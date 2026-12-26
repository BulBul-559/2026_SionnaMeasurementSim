"""C. Match published link keys and score measurements without modifying either parent."""

from __future__ import annotations

import json
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.precoding import effective_channel
from sionna_measurement_sim.io.channel_source import channel_at
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_alignment import aligned_frames
from sionna_measurement_sim.io.stage_provenance import producer
from sionna_measurement_sim.io.stage_store import open_obs, open_truth, publication, write_record

_REGIONS = ("measured", "interpolated", "extrapolated")


@dataclass
class _Energies:
    """Add each eligible link once in plan order, independent of block boundaries."""

    mask: np.ndarray
    error: float = 0.0
    energy: float = 0.0
    zero: int = 0
    scored: int = 0
    missing: int = 0
    failed: int = 0
    zero_error: float = 0.0

    def add(self, reference, estimate, valid, name, rows):
        joint = valid.ndim == 2
        masks = self.mask if joint else self.mask[None]
        counts = [int(mask.sum()) for mask in masks]
        if rows is None and not any(counts):
            self.missing += int(valid.size)
            return
        for i, (ref, est, ok) in enumerate(
            zip(reference, estimate, valid.reshape(len(valid), -1), strict=True)
        ):
            for u, success in enumerate(ok):
                energy = error = None
                if not counts[u]:
                    self.missing += 1
                    state = "no_resources"
                elif not success:
                    self.failed += 1
                    state = "estimation_failed"
                else:
                    a = ref[:, u] if joint else ref
                    b = est[:, u] if joint else est
                    energy, error = self._link(a, b, masks[u])
                    state = "scored" if energy else "zero_reference"
                if rows is not None:
                    row = rows[i * len(ok) + u]
                    row[name + "_state"] = state
                    row[name + "_resource_count"] = counts[u]
                    row[name + "_reference_energy"] = energy
                    row[name + "_error_energy"] = error
                    row[name + "_nmse"] = error / energy if energy else None

    def _link(self, ref, est, mask):
        a = np.asarray(ref[:, mask], np.complex128, order="C")
        b = np.asarray(est[:, mask], np.complex128, order="C")
        energy = float(np.sum(abs(a) ** 2))
        error = float(np.sum(abs(a - b) ** 2))
        if energy == 0:
            self.zero += 1
            self.zero_error += error
        else:
            self.scored += 1
            self.energy += energy
            self.error += error
        return energy, error

    def totals(self):
        """Sufficient statistics for pooling, with zero-energy references separate."""
        return {
            "reference_energy": self.energy,
            "error_energy": self.error,
            "zero_reference_error_energy": self.zero_error,
            "no_resources": self.missing,
            "estimation_failed": self.failed,
        }

    def result(self):
        return {
            "resource_count": int(self.mask.sum()),
            "scored": self.scored,
            "zero_reference": self.zero,
            "nmse": self.error / self.energy if self.energy else None,
        }


@dataclass
class _Separation:
    """C-only diagnostic for simultaneous spatial streams, once per frame and tone."""

    matrices: int = 0
    silent: int = 0
    deficient: int = 0
    minimum: float | None = None
    maximum: float | None = None

    def add(self, reference):
        h = np.asarray(reference.transpose(0, 3, 1, 2), dtype=np.complex128)
        if not np.isfinite(h).all():
            raise ValueError("non-finite joint reference")
        s = np.linalg.svd(h, compute_uv=False)
        top = s[..., 0]
        active = top > 0
        self.matrices += int(top.size)
        self.silent += int((~active).sum())
        if not active.any():
            return
        # A wide matrix has an implicit right nullspace even if all returned
        # singular values are positive. Silent tones have no defined ratio.
        bottom = s[..., -1] if h.shape[-2] >= h.shape[-1] else np.zeros_like(top)
        ratio = bottom[active] / top[active]
        tol = max(h.shape[-2:]) * np.finfo(np.float64).eps
        deficient = ratio <= tol
        self.deficient += int(deficient.sum())
        ratio[deficient] = 0
        lo, hi = float(ratio.min()), float(ratio.max())
        self.minimum = lo if self.minimum is None else min(self.minimum, lo)
        self.maximum = hi if self.maximum is None else max(self.maximum, hi)

    def result(self):
        return {
            "matrices": self.matrices,
            "silent": self.silent,
            "rank_deficient_active": self.deficient,
            "min_ratio": self.minimum,
            "max_ratio": self.maximum,
        }


def _decode_counts(o: h5py.File, seeds, selected: slice, rows) -> dict:
    from sionna_measurement_sim.domain.payload import draw_bits

    d = o["estimates/decoded_bits"]
    state = o["status/decoding"].asstr()[selected].reshape(-1)
    completed = np.isin(state, ["crc_pass", "crc_fail"])
    keys = np.asarray(seeds, dtype=np.uint64).ravel()
    size = d.shape[-1]
    source = draw_bits(len(keys), size, keys)
    errors = np.count_nonzero(source != d[selected].reshape(-1, size), axis=1)
    if rows is not None:
        for row, status, done, count in zip(rows, state, completed, errors, strict=True):
            row.update(
                decoding=status,
                decode_completed=bool(done),
                crc_failed=(status == "crc_fail") if done else None,
                scored_bits=size if done else 0,
                bit_errors=int(count) if done else None,
                crc_pass_with_wrong_bits=(status == "crc_pass" and bool(count)) if done else None,
            )
    n = int(completed.sum())
    failed = int(np.count_nonzero(state == "crc_fail"))
    wrong = int(np.sum(errors[completed]))
    return {
        "completed": n,
        "not_completed": len(keys) - n,
        "crc_failed": failed,
        "bit_errors": wrong,
        "scored_bits": n * size,
        "crc_pass_with_wrong_bits": int(np.count_nonzero((state == "crc_pass") & (errors > 0))),
    }


def evaluate(
    truth: Path, obs: Path, output: Path, *, block_frames: int = 64, details: bool = False
) -> dict:
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer")
    parent = open_truth(truth)
    child = open_obs(obs, parent)
    if any(Path(output).resolve().is_relative_to(p.directory) for p in (parent, child)):
        raise ValueError("evaluation output must be separate from inputs")
    with publication(output) as tmp:
        result = _write_verified(parent, child, tmp, block_frames=block_frames, details=details)
        if open_truth(parent.directory) != parent or open_obs(child.directory, parent) != child:
            raise ValueError("published inputs changed during evaluation")
    return result


def _write_verified(parent, child, tmp: Path, *, block_frames: int, details: bool):
    """Write inside an unpublished directory. Caller must verify both refs before and after."""
    recipe = json.loads((child.directory / "manifest.json").read_bytes())["recipe"]
    channel_reference = None
    if recipe["spec"]["protocol"] == "nr_pusch_mimo":
        channel_reference = recipe["channel_reference"]
    if details:
        from sionna_measurement_sim.postprocess import paired_report

        stream = paired_report.stream(
            tmp, _REGIONS, parent, child, channel_reference=channel_reference
        )
    else:
        stream = nullcontext(None)
    with stream as writer:
        result = _score(parent, child, block_frames, writer, recipe)
    if details:
        paired_report.finish(tmp, result)
    write_record(tmp / "metrics.json", result)
    return result


def _score(parent, child, block_frames, writer, recipe) -> dict:
    with (
        open_h5_read(parent.directory / "truth.h5") as t,
        open_h5_read(child.directory / "obs.h5") as o,
    ):
        frequencies = o["axes/frequencies_hz"][:]
        spec = parse_observation(recipe["spec"])
        n = len(o["index/observation_id"])
        accum = {k: _Energies(o["resources/" + k][:]) for k in _REGIONS}
        reference = "ideal_continuous_delay" if recipe["source"] == "cir_fir" else recipe["source"]
        if spec.channel_evolution == "path_doppler":
            reference = "ideal_at_tx_cp_start"
        decoder = {}
        mimo = spec.protocol == "nr_pusch_mimo"
        precoder = o["resources/precoder"][:] if mimo else None
        separation = _Separation() if spec.protocol == "nr_pusch_joint" or mimo else None
        failed = total = 0
        for section, frames in aligned_frames(t, o, recipe, block_frames=block_frames):
            ref, actual_source = channel_at(
                t,
                frequencies,
                require_cir=recipe["source"] in ("sampled_cir", "cir_fir"),
                rows=frames.physical_rows,
            )
            if actual_source != recipe["source"] and recipe["source"] != "cir_fir":
                raise ValueError("parent source mismatch")
            if precoder is not None:
                # B stores W in physical TX order, including any port permutation.
                ref = effective_channel(ref, precoder)
            est = o["estimates/cfr"][section]
            if ref.shape != est.shape:
                raise ValueError("wrong port or antenna shape")
            valid = o["status/estimation_success"][section]
            if separation is not None:
                separation.add(ref)
            total += valid.size
            failed += int((~valid).sum())
            rows = None
            if writer is not None:
                rows = writer.block(frames, o, section, valid, spec.protocol, reference)
            for name, stats in accum.items():
                stats.add(ref, est, valid, name, rows)
            if "estimates/decoded_bits" in o:
                counts = _decode_counts(o, frames.seeds(spec.seed), section, rows)
                for key, count in counts.items():
                    decoder[key] = decoder.get(key, 0) + count
            if writer is not None:
                writer.append(rows)
        result = {
            "schema": "sionna_evaluation_v1",
            "producer": producer("evaluation"),
            "truth_id": parent.truth_id,
            "truth_manifest_sha256": parent.manifest_sha256,
            "obs_id": child.obs_id,
            "obs_manifest_sha256": child.manifest_sha256,
            "received_frames": n,
            "coverage_mode": "selected" if "selected_observation_ids" in recipe else "full_plan",
            "selected_frames": n if "selected_observation_ids" in recipe else 0,
            "total": total,
            "failed": failed,
            "reference": reference,
            "aggregation": "ratio_of_summed_energies",
            "metrics": {k: v.result() for k, v in accum.items()},
            "energy_sums": {k: v.totals() for k, v in accum.items()},
        }
        if mimo:
            result["channel_reference"] = recipe["channel_reference"]
        if separation is not None:
            result["spatial_separation"] = separation.result()
        if decoder:
            bits = decoder["scored_bits"]
            completed = decoder["completed"]
            decoder.update(
                ber=decoder["bit_errors"] / bits if bits else None,
                bler=decoder["crc_failed"] / completed if completed else None,
            )
            result["decoder"] = decoder
    return result
