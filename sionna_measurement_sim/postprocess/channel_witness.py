"""Read-only, independent complex128 checks of a V3 truth publication.

Run python -m sionna_measurement_sim.postprocess.channel_witness TRUTH_DIR.
Exit 0 reports measurements or a passing gate, 1 means a failed gate, 2 an
invalid publication or invalid limits. No fitted corrections or RT imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.io.stage_store import open_truth


@dataclass(frozen=True)
class WitnessLimits:
    """Supply limits before reading any results. With no limits, only measure."""

    cir_rtol: float | None = None
    zero_atol: float | None = None
    paths_rtol: float | None = None
    zero_floor: float = 0.0

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError(f"{key} must be finite and nonnegative")
        if (self.cir_rtol is None) != (self.zero_atol is None):
            raise ValueError("set both --cir-rtol and --zero-atol to enforce limits")
        if self.paths_rtol is not None and self.cir_rtol is None:
            raise ValueError("--paths-rtol requires CIR and zero-response limits")


def _synthesize(
    group: h5py.Group,
    link: int,
    snapshot: int,
    time_s: float,
    frequencies: np.ndarray,
    shape: tuple[int, ...],
    *,
    raw: bool,
) -> np.ndarray:
    """Sum valid paths only. Raw RT coefficients require absolute RF frequencies.

    Sionna RT 2.0.1 Paths.cir uses -2π fc τ and +2π Doppler t. Paths.cfr
    subsequently applies -2π (f-fc) τ. CIR already embeds the first two phases.
    Do not call the production sampler or round the intermediate to complex64.
    """
    key = (link,) if raw else (snapshot, link)
    coeff = group["a" if raw else "coefficients"][key]
    tau = group["tau_s" if raw else "delays_s"][key]
    valid = group["valid"][key]
    if (
        coeff.dtype.kind != "c"
        or tau.dtype.kind != "f"
        or valid.dtype.kind != "b"
        or coeff.shape != tau.shape
        or coeff.shape != valid.shape
        or coeff.shape[:-1] != shape[:-1]
    ):
        raise ValueError("invalid coefficient, delay or mask axes")
    doppler = group["doppler_hz"][key] if raw else None
    if doppler is not None and (doppler.shape != valid.shape or doppler.dtype.kind != "f"):
        raise ValueError("invalid Doppler axes")
    result = np.zeros(shape, dtype=np.complex128)
    for pair in np.ndindex(shape[:-1]):
        indices = np.flatnonzero(valid[pair])
        for p in range(0, indices.size, 1024):
            active = indices[p : p + 1024]
            b = coeff[pair][active].astype(np.complex128)
            delays = tau[pair][active].astype(np.float64)
            if np.any(delays < 0) or not np.isfinite(delays).all() or not np.isfinite(b).all():
                raise ValueError("invalid active path")
            if doppler is not None:
                fd = doppler[pair][active].astype(np.float64)
                if not np.isfinite(fd).all():
                    raise ValueError("invalid Doppler")
                b *= np.exp(2j * np.pi * time_s * fd)
            for k in range(0, frequencies.size, 256):
                block = slice(k, k + 256)
                phases = -2j * np.pi * frequencies[block, None] * delays[None, :]
                result[pair][block] += np.sum(np.exp(phases) * b[None, :], axis=1)
    if not np.isfinite(result).all():
        raise ValueError("non-finite reconstruction")
    return result


def _summary(values: list[float]) -> dict:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    median, p95, p99 = np.percentile(values, [50, 95, 99])
    return {
        "count": len(values),
        "mean": float(np.mean(values)),
        "p50": float(median),
        "p95": float(p95),
        "p99": float(p99),
        "max": max(values),
    }


def _comparison(h5: h5py.File, limits: WitnessLimits, *, raw: bool) -> dict:
    cfr = h5["channel/cfr"]
    group = h5["paths" if raw else "channel/cir"]
    times = np.array(h5["axes/time_s"], dtype=np.float64)
    frequencies = np.array(h5["axes/frequencies_hz"], dtype=np.float64)
    if not raw:
        frequencies -= float(h5["axes/carrier_hz"][()])
    rtol = limits.paths_rtol if raw else limits.cir_rtol
    rows = []
    failed = []
    zero_errors = []
    for j, link_id in enumerate(h5["links/link_id"][:]):
        norm = residual = 0.0
        peak = -1.0
        worst = None
        zero_peak = None
        zero_worst = None
        for i, time_s in enumerate(times):
            expected = np.asarray(cfr[i, j], dtype=np.complex128)
            actual = _synthesize(
                group,
                j,
                i,
                float(time_s),
                frequencies,
                expected.shape,
                raw=raw,
            )
            error = np.abs(actual - expected)
            here = float(error.max())
            if here > peak:
                peak = here
                pair_bin = np.unravel_index(error.argmax(), error.shape)
                worst = [i, j, *map(int, pair_bin)]
            # A zero snapshot has no relative error. Keep it visible even on
            # links with other, nonzero snapshots.
            if np.max(np.abs(expected)) <= limits.zero_floor:
                zero_errors.append(here)
                if zero_peak is None or here > zero_peak:
                    zero_peak = here
                    peak_bin = np.unravel_index(error.argmax(), error.shape)
                    zero_worst = [i, j, *map(int, peak_bin)]
            else:
                norm += float(np.vdot(expected, expected).real)
                residual += float(np.sum(error**2))
        relative = float(np.sqrt(residual / norm)) if norm else None
        if rtol is not None and (
            (relative is not None and relative > rtol)
            or (zero_peak is not None and zero_peak > limits.zero_atol)
        ):
            failed.append(j)
        rows.append(
            {
                "link_index": j,
                "link_id": int(link_id),
                "relative_l2": relative,
                "max_abs": peak,
                "worst_index": worst,
                "zero_max_abs": zero_peak,
                "worst_zero_index": zero_worst,
            }
        )
    nonzero = [row for row in rows if row["relative_l2"] is not None]
    worst_relative = max(nonzero, key=lambda row: row["relative_l2"], default=None)
    return {
        "status": "measured" if rtol is None else ("failed" if failed else "passed"),
        "frequency_reference": "absolute_hz" if raw else "offset_from_carrier_hz",
        "relative_l2": _summary([row["relative_l2"] for row in nonzero]),
        "zero_snapshot_max_abs": _summary(zero_errors),
        "link_max_abs": _summary([row["max_abs"] for row in rows]),
        "worst_index": max(rows, key=lambda row: row["max_abs"])["worst_index"],
        "worst_relative_link_index": worst_relative["link_index"] if worst_relative else None,
        "failed_link_indices": failed,
        "per_link": rows,
    }


def channel_witness(directory: Path, limits: WitnessLimits | None = None) -> dict:
    """Validate one publication, then independently compare its stored products."""
    limits = limits or WitnessLimits()
    ref = open_truth(directory)
    payload = (ref.directory / "manifest.json").read_bytes()
    if hashlib.sha256(payload).hexdigest() != ref.manifest_sha256:
        raise ValueError("manifest changed during witness")
    record = json.loads(payload)
    if not {"cir", "cfr"} <= set(record["products"]):
        raise ValueError("witness requires both cir and cfr in a single truth publication")
    recipe = record["recipe"]
    rt = recipe.get("spec", {}).get("rt", {})
    if (
        recipe.get("coefficient_reference") != "baseband_including_carrier_phase"
        or recipe.get("gain_normalization") != "none"
        or rt.get("normalize_cfr")
        or rt.get("normalize_delays")
    ):
        raise ValueError("unverified CIR coefficient or normalization convention")
    with h5py.File(ref.directory / "truth.h5", "r") as h5:
        if h5["meta/truth_id"].asstr()[()] != ref.truth_id:
            raise ValueError("truth changed during witness")
        cir = _comparison(h5, limits, raw=False)
        if "paths" not in record["products"]:
            paths = {"status": "unavailable", "reason": "paths product absent"}
        elif (
            recipe.get("versions", {}).get("sionna_rt") != "2.0.1"
            or rt.get("engine") != "sionna_rt"
            or recipe.get("time_model") != "frozen_geometry_doppler"
        ):
            paths = {"status": "unverified", "reason": "unknown raw path phase convention"}
        else:
            paths = _comparison(h5, limits, raw=True)
    status = cir["status"]
    if limits.paths_rtol is not None and paths["status"] != "passed":
        status = "failed"
    return {
        "status": status,
        "truth_id": ref.truth_id,
        "manifest_sha256": ref.manifest_sha256,
        "limits": asdict(limits),
        "index_order": "snapshot,link,rx_ant,tx_ant,subcarrier",
        "precision": "complex128",
        "cir": cir,
        "paths": paths,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("truth", type=Path, help="V3 truth publication directory")
    parser.add_argument("--cir-rtol", type=float, help="maximum relative L2 per link")
    parser.add_argument("--paths-rtol", type=float, help="require and test raw paths as well")
    parser.add_argument("--zero-atol", type=float, help="maximum absolute error for zero snapshots")
    parser.add_argument(
        "--zero-floor", type=float, default=0, help="zero snapshot amplitude cutoff"
    )
    args = parser.parse_args(argv)
    try:
        limits = WitnessLimits(args.cir_rtol, args.zero_atol, args.paths_rtol, args.zero_floor)
        report = channel_witness(args.truth, limits)
        print(json.dumps(report, allow_nan=False))
    except (ValueError, OSError, KeyError, TypeError, ArithmeticError) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}))
        return 2
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
