"""Compare finite-record clock interpolation with the ideal delay of a HE-LTF symbol.

Run from the repository root, with explicit 4115sim YAML files as read-only
sources. Only small summary statistics leave the temporary directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def capture(obs):
    with h5py.File(obs.directory / "obs.h5") as h:
        if not np.all(h["status/estimation_success"][:]):
            raise ValueError("not all HE-LTF estimates succeeded")
        a = h["estimates/cfr"][:].astype(np.complex128)
        if a.shape[1:] != (1, 1, 242) or not len(a) or not np.isfinite(a).all():
            raise ValueError("expected finite SISO HE-LTF estimates")
        return a[:, 0, 0], h["axes/frequencies_hz"][:], h["index/observation_id"][:]


def compare(clean, estimate, offsets, seconds):
    # With an ideal time shift the entire training symbol is rotated on
    # each bin. Removing this expected phase isolates non-ideal residuals.
    expected = clean * np.exp(-2j * np.pi * offsets * seconds)
    power = np.sum(abs(clean) ** 2, axis=0)
    error = np.sum(abs(estimate - expected) ** 2, axis=0)
    magnitude = np.sum(abs(estimate) ** 2, axis=0)
    if np.any(power <= 0) or not all(np.isfinite(v).all() for v in (power, error, magnitude)):
        raise ValueError("non-finite or unexcited tone in clock witness")
    return {
        "phase_referenced_nmse": float(error.sum() / power.sum()),
        "uncorrected_nmse": float(np.sum(abs(estimate - clean) ** 2) / power.sum()),
        "edge_rms_ratio": float(np.sqrt((magnitude[0] + magnitude[-1]) / (power[0] + power[-1]))),
        "tone_rms_ratio": np.sqrt(magnitude / power).tolist(),
        "tone_nmse": (error / power).tolist(),
    }


def measure(config, work):
    from sionna_measurement_sim.app.observe import observe
    from sionna_measurement_sim.config.stages import parse_observation
    from sionna_measurement_sim.io.import_4115 import import_4115_truth
    from sionna_measurement_sim.io.stage_store import open_obs, open_truth

    t = import_4115_truth(config, work / "T", include_cir=True)
    identity = json.loads((t.directory / "manifest.json").read_bytes())
    with h5py.File(t.directory / "truth.h5") as h:
        fc = float(np.asarray(h["axes/carrier_hz"][()]).item())
    tones = np.r_[np.arange(-122, -1), np.arange(2, 123)]
    offsets = tones * 78125
    summary = {
        "config": str(config),
        "carrier_hz": fc,
        "truth_id": t.truth_id,
        "truth_manifest_sha256": t.manifest_sha256,
        "parent_recipe": identity["recipe"],
        "bins": tones.tolist(),
        "results": [],
    }
    for factor in (1, 2):
        spec = {
            "protocol": "wifi_he_su",
            "save_rx": True,
            "tx_power_dbm": 0,
            "iq": {"fft_size": 256, "oversampling": factor, "cp_length": 64, "half_width": 16},
        }
        clean = observe(parse_observation(spec), t.directory, work / f"clean-{factor}")
        h0, f, ids = capture(clean)
        if not np.array_equal(f - fc, offsets) or len(np.unique(ids)) != len(h0):
            raise ValueError("wrong HE-LTF bins or repeated observations")
        for delay_ns in (12.5, 25.0):
            delay_samples = delay_ns * factor / 50
            for op in ("clock", "clock_sinc"):
                recipe = {
                    **spec,
                    "impairments": [dict(kind=op, ppm=0, delay_samples=delay_samples)],
                }
                o = observe(
                    parse_observation(recipe),
                    t.directory,
                    work / f"{op}-{factor}-{delay_ns}",
                    replay=clean.directory,
                    block_frames=12,
                )
                h1, f1, ids1 = capture(o)
                if not np.array_equal(f, f1) or not np.array_equal(ids, ids1):
                    raise ValueError("clock replay changed observation identities or frequencies")
                row = compare(h0, h1, offsets, delay_ns * 1e-9)
                row.update(
                    oversampling=factor,
                    operator=op,
                    delay_ns=delay_ns,
                    delay_samples=delay_samples,
                    observations=len(ids),
                    obs_id=o.obs_id,
                    clean_obs_id=clean.obs_id,
                )
                summary["results"].append(row)
                summary["producer"] = json.loads((o.directory / "manifest.json").read_bytes())[
                    "producer"
                ]
        if open_obs(clean.directory, t) != clean:
            raise ValueError("clean input changed during replay")
    if open_truth(t.directory) != t:
        raise ValueError("truth changed during replay")
    return summary


def main():
    from sionna_measurement_sim.io.stage_store import checksum, publication, write_record

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sources = [
        Path(yaml.safe_load(p.read_bytes())["output"]["root_dir"]).resolve() for p in args.config
    ]
    if len(set(sources)) != len(sources) or any(
        args.output.resolve().is_relative_to(p) for p in sources
    ):
        raise ValueError("choose distinct inputs and an independent output")
    records = []
    for conf in args.config:
        with TemporaryDirectory(prefix="he-clock-") as td:
            records.append(measure(conf, Path(td)))
    with publication(args.output) as tmp:
        write_record(
            tmp / "report.json",
            {
                "schema": "he_clock_witness_v1",
                "source_sha256": checksum(Path(__file__)),
                "cases": records,
            },
        )
    print(
        json.dumps(
            {
                "report": str(args.output / "report.json"),
                "sha256": checksum(args.output / "report.json"),
            }
        )
    )


if __name__ == "__main__":
    main()
