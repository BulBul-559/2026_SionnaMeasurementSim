"""Known-timing HE-LTF CSI check on the small packed CFR of each 4115sim case.

Read only the active CFR, plan, endpoint IDs and axes. This is an offline
frequency-domain receiver check. It does not infer delay spread or CP sufficiency.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.phy.grid_effects import GridAWGN
from sionna_measurement_sim.phy.he_ltf import ACTIVE_BINS, FFT_SIZE, SPACING_HZ, he_frame
from sionna_measurement_sim.postprocess.replay_4115 import _CHANNELS
from sionna_measurement_sim.ranging.frequency import read_4115sim_axis


def _input(path: Path) -> tuple[np.ndarray, str, int, int]:
    cfg = yaml.safe_load(path.read_bytes())
    root = Path(cfg["output"]["root_dir"])
    center = cfg["carrier"]["center_frequency_hz"]
    room = cfg["input"]["scene_id"]
    with open_h5_read(root / "channel.h5") as h:
        plan = json.loads(h.attrs["plan"])
        axis = read_4115sim_axis(h)
        roles = [h["link/" + k].asstr()[()] for k in ("tx_role", "rx_role", "phy_link_direction")]
        if (
            not h.attrs["complete"]
            or roles != ["ue", "bs", "uplink"]
            or plan["room"] != room
            or Path(plan["config"]).stem != path.stem
            or center != plan["center_hz"]
            or _CHANNELS.get(path.stem.split("_")[-1]) != center
            or plan["fft_size"] != FFT_SIZE
            or plan["exclude_bins"] != [-1, 0, 1]
            or plan["tone_spacing_hz"] != SPACING_HZ
            or cfg["carrier"]["subcarrier_spacing_hz"] != SPACING_HZ
            or cfg["carrier"]["num_subcarriers"] != 245
            or not np.array_equal(axis.bin_offsets, ACTIVE_BINS)
            or not np.array_equal(
                axis.frequencies_hz, center + np.asarray(ACTIVE_BINS) * SPACING_HZ
            )
        ):
            raise ValueError(f"wrong physical grid or case: {path}")
        if (
            not np.array_equal(h["link_id"][:], np.arange(36))
            or not np.array_equal(h["ue_id"][:], np.arange(36))
            or not np.array_equal(h["bs_id"][:], np.zeros(36))
            or not np.array_equal(h["valid_mask"][:], np.ones(36, bool))
        ):
            raise ValueError("expected all 36 valid uplinks")
        ds = h["cfr"]
        if ds.shape != (36, 1, 1, 242) or ds.dtype.kind != "c":
            raise ValueError("unexpected channel layout")
        y = ds[:].astype(np.complex128)
        if not np.isfinite(y).all() or not np.any(y != 0, axis=-1).all():
            raise ValueError("invalid or zero reference")
        return y, room, center, ds.nbytes


def measure(path: Path) -> dict:
    h, room, center, size = _input(path)
    frame = he_frame(0.0)
    clean = h * frame.transmit
    n = len(clean)
    op = GridAWGN(snr_db=20, seed=1, trial_id=0)
    # Match the V3 link keys and share normalized noise across paired room trials.
    noisy = op.apply(
        clean,
        frame.active,
        np.repeat(room, n),
        np.arange(n, dtype=np.int64) << 32,
        np.zeros(n, int),
    )
    ref_power = np.sum(abs(h) ** 2, axis=(1, 2, 3))
    out = {
        "case": str(path),
        "room": room,
        "center_hz": center,
        "links": n,
        "cfr_bytes": size,
        "energy": float(ref_power.sum()),
    }
    for name, signal, n0 in [
        ("clean", clean, np.zeros(n)),
        ("awgn20", noisy, op.variance(clean, frame.active)),
    ]:
        result = frame.receive(signal, n0)
        if (
            not result.success.all()
            or result.estimate.shape != h.shape
            or not np.isfinite(result.estimate).all()
        ):
            raise ValueError(f"incomplete HE estimate: {path}")
        err = np.sum(abs(result.estimate - h) ** 2, axis=(1, 2, 3))
        out[name] = {
            "error_energy": float(err.sum()),
            "nmse": float(err.sum() / ref_power.sum()),
            "link_nmse": (err / ref_power).tolist(),
        }
    return out


def report(files: list[Path]) -> dict:
    if not files or len(
        {Path(yaml.safe_load(path.read_bytes())["output"]["root_dir"]).resolve() for path in files}
    ) != len(files):
        raise ValueError("empty or duplicate set of channel files")
    cases = [measure(path) for path in files]
    summary = {key: sum(c[key] for c in cases) for key in ("links", "cfr_bytes", "energy")}
    summary.update(
        files=len(cases),
        estimates_per_setting=summary["links"] * 242,
        receiver=he_frame(0.0).receiver_version,
        noise=GridAWGN.version,
        seed=1,
        trial_id=0,
        snr_db=20,
        tx_power_dbm=0,
    )
    for key in ("clean", "awgn20"):
        rows = np.concatenate([case[key]["link_nmse"] for case in cases])
        summary[key] = {
            "nmse": sum(case[key]["error_energy"] for case in cases) / summary["energy"],
            "link_p50_p95_max": np.percentile(rows, [50, 95, 100]).tolist(),
        }
    return {"summary": summary, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()
    cfg = Path("config/tasks/4115sim")
    files = [cfg / "02_empty_ch01.yaml", cfg / "06_obs_ch01.yaml"]
    if args.all:
        files += sorted(set(cfg.rglob("*_ch*.yaml")) - set(files))
        if len(files) != 42:
            raise ValueError("expected exactly 42 historical recipes")
    print(json.dumps(report(files), allow_nan=False))


if __name__ == "__main__":
    main()
