"""Read-only replay of the historical 4115sim ideal SISO channels, without RT or PHY."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import yaml

from sionna_measurement_sim.ranging.frequency import read_4115sim_axis

_CHANNELS = {"ch01": 2_412_000_000, "ch06": 2_437_000_000, "ch11": 2_462_000_000}
_BINS = np.arange(-122, 123)
_ACTIVE = np.abs(_BINS) > 1
_RAW_CIR = ("cir_coefficients", "cir_delays_s", "cir_valid")
_PACKED_CIR = ("coefficients", "delays_s", "offsets")


def _check(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def _evaluate(a: np.ndarray, tau: np.ndarray, spacing_hz: float) -> np.ndarray:
    """Evaluate all 245 offsets in complex128, carrying carrier phase only in a."""
    _check(a.shape == tau.shape and a.ndim == 1, "CIR shape mismatch")
    _check(np.isfinite(a).all() and np.isfinite(tau).all() and (tau >= 0).all(), "invalid CIR")
    result = np.zeros(245, dtype=np.complex128)
    # Recur by one tone, never quantize delays. vdot conjugates the phase alone.
    for start in range(0, len(a), 8192):
        tile = slice(start, start + 8192)
        b = a[tile].astype(np.complex128)
        step = np.exp(-2j * np.pi * spacing_hz * tau[tile].astype(np.float64))
        phase = np.ones_like(step)
        result[122] += b.sum()
        for k in range(1, 123):
            phase *= step
            result[122 + k] += np.dot(phase, b)
            result[122 - k] += np.vdot(phase, b)
    return result


def _check_axes(raw: h5py.File, packed: h5py.File, carrier: int) -> float:
    source = read_4115sim_axis(raw)
    dest = read_4115sim_axis(packed)
    _check(np.array_equal(source.bin_offsets, _BINS), "raw must contain all 245 bins")
    _check(np.array_equal(dest.bin_offsets, _BINS[_ACTIVE]), "packed must contain 242 bins")
    _check(source.frequencies_hz[122] == carrier, "wrong carrier for this recipe")
    _check(np.array_equal(dest.frequencies_hz, source.frequencies_hz[_ACTIVE]), "mixed channels")
    return source.spacing_hz


def _check_links(raw: h5py.File, packed: h5py.File) -> np.ndarray:
    for h5 in (raw, packed):
        roles = tuple(
            h5["link/" + k].asstr()[()] for k in ("tx_role", "rx_role", "phy_link_direction")
        )
        _check(roles == ("ue", "bs", "uplink"), "expected UE->BS uplink")
    _check(packed.attrs["complete"], "incomplete channel file")
    for key, expected in (
        ("link_id", np.arange(36)),
        ("ue_id", np.arange(36)),
        ("bs_id", np.zeros(36)),
        ("ue_code", raw["topology/tx_labels"][:]),
        ("ue_pos", raw["topology/tx_positions_m"][:]),
        ("bs_pos", np.repeat(raw["topology/rx_positions_m"][:], 36, axis=0)),
    ):
        _check(np.array_equal(packed[key][:], expected), f"source mismatch: {key}")
    _check("channel/truth/cfr" in raw, "missing direct CFR reference")
    direct = raw["channel/truth/cfr"][:]
    stored = packed["cfr"][:]
    _check(
        direct.shape == (36, 1, 1, 1, 245) and stored.shape == (36, 1, 1, 242), "invalid SISO axes"
    )
    reference = direct[:, 0, 0, 0]
    _check(reference.dtype.kind == "c" and np.isfinite(reference).all(), "invalid direct CFR")
    _check(
        np.array_equal(reference[:, _ACTIVE], stored[:, 0, 0]), "packed CFR differs from raw mask"
    )
    valid = raw["channel/truth/has_geometric_signal"][:].reshape(36)
    _check(np.array_equal(valid, packed["valid_mask"][:]), "wrong link validity")
    return reference.astype(np.complex128)


def _relative(estimate: np.ndarray, reference: np.ndarray) -> float | None:
    norm = np.linalg.norm(reference)
    return float(np.linalg.norm(estimate - reference) / norm) if norm else None


def _replay(
    raw: h5py.File,
    packed: h5py.File,
    direct: np.ndarray,
    spacing: float,
) -> list[dict[str, Any]]:
    source = raw["channel/truth"]
    required = [f"channel/truth/{k}" for k in _RAW_CIR if k not in source]
    required.extend(f"cir/{k}" for k in _PACKED_CIR if f"cir/{k}" not in packed)
    if required:
        return [{"link": i, "unavailable": required} for i in range(len(direct))]
    a, tau, valid = (source[k] for k in _RAW_CIR)
    ca, ct, offsets = (packed["cir/" + k] for k in _PACKED_CIR)
    n = len(direct)
    _check(a.shape == tau.shape == valid.shape and a.shape[:-1] == (1, n, 1, 1, 1), "CIR axes")
    _check(valid.dtype.kind == "b" and a.dtype.kind == "c" and tau.dtype.kind == "f", "CIR types")
    _check(ca.dtype.kind == "c" and ct.dtype.kind == "f", "packed CIR types")
    _check(offsets.dtype.kind in "iu", "noninteger sparse offsets")
    bounds = offsets[:].astype(np.int64)
    _check(
        bounds.shape == (n + 1,)
        and bounds[0] == 0
        and np.all(np.diff(bounds) >= 0)
        and ca.shape == ct.shape == (bounds[-1],),
        "invalid sparse offsets",
    )
    _check(
        np.array_equal(np.diff(bounds), source["geometric_path_count"][:].ravel()), "path counts"
    )
    _check(np.array_equal(np.diff(bounds) > 0, packed["valid_mask"][:]), "CIR validity")
    rows = []
    # Six links align the raw gzip chunk sizes (2 for coefficients and 3 for masks).
    for start in range(0, n, 6):
        selected = slice(start, min(start + 6, n))
        coeffs, times, masks = (ds[0, selected, 0, 0, 0, :] for ds in (a, tau, valid))
        for j, mask in enumerate(masks):
            i = start + j
            span = slice(bounds[i], bounds[i + 1])
            b, delays = ca[span], ct[span]
            _check(np.array_equal(b, coeffs[j, mask]), f"CIR coefficient mismatch at link {i}")
            _check(np.array_equal(delays, times[j, mask]), f"CIR delay mismatch at link {i}")
            replay = _evaluate(b, delays, spacing)
            ref = direct[i]
            rows.append(
                {
                    "link": i,
                    "paths": len(b),
                    "valid": bool(len(b)),
                    "active": _relative(replay[_ACTIVE], ref[_ACTIVE]),
                    "omitted": _relative(replay[~_ACTIVE], ref[~_ACTIVE]),
                    "full": _relative(replay, ref),
                    "peak_absolute": float(np.max(np.abs(replay - ref))),
                }
            )
    return rows


def replay_file(config_path: Path) -> dict[str, Any]:
    cfg = yaml.safe_load(config_path.read_text())
    carrier = _CHANNELS[config_path.stem.split("_")[-1]]
    profile = cfg["carrier"]
    _check(profile["center_frequency_hz"] == carrier, "recipe carrier mismatch")
    _check(
        profile["num_subcarriers"] == 245 and profile["subcarrier_spacing_hz"] == 78_125,
        "recipe frequency grid mismatch",
    )
    root = Path(cfg["output"]["root_dir"])
    with (
        h5py.File(root / "raw/results.h5", "r") as raw,
        h5py.File(root / "channel.h5", "r") as packed,
    ):
        spacing = _check_axes(raw, packed, carrier)
        room = raw["scene/scene_id"].asstr()[()]
        _check(room == cfg["input"]["scene_id"], "wrong source scene")
        snapshot = json.loads(raw["meta/config_snapshot"].asstr()[()])
        _check(
            not snapshot["normalize_delays"]
            and not snapshot["normalize_cfr"]
            and snapshot["num_time_steps"] == 1,
            "expected static, absolute-delay, unnormalized archive",
        )
        for key in ("max_depth", "diffuse_reflection"):
            _check(snapshot[key] == cfg["rt"][key], f"wrong RT setting: {key}")
        direct = _check_links(raw, packed)
        rows = _replay(raw, packed, direct, spacing)
        heights = []
        for role in ("bs", "ue"):
            z = packed[f"{role}_pos"][:, 2]
            _check(np.allclose(z, z[0]), f"mixed {role} heights")
            heights.append(round(float(z[0]), 3))
        return {
            "case": str(config_path),
            "room": room,
            "carrier_hz": carrier,
            "bs_ue_m": heights,
            "diffuse": snapshot["diffuse_reflection"],
            "depth": snapshot["max_depth"],
            "links": rows,
        }


def summarize(cases: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [row for case in cases for row in case["links"]]
    available = [r for r in rows if "unavailable" not in r]
    result = {
        "files": len(cases),
        "links": len(rows),
        "unavailable": len(rows) - len(available),
        "missing": sorted({name for r in rows for name in r.get("unavailable", [])}),
        "invalid": sum(not r["valid"] for r in available),
        "paths": sum(r["paths"] for r in available),
        "peak_absolute": max((r["peak_absolute"] for r in available), default=None),
    }
    for field in ("active", "omitted", "full"):
        values = [r[field] for r in available if r[field] is not None]
        result[field] = {
            "count": len(values),
            "p50_p95_max": np.percentile(values, [50, 95, 100]).tolist() if values else None,
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="all 42 configured 2.4 GHz cases")
    parser.add_argument("--details", action="store_true", help="include per-link error records")
    args = parser.parse_args()
    configs = Path("config/tasks/4115sim")
    first = [configs / "02_empty_ch01.yaml", configs / "06_obs_ch01.yaml"]
    order = first
    if args.all:
        order = first + sorted(set(configs.rglob("*_ch*.yaml")) - set(first))
        _check(len(order) == 42, "unexpected number of 2.4 GHz recipes")
    cases = [replay_file(p) for p in order]
    result = {
        "summary": summarize(cases),
        "cases": [
            dict(
                **{k: v for k, v in c.items() if k != "links"},
                **({"details": c["links"]} if args.details else {}),
                **summarize([c]),
            )
            for c in cases
        ],
    }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
