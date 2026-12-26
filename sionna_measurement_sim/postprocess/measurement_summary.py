"""Pool only comparable scene results. Counts, not averages, define denominators."""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

REGIONS = ("measured", "interpolated", "extrapolated")
_COUNTS = ("received_frames", "total", "failed", "selected_frames")
_DECODER = (
    "completed",
    "not_completed",
    "crc_failed",
    "bit_errors",
    "scored_bits",
    "crc_pass_with_wrong_bits",
)


def _fraction(num, den):
    return num / den if den else None


def _counts(rows):
    counts = {k: sum(r[k] for r in rows) for k in _COUNTS}
    counts.update(
        scenes=len({r["scene_id"] for r in rows}),
        observations=len(rows),
        selected_observations=sum(r["coverage_mode"] == "selected" for r in rows),
        estimation_failure_rate=_fraction(counts["failed"], counts["total"]),
    )
    return counts


def _region(rows, key):
    totals = [item["energy_sums"][key] for item in rows]
    metrics = [item["metrics"][key] for item in rows]
    for row, s, m in zip(rows, totals, metrics, strict=True):
        if (
            s["no_resources"] + s["estimation_failed"] + m["zero_reference"] + m["scored"]
            != row["total"]
            or (m["scored"] > 0) != (s["reference_energy"] > 0)
            or _fraction(s["error_energy"], s["reference_energy"]) != m["nmse"]
        ):
            raise ValueError("inconsistent energy or member accounting")
    result = {
        name: math.fsum(s[name] for s in totals)
        for name in ("error_energy", "reference_energy", "zero_reference_error_energy")
    }
    result.update(
        {name: sum(s[name] for s in totals) for name in ("no_resources", "estimation_failed")}
    )
    result.update({name: sum(m[name] for m in metrics) for name in ("zero_reference", "scored")})
    measured = [
        (m["nmse"], r["scene_id"])
        for r, m in zip(rows, metrics, strict=True)
        if m["nmse"] is not None
    ]
    values = [v for v, _ in measured]
    result.update(
        nmse=_fraction(result["error_energy"], result["reference_energy"]),
        scene_mean_nmse=_fraction(math.fsum(values), len(values)),
        scenes_scored=len(values),
        scene_p95_nmse=float(np.percentile(values, 95)) if values else None,
        worst_scene=max(measured)[1] if values else None,
        max_nmse=max(values) if values else None,
    )
    return result


def _decode(rows):
    if not any("decoder" in r for r in rows):
        return None
    if not all("decoder" in r for r in rows):
        raise ValueError("inconsistent decoder coverage")
    d = {key: sum(r["decoder"][key] for r in rows) for key in _DECODER}
    if d["completed"] + d["not_completed"] != sum(r["total"] for r in rows):
        raise ValueError("inconsistent decoder member count")
    d.update(
        ber=_fraction(d["bit_errors"], d["scored_bits"]),
        bler=_fraction(d["crc_failed"], d["completed"]),
    )
    return d


def summarize(rows):
    """One row per (scene, recipe). Never pool unlike receive grids or references."""
    if not rows:
        raise ValueError("empty measurement cohort")
    groups = defaultdict(list)
    seen = set()
    splits = {}
    by_scene = defaultdict(set)
    for r in rows:
        key = r["scene_id"], r["recipe_id"]
        if key in seen or r["split"] != splits.setdefault(r["scene_id"], r["split"]):
            raise ValueError("duplicate or cross-split scene/recipe")
        seen.add(key)
        by_scene[r["scene_id"]].add(r["recipe_id"])
        groups[(r["split"], r["recipe_id"], r["axis_sha256"])].append(r)
    if any(s != next(iter(by_scene.values())) for s in by_scene.values()):
        raise ValueError("incomplete recipe coverage across scenes")
    aggregated = []
    for group, items in sorted(groups.items()):
        first = items[0]
        info = {
            k: first[k]
            for k in (
                "split",
                "recipe_id",
                "axis_sha256",
                "protocol",
                "trial_id",
                "reference",
                "noise",
                "snr_db",
                "coverage_mode",
                "receiver_prior",
            )
        }
        if first["protocol"] == "nr_pusch_mimo":
            if any(r.get("channel_reference") != "effective_hw" for r in items):
                raise ValueError("expected effective SU-MIMO channels")
            info["channel_reference"] = "effective_hw"
        if any(r[k] != v for k, v in info.items() for r in items):
            raise ValueError(f"incompatible measurement group {group}")
        outcome = {
            **info,
            **_counts(items),
            "metrics": {key: _region(items, key) for key in REGIONS},
            "decoder": _decode(items),
        }
        aggregated.append(outcome)
    return {"counts": _counts(rows), "groups": aggregated}


def flat_rows(rows):
    """Stable Parquet columns. Details remain in the independently inspectable reports."""
    rows = list(rows)
    include_reference = any("channel_reference" in r for r in rows)
    for row in rows:
        out = {
            k: v
            for k, v in row.items()
            if k
            not in ("metrics", "energy_sums", "decoder", "files", "producer", "spatial_separation")
        }
        if include_reference:
            out["channel_reference"] = row.get("channel_reference")
        for key in REGIONS:
            for name in ("metrics", "energy_sums"):
                out.update({key + "_" + k: v for k, v in row[name][key].items()})
        for name in (*_DECODER, "ber", "bler"):
            out["decoder_" + name] = row.get("decoder", {}).get(name)
        for name in ("matrices", "silent", "rank_deficient_active", "min_ratio", "max_ratio"):
            out["spatial_" + name] = row.get("spatial_separation", {}).get(name)
        yield out
