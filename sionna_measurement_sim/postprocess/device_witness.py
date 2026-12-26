"""Read-only comparison of two small V3 truth publications.

Default cpu -> cuda. Use --cpu-repeat for a CPU repeatability control.
Exit 0: passed. Exit 1: discrete or numerical differences. Exit 2: invalid inputs.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_contract import PRODUCTS, TRUTH_KEYS
from sionna_measurement_sim.io.stage_store import checksum, digest, open_truth

_PRODUCTS = {"cfr", "cir", "paths", "labels"}
_FIELDS = (TRUTH_KEYS - {"meta/truth_id"}) | set.union(*(PRODUCTS[k] for k in _PRODUCTS))
_IDENTITY = ("axes/", "devices/", "links/", "scene/")
_PATH_IDS = {"path_depth", "path_type", "interaction_type", "object_id", "primitive_id"}


@dataclass(frozen=True)
class DeviceLimits:
    """Predeclared engineering budgets for the small 3.5 GHz fixture, not a GPU fit."""

    relative_l2: float = 1e-3
    zero_floor: float = 1e-12
    zero_atol: float = 1e-10
    delay_s: float = 1e-12
    distance_m: float = 1e-4
    angle_rad: float = 2e-4
    doppler_hz: float = 1e-3
    power_db: float = 1e-2

    def __post_init__(self):
        for field, value in asdict(self).items():
            if type(value) not in (int, float) or not np.isfinite(value) or value < 0:
                raise ValueError(f"invalid limit: {field}")


def _read(path: Path, backend: str):
    ref = open_truth(path)
    directory = ref.directory
    record = json.loads((directory / "manifest.json").read_text())
    recipe = dict(record["recipe"])
    if recipe.pop("solver_backend", None) != backend:
        raise ValueError(f"expected solver_backend={backend} in {directory}")
    if set(record["products"]) != _PRODUCTS or record["products"] != recipe["spec"]["products"]:
        raise ValueError("compare complete cfr, cir, paths and labels publications")
    if not recipe["inputs"] or record["producer"]["source_scope"] != "truth":
        raise ValueError("missing provenance")
    filename = directory / "truth.h5"
    with open_h5_read(filename) as h:
        fields = {key: np.asarray(h[key][()]) for key in sorted(_FIELDS)}
    if checksum(directory / "manifest.json") != ref.manifest_sha256 or (
        checksum(filename) != record["file"]["sha256"]
    ):
        raise ValueError("publication changed during comparison")
    evidence = {
        "directory": str(directory),
        "solver_backend": backend,
        "truth_id": ref.truth_id,
        "manifest_sha256": ref.manifest_sha256,
        "file_sha256": record["file"]["sha256"],
        "producer": record["producer"],
        "recipe_without_backend_sha256": digest(recipe),
    }
    return fields, evidence


def _summary(values, active, limit=None):
    """Worst indices always refer to the original reference axes."""
    flat = np.flatnonzero(active)
    result = {
        "count": int(flat.size),
        "p50": None,
        "p95": None,
        "p99": None,
        "max": None,
        "worst_index": None,
        "limit": limit,
        "exceeded": 0,
    }
    if flat.size:
        x = values.ravel()[flat]
        if not np.isfinite(x).all():
            raise ValueError("non-finite numerical error")
        peak = flat[x.argmax()]
        result.update(
            zip(("p50", "p95", "p99"), map(float, np.percentile(x, [50, 95, 99])), strict=True)
        )
        result["max"] = float(x.max())
        result["worst_index"] = list(map(int, np.unravel_index(peak, values.shape)))
        if limit is not None:
            result["exceeded"] = int(np.count_nonzero(x > limit))
    return result


def _channel(values, other, active, limits):
    """Measure one response vector over all antenna pairs and bins or paths."""
    a = np.where(active, values, 0).astype(np.complex128)
    b = np.where(active, other, 0).astype(np.complex128)
    diff = np.abs(a - b)
    axes = (-3, -2, -1)
    peak = np.max(np.abs(a), axis=axes, initial=0)
    present = np.any(active, axis=axes)
    nonzero = present & (peak > limits.zero_floor)
    relative = np.zeros_like(peak)
    norm = np.sqrt(np.sum(np.abs(a) ** 2, axis=axes))
    np.divide(np.sqrt(np.sum(diff**2, axis=axes)), norm, out=relative, where=nonzero)
    return {
        "absolute": _summary(diff, active),
        "relative_l2": _summary(relative, nonzero, limits.relative_l2),
        "zero_max_abs": _summary(
            np.max(diff, axis=axes, initial=0), present & ~nonzero, limits.zero_atol
        ),
    }


def _key(fields, index):
    """Discrete topology only. No fit to delays, gains, phases or vertex positions."""
    interactions = fields["paths/interaction_type"][index]
    steps = tuple(
        (
            int(interactions[j]),
            int(fields["paths/object_id"][index][j]),
            int(fields["paths/primitive_id"][index][j]),
        )
        for j in np.flatnonzero(interactions)
    )
    return (
        fields["paths/path_type"][index].decode(),
        int(fields["paths/path_depth"][index]),
        steps,
    )


def _align(a, b, issues):
    """Reorder candidate paths only inside each unique antenna-pair correspondence."""
    valid = a["paths/valid"]
    order = np.broadcast_to(np.arange(valid.shape[-1]), valid.shape).copy()
    selected = valid.copy()
    excluded = 0
    for pair in np.ndindex(valid.shape[:-1]):
        slots = np.flatnonzero(valid[pair])
        left = [_key(a, (*pair, p)) for p in slots]
        right = [_key(b, (*pair, p)) for p in slots]
        lookup = dict(zip(right, slots, strict=True))
        if set(left) != set(right) or len(lookup) != len(slots):
            selected[pair] = False
            excluded += 1
            if excluded <= 4:
                issues.append(
                    {
                        "field": "paths/identity",
                        "pair": list(pair),
                        "reason": "different" if set(left) != set(right) else "ambiguous",
                        "reference_only": sorted(set(left) - set(right))[:3],
                        "candidate_only": sorted(set(right) - set(left))[:3],
                    }
                )
            continue
        order[pair][slots] = [lookup[k] for k in left]

    # CIR coefficients are permuted by exactly the same mapping at every snapshot.
    for field in list(b):
        if field.startswith("paths/"):
            indices = order.reshape((*order.shape, *((1,) * (b[field].ndim - 4))))
            b[field] = np.take_along_axis(b[field], indices, axis=3)
        elif field.startswith("channel/cir/"):
            b[field] = np.take_along_axis(b[field], order[None], axis=4)
    return selected, {
        "valid_slots": int(valid.sum()),
        "matched_slots": int(selected.sum()),
        "reordered_slots": int(np.count_nonzero(order != np.arange(valid.shape[-1]))),
        "excluded_pairs": excluded,
    }


def _scalar(field, ref, other, active, limits):
    suffix = field.split("/")[-1]
    if suffix.endswith("_s"):
        limit = limits.delay_s
    elif suffix.endswith("_m"):
        limit = limits.distance_m
    elif suffix.endswith("_db"):
        limit = limits.power_db
    elif suffix.endswith("_hz"):
        limit = limits.doppler_hz
    elif suffix.endswith("_rad"):
        limit = limits.angle_rad
    else:
        raise ValueError(f"no comparison policy for {field}")
    delta = ref.astype(np.float64)[active] - other.astype(np.float64)[active]
    if suffix.startswith("phi_") or "azimuth" in suffix or "bearing" in suffix:
        delta = np.arctan2(np.sin(delta), np.cos(delta))
    error = np.zeros(ref.shape)
    error[active] = np.abs(delta)
    return _summary(error, active, limit)


def _mismatch(field, mismatch):
    return {
        "field": field,
        "count": int(mismatch.sum()),
        "first_index": np.argwhere(mismatch)[0].tolist(),
    }


def _compare(a, b, limits):
    issues, metrics = [], {}
    path_ok = base_ok = True
    for field, x in a.items():
        y = b[field]
        if x.shape != y.shape or x.dtype != y.dtype:
            issues.append(
                {
                    "field": field,
                    "reference": [x.shape, str(x.dtype)],
                    "candidate": [y.shape, str(y.dtype)],
                }
            )
            if field.startswith(("paths/", "channel/cir/")):
                path_ok = False
            else:
                base_ok = False
            continue
        if field.startswith(_IDENTITY) or field in {"paths/valid", "channel/cir/valid"}:
            if not np.array_equal(x, y):
                issues.append(_mismatch(field, x != y))
                if field.startswith(_IDENTITY):
                    base_ok = False
                else:
                    path_ok = False
    if not base_ok:
        return {
            "discrete": issues,
            "numeric": metrics,
            "skipped": "different physical axes or layout",
        }
    selected, alignment = None, None
    if path_ok:
        selected, alignment = _align(a, b, issues)

    for field, x in a.items():
        if field.startswith(_IDENTITY) or field in {"paths/valid", "channel/cir/valid"}:
            continue
        y = b[field]
        active = np.ones(x.shape, bool)
        if field.startswith(("paths/", "channel/cir/")):
            if not path_ok or field.split("/")[-1] in _PATH_IDS:
                continue
            if field == "paths/vertices_m":
                used = selected[..., None] & (a["paths/interaction_type"] != 0)
                active = np.broadcast_to(used[..., None], x.shape)
            else:
                active = np.broadcast_to(selected, x.shape)
        if x.dtype.kind not in "fc":
            if not np.array_equal(x, y):
                issues.append(_mismatch(field, x != y))
            continue
        missing = active & ~(np.isfinite(x) & np.isfinite(y))
        if missing.any():
            allowed = np.zeros_like(active)
            if field.startswith("labels/"):
                geometric = "los_exists" if field.startswith("labels/los_") else "geometric_exists"
                no_path = ~a["quality/" + geometric] & ~b["quality/" + geometric]
                if (
                    "aoa_" in field
                    or "delay_s" in field
                    or field.endswith(("los_distance_m", "propagation_range_m"))
                ):
                    allowed = no_path & np.isnan(x) & np.isnan(y)
            elif field == "quality/mean_cfr_power_db":
                allowed = np.isneginf(x) & np.isneginf(y)
            if (missing & ~allowed).any():
                issues.append(_mismatch(field, missing & ~allowed))
            active = active & ~missing
        if x.dtype.kind == "c":
            for name, item in _channel(x, y, active, limits).items():
                metrics[field + "/" + name] = item
        else:
            metrics[field] = _scalar(field, x, y, active, limits)
    return {
        "discrete": issues,
        "numeric": metrics,
        "path_alignment": alignment,
        "skipped": None if path_ok else "path and CIR fields with incompatible axes/masks",
    }


def device_witness(
    reference: Path,
    candidate: Path,
    *,
    cpu_repeat: bool = False,
    limits: DeviceLimits | None = None,
) -> dict:
    """Compare complete V3 direct simulations without importing RT or touching CUDA."""
    if (Path(reference) / "truth.h5").samefile(Path(candidate) / "truth.h5"):
        raise ValueError("two independent truth publications required")
    a, cpu = _read(reference, "cpu")
    b, other = _read(candidate, "cpu" if cpu_repeat else "cuda")
    if cpu["recipe_without_backend_sha256"] != other["recipe_without_backend_sha256"]:
        raise ValueError("different recipe, input assets or physical conventions")
    if cpu["producer"] != other["producer"]:
        raise ValueError("different source or dependency versions")
    limits = limits or DeviceLimits()
    report = _compare(a, b, limits)
    failed = [field for field, row in report["numeric"].items() if row["exceeded"]]
    return {
        "status": "failed" if failed or report["discrete"] else "passed",
        "mode": "cpu-repeat" if cpu_repeat else "cpu-cuda",
        "hardware_identity_verified": False,
        "reference": cpu,
        "candidate": other,
        "link_ids": a["links/link_id"].tolist(),
        "limits": asdict(limits),
        "numerical_failures": failed,
        **report,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--cpu-repeat", action="store_true")
    parser.add_argument("--limits", type=Path, help="JSON object with all eight numerical limits")
    args = parser.parse_args(argv)
    try:
        limits = DeviceLimits()
        if args.limits:
            overrides = json.loads(args.limits.read_text())
            if not isinstance(overrides, dict) or set(overrides) != set(asdict(limits)):
                raise ValueError("supply all and only the declared limits")
            limits = DeviceLimits(**overrides)
        report = device_witness(
            args.reference, args.candidate, cpu_repeat=args.cpu_repeat, limits=limits
        )
        print(json.dumps(report, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as exc:
        print(json.dumps({"status": "invalid", "error": str(exc)}))
        return 2
    return int(report["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
