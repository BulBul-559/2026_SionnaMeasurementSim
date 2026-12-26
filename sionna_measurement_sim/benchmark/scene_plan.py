"""Read-only EnvMIMO training requests over a caller-verified scene inventory."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..io.envmimo_reference import SPLIT, inspect_open_scene
from ..io.h5_access import open_h5_read
from ..io.stage_store import canonical, digest

_SCHEMA = "envmimo_scene_plan_v1"
_TIERS = ("small", "medium", "large")
_OFFSETS = (0, 1920)


def _integer(x, name, minimum=0):
    if type(x) is not int or not minimum <= x < 2**63:
        raise ValueError(f"expected {minimum} <= {name} < 2**63")


def _offset(row):
    return row["legacy_global_start"] - row["global_start"]


def _candidates(inventory, rows):
    seen = set()
    for row in inventory:
        name = row["scene_id"]
        if (not isinstance(name, str) or not name or Path(name).name != name
                or name in seen or row["h5_path"] != f"scenes/{name}.h5"
                or row["split"] not in {"train", "val", "test"}):
            raise ValueError(f"duplicate or invalid scene: {name}")
        seen.add(name)
        for k in ("global_start", "legacy_global_start", "num_links", "m117_count"):
            _integer(row[k], k)
    candidates = []
    start = last = 0
    excluded = Counter()
    for row in sorted(inventory, key=lambda r: r["global_start"]):
        delta = _offset(row)
        n = row["num_links"]
        if (row["global_start"] != start or not n or row["m117_count"] > n
                or delta not in _OFFSETS or delta < last
                or row["legacy_global_start"] + n > 2**63):
            raise ValueError("invalid current or legacy inventory continuity")
        start += n
        last = delta
        if row["split"] == "train":
            if row["m117_count"] >= rows:
                candidates.append(row)
            else:
                excluded[str(delta)] += 1
    if {_offset(r) for r in candidates} != set(_OFFSETS):
        raise ValueError("insufficient train m117 rows on both sides of the ID boundary")
    # Quantile ranks are deterministic even with tied link counts.
    ranked = sorted(candidates, key=lambda r: (r["num_links"], r["scene_id"]))
    tiers = {r["scene_id"]: _TIERS[i * 3 // len(ranked)] for i, r in enumerate(ranked)}
    return candidates, tiers, dict(excluded)


def _stamp(path):
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino


def _sample(root, row, count, grouped, seed):
    scene = row["scene_id"]
    path = root / row["h5_path"]
    before = _stamp(path)
    if (path.resolve(strict=True) != path
            or before[:2] != (row["output_bytes"], row["mtime_ns"])):
        raise ValueError(f"scene file drift: {scene}")
    with open_h5_read(path) as f:
        arrays, selected, observed = inspect_open_scene(f, row)
    if _stamp(path) != before or any(row[k] != value for k, value in observed.items()):
        raise ValueError(f"scene evidence mismatch: {scene}")
    rng = np.random.Generator(np.random.PCG64([seed, 1, row["global_start"]]))
    ue, bs = arrays["ue_id"], arrays["bs_id"]
    eligible = None
    if grouped:
        by_ue = defaultdict(dict)
        for i in selected:
            by_ue[int(ue[i])].setdefault(int(bs[i]), int(i))
        pools = [list(entries.values()) for entries in by_ue.values() if len(entries) >= 4]
        eligible = len(pools)
        if eligible < count // 4:
            return [], eligible
        groups = [rng.choice(pools[j], 4, replace=False)
                  for j in rng.choice(eligible, count // 4, replace=False)]
    else:
        groups = rng.choice(selected, count, replace=False).reshape(-1, 1)
    units = [
        [(scene, int(i), row["global_start"] + int(i), row["legacy_global_start"] + int(i),
          int(ue[i]), int(bs[i])) for i in unit]
        for unit in groups
    ]
    return units, eligible


def _draw(root, candidates, tiers, scene_count, count, grouped, seed):
    """Boundary strata first, then balance size ranks and offset regions."""
    rng = np.random.Generator(np.random.PCG64([seed, 0]))
    tried = set()
    regions, sizes, selected = Counter(), Counter(), Counter()
    summaries, skipped, units = [], [], []

    def try_scene(row, role):
        name = row["scene_id"]
        if name in tried:
            return False
        tried.add(name)
        side, tier = _offset(row), tiers[name]
        sample, eligible = _sample(root, row, count, grouped, seed)
        info = {k: row[k] for k in ("scene_id", "num_links", "m117_count", "global_start",
                                   "legacy_global_start", "split")}
        info.update(role=role, size_tier=tier, eligible_ues=eligible, offset=side)
        if not sample:
            skipped.append({**info, "reason": "too_few_ues_with_four_bs",
                            "required_ues": count // 4})
            return False
        summaries.append(info)
        units.extend(sample)
        regions[side] += 1
        sizes[tier] += 1
        selected[side, tier] += 1
        return True

    for side in _OFFSETS:
        ordered = reversed(candidates) if side == 0 else iter(candidates)
        if not any(try_scene(r, "boundary") for r in ordered if _offset(r) == side):
            raise ValueError(f"insufficient eligible boundary scenes at offset {side}")

    pools = defaultdict(list)
    for row in candidates:
        if row["scene_id"] not in tried:
            pools[_offset(row), tiers[row["scene_id"]]].append(row)
    for group in pools.values():
        rng.shuffle(group)
    exhausted = []
    while len(summaries) < scene_count:
        if not pools:
            raise ValueError(f"insufficient eligible scenes for {scene_count}; skipped={skipped}")
        # Retry within a selected stratum before considering another one.
        side, tier = min(pools, key=lambda k: (
            sizes[k[1]] > 0, regions[k[0]], sizes[k[1]], selected[k], k[0], _TIERS.index(k[1]),
        ))
        pool = pools[side, tier]
        while pool:
            if try_scene(pool.pop(), "stratified"):
                break
        else:
            exhausted.append({"offset": side, "size_tier": tier})
        if not pool:
            del pools[side, tier]
    order = np.random.Generator(np.random.PCG64([seed, 2])).permutation(len(units))
    flat = [item for j in order for item in units[j]]
    return flat, summaries, skipped, exhausted


def freeze_plan(
    root: Path, inventory: list[dict], *, scene_count: int, rows_per_scene: int,
    batch_size: int, seed: int, grouped: bool = False,
) -> dict:
    """Freeze exact rows from the already verified inventory, without reading CFR."""
    _integer(scene_count, "scene_count", 2)
    _integer(rows_per_scene, "rows_per_scene", 1)
    _integer(batch_size, "batch_size", 1)
    _integer(seed, "seed")
    if type(grouped) is not bool or (grouped and (rows_per_scene % 4 or batch_size % 4)):
        raise ValueError("grouped must be bool and four-BS groups require multiples of four")
    root = Path(root).resolve(strict=True)
    candidates, tiers, excluded = _candidates(inventory, rows_per_scene)
    if len(candidates) < scene_count:
        raise ValueError("insufficient train scenes with enough m117 rows")
    flat, summaries, skipped, exhausted = _draw(
        root, candidates, tiers, scene_count, rows_per_scene, grouped, seed,
    )
    n = scene_count * rows_per_scene
    if len(flat) != n or len({r[2] for r in flat}) != n or len({r[3] for r in flat}) != n:
        raise ValueError("missing or duplicate source rows")
    inventory_hash = hashlib.sha256()
    for row in sorted(inventory, key=lambda r: r["scene_id"]):
        inventory_hash.update(canonical(row) + b"\n")
    plan = {
        "schema": _SCHEMA, "inventory_sha256": inventory_hash.hexdigest(),
        "split": "train", "split_id": SPLIT, "seed": seed,
        "scene_count": scene_count, "rows_per_scene": rows_per_scene, "batch_size": batch_size,
        "grouped": grouped, "samples": n, "scenes": [r["scene_id"] for r in summaries],
        "scene_summary": summaries, "prefiltered": excluded,
        "skipped": skipped, "exhausted_strata": exhausted,
        "batches": [], "global_ids": [], "legacy_global_ids": [], "ue_ids": [], "bs_ids": [],
    }
    for i in range(0, n, batch_size):
        batch = flat[i:i + batch_size]
        plan["batches"].append([[r[0], r[1]] for r in batch])
        for p, key in enumerate(("global_ids", "legacy_global_ids", "ue_ids", "bs_ids"), start=2):
            plan[key].append([r[p] for r in batch])
    plan["order_sha256"] = digest(plan["batches"])
    plan["plan_sha256"] = digest(plan)
    return plan


def _integrity(plan):
    body = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if (plan.get("schema") != _SCHEMA or plan.get("split") != "train"
            or plan.get("split_id") != SPLIT or plan.get("plan_sha256") != digest(body)
            or plan.get("order_sha256") != digest(plan["batches"])):
        raise ValueError("unrecognized or changed scene plan")


def verify_plan(
    root: Path, inventory: list[dict], plan: dict, *, expected_sha256: str | None = None,
) -> None:
    """Regenerate against an independently verified source. Optional pin binds the request."""
    _integrity(plan)
    if expected_sha256 is not None and plan["plan_sha256"] != expected_sha256:
        raise ValueError("scene plan pin mismatch")
    rebuilt = freeze_plan(
        root, inventory, scene_count=plan["scene_count"], rows_per_scene=plan["rows_per_scene"],
        batch_size=plan["batch_size"], grouped=plan["grouped"], seed=plan["seed"],
    )
    if rebuilt["plan_sha256"] != plan["plan_sha256"]:
        raise ValueError("scene plan does not reproduce from supplied inventory")


def _cursor(plan_sha, rank, world_size, next_step):
    result = {"plan_sha256": plan_sha, "rank": rank, "world_size": world_size,
              "next_step": next_step}
    result["cursor_sha256"] = digest(result)
    return result


def rank_batches(
    plan: dict, *, rank: int = 0, world_size: int = 1, cursor: dict | None = None,
) -> Iterator[dict]:
    """Distribute whole batches. Only checkpoint next_cursor after consuming this step.

    The input must be a trusted freeze_plan result or already verified via verify_plan.
    Blank ranks replay an entire batch with loss_mask=False for every occurrence.
    """
    _integrity(plan)
    _integer(rank, "rank")
    _integer(world_size, "world_size", 1)
    if rank >= world_size:
        raise ValueError("rank must be below world_size")
    sha = plan["plan_sha256"]
    count = len(plan["batches"])
    steps = (count + world_size - 1) // world_size
    first = 0
    if cursor is not None:
        first = cursor.get("next_step")
        _integer(first, "next_step")
        if first > steps or canonical(cursor) != canonical(_cursor(sha, rank, world_size, first)):
            raise ValueError("wrong cursor, plan, rank or world size")
    for step in range(first, steps):
        slot = step * world_size + rank
        index = slot % count
        padding = slot >= count
        keys = [list(item) for item in plan["batches"][index]]
        yield {
            "step": step, "rank": rank, "world_size": world_size, "slot": slot,
            "batch_index": index, "batch": keys, "padding": padding,
            "loss_mask": [not padding] * len(keys),
            **{k: list(plan[k][index]) for k in ("global_ids", "legacy_global_ids",
                                                "ue_ids", "bs_ids")},
            "next_cursor": _cursor(sha, rank, world_size, step + 1),
        }
