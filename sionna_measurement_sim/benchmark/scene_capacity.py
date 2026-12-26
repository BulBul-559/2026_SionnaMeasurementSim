"""Inventory-only EnvMIMO capacity bounds and deterministic sampling quotas.

No dataset path is accepted. A quota is not evidence of H5 contents, actual disk
traffic, or a measured cache miss. Consumers must verify the scene side arrays
against the same release before mapping selected ranks to physical row numbers.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io import envmimo_reference as ref
from sionna_measurement_sim.io.stage_store import canonical, digest

ROW_BYTES = 16 * 2 * 768 * 8
DEFAULT_ROWS = 3_145_728  # 576 GiB of distinct logical CFR, planning only
DEFAULT_SEED = 4115
_SCHEMA = "envmimo_m117_capacity_v1"


def _require(ok, reason):
    if not ok:
        raise ValueError(f"capacity: {reason}")


def _int(value, lower=0):
    return type(value) is int and lower <= value < 2**63


def _checked(path, pin):
    _require(not path.is_symlink() and path.is_file(), f"indirect or absent {path.name}")
    raw = path.read_bytes()
    _require(hashlib.sha256(raw).hexdigest() == pin, f"wrong {path.name} digest")
    return raw


def _train(inventory, *, complete=False):
    """Allow a verified subset with gaps, never overlapping global ID intervals."""
    seen = set()
    train = []
    stop = gap = 0
    for r in sorted(inventory, key=lambda r: r["global_start"]):
        sid, n, count = r["scene_id"], r["num_links"], r["m117_count"]
        _require(
            isinstance(sid, str)
            and sid
            and sid != ".."
            and Path(sid).name == sid
            and sid not in seen
            and r["h5_path"] == f"scenes/{sid}.h5",
            "scene identity",
        )
        seen.add(sid)
        _require(
            r["split"] in ref.PARTS
            and _int(n, 1)
            and _int(count)
            and _int(r["valid_link_count"])
            and count <= r["valid_link_count"] <= n
            and isinstance(r["side_sha256"], str)
            and re.fullmatch("[0-9a-f]{64}", r["side_sha256"]),
            "invalid counts, split or side digest",
        )
        start, old = r["global_start"], r["legacy_global_start"]
        _require(
            _int(start)
            and _int(old)
            and old + n <= 2**63
            and start >= stop
            and (not complete or start == stop)
            and old - start in (0, 1920)
            and old - start >= gap,
            "global ID continuity",
        )
        stop, gap = start + n, old - start
        if complete:
            _require(
                r["dtype"] == "complex64"
                and r["cfr_shape"] == [n, 16, 2, 768]
                and _int(r["output_bytes"], 1)
                and _int(r["mtime_ns"]),
                "scene layout",
            )
        if r["split"] == "train":
            train.append(r)
    _require(any(s["m117_count"] for s in train), "empty m117 training set")
    return train


def load_inventory(reference: Path, pin: str) -> list[dict]:
    """Check only reference.json and inventory.jsonl. No scene or index file access."""
    raw = _checked(reference / "reference.json", pin)
    summary = json.loads(raw)
    _require(
        canonical(summary) + b"\n" == raw
        and summary.get("contract") == "envmimo3k_m117_reference_v1"
        and summary.get("split") == ref.SPLIT
        and summary.get("inputs") == ref.PINS
        and summary.get("cfr_payload_hashed") is False
        and summary.get("images_hashed") is False,
        "unsupported release",
    )
    data = _checked(reference / "inventory.jsonl", summary.get("inventory_sha256"))
    rows = [json.loads(line) for line in data.splitlines()]
    try:
        _train(rows, complete=True)
        _require(
            [r["scene_id"] for r in rows] == sorted(r["scene_id"] for r in rows), "inventory order"
        )
        # Recompute counts for all splits, historical ID gaps, total archive bytes
        # and the canonical inventory digest with the registered release rules.
        _require(canonical(ref._summary(summary, rows)) == canonical(summary), "release totals")
    except (KeyError, TypeError) as exc:
        raise ValueError("invalid inventory entry") from exc
    return rows


def capacity(inventory: list[dict]) -> dict:
    """Exact upper bounds over training scenes, independent of selection order."""
    train = _train(inventory)
    ranks = sorted((r["m117_count"] for r in train), reverse=True)
    total = sum(ranks)
    # For k distinct scenes the kth largest eligible count bounds every equal draw.
    rows, k, each = max((i * n, i, n) for i, n in enumerate(ranks, 1))
    return dict(
        train_scenes=len(train),
        train_valid_rows=sum(r["valid_link_count"] for r in train),
        train_m117_rows=total,
        row_bytes=ROW_BYTES,
        train_cfr_bytes=total * ROW_BYTES,
        equal_ceiling=dict(scenes=k, rows_per_scene=each, rows=rows, cfr_bytes=rows * ROW_BYTES),
        scene_limits={
            str(count): dict(
                max_rows=sum(ranks[:count]),
                max_cfr_bytes=sum(ranks[:count]) * ROW_BYTES,
                equal_rows=count * ranks[count - 1],
                equal_cfr_bytes=count * ranks[count - 1] * ROW_BYTES,
            )
            for count in (128, 256)
            if count <= len(ranks)
        },
    )


def allocate(inventory: list[dict], target_rows: int, seed: int = DEFAULT_SEED) -> list[dict]:
    """Largest-remainder quotas over train rows. Return only positive quotas.

    Before reducing the inventory to a smaller study, call load_inventory on
    the complete pinned release. Keep the original global starts and side hashes.
    """
    train = _train(inventory)
    total = sum(r["m117_count"] for r in train)
    _require(_int(seed) and _int(target_rows, 1) and target_rows <= total, "invalid seed or target")
    ranked = []
    left = target_rows
    for r in train:
        n = r["m117_count"]
        base, rem = divmod(n * target_rows, total)
        entry = {
            k: r[k]
            for k in (
                "scene_id",
                "split",
                "num_links",
                "h5_path",
                "side_sha256",
                "global_start",
                "legacy_global_start",
            )
        }
        key = digest([_SCHEMA, seed, entry, n])
        entry.update(available=n, count=base, draw_seed=int(key[:15], 16))
        ranked.append((-rem, key, entry))
        left -= base
    for _, _, entry in sorted(ranked, key=lambda v: (v[0], v[1], v[2]["scene_id"]))[:left]:
        entry["count"] += 1
    result = sorted((v for _, _, v in ranked if v["count"]), key=lambda v: v["scene_id"])
    _require(
        sum(v["count"] for v in result) == target_rows
        and all(0 < v["count"] <= v["available"] for v in result),
        "invalid apportionment",
    )
    return result


def draw_rows(entry: dict, eligible) -> np.ndarray:
    """Choose physical m117 rows from a previously verified scene, without replacement.

    Caller must first verify scene_id, file identity and side_sha256. Random keys
    rank the ascending physical rows, with ties broken by original row number.
    """
    ids = np.asarray(eligible)
    n, k = entry["available"], entry["count"]
    _require(
        entry["split"] == "train"
        and _int(n, 1)
        and _int(k, 1)
        and k <= n
        and _int(entry["draw_seed"])
        and ids.shape == (n,)
        and ids.dtype.kind in "iu"
        and ids[0] >= 0
        and ids[-1] < entry["num_links"]
        and np.all(ids[1:] > ids[:-1]),
        "invalid eligible rows or quota",
    )
    keys = np.random.PCG64(entry["draw_seed"]).random_raw(n)
    return ids[np.argsort(keys, kind="stable")[:k]].astype(np.int64, copy=False)


def build_plan(
    reference: Path, pin: str, *, target_rows: int = DEFAULT_ROWS, seed: int = DEFAULT_SEED
) -> dict:
    """Plan distinct train rows. No row mapping, H5 verification or benchmark is run."""
    rows = load_inventory(reference, pin)
    entries = allocate(rows, target_rows, seed)
    plan = dict(
        schema=_SCHEMA,
        scope="inventory_only",
        h5_opened=False,
        measured=False,
        reference_sha256=pin,
        inventory_sha256=hashlib.sha256(ref._inventory(rows)).hexdigest(),
        capacity=capacity(rows),
        split="train",
        split_id=ref.SPLIT,
        seed=seed,
        allocation_rule="largest_remainder_m117_sha256_ties",
        draw_rule="pcg64_raw_uint64_stable_rank_ascending_eligible",
        target_rows=target_rows,
        planned_unique_rows=sum(v["count"] for v in entries),
        planned_cfr_bytes=target_rows * ROW_BYTES,
        selected_scenes=len(entries),
        allocation_sha256=digest(entries),
        allocation=entries,
    )
    plan["plan_sha256"] = digest(plan)
    return plan


def verify_plan(
    reference: Path, pin: str, plan: dict, *, expected_sha256: str | None = None
) -> None:
    """Recompute the complete plan. An external plan pin also fixes seed and target."""
    _require(isinstance(plan, dict), "missing plan")
    if expected_sha256 is not None:
        _require(plan.get("plan_sha256") == expected_sha256, "wrong plan pin")
    expected = build_plan(
        reference, pin, target_rows=plan.get("target_rows"), seed=plan.get("seed")
    )
    _require(canonical(plan) == canonical(expected), "unreproducible capacity plan")
