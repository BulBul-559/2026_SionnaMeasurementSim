"""Bounded single-reader trial. Coalesce reads without changing training minibatches."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from ..io.envmimo_reference import _inspect
from ..io.stage_store import checksum, digest, publication, write_record
from .read_window import delta, snapshot
from .scene_batches import Fetched
from .scene_capacity import ROW_BYTES, allocate, draw_rows, load_inventory
from .scene_io import _validate
from .scene_reader import SceneReader

_MAX_SCENES = 256
_MAX_ROWS = 4096
_BATCH = 32
_WINDOWS = (1, 16, 16, 1)


def sample(inventory, n):
    """Select one training scene from each population quantile without opening any H5."""
    if type(n) is not int or not 1 <= n <= _MAX_SCENES:
        raise ValueError("scene limit")
    ranked = sorted(
        (r for r in inventory if r["split"] == "train" and r["m117_count"] > 0),
        key=lambda r: (r["m117_count"], r["scene_id"]),
    )
    if len(ranked) < n:
        raise ValueError("too few training scenes")
    # Use midpoint ranks. Resolve ties reproducibly, then shuffle the rows, not the tiers.
    return [ranked[(2 * i + 1) * len(ranked) // (2 * n)] for i in range(n)]


def plan_read(root, inventory, n, rows, seed):
    if type(rows) is not int or not n <= rows <= _MAX_ROWS:
        raise ValueError("row limit")
    chosen = sample(inventory, n)
    by_id = {r["scene_id"]: r for r in chosen}
    quota = allocate(chosen, rows, seed)
    records = []
    for item in quota:
        name = item["scene_id"]
        source = by_id[name]
        actual, arrays, eligible = _inspect(root, source)
        if any(actual[k] != source[k] for k in ("side_sha256", "m117_count", "mtime_ns")):
            raise ValueError(f"source drift: {name}")
        for index in draw_rows(item, eligible):
            i = int(index)
            records.append(
                (
                    (name, i),
                    int(arrays["ue_id"][i]),
                    int(arrays["bs_id"][i]),
                    source["global_start"] + i,
                    source["legacy_global_start"] + i,
                )
            )
    if len({r[0] for r in records}) != rows:
        raise ValueError("duplicate or missing identity")
    np.random.Generator(np.random.PCG64(seed)).shuffle(records)
    plan = dict(
        schema="sionna_scene_window_v1",
        seed=seed,
        selected_scenes=n,
        scenes=len(quota),
        rows=rows,
        cfr_bytes=rows * ROW_BYTES,
        allocation=quota,
    )
    for col, key in enumerate(("batches", "ue_ids", "bs_ids", "global_ids", "legacy_global_ids")):
        plan[key] = [
            [r[col] for r in records[i : i + _BATCH]] for i in range(0, len(records), _BATCH)
        ]
    return plan, by_id


def read_pass(root, plan, scenes, window, expected=None):
    if type(window) is not int or not 1 <= window <= max(_WINDOWS):
        raise ValueError("window limit")
    groups = plan["batches"]
    if (
        not groups
        or sum(map(len, groups)) != plan["rows"]
        or not all(0 < len(b) <= _BATCH for b in groups)
    ):
        raise ValueError("invalid minibatch sizes")
    if (
        plan["rows"] > _MAX_ROWS
        or len(scenes) > _MAX_SCENES
        or (expected is not None and len(expected) != len(groups))
    ):
        raise ValueError("invalid comparison or study size")
    start = snapshot(root)
    times, hashes = [], []
    verify_s = 0.0
    with SceneReader(root, list(scenes.values()), max_open=8) as reader:
        for j in range(0, len(groups), window):
            group = groups[j : j + window]
            keys = tuple((name, i) for b in group for name, i in b)
            t0 = time.perf_counter()
            arrays = reader.get(keys)
            t1 = time.perf_counter()
            times.append(t1 - t0)
            off = 0
            for k, b in enumerate(group, j):
                end = off + len(b)
                part = Fetched(
                    k, keys[off:end], {name: arr[off:end] for name, arr in arrays.items()}, 0, 0.0
                )
                actual = _validate(part, plan, scenes)
                if expected is not None and expected[k] != actual:
                    raise ValueError(f"changed payload at batch {k}")
                hashes.append(actual)
                off = end
            del arrays, part
            verify_s += time.perf_counter() - t1
        stats = reader.stats()
    counters = delta(start, snapshot(root))
    if (
        stats["requested"] != plan["rows"]
        or stats["fetched"] != plan["rows"]
        or stats["requested_bytes"] != plan["rows"] * (ROW_BYTES + 48)
    ):
        raise ValueError("training coverage or row layout mismatch")
    return dict(
        window_batches=window,
        calls=len(times),
        reader=stats,
        counters=counters,
        get_s=sum(times),
        validation_s=verify_s,
        call_ms_p50_p95_max=(np.percentile(times, [50, 95, 100]) * 1e3).tolist(),
        raw_cfr_buffer_bytes=min(window * _BATCH, plan["rows"]) * ROW_BYTES,
        payload_sha256=digest(hashes),
        batches_sha256=hashes,
    )


def run(root, reference, pin, out, *, n=256, rows=4096, seed=4115):
    root = root.resolve(strict=True)
    out = out.resolve()
    if out.is_relative_to(root) or out.is_relative_to(reference.resolve()):
        raise ValueError("keep reports outside the dataset and release")
    with publication(out) as stage:
        inventory = load_inventory(reference, pin)
        before = snapshot(root)
        time.sleep(1)
        begin = snapshot(root)
        plan, scenes = plan_read(root, inventory, n, rows, seed)
        prep = delta(begin, snapshot(root))
        plan.update(reference_pin=pin)
        write_record(stage / "plan.json", plan)
        print("plan", plan["scenes"], plan["rows"], checksum(stage / "plan.json"), flush=True)
        runs = []
        for window in _WINDOWS:
            witness = read_pass(
                root, plan, scenes, window, runs[0]["batches_sha256"] if runs else None
            )
            runs.append(witness)
            print(
                window,
                round(witness["get_s"], 3),
                witness["reader"]["opens"],
                witness["counters"]["read_bytes"],
                flush=True,
            )
        if load_inventory(reference, pin) != inventory:
            raise ValueError("release changed during comparison")
        report = dict(
            schema="sionna_scene_window_result_v1",
            reference_pin=pin,
            plan_sha256=checksum(stage / "plan.json"),
            selected_scenes=n,
            scenes=plan["scenes"],
            rows=rows,
            cfr_bytes=rows * ROW_BYTES,
            background=delta(before, begin),
            metadata=prep,
            read_passes=runs,
            exceeds_cache_verified=False,
            source_payload_pinned_before_trial=False,
        )
        write_record(stage / "report.json", report)
    return checksum(out / "report.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--scenes", type=int, default=256)
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=4115)
    a = parser.parse_args()
    print("report", run(a.root, a.reference, a.pin, a.output, n=a.scenes, rows=a.rows, seed=a.seed))
