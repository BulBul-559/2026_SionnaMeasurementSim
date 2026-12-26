"""Measure identical m117 batches across local and prefetched HDF5 readers.

The timed pass includes identity checks and hashes. CPU only. No cache flush,
data rewrite, tensor cache or network service. Run on the Linux experiment host.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import time
from pathlib import Path

import h5py
import numpy as np

from sionna_measurement_sim.io.envmimo_reference import verify_reference
from sionna_measurement_sim.io.stage_store import checksum, digest, publication, write_record

from .scene_batches import Fetched, SceneBatches, _usage
from .scene_plan import freeze_plan, verify_plan

_COUNTERS = (
    "opens",
    "ranges",
    "fetched",
    "requested",
    "payload_bytes",
    "requested_bytes",
    "cpu_s",
    "read_bytes",
    "rchar",
)


def _deltas(stats, prior):
    """A new worker reports counters relative to its startup baseline."""
    current = stats["processes"]
    previous = {p["pid"]: p for p in prior["processes"]}
    if not previous.keys() <= {p["pid"] for p in current}:
        raise ValueError("reader processes changed during pass")
    report = {}
    for name in _COUNTERS:
        if any(name not in p for p in [*current, *previous.values()]):
            report[name] = None
        else:
            report[name] = sum(p[name] for p in current) - sum(p[name] for p in previous.values())
    report.update(
        peak_handles_per_process=max(p["peak_open"] for p in current),
        max_process_rss_kib=max(p["peak_rss_kib"] for p in current),
    )
    return report


def _pass_usage(counts, start, end, *, workers):
    """Count the parent once and distinguish worker counters from process totals."""
    names = ("cpu_s", "read_bytes", "rchar")
    parent = {
        name: end[name] - start[name] if name in end and name in start else None for name in names
    }
    parent.update(pid=os.getpid(), peak_rss_kib=end["peak_rss_kib"])
    children = {name: counts[name] if workers else 0 for name in names}
    for name in names:
        p, w = parent[name], children[name]
        counts[name] = None if p is None or w is None else p + w
    counts.update(
        parent_usage=parent,
        workers_usage=children,
        max_process_rss_kib=max(end["peak_rss_kib"], counts["max_process_rss_kib"]),
    )


def _validate(item: Fetched, plan, scenes):
    i = item.index
    if item.keys != tuple(map(tuple, plan["batches"][i])):
        raise ValueError("wrong scene or row order")
    a = item.arrays
    if not (
        np.array_equal(a["link_id"], [k for _, k in item.keys])
        and np.array_equal(a["ue_id"], plan["ue_ids"][i])
        and np.array_equal(a["bs_id"], plan["bs_ids"][i])
        and np.all(a["csi_power_db"] >= -117)
    ):
        raise ValueError(f"wrong training identity at batch {i}")
    for j, (scene, row) in enumerate(item.keys):
        spec = scenes[scene]
        if (
            spec["split"] != "train"
            or row + spec["global_start"] != plan["global_ids"][i][j]
            or row + spec["legacy_global_start"] != plan["legacy_global_ids"][i][j]
        ):
            raise ValueError(f"wrong current or historical ID at batch {i}")
    h = hashlib.sha256()
    for key in sorted(a):
        value = a[key]
        h.update(f"{key}/{value.dtype.str}/{value.shape}".encode())
        h.update(memoryview(value).cast("B"))
    return h.hexdigest()


def _pass(source, plan, scenes, expected=None):
    before = source.stats()
    iterator = source.read(plan["batches"])
    waits = []
    services = []
    payload = []
    validation_s = 0.0
    parent_start = _usage()
    start = time.perf_counter()
    for i in range(len(plan["batches"])):
        fetched = time.perf_counter()
        item = next(iterator)
        received = time.perf_counter()
        if item.index != i:
            raise ValueError("missing or reordered batch")
        waits.append((received - fetched) * 1e3)
        services.append(item.service_s * 1e3)
        payload.append(_validate(item, plan, scenes))
        if expected is not None and payload[i] != expected[i]:
            raise ValueError(f"numeric mismatch at batch {i}")
        del item
        validation_s += time.perf_counter() - received
    if next(iterator, None) is not None:
        raise ValueError("unexpected trailing batch")
    elapsed = time.perf_counter() - start
    parent_end = _usage()
    after = source.stats()
    counts = _deltas(after, before)
    _pass_usage(counts, parent_start, parent_end, workers=source.workers)
    if counts["requested"] != plan["samples"] or counts["fetched"] > counts["requested"]:
        raise ValueError("unexpected row counts")
    return {
        "elapsed_s": elapsed,
        "verified_samples_s": plan["samples"] / elapsed,
        "first_wait_ms": waits[0],
        "wait_ms": waits,
        "service_ms": services,
        "wait_percentiles_ms": np.percentile(waits, [50, 95, 99]).tolist(),
        "service_percentiles_ms": np.percentile(services, [50, 95, 99]).tolist(),
        "validation_s": validation_s,
        "batch_sha256": payload,
        "payload_sha256": digest(payload),
        **counts,
        "process_stats": after,
    }


def compare(
    root, inventory, plan, *, limits=(8, 128), workers=2, prefetch=1, passes=2, reverse=False
):
    if not limits or len(set(limits)) != len(limits) or passes < 1 or workers < 1:
        raise ValueError("invalid benchmark matrix")
    all_scenes = {r["scene_id"]: r for r in inventory}
    chosen = {s: all_scenes[s] for s in plan["scenes"]}
    expected = None
    results = []
    # Use the same plan with a small LRU and a wider LRU. Row reading is a
    # control for the same handle limit as the first merged pass.
    matrix = [("row", 0, limits[0])]
    matrix.extend(("merged", w, limit) for limit in limits for w in (0, workers))
    if reverse:
        matrix.reverse()
    for mode, n, cap in matrix:
        start = time.perf_counter()
        with SceneBatches(
            root,
            list(chosen.values()),
            batch_size=plan["batch_size"],
            mode=mode,
            max_open=cap,
            workers=n,
            prefetch=prefetch,
        ) as source:
            record = {
                "mode": mode,
                "workers": n,
                "max_open": cap,
                "prefetch": prefetch if n else 0,
                "startup_s": time.perf_counter() - start,
                "passes": [],
            }
            for iteration in range(passes):
                data = _pass(source, plan, chosen, expected)
                if data["peak_handles_per_process"] > cap:
                    raise ValueError("scene handle budget exceeded")
                if expected is None:
                    expected = data["batch_sha256"]
                record["passes"].append(data)
                print(
                    f"{mode} workers={n} handles={cap} pass={iteration + 1}: "
                    f"{data['verified_samples_s']:.1f} samples/s, "
                    f"{data['opens']} opens, {data['read_bytes']} kernel read_bytes",
                    flush=True,
                )
        record["total_s"] = time.perf_counter() - start
        results.append(record)
    return results


def _code():
    pkg = Path(__file__).resolve().parents[1]
    return {
        s: checksum(pkg / s)
        for s in (
            "benchmark/scene_io.py",
            "benchmark/scene_plan.py",
            "benchmark/scene_reader.py",
            "benchmark/scene_batches.py",
            "benchmark/training_io.py",
            "io/envmimo_reference.py",
            "io/h5_access.py",
        )
    }


def run(args):
    root, factory, ref = (p.resolve(strict=True) for p in (args.root, args.factory, args.reference))
    out = args.output
    if any(out.resolve().is_relative_to(p) for p in (root, factory, ref)):
        raise ValueError("cannot publish within input")
    summary, inventory = verify_reference(ref, root, factory, args.pin)
    code = _code()
    plan = freeze_plan(
        root,
        inventory,
        scene_count=args.scenes,
        rows_per_scene=args.rows,
        batch_size=args.batch_size,
        seed=args.seed,
        grouped=args.grouped,
    )
    if args.plan_pin and plan["plan_sha256"] != args.plan_pin:
        raise ValueError("frozen sampling plan changed")
    if plan["inventory_sha256"] != summary["inventory_sha256"]:
        raise ValueError("inventory changed")
    with publication(out) as tmp:
        write_record(tmp / "plan.json", plan)
        print(plan["plan_sha256"], plan["samples"], flush=True)
        results = compare(
            root,
            inventory,
            plan,
            limits=args.max_open,
            workers=args.workers,
            prefetch=args.prefetch,
            passes=args.passes,
            reverse=args.reverse,
        )
        payload = results[0]["passes"][0]["payload_sha256"]
        if args.payload_pin is not None and args.payload_pin != payload:
            raise ValueError("different payload than the pinned comparison")
        verify_plan(root, inventory, plan, expected_sha256=plan["plan_sha256"])
        verify_reference(ref, root, factory, args.pin)
        if code != _code():
            raise ValueError("benchmark code changed")
        write_record(
            tmp / "report.json",
            {
                "schema": "envmimo_training_reads_v2",
                "versions": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "h5py": h5py.__version__,
                    "hdf5": h5py.version.hdf5_version,
                },
                "reference_sha256": args.pin,
                "plan_sha256": plan["plan_sha256"],
                "plan_file_sha256": checksum(tmp / "plan.json"),
                "order_sha256": plan["order_sha256"],
                "samples": plan["samples"],
                "scenes": plan["scene_count"],
                "batch_size": plan["batch_size"],
                "grouped": plan["grouped"],
                "sources": code,
                "payload_sha256": payload,
                "reverse": args.reverse,
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "measurement": "Timed read, handoff and in-order verification. Startup excluded. "
                "Totals count parent plus workers. Worker deltas end at last batch snapshot. "
                "I/O counters include metadata. RSS is a lifetime high-water mark per process. "
                "System caches left intact. "
                "No images, model, DDP or GPU.",
                "runs": results,
            },
        )
    return out / "report.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "reference", "factory", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--pin", required=True)
    p.add_argument("--plan-pin")
    p.add_argument("--payload-pin", help="Require the same payload hash as an earlier run")
    p.add_argument("--reverse", action="store_true", help="Reverse configuration order only")
    p.add_argument("--scenes", type=int, default=128)
    p.add_argument("--rows", type=int, default=64)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--seed", type=int, default=4115)
    p.add_argument("--grouped", action="store_true")
    p.add_argument("--max-open", type=int, nargs="+", default=[8, 128])
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--prefetch", type=int, default=1)
    p.add_argument("--passes", type=int, default=2)
    args = p.parse_args()
    print(run(args), flush=True)


if __name__ == "__main__":
    main()
