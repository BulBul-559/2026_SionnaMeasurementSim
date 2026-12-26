"""Bounded CPU DataLoader comparison on the original Front3D training pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from . import training_cache as tc
from .training_io import _FIELDS, Batch, freeze_batches, read_batch

_PILOT_PLAN = "edaa266dbaec0d02f3d0e043b94696e5674020a4fbb7816652f3160afc4879c1"
_PILOT_PARENT = "6b06c6099106933cf2bc3925e899d8e10732a3ca74965c730db7a518a7feb704"
_BATCH = 16
_SEED = 4115
_BLOCK = 8
_MODES = ("row_collate", "row_batch", "grouped", "parquet_grouped", "parquet_cache")
Plan = tuple[tuple[int, ...], ...]


def epoch_plan(size: int, epoch: int, *, pattern: str = "shuffle", seed: int = _SEED) -> Plan:
    """A deterministic sampler over the immutable physical pilot order."""
    if not (1 <= size <= 128) or epoch < 0:
        raise ValueError("expected 1..128 pilot keys and a nonnegative epoch")
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    ids = np.arange(size)
    if pattern == "shuffle":
        rng.shuffle(ids)
    elif pattern == "block":
        blocks = [ids[start : start + _BLOCK] for start in range(0, size, _BLOCK)]
        ids = np.concatenate([rng.permutation(blocks[i]) for i in rng.permutation(len(blocks))])
    elif pattern != "fixed":
        raise ValueError("unknown sampling pattern")
    return tuple(tuple(map(int, ids[start : start + _BATCH])) for start in range(0, size, _BATCH))


def _index(path: Path, sample: tc.Frozen) -> Batch:
    """Compile the Parquet projection once. All payloads remain H5 requests."""
    columns = ["scene_id", "link_id", "parent_row", "physical_row", "split", "split_id"]
    with pq.ParquetFile(path / "index.parquet") as f:
        table = f.read(columns=columns, use_threads=False)
    if (
        table.num_rows != len(sample.keys)
        or (table.schema.metadata or {}).get(b"parent_sha256") != sample.parent_sha256.encode()
    ):
        raise ValueError("Parquet parent or coverage mismatch")
    keys = sample.keys
    entries = []
    for i, row in enumerate(table.to_pylist()):
        key = (row["scene_id"], row["parent_row"])
        if (
            row["split_id"] != tc._SPLIT
            or row["split"] != "train"
            or row["physical_row"] != i
            or row["parent_row"] != row["link_id"]
            or key != keys[i]
        ):
            raise ValueError("Parquet scene, parent or physical ordering mismatch")
        entries.append(key)
    return tuple(entries)


class _SceneRows:
    """Ordinary map-style per-sample HDF5 reads and PyTorch default collation."""

    def __init__(self, source, keys):
        self.source = source
        self.keys = keys
        self.ranges = 0

    def __getitem__(self, i):
        scene, row = self.keys[i]
        self.ranges += 1
        return {
            "scene_id": scene,
            **{
                name: torch.from_numpy(np.asarray(ds[row]))
                for name, ds in self.source[scene].items()
            },
        }


class _BatchRows(_SceneRows):
    """Batch request as sampler key. Default conversion wraps the filled arrays."""

    def __init__(self, source, keys, mode, cache):
        super().__init__(source, keys)
        self.mode = mode
        self.cache = cache

    def __getitem__(self, indices):
        keys = tuple(self.keys[i] for i in indices)
        if self.mode == "parquet_cache":
            data, count, _ = self.cache.read(keys)
        else:
            data, count, _ = read_batch(self.source, keys, merged=self.mode != "row_batch")
        self.ranges += count
        return {"scene_id": [s for s, _ in keys], **data}


def _verify(data, indices, keys, reference, digest):
    expected = [keys[i] for i in indices]
    if data["scene_id"] != [s for s, _ in expected]:
        raise ValueError("scene order changed")
    for name in _FIELDS:
        value = data[name]
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu":
            raise ValueError("expected CPU tensors")
        array = value.numpy()
        target = reference[name][list(indices)]
        if (
            target.shape != array.shape
            or target.dtype != array.dtype
            or not np.array_equal(array.view(np.uint8), target.view(np.uint8))
        ):
            raise ValueError(f"{name} value, order or dtype mismatch")
        digest.update(memoryview(array).cast("B"))


def _measure(plan: Plan, mode: str, sources, keys, projected, cache, reference):
    generator = torch.Generator().manual_seed(_SEED)
    if mode == "row_collate":
        dataset = _SceneRows(sources, keys)
        loader = DataLoader(dataset, batch_sampler=plan, num_workers=0, generator=generator)
    else:
        selected = projected if mode.startswith("parquet") else keys
        dataset = _BatchRows(sources, selected, mode, cache)
        loader = DataLoader(
            dataset, sampler=plan, batch_size=None, num_workers=0, generator=generator
        )
    checksum = hashlib.sha256()
    times = []
    start = time.perf_counter_ns()
    iterator = iter(loader)
    setup = tc._elapsed_ms(start)
    for batch in plan:
        start = time.perf_counter_ns()
        result = next(iterator)
        times.append(tc._elapsed_ms(start))
        _verify(result, batch, keys, reference, checksum)
        del result
    if next(iterator, None) is not None:
        raise ValueError("unexpected extra batch")
    return {
        "pass_ms": setup + sum(times),
        "batch_ms": times,
        "ranges": dataset.ranges,
        "payload_sha256": checksum.hexdigest(),
    }


def _plan_report(plan: Plan, keys: Batch, previous: set):
    logical = tuple(tuple(keys[i] for i in batch) for batch in plan)
    if sorted(i for batch in plan for i in batch) != list(range(len(keys))):
        raise ValueError("epoch plan did not cover each key exactly once")
    pairs = {tuple(sorted(p)) for batch in plan for p in combinations(batch, 2)}
    return {
        "request_sha256": tc._digest(logical),
        "scenes_per_batch": float(np.mean([len({s for s, _ in b}) for b in logical])),
        "retained_pair_fraction": len(previous & pairs) / len(pairs)
        if previous and pairs
        else None,
    }, pairs


def _summary(results, n):
    total = np.asarray([row["pass_ms"] for row in results])
    batches = np.asarray([row["batch_ms"] for row in results])
    return {
        "epoch_ms": float(np.median(total)),
        "samples_per_s": float(1000 * n * len(results) / total.sum()),
        "batch_ms_p50_p95_p99": np.percentile(batches, [50, 95, 99]).tolist(),
        "ranges_per_epoch": float(np.mean([row["ranges"] for row in results])),
    }


def _run_epochs(source, sample, cache, projected, reference, epochs):
    keys = sample.keys
    profiles = {
        "shuffle": _MODES,
        "fixed": ("parquet_cache",),
        "block": ("parquet_cache",),
    }
    details = {pattern: [] for pattern in profiles}
    previous = {pattern: set() for pattern in profiles}
    modes = [(pattern, mode) for pattern, modes in profiles.items() for mode in modes]
    # Rotate all seven paths so early/late effects are shared across samplers.
    for epoch in range(epochs + 1):
        plans = {}
        stats = {}
        for pattern in profiles:
            start = time.perf_counter_ns()
            plans[pattern] = epoch_plan(len(keys), epoch, pattern=pattern)
            plan_ms = tc._elapsed_ms(start)
            info, pairs = _plan_report(plans[pattern], keys, previous[pattern])
            if epoch:
                previous[pattern] = pairs
            stats[pattern] = dict(epoch=epoch, plan_ms=plan_ms, **info, readers={})
        offset = epoch % len(modes)
        for pattern, mode in modes[offset:] + modes[:offset]:
            outcome = _measure(plans[pattern], mode, source, keys, projected, cache, reference)
            payload = outcome.pop("payload_sha256")
            row = stats[pattern]
            if row.setdefault("payload_sha256", payload) != payload:
                raise ValueError("readers disagree on epoch payload")
            if pattern == "fixed" and payload != sample.payload_sha256:
                raise ValueError("fixed parent sequence changed")
            row["readers"][mode] = outcome
        if epoch:
            for pattern in profiles:
                details[pattern].append(stats[pattern])
    summary = {}
    for pattern, runs in details.items():
        if pattern != "fixed" and len({r["request_sha256"] for r in runs}) != epochs:
            raise ValueError("repeated full permutation")
        fractions = [r["retained_pair_fraction"] for r in runs[1:]]
        summary[pattern] = {
            "retained_pair_fraction": float(np.mean(fractions)),
            "scenes_per_batch": float(np.mean([r["scenes_per_batch"] for r in runs])),
            "sampler_ms": float(np.median([r["plan_ms"] for r in runs])),
            "readers": {
                mode: _summary([r["readers"][mode] for r in runs], len(keys))
                for mode in profiles[pattern]
            },
        }
    return summary, details


def compare_epochs(root: Path, *, epochs: int = 7, historical: bool = False) -> dict:
    """Read only the original random sample. Resample in memory, never rebind parent keys."""
    if not 2 <= epochs <= 12:
        raise ValueError("expected 2 to 12 epochs")
    root = Path(root)
    start = time.perf_counter_ns()
    _, _, train = tc._metadata(root, historical)
    with ExitStack() as stack:
        scenes = {
            s: stack.enter_context(h5py.File(root / "scenes" / f"{s}.h5", "r"))
            for s in list(train)[:4]
        }
        batches = freeze_batches(scenes, rows_per_scene=32, batch_size=_BATCH, seed=_SEED)
        if historical and tc._digest(batches) != _PILOT_PLAN:
            raise ValueError("not the original 128-key pilot ordering")
        sample = tc.freeze(root, scenes, batches, historical=historical)
        if historical and sample.parent_sha256 != _PILOT_PARENT:
            raise ValueError("not the original pilot payload")
        if len(sample.keys) > 128 or len(sample.keys) != sum(map(len, batches)):
            raise ValueError("unexpected duplicate or enlarged pilot")
        setup = {"freeze_ms": tc._elapsed_ms(start)}
        sources = tc._source_fields(scenes)
        # Correctness witness: independent scalar reads in original order.
        reference = read_batch(sources, sample.keys, merged=False)[0]
        start = time.perf_counter_ns()
        path = stack.enter_context(tc.temporary_cache(scenes, sample))
        setup["materialize_ms"] = tc._elapsed_ms(start)
        setup["bytes"] = {file.name: file.stat().st_size for file in path.iterdir()}
        start = time.perf_counter_ns()
        cache = stack.enter_context(tc.verified_cache(path, root, scenes, sample))
        setup["verify_ms"] = tc._elapsed_ms(start)
        start = time.perf_counter_ns()
        projected = _index(path, sample)
        setup["project_ms"] = tc._elapsed_ms(start)
        summary, details = _run_epochs(sources, sample, cache, projected, reference, epochs)
        return {
            "pilot": sample.manifest(),
            "setup": setup,
            "epochs": epochs,
            "batch_size": _BATCH,
            "seed": _SEED,
            "block_size": _BLOCK,
            "summary": summary,
            "runs": details,
            "environment": {
                "torch": torch.__version__,
                "h5py": h5py.__version__,
                "pyarrow": pa.__version__,
                "numpy": np.__version__,
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "workers": 0,
                "threads": torch.get_num_threads(),
                "nice": os.nice(0),
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument(
        "--historical-snapshot",
        action="store_true",
        help="Only the exact original 128 keys, metadata and parent fingerprint",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    report = compare_epochs(args.root, epochs=args.epochs, historical=args.historical_snapshot)
    print(json.dumps(report, allow_nan=False))


if __name__ == "__main__":
    main()
