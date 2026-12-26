"""Read-only, single-process comparison on a small frozen EnvMIMO-3k training sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import h5py
import numpy as np

_FIELDS = ("cfr", "link_id", "ue_id", "bs_id", "target_xy")
_SPLIT = "m117_seed2026_scene_level"
Row = tuple[str, int]
Batch = tuple[Row, ...]


def freeze_batches(
    scenes: dict[str, h5py.File],
    *,
    rows_per_scene: int,
    batch_size: int,
    seed: int,
    grouped: bool = False,
) -> tuple[Batch, ...]:
    """Freeze m117 row IDs before either reader is timed. Group size is four BSs."""
    width = 4 if grouped else 1
    if not scenes or min(rows_per_scene, batch_size) < 1:
        raise ValueError("positive sample sizes and at least one scene required")
    if batch_size % width or rows_per_scene % width:
        raise ValueError("sample and batch sizes must be multiples of the group size")
    rng = np.random.default_rng(seed)
    units: list[Batch] = []
    for scene, h5 in scenes.items():
        n = len(h5["cfr"])
        if not np.array_equal(h5["link_id"][:], np.arange(n)):
            raise ValueError("expected scene-local link_id to match the physical row")
        valid = h5["valid_mask"][:] & (h5["csi_power_db"][:] >= -117)
        if valid.shape != (n,):
            raise ValueError("unexpected m117 mask shape")
        candidates = np.flatnonzero(valid)
        if grouped:
            ue, bs = h5["ue_id"][:], h5["bs_id"][:]
            groups: dict[int, dict[int, int]] = defaultdict(dict)
            for row in candidates:
                groups[int(ue[row])].setdefault(int(bs[row]), int(row))
            eligible = [tuple(values.values()) for values in groups.values() if len(values) >= 4]
            for index in rng.choice(len(eligible), rows_per_scene // width, replace=False):
                rows = rng.choice(eligible[index], width, replace=False)
                units.append(tuple((scene, int(row)) for row in rows))
        else:
            rows = rng.choice(candidates, rows_per_scene, replace=False)
            units.extend(((scene, int(row)),) for row in rows)
    rng.shuffle(units)
    order = [item for unit in units for item in unit]
    return tuple(tuple(order[i:i + batch_size]) for i in range(0, len(order), batch_size))


def _ranges(batch: Batch, merged: bool):
    """Yield (scene, start, stop, output positions for each input row)."""
    if not merged:
        for pos, (scene, row) in enumerate(batch):
            yield scene, row, row + 1, [[pos]]
        return
    positions: dict[Row, list[int]] = defaultdict(list)
    for pos, key in enumerate(batch):
        positions[key].append(pos)
    current, start, stop = "", 0, 0
    destinations: list[list[int]] = []
    for (scene, row), targets in sorted(positions.items()):
        if current != scene or row != stop:
            if destinations:
                yield current, start, stop, destinations
            current, start, destinations = scene, row, []
        destinations.append(targets)
        stop = row + 1
    if destinations:
        yield current, start, stop, destinations


def read_batch(
    sources: dict[str, dict[str, h5py.Dataset]], batch: Batch, *, merged: bool,
) -> tuple[dict[str, np.ndarray], int, int]:
    """Gather strictly adjacent rows only. Restore order and duplicate occurrences."""
    if not batch:
        raise ValueError("empty batch")
    arrays = {
        name: np.empty((len(batch), *ds.shape[1:]), dtype=ds.dtype)
        for name, ds in sources[batch[0][0]].items()
    }
    ranges = fetched = 0
    for scene, start, stop, positions in _ranges(batch, merged):
        ranges += 1
        fetched += stop - start
        if start < 0 or stop > sources[scene]["cfr"].shape[0]:
            raise IndexError("scene row out of bounds")
        for name, ds in sources[scene].items():
            out = arrays[name]
            if stop == start + 1:
                value = ds[start]
                for pos in positions[0]:
                    out[pos] = value
            else:
                block = ds[start:stop]
                for local, targets in enumerate(positions):
                    for pos in targets:
                        out[pos] = block[local]
    return arrays, ranges, fetched


def compare(
    scenes: dict[str, h5py.File], batches: tuple[Batch, ...], *, rounds: int,
) -> dict:
    """Time allocation, request planning, data access and scatter, excluding checksums."""
    if rounds < 1 or not batches:
        raise ValueError("positive rounds and nonempty batches required")
    sources = {s: {k: h[k] for k in _FIELDS} for s, h in scenes.items()}
    first = next(iter(sources.values()))
    for datasets in sources.values():
        for k, ds in datasets.items():
            if (ds.shape[1:] != first[k].shape[1:] or ds.dtype != first[k].dtype
                    or len(ds) != len(datasets["cfr"])):
                raise ValueError(f"inconsistent scene layout for {k}")

    request_count = sum(map(len, batches))
    row_bytes = sum(int(np.prod(ds.shape[1:])) * ds.dtype.itemsize for ds in first.values())
    expected = None
    report = {
        "requests": request_count, "unique": len({key for batch in batches for key in batch}),
        "plan_sha256": hashlib.sha256(json.dumps(batches).encode()).hexdigest(),
        "fields": _FIELDS, "bytes_per_row": row_bytes, "scene_count": len(scenes),
        "cfr_chunks": first["cfr"].chunks, "cfr_compression": first["cfr"].compression,
    }
    timings = {"row": [], "merged": []}
    for cycle in range(rounds + 1):
        # Untimed correctness pass first. Alternate the timed order to reduce bias.
        for mode in (("merged", "row") if cycle % 2 == 0 and cycle else ("row", "merged")):
            digest = hashlib.sha256()
            durations = []
            ranges = fetched = 0
            for batch in batches:
                start = time.perf_counter_ns()
                data, count, rows = read_batch(sources, batch, merged=mode == "merged")
                durations.append((time.perf_counter_ns() - start) / 1e6)
                if not np.array_equal(data["link_id"], [row for _, row in batch]):
                    raise ValueError("returned IDs differ from the frozen order")
                for key in _FIELDS:
                    digest.update(memoryview(data[key]).cast("B"))
                ranges += count
                fetched += rows
                del data
            if expected is None:
                expected = digest.hexdigest()
            if digest.hexdigest() != expected:
                raise ValueError("reader mismatch on the frozen request sequence")
            if cycle:
                timings[mode].append(durations)
            else:
                report[mode] = {"ranges": ranges, "rows_read": fetched,
                                "dataset_reads": ranges * len(_FIELDS),
                                "first_ms": sum(durations)}
    report["payload_sha256"] = expected
    for mode, elapsed in timings.items():
        samples = np.asarray(elapsed)
        report[mode]["rows_per_s"] = float(np.median(1000 * request_count / samples.sum(axis=1)))
        report[mode]["batch_ms_p50_p95_p99"] = np.percentile(samples, [50, 95, 99]).tolist()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=4)
    parser.add_argument("--rows-per-scene", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=4115)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--pattern", choices=("random", "multi-bs"), default="random")
    parser.add_argument("--duplicates", action="store_true", help="Repeat the first row per batch")
    parser.add_argument("--show-plan", action="store_true")
    args = parser.parse_args()
    split = args.root / "splits" / _SPLIT / "train_scenes.txt"
    names = split.read_text(encoding="utf-8").splitlines()
    if not 1 <= args.scenes <= len(names) or len(set(names)) != len(names):
        parser.error("invalid training scene count or duplicate scene identifiers")
    with ExitStack() as stack:
        scenes = {}
        for name in names[:args.scenes]:
            if not name or Path(name).name != name:
                parser.error("invalid training scene identifier")
            path = args.root / "scenes" / f"{name}.h5"
            scenes[name] = stack.enter_context(h5py.File(path, "r"))
        plan = freeze_batches(
            scenes, rows_per_scene=args.rows_per_scene, batch_size=args.batch_size,
            seed=args.seed, grouped=args.pattern == "multi-bs",
        )
        if args.duplicates:
            plan = tuple((*batch, batch[0]) for batch in plan)
        if args.show_plan:
            print(json.dumps(plan), flush=True)
        result = compare(scenes, plan, rounds=args.rounds)
        result.update(pattern=args.pattern, split=_SPLIT, seed=args.seed, rounds=args.rounds,
                      numpy=np.__version__, h5py=h5py.__version__, hdf5=h5py.version.hdf5_version)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
