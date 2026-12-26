"""Bounded, disposable CPU pilot for a frozen EnvMIMO-3k train request sequence."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .training_io import _FIELDS, _SPLIT, Batch, Row, freeze_batches, read_batch

# Only the exact small historical pilot may be timed despite obsolete manifest links.
_HISTORICAL = "704d63a448b47763e01465b34fe82bd77a0310f846948c39b7410f26c675be28"
_PILOT_PARENTS = {
    "6b06c6099106933cf2bc3925e899d8e10732a3ca74965c730db7a518a7feb704",
    "f050301232a65ca0e7563c4b0ccb7b409b73445161ca9e1fe5adb91614dc5cd4",
    "5b901e12b4e6c7b4ab7a8d8526a3390e32be826b9a0bc6b565f834016e5108e9",
}
_MAX_BYTES = 32 * 1024**2
_MAX_REQUESTS = 256


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _digest(value):
    return _sha(json.dumps(value, sort_keys=True).encode())


def _metadata(root: Path, historical: bool):
    directory = root / "splits" / _SPLIT
    lists = [f"{name}_scenes.txt" for name in ("train", "val", "test", "all")]
    paths = [root / "manifest.json", directory / "split_manifest.json",
             directory / "checksums.sha256", *(directory / name for name in lists)]
    if any(p.stat().st_size > 8 * 1024**2 for p in paths):
        raise ValueError("metadata exceeds pilot limit")
    raw = {p.name: p.read_bytes() for p in paths}
    hashes = {k: _sha(v) for k, v in raw.items()}
    metadata_sha = _digest(hashes)
    checks = dict(line.split(maxsplit=1)[::-1]
                  for line in raw["checksums.sha256"].decode().splitlines() if line.strip())
    for name in ["split_manifest.json", *lists]:
        if checks.get(name) != hashes[name]:
            raise ValueError(f"split checksum mismatch: {name}")
    split = json.loads(raw["split_manifest.json"])
    filt = split["link_filter"]
    if (split["split_id"] != _SPLIT or split["split_level"] != "scene"
            or (filt["field"], filt["op"], filt["value"]) != ("csi_power_db", ">=", -117)):
        raise ValueError("unexpected split or link filter")
    expected = {"manifest.json": split["dataset_manifest_sha256"], **split["scene_list_sha256"]}
    stale = [k for k in ["manifest.json", *lists] if expected[k] != hashes[k]]
    if historical and metadata_sha != _HISTORICAL:
        raise ValueError("not the pinned historical snapshot")
    if stale and not historical:
        raise ValueError(f"stale split manifest links: {stale}")
    train, val, test, all_ids = (raw[name].decode().splitlines() for name in lists)
    combined = train + val + test
    entries = json.loads(raw["manifest.json"])["scenes"]
    scenes = {r["scene_id"]: r for r in entries}
    if (not train or len(set(combined)) != len(combined)
            or set(combined) != set(all_ids) or len(combined) != len(all_ids)
            or set(all_ids) != set(scenes) or len(scenes) != len(entries)
            or any(not s or Path(s).name != s or s == ".." for s in combined)):
        raise ValueError("overlapping, missing or invalid scene IDs")
    return metadata_sha, stale, {s: scenes[s] for s in train}


def _source_fields(scenes):
    return {s: {k: h[k] for k in _FIELDS} for s, h in scenes.items()}


def _update(digest, data, batch):
    if not np.array_equal(data["link_id"], [row for _, row in batch]):
        raise ValueError("returned ID mismatch")
    for name in _FIELDS:
        digest.update(memoryview(data[name]).cast("B"))


@dataclass(frozen=True)
class Frozen:
    batches: tuple[Batch, ...]
    metadata_sha256: str
    stale: tuple[str, ...]
    parent_sha256: str
    payload_sha256: str

    @property
    def keys(self) -> Batch:
        return tuple(dict.fromkeys(key for batch in self.batches for key in batch))

    def manifest(self):
        return {
            "version": 1, "split_id": _SPLIT, "split": "train",
            "metadata_sha256": self.metadata_sha256, "stale_links": list(self.stale),
            "parent_sha256": self.parent_sha256, "payload_sha256": self.payload_sha256,
            "plan_sha256": _digest(self.batches), "physical_order": "first-occurrence",
            "order_sha256": _digest(self.keys), "unique": len(self.keys),
            "requests": sum(map(len, self.batches)), "fields": list(_FIELDS),
        }


def freeze(root: Path, scenes: dict[str, h5py.File], batches: tuple[Batch, ...],
           *, historical: bool = False) -> Frozen:
    """Bind the exact selected values, order, layout, frequency grid and filter inputs."""
    metadata, stale, train = _metadata(root, historical)
    if not batches or not all(batches) or sum(map(len, batches)) > _MAX_REQUESTS:
        raise ValueError("empty or oversized pilot plan")
    if not 1 <= len(scenes) <= 4 or not scenes.keys() <= train.keys():
        raise ValueError("expected up to four train scenes")
    sources = _source_fields(scenes)
    selected = {s: set() for s in scenes}
    for batch in batches:
        for s, row in batch:
            if s not in scenes or type(row) is not int or not 0 <= row < len(sources[s]["cfr"]):
                raise ValueError("invalid frozen scene or row")
            selected[s].add(row)

    layout = None
    masks = {}
    for s, h5 in scenes.items():
        src = sources[s]
        if (h5.mode != "r" or h5["scene_id"].asstr()[()] != s or not selected[s]
                or not (root / "scenes" / f"{s}.h5").samefile(h5.filename)):
            raise ValueError("source must match read-only scene identity")
        n = len(src["cfr"])
        if (train[s]["status"] != "completed" or train[s]["num_links"] != n
                or list(src["cfr"].shape) != train[s]["cfr_shape"]
                or src["cfr"].ndim != 4 or src["cfr"].dtype != np.complex64
                or src["target_xy"].shape != (n, 2) or src["target_xy"].dtype.kind != "f"
                or any(src[k].shape != (n,) or src[k].dtype.kind not in "iu"
                       for k in ("link_id", "ue_id", "bs_id"))
                or h5["valid_mask"].shape != (n,) or h5["valid_mask"].dtype.kind != "b"
                or h5["csi_power_db"].shape != (n,)):
            raise ValueError("source layout or count mismatch")
        freq = h5["frequency/frequencies_hz"][:]
        if (freq.shape != src["cfr"].shape[-1:] or not np.isfinite(freq).all()
                or not np.all(np.diff(freq) > 0)):
            raise ValueError("invalid frequency axis")
        current = ([(k, ds.shape[1:], ds.dtype.str) for k, ds in src.items()],
                   freq.dtype.str, _sha(freq.tobytes()))
        if layout is not None and current != layout:
            raise ValueError("inconsistent scene layout or frequency")
        layout = current
        rows = sorted(selected[s])
        power = h5["csi_power_db"][rows]
        if (not np.array_equal(src["link_id"][rows], rows) or not h5["valid_mask"][rows].all()
                or not np.isfinite(power).all() or (power < -117).any()):
            raise ValueError("invalid source link or filter")
        masks[s] = (rows, power.dtype.str, _sha(power.tobytes()))
    row_bytes = sum(ds.dtype.itemsize * int(np.prod(ds.shape[1:]))
                    for ds in next(iter(sources.values())).values())
    if row_bytes * sum(map(len, batches)) > _MAX_BYTES:
        raise ValueError("payload exceeds pilot limit")
    digest = hashlib.sha256()
    for batch in batches:
        data, _, _ = read_batch(sources, batch, merged=False)
        if not np.isfinite(data["cfr"]).all() or not np.isfinite(data["target_xy"]).all():
            raise ValueError("non-finite source data")
        _update(digest, data, batch)
    payload = digest.hexdigest()
    parent = _digest((metadata, layout, masks, batches, payload))
    if historical and parent not in _PILOT_PARENTS:
        raise ValueError("not an original pilot request and payload")
    return Frozen(batches, metadata, tuple(stale), parent, payload)


def _index(sample: Frozen, arrays):
    names, rows = zip(*sample.keys, strict=True)
    count = len(rows)
    return pa.table({
        "physical_row": np.arange(count, dtype=np.int64),
        "scene_id": names, "link_id": rows, "parent_row": rows,
        "sample_key": [json.dumps(key) for key in sample.keys],
        "split_id": [_SPLIT] * count, "split": ["train"] * count,
        "ue_id": arrays["ue_id"], "bs_id": arrays["bs_id"],
    }).replace_schema_metadata({b"parent_sha256": sample.parent_sha256.encode()})


@contextmanager
def temporary_cache(scenes, sample: Frozen):
    """Materialize at most the validated pilot selection. Clean up even on failure."""
    with tempfile.TemporaryDirectory(prefix="training-io-") as directory:
        path = Path(directory)
        arrays, _, _ = read_batch(_source_fields(scenes), sample.keys, merged=True)
        with h5py.File(path / "data.h5", "x") as h5:
            h5.attrs["parent_sha256"] = sample.parent_sha256
            for key, array in arrays.items():
                h5.create_dataset(key, data=array, chunks=None)
        pq.write_table(_index(sample, arrays), path / "index.parquet", compression=None)
        (path / "manifest.json").write_text(json.dumps(sample.manifest()), encoding="utf-8")
        del arrays
        yield path


@dataclass
class Cache:
    positions: dict[Row, int]
    arrays: dict[str, h5py.Dataset]

    def read(self, batch: Batch):
        """Read a dense range directly, or gather exact ranges with duplicate scatter."""
        if not batch:
            raise ValueError("empty batch")
        rows = [self.positions[key] for key in batch]
        start = rows[0]
        if rows == list(range(start, start + len(rows))):
            return {k: ds[start:start + len(rows)] for k, ds in self.arrays.items()}, 1, len(rows)
        return read_batch({"": self.arrays}, tuple(("", r) for r in rows), merged=True)


@contextmanager
def verified_cache(path: Path, root: Path, scenes, sample: Frozen):
    """Recheck source selection and both artifacts once before timing any batches."""
    if (json.loads((path / "manifest.json").read_text(encoding="utf-8")) != sample.manifest()
            or freeze(root, scenes, sample.batches, historical=bool(sample.stale)) != sample):
        raise ValueError("changed plan, manifest or parent fingerprint")
    with h5py.File(path / "data.h5", "r") as h5:
        if h5.attrs["parent_sha256"] != sample.parent_sha256 or set(h5.keys()) != set(_FIELDS):
            raise ValueError("cache parent or fields mismatch")
        arrays = {k: h5[k] for k in _FIELDS}
        source = next(iter(scenes.values()))
        for k, ds in arrays.items():
            if ds.shape != (len(sample.keys), *source[k].shape[1:]) or ds.dtype != source[k].dtype:
                raise ValueError("cache shape or dtype mismatch")
        with pq.ParquetFile(path / "index.parquet") as file:
            table = file.read(use_threads=False)
        ids = {k: arrays[k][:] for k in ("ue_id", "bs_id")}
        if not table.equals(_index(sample, ids), check_metadata=True):
            raise ValueError("cache index or parent mismatch")
        mapping = dict(zip(sample.keys, table["physical_row"].to_pylist(), strict=True))
        cache = Cache(mapping, arrays)
        digest = hashlib.sha256()
        for batch in sample.batches:
            _update(digest, cache.read(batch)[0], batch)
        if digest.hexdigest() != sample.payload_sha256:
            raise ValueError("cache payload mismatch")
        yield cache


def _elapsed_ms(start):
    return (time.perf_counter_ns() - start) / 1e6


def _time_reads(scenes, sample, cache, rounds):
    sources = _source_fields(scenes)
    modes = ("row", "merged", "cache")
    timings = {m: [] for m in modes}
    results = {}
    for cycle in range(rounds + 1):
        offset = cycle % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            digest = hashlib.sha256()
            elapsed, ranges, fetched = [], 0, 0
            for batch in sample.batches:
                start = time.perf_counter_ns()
                data, count, rows = (cache.read(batch) if mode == "cache"
                                     else read_batch(sources, batch, merged=mode == "merged"))
                elapsed.append(_elapsed_ms(start))
                _update(digest, data, batch)
                ranges += count
                fetched += rows
                del data
            if digest.hexdigest() != sample.payload_sha256:
                raise ValueError(f"{mode} batch mismatch")
            if cycle:
                timings[mode].append(elapsed)
            else:
                results[mode] = {"ranges": ranges, "rows_read": fetched, "warm_ms": sum(elapsed)}
    for mode, times in timings.items():
        elapsed = np.asarray(times)
        results[mode]["pass_ms"] = float(np.median(elapsed.sum(axis=1)))
        results[mode]["batch_ms_p50_p95_p99"] = np.percentile(elapsed, [50, 95, 99]).tolist()
    return results


def compare(root: Path, scenes, sample: Frozen, *, rounds: int):
    if not 1 <= rounds <= 12:
        raise ValueError("expected 1 to 12 timed rounds")
    report = sample.manifest()
    start = time.perf_counter_ns()
    with temporary_cache(scenes, sample) as path:
        report["build_ms"] = _elapsed_ms(start)
        report["bytes"] = {p.name: p.stat().st_size for p in path.iterdir()}
        start = time.perf_counter_ns()
        with verified_cache(path, root, scenes, sample) as cache:
            report["verify_ms"] = _elapsed_ms(start)
            report.update(_time_reads(scenes, sample, cache, rounds))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pattern", choices=("random", "multi-bs", "duplicates"), default="random")
    parser.add_argument("--historical-snapshot", action="store_true",
                        help="Only for the pinned historical metadata and sample fingerprints")
    parser.add_argument("--rounds", type=int, default=6)
    args = parser.parse_args()
    _, _, train = _metadata(args.root, args.historical_snapshot)
    with ExitStack() as stack:
        names = list(train)[:4]
        scenes = {s: stack.enter_context(h5py.File(args.root / "scenes" / f"{s}.h5", "r"))
                  for s in names}
        batches = freeze_batches(scenes, rows_per_scene=32, batch_size=16, seed=4115,
                                 grouped=args.pattern == "multi-bs")
        if args.pattern == "duplicates":
            batches = tuple((*batch, batch[0]) for batch in batches)
        start = time.perf_counter_ns()
        sample = freeze(args.root, scenes, batches, historical=args.historical_snapshot)
        freeze_ms = _elapsed_ms(start)
        result = compare(args.root, scenes, sample, rounds=args.rounds)
        result.update(pattern=args.pattern, rounds=args.rounds, seed=4115, freeze_ms=freeze_ms,
                      pyarrow=pa.__version__, numpy=np.__version__, h5py=h5py.__version__)
        print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
