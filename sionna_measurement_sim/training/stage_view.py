"""Fixed-grid channel batches, with supervision separate from model features."""

from __future__ import annotations

import json
import os
from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from operator import index
from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow.parquet as pq

from sionna_measurement_sim.domain.precoding import effective_channel, matrix_digest
from sionna_measurement_sim.io.channel_source import FullBandCFR, channel_at
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.training.stage_index import (
    FIELDS,
    MIMO_SCHEMA,
    MODES,
    SCHEMA,
    build_index,
)

__all__ = ["ChannelBatch", "TrainingView", "build_index"]


@dataclass(frozen=True)
class ChannelBatch:
    """Channel axes [batch, rx, stream, frequency], validity [batch, stream, frequency]."""

    cfr: np.ndarray
    valid: np.ndarray
    frequencies_hz: np.ndarray
    target: np.ndarray | None
    regions: dict[str, np.ndarray] | None
    channel_reference: ClassVar[str | None] = None


@dataclass(frozen=True)
class LayerChannelBatch(ChannelBatch):
    """Layer identity is type metadata and must not become an input feature."""

    channel_reference: ClassVar[str] = "effective_hw"


def _stamp(path):
    if path.is_symlink():
        raise ValueError("symlinked training artifact")
    stat = path.stat()
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _verify(path, sha):
    stamp = _stamp(path)
    if checksum(path) != sha or _stamp(path) != stamp:
        raise ValueError(f"training artifact checksum mismatch: {path.name}")
    return stamp


def _read_obs(h, rows):
    """Issue a slice per contiguous run, restoring duplicates in caller order."""
    unique, inverse = np.unique(rows, return_inverse=True)
    runs = np.split(unique, np.flatnonzero(np.diff(unique) != 1) + 1)

    def select(name):
        ds = h[name]
        values = np.empty((len(unique), *ds.shape[1:]), dtype=ds.dtype)
        pos = 0
        for run in runs:
            values[pos : pos + len(run)] = ds[int(run[0]) : int(run[-1]) + 1]
            pos += len(run)
        return values[inverse]

    cfr = select("estimates/cfr")
    success = select("status/estimation_success").reshape(len(rows), -1, 1)
    masks = {k: h["resources/" + k][:] for k in ("measured", "interpolated", "extrapolated")}
    valid = success & np.logical_or.reduce(list(masks.values()))[None]
    cfr = np.where(valid[:, None], cfr, 0)
    return cfr, valid, masks


class TrainingView:
    """Context-managed, process-local reader for one pinned split.

    Construct independently in each worker. The O-only mode has no parent file
    dependency after the index is built. Identity and replay data stay out of X.
    """

    def __init__(self, directory: Path, pin: str, *, split: str, max_open: int = 8):
        if type(max_open) is not int or max_open < 1:
            raise ValueError("max_open must be positive")
        self.root = Path(directory).resolve(strict=True)
        self._pin = pin
        self._split = split
        self._limit = max_open
        self._pid = None
        self._files = OrderedDict()
        self._bands = {}
        self._stamps = {}
        self._table = None
        self._last = None

    def __enter__(self):
        if self._pid is not None:
            raise RuntimeError("training view already entered")
        self._pid = os.getpid()
        try:
            self._open()
            return self
        except BaseException:
            self.close()
            raise

    def _open(self):
        manifest = self.root / "manifest.json"
        self._stamps[manifest] = _verify(manifest, self._pin)
        meta = json.loads(manifest.read_bytes())
        axes = meta["axes"]
        mimo = axes.get("protocol") == "nr_pusch_mimo"
        if meta["schema"] != (MIMO_SCHEMA if mimo else SCHEMA) or meta["mode"] not in MODES:
            raise ValueError("unsupported training index")
        self._mode = meta["mode"]
        if mimo and (self._mode == "truth" or axes.get("channel_reference") != "effective_hw"):
            raise ValueError("invalid SU-MIMO channel reference")
        self._mimo_axes = axes if mimo else None
        self._freq = np.asarray(axes["frequencies_hz"], np.float64)
        self._entries = meta["artifacts"]
        data = self.root / "samples.parquet"
        self._stamps[data] = _verify(data, meta["samples_sha256"])
        self._table = pq.ParquetFile(data)
        if self._table.schema_arrow != FIELDS or self._table.num_row_groups != len(meta["blocks"]):
            raise ValueError("wrong training index schema")
        self._ends = []
        self._groups = []
        count = 0
        for i, (entry, n) in enumerate(meta["blocks"]):
            if self._entries[entry]["split"] == self._split:
                count += n
                self._groups.append(i)
                self._ends.append(count)
        if not count:
            raise ValueError("unknown or empty split")
        self._check([manifest, data])

    def _check(self, paths=()):
        if self._pid is None or self._pid != os.getpid():
            raise RuntimeError("training view closed or owned by another process")
        if any(_stamp(p) != self._stamps[p] for p in paths):
            raise ValueError("training publication changed while open")

    def close(self):
        if self._pid is None:
            return
        self._check()
        self._bands.clear()
        for h in self._files.values():
            h.close()
        self._files.clear()
        if self._table is not None:
            self._table.close()
        self._table = None
        self._stamps.clear()
        self._last = None
        self._pid = None

    def __exit__(self, *_):
        self.close()

    def __len__(self):
        self._check()
        return self._ends[-1]

    def identities(self, positions):
        """Resolve split-local logical offsets, retaining requested order and multiplicity."""
        paths = [self.root / "manifest.json", self.root / "samples.parquet"]
        self._check(paths)
        groups = defaultdict(list)
        for dest, pos in enumerate(positions):
            if isinstance(pos, (bool, np.bool_)):
                raise ValueError("invalid sample index")
            pos = index(pos)
            if not 0 <= pos < len(self):
                raise IndexError(pos)
            slot = bisect_right(self._ends, pos)
            groups[self._groups[slot]].append((dest, pos - (self._ends[slot - 1] if slot else 0)))
        if not groups:
            raise ValueError("empty training batch")
        out = [None] * sum(map(len, groups.values()))
        for group, requested in groups.items():
            if self._last is None or self._last[0] != group:
                self._last = (group, self._table.read_row_group(group, use_threads=False))
            selected = self._last[1].take([p for _, p in requested]).to_pylist()
            for (dest, _), row in zip(requested, selected, strict=True):
                if row["split"] != self._split:
                    raise ValueError("training split mismatch")
                out[dest] = row
        self._check(paths)
        return out

    def _file(self, info, touched):
        path = Path(os.path.abspath(self.root / info["path"]))
        manifest = path.with_name("manifest.json")
        if path not in self._stamps:
            mark = _verify(manifest, info["manifest_sha256"])
            self._stamps[path] = _verify(path, info["sha256"])
            self._stamps[manifest] = mark
        self._check([path, manifest])
        touched.update((path, manifest))
        if path not in self._files:
            if len(self._files) >= self._limit:
                _, old = self._files.popitem(last=False)
                self._bands.pop(old.filename, None)
                old.close()
            self._files[path] = open_h5_read(path)
        self._files.move_to_end(path)
        return self._files[path]

    def _truth(self, rows, touched):
        # Different trials frequently share a T. One request per file and
        # sampling rule lets channel_at deduplicate across all of them.
        groups = defaultdict(list)
        for i, row in enumerate(rows):
            entry = self._entries[row["artifact"]]
            groups[(row["truth_id"], entry["source"] != "exact_cfr")].append(i)
        values = [None] * len(rows)
        for (_, use_cir), indices in groups.items():
            entry = self._entries[rows[indices[0]]["artifact"]]
            t = self._file(entry["truth"], touched)
            physical = np.asarray([rows[i]["truth_rows"] for i in indices], np.int64)
            if physical.shape[1] == 1:
                physical = physical[:, 0]
            if self._mode == "truth" and not use_cir:
                # Truth-only indices always select all bins. Keep the binding
                # only as long as this validated, stamp-checked H5 handle.
                name = t.filename
                if name not in self._bands:
                    self._bands[name] = FullBandCFR(t, self._freq)
                truth, actual = self._bands[name].read(physical), "exact_cfr"
            else:
                truth, actual = channel_at(t, self._freq, require_cir=use_cir, rows=physical)
            if (
                actual != ("sampled_cir" if use_cir else "exact_cfr")
                or not np.isfinite(truth).all()
            ):
                raise ValueError("invalid channel target")
            for j, dest in enumerate(indices):
                values[dest] = truth[j]
        return np.stack(values)

    def read(self, positions) -> ChannelBatch:
        rows = self.identities(positions)
        touched = {self.root / "manifest.json", self.root / "samples.parquet"}
        targets = None if self._mode == "obs" else self._truth(rows, touched)
        if self._mode == "truth":
            self._check(touched)
            ok = np.ones((len(rows), *targets.shape[2:]), bool)
            return ChannelBatch(targets, ok, self._freq.copy(), None, None)

        by_source = defaultdict(list)
        for i, row in enumerate(rows):
            by_source[row["artifact"]].append(i)
        x = [None] * len(rows)
        valid = [None] * len(rows)
        regions = {k: [None] * len(rows) for k in ("measured", "interpolated", "extrapolated")}
        projected = False
        for source, indices in by_source.items():
            o = self._file(self._entries[source]["obs"], touched)
            if self._mimo_axes is not None:
                w = o["resources/precoder"][:]
                if (
                    matrix_digest(w) != self._mimo_axes["precoder_sha256"]
                    or o["resources/dmrs_ports"][:].tolist() != self._mimo_axes["dmrs_ports"]
                ):
                    raise ValueError("incompatible SU-MIMO precoder or DMRS ports")
                if targets is not None and not projected:
                    # All trials share W. Project the whole aligned physical batch once.
                    targets = effective_channel(targets, w)
                    projected = True
            features, ok, masks = _read_obs(o, [rows[i]["obs_row"] for i in indices])
            if targets is not None and features.shape[1:] != targets.shape[1:]:
                raise ValueError("wrong paired channel shape")
            for j, dest in enumerate(indices):
                x[dest] = features[j]
                valid[dest] = ok[j]
                for key in regions:
                    regions[key][dest] = masks[key]
        self._check(touched)
        batch_type = LayerChannelBatch if self._mimo_axes is not None else ChannelBatch
        return batch_type(
            np.stack(x),
            np.stack(valid),
            self._freq.copy(),
            targets,
            {k: np.stack(v) for k, v in regions.items()},
        )
