"""Bounded, process-local access to train rows in a verified EnvMIMO inventory."""

from __future__ import annotations

import os
from collections import OrderedDict
from math import prod
from pathlib import Path

import numpy as np

from sionna_measurement_sim.io.envmimo_reference import inspect_open_scene
from sionna_measurement_sim.io.h5_access import open_h5_read

from .training_io import _FIELDS, Batch, _ranges


class SceneReader:
    """Read original m117 rows. Pass an unopened instance to workers, or construct one per worker.

    A key is (scene_id, physical H5 row), never a filtered or global index.
    No CFR tensor is cached here. Validation retains one eligibility flag per row
    in a boolean array for each visited scene, independent of the open-file LRU.
    """

    def __init__(self, root: Path, inventory: list[dict], max_open: int = 8, mode: str = "merged"):
        if type(max_open) is not int or max_open < 1:
            raise ValueError("max_open must be a positive integer")
        if mode not in ("row", "merged"):
            raise ValueError("mode must be row or merged")
        self._root = Path(root).resolve(strict=True)
        self._inventory = {}
        for row in inventory:
            scene = row["scene_id"]
            if (
                not isinstance(scene, str)
                or not scene
                or Path(scene).name != scene
                or scene in self._inventory
                or row["h5_path"] != f"scenes/{scene}.h5"
                or row["split"] not in ("train", "val", "test")
            ):
                raise ValueError(f"invalid or duplicate inventory scene: {scene}")
            self._inventory[scene] = dict(row)
        self._mode = mode
        self._limit = max_open
        self._pid = None
        self._closed = False
        self._handles = OrderedDict()
        self._stamps = {}
        self._eligible = {}
        self._stats = dict(
            opens=0,
            peak_open=0,
            ranges=0,
            fetched=0,
            requested=0,
            payload_bytes=0,
            requested_bytes=0,
        )

    def __enter__(self):
        self._check_owner()
        if self._closed:
            raise RuntimeError("scene reader closed")
        return self

    def __exit__(self, *_):
        self.close()

    def __getstate__(self):
        if self._handles:
            raise RuntimeError("cannot transfer open scene handles to another process")
        return vars(self).copy()

    def _check_owner(self):
        if self._pid is not None and self._pid != os.getpid():
            raise RuntimeError("scene handles belong to another process")

    def close(self):
        self._check_owner()
        while self._handles:
            _, (handle, _) = self._handles.popitem()
            handle.close()
        self._closed = True

    def stats(self) -> dict:
        """Count successful payload reads in logical bytes, excluding metadata and validation."""
        self._check_owner()
        return self._stats.copy()

    def _stamp(self, scene):
        row = self._inventory[scene]
        path = self._root / row["h5_path"]
        stat = path.stat()
        stamp = stat.st_dev, stat.st_ino, stat.st_ctime_ns
        if (
            path.resolve(strict=True) != path
            or stat.st_size != row["output_bytes"]
            or stat.st_mtime_ns != row["mtime_ns"]
            or self._stamps.get(scene, stamp) != stamp
        ):
            raise ValueError(f"scene file drift: {scene}")
        return stamp

    def _source(self, scene, stamp):
        if scene in self._handles:
            self._handles.move_to_end(scene)
            return self._handles[scene][1]
        # Evict before opening, including the very first metadata inspection.
        if len(self._handles) == self._limit:
            _, (old, _) = self._handles.popitem(last=False)
            old.close()
        row = self._inventory[scene]
        handle = open_h5_read(self._root / row["h5_path"])
        self._pid = os.getpid()
        self._stats["opens"] += 1
        self._stats["peak_open"] = max(self._stats["peak_open"], len(self._handles) + 1)
        try:
            if scene not in self._eligible:
                _, selected, evidence = inspect_open_scene(handle, row)
                if (
                    ("cfr_shape" in row and tuple(row["cfr_shape"]) != handle["cfr"].shape)
                    or ("dtype" in row and np.dtype(row["dtype"]) != handle["cfr"].dtype)
                    or any(evidence[k] != row[k] for k in ("side_sha256", "m117_count"))
                    or self._stamp(scene) != stamp
                ):
                    raise ValueError(f"scene side columns or metadata changed: {scene}")
                eligible = np.zeros(row["num_links"], dtype=bool)
                eligible[selected] = True
                self._eligible[scene] = eligible
                self._stamps[scene] = stamp
            fields = {name: handle[name] for name in (*_FIELDS, "csi_power_db")}
            fields["bs"] = handle["rx_pos"]
            self._handles[scene] = handle, fields
            return fields
        except BaseException:
            handle.close()
            raise

    def get(self, batch: Batch) -> dict[str, np.ndarray]:
        """Merge only adjacent rows within one scene. Preserve all duplicate destinations."""
        self._check_owner()
        if self._closed:
            raise RuntimeError("scene reader closed")
        if not batch:
            raise ValueError("empty training batch")
        keys = []
        for scene, i in batch:
            row = self._inventory.get(scene)
            if row is None or row["split"] != "train":
                raise ValueError(f"unknown or non-training scene: {scene}")
            if (
                not isinstance(i, (int, np.integer))
                or isinstance(i, bool)
                or not 0 <= int(i) < row["num_links"]
            ):
                raise IndexError(f"invalid physical row for {scene}: {i}")
            keys.append((scene, int(i)))

        stamps = {s: self._stamp(s) for s in dict.fromkeys(s for s, _ in keys)}
        arrays = {}
        for scene, start, stop, positions in _ranges(tuple(keys), self._mode == "merged"):
            fields = self._source(scene, stamps[scene])
            if not self._eligible[scene][start:stop].all():
                raise ValueError(f"outside m117 training selection: {scene}[{start}:{stop}]")
            if not arrays:
                arrays = {
                    name: np.empty((len(keys), *ds.shape[1:]), dtype=ds.dtype)
                    for name, ds in fields.items()
                }
                row_bytes = sum(a.dtype.itemsize * prod(a.shape[1:]) for a in arrays.values())
            for name, ds in fields.items():
                block = ds[start:stop]
                for local, targets in enumerate(positions):
                    for target in targets:
                        arrays[name][target] = block[local]
            requested = sum(map(len, positions))
            self._stats["ranges"] += 1
            self._stats["fetched"] += stop - start
            self._stats["requested"] += requested
            self._stats["payload_bytes"] += (stop - start) * row_bytes
            self._stats["requested_bytes"] += requested * row_bytes

        for scene in stamps:
            self._stamp(scene)
        if not np.array_equal(arrays["link_id"], [i for _, i in keys]):
            raise ValueError("returned row order differs from physical link IDs")
        if not np.isfinite(arrays["cfr"]).all():
            raise ValueError("non-finite training CFR")
        return arrays
