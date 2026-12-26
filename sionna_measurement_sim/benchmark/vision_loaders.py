"""Three CPU readers for the verified 128-link VisionRadioLoc training pilot.

The caller verifies inventory and side-array pins before the worker starts. Keep
this module importable in the trainer's environment without Parquet or Sionna.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import torch

from . import visionradioloc as pilot
from .training_io import read_batch
from .vision_step import _FIELDS, _merged, _size_guard

_RAW = (*pilot._FIELDS, "csi_power_db", "bs")
_RAW_IDS = {"link_id": "local_link_index", "ue_id": "ue_id", "bs_id": "bs_id"}
_ROW_IDS = {
    "record_index": "record_index",
    "local_link_index": "local_link_index",
    "global_link_id": "global_link_id",
    "global_tx_index": "ue_id",
    "global_rx_index": "bs_id",
}


def _check_file(root, row):
    scene = row["scene_id"]
    path = root / row["h5_path"]
    stat = path.stat()
    if (
        path.resolve() != root / "scenes" / f"{scene}.h5"
        or row["output_bytes"] != stat.st_size
        or row["mtime_ns"] != stat.st_mtime_ns
    ):
        raise ValueError(f"changed training file: {scene}")


def _check_ids(raw, mapping, plan, positions):
    for name, key in mapping.items():
        if not np.array_equal(raw[name], plan[key][positions]):
            raise ValueError(f"training identity mismatch: {name}")


class _Readers:
    def __init__(self, stack, root, vrl, selected, scratch):
        self._stack = stack
        self._links, self._csi = pilot._consumer(vrl)
        self._sources, batches = pilot._open(stack, root, selected, _check_file, boundary=False)
        for scene, source in self._sources.items():
            cfr = source["cfr"]
            if (
                cfr.shape != (selected[scene]["num_links"], 16, 2, 768)
                or cfr.dtype != np.complex64
                or cfr.file["scene_id"].asstr()[()] != scene
            ):
                raise ValueError(f"unexpected full CFR or scene identity: {scene}")
        # B=16 is part of the source pin. Training can regroup flat positions at will.
        self.keys = tuple(key for batch in batches for key in batch)
        self.plan_sha256 = pilot._digest(batches)
        _size_guard(root, selected)
        self._assets = pilot._assets(root, selected)
        records = self._links.build_scene_dataset_records(root, split="train", limit=len(selected))
        slots = pilot._records(records, root, selected)
        plan = pilot._plan(batches, selected, self._sources, slots)
        self.tensor_plan_sha256 = pilot._digest(plan)
        self.global_link_ids = tuple(plan["global_link_id"])
        self._ids = {k: np.asarray(v, dtype=np.int64) for k, v in plan.items() if k != "metadata"}
        path = scratch / "plan.json"
        path.write_text(json.dumps(plan, sort_keys=True))
        self._dataset = stack.enter_context(
            closing(
                self._links.CfrLinkDataset(
                    scene_dataset_root=root,
                    split="train",
                    scene_limit=len(selected),
                    link_index_path=path,
                    cache_root=None,
                    seed=pilot._SEED,
                    candidate_strategy="vision_token",
                    include_image=True,
                    include_csi_input=True,
                    include_csi_power=True,
                    csi_feature_mode="energy_norm_complex",
                    csi_energy_norm_eps=pilot._EPS,
                )
            )
        )
        if (
            pilot._records(self._dataset.records, root, selected) != slots
            or len(self._dataset) != len(self)
            or not isinstance(self._dataset.index, self._links.TensorLinkIndex)
        ):
            raise ValueError("unexpected VRL training index")
        self.cache_path = scratch / "raw.h5"
        self._cache = None
        self._closed = False

    def __len__(self):
        return len(self.keys)

    def get(self, mode: str, indices: list[int]) -> dict[str, torch.Tensor]:
        """Use physical positions in the frozen plan. Return fresh CPU inputs in request order."""
        if self._closed:
            raise RuntimeError("training readers closed")
        if not len(indices):
            raise ValueError("empty training batch")
        if any(
            not isinstance(i, (int, np.integer)) or isinstance(i, bool) or not 0 <= i < len(self)
            for i in indices
        ):
            raise IndexError("invalid frozen position")
        positions = [int(i) for i in indices]
        keys = tuple(self.keys[i] for i in positions)
        if mode == "row":
            batch = self._links.cfr_link_collate_fn([self._dataset[i] for i in positions])
            if batch["scene_key"] != [scene for scene, _ in keys]:
                raise ValueError("VRL training scene order mismatch")
            _check_ids(batch, _ROW_IDS, self._ids, positions)
            return {k: batch[k] for k in _FIELDS}
        if mode == "merged":
            raw, _, _ = read_batch(self._sources, keys, merged=True)
        elif mode == "cache":
            if self._cache is None:
                raise RuntimeError("call build_cache before reading the training cache")
            rows = tuple(("cache", i) for i in positions)
            raw, _, _ = read_batch(self._cache, rows, merged=True)
        else:
            raise ValueError(f"unknown training reader: {mode}")
        _check_ids(raw, _RAW_IDS, self._ids, positions)
        return _merged(keys, raw, self._assets, self._csi)

    def build_cache(self) -> dict:
        """Gather, verify and reopen one ephemeral H5. Include verification in build timing."""
        if self._closed or self._cache is not None:
            raise RuntimeError("training readers closed or cache already built")
        raw, _, count = read_batch(self._sources, self.keys, merged=True)
        _check_ids(raw, _RAW_IDS, self._ids, slice(None))
        if count != len(self) or not all(np.isfinite(raw[name]).all() for name in _RAW):
            raise ValueError("invalid frozen training payload")
        # Recreate the original field-by-field B16 hash, independent of training batch size.
        digest = hashlib.sha256()
        for start in range(0, len(self), pilot._BATCH):
            for name in pilot._FIELDS:
                digest.update(memoryview(raw[name][start : start + pilot._BATCH]).cast("B"))
        if digest.hexdigest() != pilot._PAYLOAD:
            raise ValueError("frozen training payload changed")
        complete = hashlib.sha256()
        with h5py.File(self.cache_path, "x") as out:
            out.attrs["plan_sha256"] = self.plan_sha256
            out.attrs["tensor_plan_sha256"] = self.tensor_plan_sha256
            out.attrs["source_payload_sha256"] = digest.hexdigest()
            out["index/scene_key"] = np.asarray([s for s, _ in self.keys], dtype="S")
            for field in ("record_index", "global_link_id"):
                out[f"index/{field}"] = self._ids[field]
            for name in _RAW:
                complete.update(memoryview(raw[name]).cast("B"))
                out[name] = raw[name]
            out.attrs["raw_sha256"] = complete.hexdigest()

        cache = self._stack.enter_context(h5py.File(self.cache_path, "r"))
        if (
            cache["index/scene_key"].asstr()[:].tolist() != [s for s, _ in self.keys]
            or any(
                not np.array_equal(cache[f"index/{field}"][:], self._ids[field])
                for field in ("record_index", "global_link_id")
            )
            or any(
                cache[name].dtype != raw[name].dtype
                or not np.array_equal(cache[name][:], raw[name])
                for name in _RAW
            )
        ):
            raise ValueError("training cache failed raw round-trip")
        self._cache = {"cache": {name: cache[name] for name in _RAW}}
        return {
            "cache_bytes": self.cache_path.stat().st_size,
            "raw_bytes": sum(a.nbytes for a in raw.values()),
            "rows": len(self),
            "fields": list(_RAW),
            "global_link_ids": list(self.global_link_ids),
            **dict(cache.attrs),
        }


@contextmanager
def loaders(root: Path, vrl: Path, selected: dict, work: Path):
    """Open only the original four train scenes. Never publish or reuse a cache."""
    root, vrl, work = (Path(p).resolve(strict=True) for p in (root, vrl, work))
    if any(work.is_relative_to(base) for base in (root, vrl)):
        raise ValueError("training scratch must be outside source directories")
    if set(selected) != set(pilot._SCENES) or any(
        s != row["scene_id"] for s, row in selected.items()
    ):
        raise ValueError("expected the original four training scenes")
    ordered = pilot._select(root, list(selected.values()))
    with ExitStack() as stack:
        scratch = Path(stack.enter_context(TemporaryDirectory(dir=work, prefix="vision-")))
        data = _Readers(stack, root, vrl, ordered, scratch)
        try:
            yield data
        finally:
            data._closed = True
        for row in ordered.values():
            _check_file(root, row)
        if pilot._assets(root, ordered)[1] != data._assets[1]:
            raise ValueError("training assets changed during run")
