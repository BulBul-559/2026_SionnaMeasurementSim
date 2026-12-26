"""Use a pinned V3 TrainingView as the only channel input to the VRL pilot."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from sionna_measurement_sim.training.stage_view import TrainingView

from . import vision_step, visionradioloc
from .vision_cohort import AXIS, CARRIER


def _check_index(meta, selected, identities):
    axes = meta["axes"]
    if (
        meta["mode"] != "truth"
        or not np.array_equal(axes["frequencies_hz"], AXIS)
        or axes["time_s"] != [0]
        or axes["carrier_hz"] != CARRIER
        or axes["direction"] != "uplink"
        or axes["delay_reference"] != "absolute"
        or axes["rx_array_shape"] != [4, 4]
        or axes["tx_array_shape"] != [1, 2]
    ):
        raise ValueError("expected static Front3D truth index on the legacy frequency axis")
    for (scene, link), row in zip(selected, identities, strict=True):
        entry = meta["artifacts"][row["artifact"]]
        pin = scene["manifest_sha256"]
        if (
            row["split"] != scene["split"]
            or row["scene_id"] != scene["scene_id"]
            or row["truth_id"] != scene["truth_id"]
            or row["truth_manifest_sha256"] != pin
            or row["snapshot_id"] != 0
            or row["truth_rows"] != [link["truth_row"]]
            or row["rx_id"] != link["bs_id"]
            or row["link_ids"] != [(int(link["ue_id"]) << 32) | int(link["bs_id"])]
            or row["obs_id"] is not None
            or row["obs_row"] is not None
            or entry["source"] != "exact_cfr"
            or "obs" in entry
            or entry["truth"]["manifest_sha256"] != pin
            or entry["split"] != scene["split"]
        ):
            raise ValueError("V3 training identity mismatch")


class NativeReader:
    """Map eligible split-local requests to the full index, retaining order and repeats."""

    def __init__(self, directory: Path, cohort: dict, root: Path, vrl: Path, split: str):
        self._index = directory / "index"
        self._pin = cohort["index_sha256"]
        self._root, self._vrl, self._split = root, vrl, split
        scenes = cohort["scenes"]
        names = [s["scene_id"] for s in scenes]
        if (
            split not in {"train", "val"}
            or len(set(names)) != len(names)
            or any(not n or n == ".." or Path(n).name != n for n in names)
        ):
            raise ValueError("invalid training split or duplicate scene")
        self._scenes = {s["scene_id"]: s for s in scenes if s["split"] == split}
        self._selected = [(s, k) for s in self._scenes.values() for k in s["links"]]
        self._positions = [k["view_position"] for _, k in self._selected]
        if not self._positions or len(set(self._positions)) != len(self._positions):
            raise ValueError("empty or duplicate training positions")
        self._keys = [(s["scene_id"], k["local_link_index"]) for s, k in self._selected]
        self._targets = np.asarray([k["target_xy"] for _, k in self._selected], np.float32)
        self._bs = np.asarray([k["bs"] for _, k in self._selected], np.float32)
        if (
            self._targets.shape != (len(self), 2)
            or self._bs.shape != (len(self), 3)
            or not np.isfinite(self._targets).all()
            or not np.isfinite(self._bs).all()
        ):
            raise ValueError("invalid scene positions")
        self._view = None

    def __len__(self):
        return len(self._positions)

    def __enter__(self):
        if self._view is not None:
            raise RuntimeError("native reader already open")
        view = TrainingView(self._index, self._pin, split=self._split, max_open=4)
        view.__enter__()
        try:
            # Validate the entire cohort once. TrainingView checks its pinned files
            # on each read, so the timed path needs no second Parquet lookup.
            meta = json.loads((self._index / "manifest.json").read_bytes())
            _check_index(meta, self._selected, view.identities(self._positions))
            vision_step._size_guard(self._root, self._scenes)
            self._assets = visionradioloc._assets(self._root, self._scenes)
            for name, scene in self._scenes.items():
                seen = self._assets[1][name]
                pins = scene["assets"]
                if (
                    seen["png_sha256"] != pins["floorplan_1p60.png"]
                    or seen["meta_sha256"] != pins["meta.json"]
                ):
                    raise ValueError(f"changed floorplan or metadata: {name}")
            _, self._csi = visionradioloc._consumer(self._vrl)
        except BaseException:
            view.close()
            raise
        self._view = view
        return self

    def __exit__(self, *exc):
        self._view.close()
        self._view = self._assets = None

    def get(self, indices: list[int]) -> dict[str, torch.Tensor]:
        if self._view is None:
            raise RuntimeError("native reader closed")
        if not len(indices) or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(self)
            for i in indices
        ):
            raise IndexError("invalid native reader index")
        positions = [self._positions[i] for i in indices]
        batch = self._view.read(positions)
        if (
            batch.target is not None
            or batch.regions is not None
            or batch.cfr.shape != (len(indices), 16, 2, 768)
            or batch.cfr.dtype != np.complex64
            or batch.valid.shape != (len(indices), 2, 768)
            or batch.valid.dtype != np.bool_
            or not batch.valid.all()
            or not np.array_equal(batch.frequencies_hz, AXIS)
        ):
            raise ValueError("expected valid V3 truth-only CFR batch")
        keys = [self._keys[i] for i in indices]
        raw = {
            "cfr": batch.cfr,
            "target_xy": self._targets[list(indices)],
            "bs": self._bs[list(indices)],
        }
        return vision_step._merged(keys, raw, self._assets, self._csi)
