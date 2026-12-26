"""Read a compact projection of new Front3D truth with the unmodified VRL reader.

This benchmark view is neither an archived scene nor a V3 publication. The caller
pins the EnvMIMO inventory, including each global index origin. Only identities,
positions and assets come from the old scenes. Never use their CFR or power.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np

from .training_io import _SPLIT

if TYPE_CHECKING:
    import torch

_SPLITS = Path("splits") / _SPLIT / "scene_split.jsonl"
_IDS = {
    "record_index": "record_index",
    "local_link_index": "local_link_index",
    "source_local_link_index": "source_local_link_index",
    "global_link_id": "global_link_id",
    "global_tx_index": "ue_id",
    "global_rx_index": "bs_id",
}


def _plan(scenes, split):
    if split not in {"train", "val"}:
        raise ValueError("unsupported projection split")
    selected = [s for s in scenes if s["split"] == split]
    if not selected:
        raise ValueError("empty projection split")
    plan = {key: [] for key in _IDS.values()}
    for slot, scene in enumerate(selected):
        for row, link in enumerate(scene["links"]):
            plan["record_index"].append(slot)
            plan["local_link_index"].append(row)
            plan["source_local_link_index"].append(int(link["local_link_index"]))
            for key in ("ue_id", "bs_id", "global_link_id"):
                plan[key].append(int(link[key]))
    plan["metadata"] = {
        "kind": "scene_dataset_link_index_plan",
        "version": 1,
        "split": split,
        "selected_link_count": len(plan["record_index"]),
        "sources": [
            [s["scene_id"], s["manifest_sha256"], [int(k["truth_row"]) for k in s["links"]]]
            for s in selected
        ],
    }
    return selected, plan


def _indices(scene, field):
    values = [k[field] for k in scene["links"]]
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0 for v in values):
        raise ValueError(f"invalid projection index: {field}")
    return np.asarray(values, dtype=np.int64)


def _project_scene(folder, root, scene, t, old):
    name = scene["scene_id"]
    rows = _indices(scene, "truth_row")
    local = _indices(scene, "local_link_index")
    gids = _indices(scene, "global_link_id")
    cfr = t["channel/cfr"]
    if (
        not len(rows)
        or len(set(rows)) != len(rows)
        or len(set(local)) != len(local)
        or len(set(gids - local)) != 1
        or np.any(gids < local)
        or max(rows) >= cfr.shape[1]
        or max(local) >= len(old["link_id"])
    ):
        raise ValueError(f"invalid projection rows: {name}")
    if (
        old["scene_id"].asstr()[()] != name
        or not np.all(t["links/scene_id"].asstr()[:] == name)
        or t["links/direction"].asstr()[()] != "uplink"
        or old["link/phy_link_direction"].asstr()[()] != "uplink"
        or not np.array_equal(old["link_id"][:][local], local)
        or not t["quality/nonzero"][0][rows].all()
    ):
        raise ValueError(f"wrong scene, direction or invalid link: {name}")
    freq = 3_488_495_000 + np.arange(768) * 30_000
    if (
        cfr.shape != (1, len(t["links/link_id"]), 16, 2, 768)
        or cfr.dtype != np.complex64
        or t["axes/carrier_hz"][()] != 3.5e9
        or t["axes/bandwidth_hz"][()] != 23.04e6
        or not np.array_equal(t["axes/frequencies_hz"][:], freq)
        or not np.array_equal(old["frequency/frequencies_hz"][:], freq)
    ):
        raise ValueError(f"wrong projection channel axes: {name}")

    for axis, role, shape in (("tx", "ue", [1, 2]), ("rx", "bs", [4, 4])):
        ids = _indices(scene, role + "_id")
        dev = "devices/" + axis + "_"
        if (
            not np.array_equal(t["links/" + axis + "_id"][:][rows], ids)
            or not np.array_equal(old[role + "_id"][:][local], ids)
            or not np.array_equal(t[dev + "array_shape"][:], shape)
            or not np.array_equal(t[dev + "spacing_lambda"][:], [0.5, 0.5])
            or t[dev + "polarization"].asstr()[()] != "V"
            or t[dev + "pattern"].asstr()[()] != "iso"
        ):
            raise ValueError(f"wrong {role} identity or array: {name}")
        positions = t[dev + "positions_m"][:][rows].astype(np.float32)
        if (
            not np.array_equal(old[axis + "_pos"][:][local], positions)
            or axis == "tx"
            and not np.array_equal(old["target_xy"][:][local], positions[:, :2])
        ):
            raise ValueError(f"wrong {role} coordinates: {name}")

    assets = folder / "assets" / name
    assets.mkdir(parents=True)
    for filename, field in (
        ("floorplan_1p60.png", "floorplan/image_png"),
        ("meta.json", "floorplan/meta_json"),
        ("label_panel_0p5.json", "assets/label_json"),
    ):
        content = (root / "assets" / name / filename).read_bytes()
        if old[field + "/bytes"][:].tobytes() != content:
            raise ValueError(f"asset identity mismatch: {name}/{filename}")
        (assets / filename).write_bytes(content)
    with h5py.File(folder / "scenes" / f"{name}.h5", "x") as out:
        out["target_xy"] = old["target_xy"][:][local]
        out["rx_pos"] = old["rx_pos"][:][local]
        dest = out.create_dataset("cfr", (len(rows), *cfr.shape[2:]), dtype=cfr.dtype)
        for index, row in enumerate(rows):
            dest[index] = cfr[0, row]


def make_projection(destination: Path, root: Path, scenes: list[dict]) -> None:
    """Project pinned truth once in the producer environment, before timing."""
    from sionna_measurement_sim.io.h5_access import open_h5_read
    from sionna_measurement_sim.io.stage_store import open_truth, publication, write_record

    names = {s["scene_id"] for s in scenes}
    if (
        not names
        or len(names) != len(scenes)
        or any(not name or Path(name).name != name or name == ".." for name in names)
    ):
        raise ValueError("missing, unsafe or duplicate projection scene")
    requested = [k["global_link_id"] for s in scenes for k in s["links"]]
    if len(requested) != len(set(requested)):
        raise ValueError("duplicate global link")
    membership = {}
    with (root / _SPLITS).open() as source:
        for line in source:
            rec = json.loads(line)
            name = rec["scene_id"]
            if name in names:
                if name in membership or rec["h5_path"] != f"scenes/{name}.h5":
                    raise ValueError("ambiguous historical scene")
                membership[name] = rec["split"]
    with publication(destination) as folder:
        (folder / "scenes").mkdir()
        (folder / _SPLITS).parent.mkdir(parents=True)
        records = []
        for scene in scenes:
            name, split = scene["scene_id"], scene["split"]
            if split not in {"train", "val"} or membership.get(name) != split:
                raise ValueError(f"wrong historical split: {name}")
            ref = open_truth(Path(scene["truth_dir"]))
            if ref.manifest_sha256 != scene["manifest_sha256"]:
                raise ValueError(f"wrong truth pin: {name}")
            path = f"scenes/{name}.h5"
            with open_h5_read(ref.directory / "truth.h5") as t, open_h5_read(root / path) as old:
                _project_scene(folder, root, scene, t, old)
            records.append({"scene_id": name, "split": split, "h5_path": path})
        (folder / _SPLITS).write_text("".join(json.dumps(r) + "\n" for r in records))
        for split in {s["split"] for s in scenes}:
            _, plan = _plan(scenes, split)
            write_record(folder / f"{split}.json", plan)


class ProjectedReader:
    """Single-process, uncached VRL row reader. Indices are split-local plan positions."""

    def __init__(self, destination: Path, vrl: Path, scenes: list[dict], split: str):
        self._root, self._vrl, self._split = destination, vrl, split
        self._scenes, self._plan = _plan(scenes, split)
        self._dataset = None

    def __len__(self):
        return len(self._plan["record_index"])

    def __enter__(self):
        from . import visionradioloc as pilot

        if self._dataset is not None:
            raise RuntimeError("projection reader already open")
        path = self._root / f"{self._split}.json"
        if json.loads(path.read_bytes()) != self._plan:
            raise ValueError("projection plan changed")
        links, _ = pilot._consumer(self._vrl)
        self._collate = links.cfr_link_collate_fn
        dataset = links.CfrLinkDataset(
            scene_dataset_root=self._root,
            split=self._split,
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
        try:
            if len(dataset) != len(self) or len(dataset.records) != len(self._scenes):
                raise ValueError("projection length changed")
            for record, scene in zip(dataset.records, self._scenes, strict=True):
                name = scene["scene_id"]
                if (
                    record.scene_key != name
                    or record.split != self._split
                    or record.h5_layout != "scene_h5_link"
                    or record.result_files != (self._root / "scenes" / f"{name}.h5",)
                    or record.image_file != self._root / "assets" / name / "floorplan_1p60.png"
                ):
                    raise ValueError("projection scene identity mismatch")
        except BaseException:
            dataset.close()
            raise
        self._dataset = dataset
        return self

    def __exit__(self, *exc):
        self._dataset.close()
        self._dataset = None

    def get(self, indices: list[int]) -> dict[str, torch.Tensor]:
        from .vision_step import _FIELDS

        if self._dataset is None:
            raise RuntimeError("projection reader closed")
        if not len(indices) or any(
            isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(self)
            for i in indices
        ):
            raise IndexError("invalid projection index")
        batch = self._collate([self._dataset[int(i)] for i in indices])
        names = [self._scenes[self._plan["record_index"][i]]["scene_id"] for i in indices]
        if batch["scene_key"] != names:
            raise ValueError("projection scene order mismatch")
        for field, key in _IDS.items():
            if batch[field].tolist() != [self._plan[key][i] for i in indices]:
                raise ValueError(f"projection identity mismatch: {field}")
        return {key: batch[key] for key in _FIELDS}
