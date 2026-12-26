"""Analytic V3 truth, independent coordinates and no historical channel payload."""

import json
import os
from pathlib import Path

import h5py
import numpy as np
import pytest
from PIL import Image
from test_stage_contract import fixture

from sionna_measurement_sim.benchmark.vision_projection import (
    _SPLITS,
    ProjectedReader,
    make_projection,
)
from sionna_measurement_sim.benchmark.vision_step import _FIELDS
from sionna_measurement_sim.io.stage_store import publish_truth


def _scene(tmp_path, name="example", split="train", offset=100):
    root = tmp_path / "old"
    assets = root / "assets" / name
    assets.mkdir(parents=True)
    Image.new("L", (83, 45), color=127).save(assets / "floorplan_1p60.png")
    (assets / "meta.json").write_text('{"grid_shape":[45,83],"resolution_m_per_pixel":0.1}')
    (assets / "label_panel_0p5.json").write_text("{}")
    path = f"scenes/{name}.h5"
    (root / "scenes").mkdir(exist_ok=True)
    (root / _SPLITS).parent.mkdir(parents=True, exist_ok=True)
    with (root / _SPLITS).open("a") as fp:
        fp.write(json.dumps(dict(scene_id=name, split=split, h5_path=path)) + "\n")
    with h5py.File(root / path, "x") as h:
        h["scene_id"] = name
        h["link/phy_link_direction"] = "uplink"
        h["frequency/frequencies_hz"] = 3_488_495_000 + np.arange(768) * 30_000
        h["link_id"] = np.arange(4)
        h["bs_id"] = [0, 1, 0, 1]
        h["ue_id"] = [0, 0, 1, 1]
        h["tx_pos"] = np.repeat([[1, 1, 1.6], [1, 3, 1.6]], 2, axis=0).astype("f4")
        h["target_xy"] = h["tx_pos"][:, :2]
        h["rx_pos"] = np.tile([[1, 2, 2.4], [2, 2, 2.4]], (2, 1)).astype("f4")
        for file, key in (
            ("floorplan_1p60.png", "floorplan/image_png"),
            ("meta.json", "floorplan/meta_json"),
            ("label_panel_0p5.json", "assets/label_json"),
        ):
            h[key + "/bytes"] = np.frombuffer((assets / file).read_bytes(), np.uint8)
    data = fixture(legacy=True)
    f = data.fields
    f["links/scene_id"] = np.repeat(name, 2)
    f["links/tx_id"] = np.array([0, 1])
    f["links/rx_id"] = np.array([1, 0])
    f["links/link_id"] = (f["links/tx_id"] << 32) | f["links/rx_id"]
    f["axes/frequencies_hz"] = 3_488_495_000 + np.arange(768) * 30_000
    f["axes/bandwidth_hz"] = 23.04e6
    f["devices/tx_array_shape"], f["devices/rx_array_shape"] = [1, 2], [4, 4]
    f["devices/tx_positions_m"] = np.array([[1, 1, 1.6], [1, 3, 1.6]])
    f["devices/rx_positions_m"] = np.array([[2, 2, 2.4], [1, 2, 2.4]])
    cfr = f["channel/cfr"] = np.ones((1, 2, 16, 2, 768), dtype="c8")
    cfr[0, 1] = 2j
    f["quality/nonzero"] = np.ones((1, 2), bool)
    f["quality/mean_cfr_power_db"] = np.array([[0, 20 * np.log10(2)]])
    ref = publish_truth(tmp_path / name, data)
    return dict(
        scene_id=name,
        split=split,
        truth_dir=str(ref.directory),
        manifest_sha256=ref.manifest_sha256,
        links=[
            dict(truth_row=1, local_link_index=2, ue_id=1, bs_id=0, global_link_id=offset + 2),
            dict(truth_row=0, local_link_index=1, ue_id=0, bs_id=1, global_link_id=offset + 1),
        ],
    )


def test_reordered_cfr_and_two_distinct_row_numbers(tmp_path):
    scene = _scene(tmp_path)
    output = tmp_path / "projection"
    make_projection(output, tmp_path / "old", [scene])
    with h5py.File(output / "scenes/example.h5") as h:
        assert set(h) == {"cfr", "target_xy", "rx_pos"}
        assert (h["cfr"][0] == 2j).all() and (h["cfr"][1] == 1).all()
        np.testing.assert_array_equal(h["target_xy"][:], [[1, 3], [1, 1]])
    plan = json.loads((output / "train.json").read_bytes())
    assert plan["local_link_index"] == [0, 1] and plan["source_local_link_index"] == [2, 1]
    with pytest.raises(FileExistsError):
        make_projection(output, tmp_path / "old", [scene])
    scene["links"].reverse()
    with (
        pytest.raises(ValueError, match="plan changed"),
        ProjectedReader(output, tmp_path, [scene], "train"),
    ):
        pass


@pytest.mark.parametrize(
    "bad", ["split", "manifest", "position", "freq", "row", "id", "global", "asset"]
)
def test_wrong_source_leaves_no_projection(tmp_path, bad):
    scene = _scene(tmp_path)
    output = tmp_path / "projection"
    link = scene["links"][0]
    with h5py.File(tmp_path / "old/scenes/example.h5", "r+") as h:
        if bad == "split":
            scene["split"] = "val"
        elif bad == "manifest":
            scene["manifest_sha256"] = "0" * 64
        elif bad == "position":
            h["rx_pos"][2, 1] += 1
        elif bad == "freq":
            h["frequency/frequencies_hz"][7] += 15000
        elif bad == "row":
            link["truth_row"] = -1
        elif bad == "id":
            link["bs_id"] = 1
        elif bad == "global":
            link["global_link_id"] += 1
        elif bad == "asset":
            h["floorplan/image_png/bytes"][0] = 0
    with pytest.raises(ValueError):
        make_projection(output, tmp_path / "old", [scene])
    assert not output.exists()


@pytest.mark.skipif("VRL_TEST_CHECKOUT" not in os.environ, reason="optional VRL checkout")
def test_real_projected_reader(tmp_path):
    scenes = [
        _scene(tmp_path),
        _scene(tmp_path, "reserve", "val", 200),
        _scene(tmp_path, "second", "train", 300),
    ]
    output = tmp_path / "projection"
    make_projection(output, tmp_path / "old", scenes)
    for split, order in [("train", [3, 0, 3]), ("val", [1, 0, 1])]:
        with ProjectedReader(
            output, Path(os.environ["VRL_TEST_CHECKOUT"]), scenes, split
        ) as reader:
            batch = reader.get(order)
            assert set(batch) == set(_FIELDS)
            assert batch["target_xy_m"].tolist() == [[1, 1], [1, 3], [1, 1]]
            assert batch["bs_xy_m"].tolist() == [[2, 2], [1, 2], [2, 2]]
            assert batch["csi_input"].shape == (3, 2, 32, 768)
            np.testing.assert_allclose(batch["csi_power_db"], [0, 20 * np.log10(2), 0], atol=1e-5)
            with pytest.raises(IndexError):
                reader.get([-1])
            reader._dataset.index.global_link_id[0] += 1
            with pytest.raises(ValueError, match="global_link_id"):
                reader.get([0])
        with pytest.raises(RuntimeError, match="closed"):
            reader.get([0])
