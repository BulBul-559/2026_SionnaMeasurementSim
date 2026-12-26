"""Exercise a real pinned training index without RT, archived CFR, or a GPU."""

import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_vision_projection import _scene

from sionna_measurement_sim.benchmark import visionradioloc
from sionna_measurement_sim.benchmark.vision_native_reader import NativeReader
from sionna_measurement_sim.benchmark.vision_projection import ProjectedReader, make_projection
from sionna_measurement_sim.benchmark.vision_step import _FIELDS
from sionna_measurement_sim.io.stage_store import checksum, open_truth, write_record
from sionna_measurement_sim.training.stage_view import build_index


def _cohort(tmp_path, split="train"):
    row = _scene(tmp_path, split=split)
    plan = tmp_path / "plan.json"
    write_record(plan, {"scenes": [{k: v for k, v in row.items() if k != "links"}]})
    pin = build_index(plan, [], tmp_path / "index", mode="truth")
    row["truth_id"] = open_truth(Path(row["truth_dir"])).truth_id
    row["assets"] = {
        file: checksum(tmp_path / "old/assets/example" / file)
        for file in ("meta.json", "floorplan_1p60.png")
    }
    row["links"][0].update(view_position=1, target_xy=[1, 3], bs=[1, 2, 2.4])
    row["links"][1].update(view_position=0, target_xy=[1, 1], bs=[2, 2, 2.4])
    return {"index_sha256": pin, "scenes": [row]}


def _consumer(monkeypatch):
    # Assert that the CSI path sees exactly the requested physical rows.
    seen = []

    def features(x, *, eps):
        assert eps == 1e-12 and x.dtype == np.complex64
        seen.append(x.copy())
        return torch.from_numpy(np.stack((x.real, x.imag), axis=1).reshape(-1, 2, 32, 768))

    csi = SimpleNamespace(
        cfr_batch_to_energy_norm_complex=features,
        cfr_batch_power_db=lambda x, eps: torch.from_numpy(np.abs(x[:, 0, 0, 0])),
    )
    monkeypatch.setattr(visionradioloc, "_consumer", lambda _: (None, csi))
    return seen


def test_repeat_sparse_truth_position_and_separate_labels(tmp_path, monkeypatch):
    cohort = _cohort(tmp_path, "val")
    links = cohort["scenes"][0]["links"]
    links.pop()  # compact plan position 0 maps to index row 1
    seen = _consumer(monkeypatch)
    with NativeReader(tmp_path, cohort, tmp_path / "old", tmp_path, "val") as reader:
        assert len(reader) == 1
        batch = reader.get([0, 0])
        assert set(batch) == set(_FIELDS)
        assert batch["target_xy_m"].tolist() == [[1, 3], [1, 3]]
        assert batch["bs_xy_m"].tolist() == [[1, 2], [1, 2]]
        assert seen[0].shape == (2, 16, 2, 768) and (seen[0] == 2j).all()
        for indices in ([], [-1], [1], [True]):
            with pytest.raises(IndexError):
                reader.get(indices)
    with pytest.raises(RuntimeError, match="closed"):
        reader.get([0])
    links[0]["target_xy"] = [2, 4]
    with NativeReader(tmp_path, cohort, tmp_path / "old", tmp_path, "val") as reader:
        changed = reader.get([0, 0])
        assert torch.equal(batch["csi_input"], changed["csi_input"])
        assert not torch.equal(batch["target_xy_m"], changed["target_xy_m"])


@pytest.mark.parametrize(
    "bad", ["index", "position", "scene_pin", "ue", "floorplan_1p60.png", "meta.json"]
)
def test_reject_before_reading_samples(tmp_path, bad):
    cohort = _cohort(tmp_path)
    scene = cohort["scenes"][0]
    if bad == "index":
        cohort["index_sha256"] = "a" * 64
    elif bad == "position":
        scene["links"][0]["view_position"] = 0
        scene["links"][1]["view_position"] = 1
    elif bad == "scene_pin":
        scene["manifest_sha256"] = "b" * 64
    elif bad == "ue":
        scene["links"][0]["ue_id"] += 1
    else:
        scene["assets"][bad] = "c" * 64
    with (
        pytest.raises(ValueError),
        NativeReader(tmp_path, cohort, tmp_path / "old", tmp_path, "train"),
    ):
        pass


def test_reject_masks_grid_and_observation_targets(tmp_path, monkeypatch):
    seen = _consumer(monkeypatch)
    with NativeReader(tmp_path, _cohort(tmp_path), tmp_path / "old", tmp_path, "train") as reader:
        batch = reader._view.read([1, 0])
        for change in (
            dict(valid=np.zeros_like(batch.valid)),
            dict(target=batch.cfr),
            dict(frequencies_hz=batch.frequencies_hz + 15000),
            dict(regions={}),
        ):
            monkeypatch.setattr(reader._view, "read", lambda _, c=change: replace(batch, **c))
            with pytest.raises(ValueError, match="truth-only"):
                reader.get([0, 1])
    assert not seen


@pytest.mark.skipif("VRL_TEST_CHECKOUT" not in os.environ, reason="optional VRL checkout")
def test_native_equals_real_projected_reader(tmp_path):
    cohort = _cohort(tmp_path)
    vrl = Path(os.environ["VRL_TEST_CHECKOUT"])
    projection = tmp_path / "projection"
    root = tmp_path / "old"
    make_projection(projection, root, cohort["scenes"])
    with (
        NativeReader(tmp_path, cohort, root, vrl, "train") as native,
        ProjectedReader(projection, vrl, cohort["scenes"], "train") as baseline,
    ):
        for order in ([0, 1, 0], [1, 0], [0]):
            a, b = native.get(order), baseline.get(order)
            for field in _FIELDS:
                torch.testing.assert_close(a[field], b[field], atol=1e-6, rtol=1e-6)
