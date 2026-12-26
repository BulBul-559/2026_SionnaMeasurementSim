"""The optional integration case runs the actual VRL model with generated data only."""

import json
import os
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from sionna_measurement_sim.benchmark import vision_step as step
from sionna_measurement_sim.benchmark import visionradioloc as pilot
from sionna_measurement_sim.io import envmimo_reference as ref


@pytest.mark.parametrize("fault", ["name", "shape", "dtype", "nan", "value", "both_nan"])
def test_comparison_rejects_invalid_gradient(fault):
    a = {"csi": torch.ones(3)}
    b = {"csi": torch.ones(3)}
    if fault == "name":
        b["other"] = b.pop("csi")
    elif fault == "shape":
        b["csi"] = b["csi"][None]
    elif fault == "dtype":
        b["csi"] = b["csi"].double()
    elif fault == "value":
        b["csi"][1] = 5
    else:
        b["csi"][0] = torch.nan
        if fault == "both_nan":
            a["csi"][0] = torch.nan
    with pytest.raises(ValueError):
        step._compare(a, b)


def test_close_gradients_but_strict_initialization():
    a = {"csi": torch.ones(3)}
    b = {"csi": a["csi"] + 1e-6}
    result = step._compare(a, b)
    assert 0 < result["max_abs"] < 2e-6
    assert result["vrl_sha256"] != result["merged_sha256"]
    with pytest.raises(ValueError, match="csi"):
        step._compare(a, b, exact=True)


def test_image_budget(tmp_path):
    folder = tmp_path / "assets" / "s"
    folder.mkdir(parents=True)
    Image.new("L", (step._LIMIT + 1, 3)).save(folder / "floorplan_1p60.png")
    with pytest.raises(ValueError, match="pixel budget"):
        step._size_guard(tmp_path, ["s"])


def _synthetic(folder, monkeypatch):
    root = folder / "dataset"
    split = root / "splits" / pilot._SPLIT
    split.mkdir(parents=True)
    (split / "train_scenes.txt").write_text("\n".join(pilot._SCENES))
    (root / "scenes").mkdir()
    rows = []
    rng = np.random.default_rng(7)
    for j, scene in enumerate(pilot._SCENES):
        asset = root / "assets" / scene
        asset.mkdir(parents=True)
        dims = [96 + j * 7, 97 + j * 3]
        Image.fromarray(rng.integers(256, size=dims, dtype=np.uint8)).save(
            asset / "floorplan_1p60.png"
        )
        meta = {"grid_shape": dims, "resolution_m_per_pixel": 0.03}
        (asset / "meta.json").write_text(json.dumps(meta))
        path = f"scenes/{scene}.h5"
        rows.append({"scene_id": scene, "split": "train", "h5_path": path,
                     "global_start": 32 * j, "label_file": "unused"})
        with h5py.File(root / path, "w") as h:
            ids = np.arange(32)
            h["link_id"] = ids
            h["ue_id"] = ids + 32
            h["bs_id"] = ids % 5
            h["valid_mask"] = ids >= 0
            h["csi_power_db"] = np.full(32, -85, dtype="f4")
            h["target_xy"] = rng.uniform(0.5, 2.5, (32, 2)).astype("f4")
            h["rx_pos"] = rng.uniform(0.2, 2.0, (32, 3)).astype("f4")
            h.create_dataset("cfr", (32, 16, 2, 768), dtype="c8", chunks=(1, 16, 2, 768))
    (split / "scene_split.jsonl").write_text("\n".join(json.dumps(r) for r in reversed(rows)))
    with ExitStack() as stack:
        scenes = {s: stack.enter_context(h5py.File(root / "scenes" / f"{s}.h5", "r+"))
                  for s in pilot._SCENES}
        batches = pilot.freeze_batches(scenes, rows_per_scene=32, batch_size=16, seed=4115)
        for s, i in batches[0][:2]:
            a = rng.normal(size=(16, 2, 768, 2)).astype("f4") * 1e-5
            scenes[s]["cfr"][i] = a.view("c8")[..., 0]
    monkeypatch.setattr(pilot, "_PLAN", pilot._digest(batches))
    monkeypatch.setattr(ref, "verify_reference", lambda *args, **kwargs: ({}, rows))
    monkeypatch.setattr(ref, "check_scene", lambda *args: None)
    return root, batches


@pytest.mark.skipif("VRL_TEST_CHECKOUT" not in os.environ, reason="optional external checkout")
def test_both_real_encoders_and_training_on_synthetic_h5(monkeypatch, tmp_path):
    with TemporaryDirectory(dir=tmp_path) as name:
        base = Path(name)
        root, batches = _synthetic(base, monkeypatch)
        output = base / "reports" / "result.json"
        result = step.run(root=root, reference=root, factory=root, pin="test",
                          vrl=Path(os.environ["VRL_TEST_CHECKOUT"]), output=output)
        assert result["pilot"]["keys"] == batches[0][:2]
        assert result["pilot"]["padded_shape"][0:2] == [2, 1]
        assert all(n >= 10 for n in result["valid_candidates"])
        assert all(n > 0 for n in result["updated_parameter_tensors"]["vrl"].values())
        assert result["losses"]["vrl"]["total"] > 0
        assert set(result["checks"]) == {"forward", "loss", "gradients", "after_sgd", "sgd_delta"}
        assert result["checks"]["gradients"]["compared"] > 20
        for part in result["checks"].values():
            assert part["max_abs"] == 0
        assert list(output.parent.iterdir()) == [output]
