"""Synthetic-only tests. VRL_TEST_CHECKOUT enables the real external consumer."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from sionna_measurement_sim.benchmark import visionradioloc as pilot
from sionna_measurement_sim.io import envmimo_reference as reference


def _fixture(root):
    folder = root / "splits" / pilot._SPLIT
    folder.mkdir(parents=True)
    (folder / "train_scenes.txt").write_text("\n".join(pilot._SCENES) + "\n")
    (root / "scenes").mkdir()
    rows = []
    n = 34
    for j, s in enumerate(pilot._SCENES):
        path = f"scenes/{s}.h5"
        rows.append({
            "scene_id": s, "split": "train", "h5_path": path, "num_links": n,
            "global_start": n * j, "legacy_global_start": n * j + 1920, "label_file": "unused",
        })
        asset = root / "assets" / s
        asset.mkdir(parents=True)
        dims = [31 + j, 17 + j]
        img = np.arange(np.prod(dims)).reshape(dims).astype(np.uint8)
        Image.fromarray(img).save(asset / "floorplan_1p60.png")
        meta = {"resolution_m_per_pixel": 0.03, "grid_shape": dims}
        (asset / "meta.json").write_text(json.dumps(meta))
        with h5py.File(root / path, "w") as h:
            ids = np.arange(n)
            h["scene_id"] = s
            h["link_id"] = ids
            h["ue_id"] = ids + j * 13
            h["bs_id"] = ids % 3
            h["rx_pos"] = np.column_stack((ids / 7, ids / 9, ids)).astype("f4")
            h["target_xy"] = np.column_stack((ids / 5, ids)).astype("f4")
            h["valid_mask"] = ids > 0
            h["csi_power_db"] = np.where(ids == 1, -118, -117).astype("f4")
            # Deliberately weaker than the stored power; no second selection allowed.
            h["cfr"] = ((ids[:, None, None, None] + 1j * j)
                        * np.ones((1, 2, 1, 4)) * 1e-9).astype("c8")
    # The VRL record order need not be the order of train_scenes.txt.
    (folder / "scene_split.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in reversed(rows))
    )
    return rows


def _sample(tmp_path, monkeypatch):
    root = tmp_path / "root"
    rows = _fixture(root)
    calls = []

    def verify(directory, root, factory, pin, *, full):
        assert pin == "external pin" and not full
        calls.append("pin")
        return {}, list(reversed(rows))

    def check(root, row):
        calls.append(row["scene_id"])

    monkeypatch.setattr(reference, "verify_reference", verify)
    monkeypatch.setattr(reference, "check_scene", check)
    with ExitStack() as stack:
        scenes = {
            r["scene_id"]: stack.enter_context(h5py.File(root / r["h5_path"], "r"))
            for r in rows
        }
        plan = pilot.freeze_batches(scenes, rows_per_scene=32, seed=4115, batch_size=16)
        digest = hashlib.sha256()
        for batch in plan:
            for field in pilot._FIELDS:
                data = np.stack([scenes[s][field][i] for s, i in batch])
                digest.update(data.tobytes())
    monkeypatch.setattr(pilot, "_PLAN", pilot._digest(plan))
    monkeypatch.setattr(pilot, "_PAYLOAD", digest.hexdigest())
    for name in ("ref", "vrl", "factory"):
        (tmp_path / name).mkdir()
    args = {
        "root": root, "reference": tmp_path / "ref", "vrl": tmp_path / "vrl",
        "factory": tmp_path / "factory", "pin": "external pin", "timing": True,
        "output": tmp_path / "new" / "report.json",
    }
    return args, calls, rows


def _mock_links(root, rows, corrupt):
    records = [
        SimpleNamespace(
            scene_key=row["scene_id"], split="train", h5_layout="scene_h5_link",
            result_files=(root / row["h5_path"],),
            image_file=root / "assets" / row["scene_id"] / "floorplan_1p60.png",
        ) for row in reversed(rows)
    ]

    class Dataset:
        def __init__(self, *, link_index_path, **kwargs):
            self.plan = json.loads(link_index_path.read_bytes())
            self.index = self.plan["local_link_index"]
            self.records = records
            assert kwargs["cache_root"] is None and kwargs["include_image"]
            assert kwargs["include_csi_input"] and kwargs["include_csi_power"]

        def close(self):
            pass

        def __len__(self):
            return len(self.index)

        def __getitem__(self, pos):
            p = self.plan
            j = p["record_index"][pos]
            s = self.records[j].scene_key
            path = self.records[j].result_files[0]
            i = self.index[pos]
            with h5py.File(path, "r") as h:
                cfr = torch.from_numpy(h["cfr"][i])
                bs = torch.from_numpy(h["rx_pos"][i, :2])
                xy = torch.from_numpy(h["target_xy"][i])
            with Image.open(self.records[j].image_file) as img:
                a = torch.from_numpy(np.array(img, dtype="f4")) / 255
            h, w = a.shape
            pix = bs / 0.03
            pix[1] = h - pix[1]
            data = {
                "global_link_id": p["global_link_id"][pos],
                "local_link_index": i, "record_index": j, "orig_size": torch.tensor([h, w]),
                "global_tx_index": p["ue_id"][pos], "global_rx_index": p["bs_id"][pos],
                "local_tx_index": p["ue_id"][pos], "local_rx_index": p["bs_id"][pos],
                "target_xy_m": xy, "bs_xy_m": bs, "bs_xy_px": pix, "meter_per_pixel": 0.03,
                "csi_input": _features(cfr[None], eps=1e-12)[0],
                "csi_power_db": _power(cfr[None], eps=1e-12)[0],
                "image": torch.zeros((1, 64, 32)),
                "valid_pixel_mask": torch.zeros((1, 64, 32), dtype=torch.bool),
            }
            data["image"][0, :h, :w] = a
            data["valid_pixel_mask"][0, :h, :w] = True
            data = {k: torch.as_tensor(v) for k, v in data.items()}
            if corrupt and pos == 0:
                data[corrupt] = data[corrupt].clone()
                data[corrupt].view(-1)[-1] = 1 if corrupt == "valid_pixel_mask" else 12345
            return {"scene_key": s, "h5_path": str(path), **data}

    def build(path, **kwargs):
        for record in records:
            s = record.scene_key
            h5 = path / "scenes" / f"{s}.h5"
            png = path / "assets" / s / "floorplan_1p60.png"
            assert h5.samefile(record.result_files[0]) and png.samefile(record.image_file)
            record.result_files = (h5,)
            record.image_file = png
        return records

    return SimpleNamespace(
        build_scene_dataset_records=build,
        CfrLinkDataset=Dataset, TensorLinkIndex=list,
        cfr_link_collate_fn=torch.utils.data.default_collate,
    )


def _power(raw, eps):
    cfr = torch.as_tensor(raw)
    return 10 * torch.log10(cfr.abs().square().mean(dim=(1, 2, 3)) + eps)


def _features(raw, eps):
    cfr = torch.as_tensor(raw).flatten(1, 2)
    value = cfr / (cfr.abs().square().mean(dim=(1, 2), keepdim=True) + eps).sqrt()
    return torch.stack([value.real, value.imag], dim=1)


def _install(monkeypatch, args, rows, corrupt=None):
    links = _mock_links(args["root"], rows, corrupt)
    csi = SimpleNamespace(cfr_batch_to_energy_norm_complex=_features, cfr_batch_power_db=_power)
    monkeypatch.setattr(pilot, "_consumer", lambda _: (links, csi))
    monkeypatch.setattr(pilot, "_source", lambda _: {"loaded_source_sha256": "mock"})


def _success(args, calls):
    result = pilot.run(**args)
    assert calls == ["pin", *pilot._SCENES]
    assert result["unique"] == 128 and result["batches"] == 8
    assert len(result["timing"]["next_ms"]) == 8
    assert result["global_start"] != result["legacy_global_start"]
    assert result["max_abs_consumer_vs_stored_power_db"] > 1
    assert result["returned_plan_sha256"] == result["plan_sha256"] == pilot._PLAN
    assert result["source_payload_sha256"] == pilot._PAYLOAD
    assert result["record_index"][pilot._SCENES[0]] == 3
    assert not any(result["max_abs_error"].values())
    out = args["output"]
    assert json.loads(out.read_text())["unique"] == 128
    assert list(out.parent.iterdir()) == [out]
    with pytest.raises(FileExistsError):
        pilot.run(**args)


def test_frozen_json_ids_image_power_and_collate(tmp_path, monkeypatch):
    args, calls, rows = _sample(tmp_path, monkeypatch)
    _install(monkeypatch, args, rows)
    _success(args, calls)


@pytest.mark.skipif("VRL_TEST_CHECKOUT" not in os.environ, reason="optional external checkout")
def test_real_consumer_on_generated_h5_only(tmp_path, monkeypatch):
    args, calls, _ = _sample(tmp_path, monkeypatch)
    args["vrl"] = Path(os.environ["VRL_TEST_CHECKOUT"])
    _success(args, calls)


@pytest.mark.parametrize("field", [
    "global_link_id", "local_link_index", "global_tx_index", "bs_xy_m", "bs_xy_px",
    "target_xy_m", "image", "valid_pixel_mask", "csi_input", "csi_power_db",
])
def test_consumer_mismatch_never_publishes(tmp_path, monkeypatch, field):
    args, _, rows = _sample(tmp_path, monkeypatch)
    _install(monkeypatch, args, rows, field)
    with pytest.raises(ValueError, match=field):
        pilot.run(**args)
    assert not list(args["output"].parent.iterdir())


@pytest.mark.parametrize("field", ["_PLAN", "_PAYLOAD"])
def test_changed_order_or_source_rejected(tmp_path, monkeypatch, field):
    args, _, rows = _sample(tmp_path, monkeypatch)
    _install(monkeypatch, args, rows)
    monkeypatch.setattr(pilot, field, "changed")
    with pytest.raises(ValueError, match="order"):
        pilot.run(**args)
    assert not args["output"].exists()


@pytest.mark.parametrize("field", ["root", "vrl", "factory", "reference"])
def test_output_must_not_resolve_inside_any_input(tmp_path, monkeypatch, field):
    args, calls, _ = _sample(tmp_path, monkeypatch)
    alias = tmp_path / "alias"
    alias.symlink_to(args[field], target_is_directory=True)
    args["output"] = alias / "nested" / "bad.json"
    with pytest.raises(ValueError, match="outside"):
        pilot.run(**args)
    assert not calls and not args["output"].parent.exists()


def _boundary_sample(tmp_path, monkeypatch):
    args, calls, rows = _sample(tmp_path, monkeypatch)
    args["boundary"] = True
    # Unselected scenes deliberately have no files. Validation/test scenes straddle
    # the actual transition, and there is one further train scene on each side.
    for i, row in enumerate(rows):
        row["global_start"] = 34 * (i + (1 if i < 2 else 3))
        row["legacy_global_start"] = row["global_start"] + (0 if i < 2 else 1920)
    for i, split in [(7, "train"), (3, "val"), (0, "train"), (4, "test")]:
        rows.append({
            "scene_id": f"other_{i}", "num_links": 34, "split": split,
            "global_start": 34 * i, "legacy_global_start": 34 * i + (0 if i < 4 else 1920),
            "h5_path": f"scenes/other_{i}.h5",
        })
    folder = args["root"] / "splits" / pilot._SPLIT
    (folder / "train_scenes.txt").write_text(
        "other_0\n" + "\n".join(reversed(pilot._SCENES)) + "\nother_7\n"
    )
    (folder / "scene_split.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in reversed(rows))
    )
    monkeypatch.setattr(pilot, "_PLAN", "original pilot only")
    monkeypatch.setattr(pilot, "_PAYLOAD", "original pilot only")
    return args, calls, rows


@pytest.mark.parametrize("external", [False, True])
def test_boundary_view_matches_collated_current_ids(tmp_path, monkeypatch, external):
    args, calls, rows = _boundary_sample(tmp_path, monkeypatch)
    if external:
        if "VRL_TEST_CHECKOUT" not in os.environ:
            pytest.skip("optional external checkout")
        args["vrl"] = Path(os.environ["VRL_TEST_CHECKOUT"])
    else:
        _install(monkeypatch, args, rows[:4])
    original = args["root"] / "splits" / pilot._SPLIT / "scene_split.jsonl"
    data = original.read_bytes()
    result = pilot.run(**args)
    assert calls == ["pin", *pilot._SCENES]
    assert result["mode"] == "boundary" and result["unique"] == 128
    assert result["scenes"] == list(pilot._SCENES)
    assert result["returned_global_link_id_sha256"] == result["global_link_id_sha256"]
    assert result["legacy_global_link_id_sha256"] != result["global_link_id_sha256"]
    assert result["legacy_minus_current_counts"] == {"0": 64, "1920": 64}
    assert result["last_unshifted_sample"]["global_link_id"] == 34 * 2 + 33
    assert result["first_shifted_sample"]["global_link_id"] == 34 * 5 + 2
    assert result["first_shifted_sample"]["legacy_global_link_id"] == 34 * 5 + 2 + 1920
    assert result["returned_plan_sha256"] == result["plan_sha256"] != pilot._PLAN
    assert result["source_payload_sha256"] != pilot._PAYLOAD
    assert original.read_bytes() == data
    assert result["scene_split_view_sha256"] == pilot._sha(
        b"".join(data.splitlines(keepends=True)[-4:])
    )
    assert list(args["output"].parent.iterdir()) == [args["output"]]


def test_boundary_rejects_relaying_legacy_id(tmp_path, monkeypatch):
    args, _, rows = _boundary_sample(tmp_path, monkeypatch)
    _install(monkeypatch, args, rows[:4])
    original = pilot._plan

    def wrong_plan(batches, selected, sources, slots):
        plan = original(batches, selected, sources, slots)
        plan["global_link_id"] = [
            selected[s]["legacy_global_start"] + i for batch in batches for s, i in batch
        ]
        return plan

    monkeypatch.setattr(pilot, "_plan", wrong_plan)
    with pytest.raises(ValueError, match="global_link_id"):
        pilot.run(**args)
    assert not list(args["output"].parent.iterdir())


@pytest.mark.parametrize("reason", ["gap", "reversal", "unknown", "coverage"])
def test_invalid_id_transition(tmp_path, monkeypatch, reason):
    _, _, rows = _boundary_sample(tmp_path, monkeypatch)
    if reason == "gap":
        rows[2]["global_start"] += 1
    elif reason == "reversal":
        rows[3]["legacy_global_start"] = rows[3]["global_start"]
    elif reason == "unknown":
        rows[0]["legacy_global_start"] += 1
    else:
        rows[0]["split"] = rows[1]["split"] = "test"
    with pytest.raises(ValueError, match="boundary"):
        pilot._boundary_names(rows)


@pytest.mark.parametrize("problem", ["duplicate", "replaced", "missing"])
def test_boundary_rejects_split_substitution(tmp_path, monkeypatch, problem):
    args, _, rows = _boundary_sample(tmp_path, monkeypatch)
    _install(monkeypatch, args, rows[:4])
    split = args["root"] / "splits" / pilot._SPLIT / "scene_split.jsonl"
    lines = split.read_text().splitlines()
    if problem == "duplicate":
        lines.append(lines[-1])
    elif problem == "replaced":
        lines[-1] = json.dumps(json.loads(lines[-1]) | {"h5_path": "other.h5"})
    else:
        lines.pop()
    split.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="split record"):
        pilot.run(**args)
    assert not list(args["output"].parent.iterdir())
