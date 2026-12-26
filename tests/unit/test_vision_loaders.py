"""Only generated CFR, identities and images. Set VRL_TEST_CHECKOUT for the real reader."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
from PIL import Image

from sionna_measurement_sim.benchmark import visionradioloc as pilot
from sionna_measurement_sim.benchmark.vision_loaders import loaders
from sionna_measurement_sim.benchmark.vision_step import _FIELDS


def _fixture(root, monkeypatch):
    split = root / "splits" / pilot._SPLIT
    split.mkdir(parents=True)
    (split / "train_scenes.txt").write_text("\n".join(pilot._SCENES))
    (root / "scenes").mkdir()
    rows, arrays = {}, {}
    ids = np.arange(34, dtype=np.int64)
    for j, scene in enumerate(pilot._SCENES):
        folder = root / "assets" / scene
        folder.mkdir(parents=True)
        shape = [60 + j, 87 + j]
        Image.new("L", tuple(reversed(shape)), color=j + 51).save(folder / "floorplan_1p60.png")
        (folder / "meta.json").write_text(
            json.dumps({"grid_shape": shape, "resolution_m_per_pixel": 0.1})
        )
        # Deliberately weak levels. Reapplying m117 to derived power would lose links.
        channel = (ids[:, None, None, None] + 1j * j) * 1e-9
        channel = channel * np.linspace(1, 2, 16 * 2 * 768).reshape(1, 16, 2, 768)
        path = f"scenes/{scene}.h5"
        arrays[scene] = {
            "link_id": ids,
            "ue_id": ids + j * 50,
            "bs_id": ids % 2,
            "valid_mask": ids != 0,
            "csi_power_db": np.where(ids == 1, -118, -117).astype("f4"),
            "cfr": channel.astype("c8"),
            "target_xy": np.column_stack([ids / 20, ids / 10]).astype("f4"),
            "rx_pos": np.column_stack([ids / 10, ids / 12, ids]).astype("f4"),
        }
        with h5py.File(root / path, "x") as h:
            h["scene_id"] = scene
            for key, a in arrays[scene].items():
                h[key] = a
        stat = (root / path).stat()
        rows[scene] = {
            "scene_id": scene,
            "split": "train",
            "h5_path": path,
            "label_file": "unused",
            "num_links": len(ids),
            "output_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "global_start": 500 * j,
        }
    (split / "scene_split.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in reversed(rows.values()))
    )
    batches = pilot.freeze_batches(arrays, rows_per_scene=32, batch_size=16, seed=4115)
    digest = hashlib.sha256()
    for batch in batches:
        for field in pilot._FIELDS:
            digest.update(np.stack([arrays[s][field][i] for s, i in batch]).tobytes())
    monkeypatch.setattr(pilot, "_PLAN", pilot._digest(batches))
    monkeypatch.setattr(pilot, "_PAYLOAD", digest.hexdigest())
    return rows, arrays, [key for batch in batches for key in batch]


def _standin(root, rows, arrays):
    # The isolated unit suite can run without a checkout. Reversed VRL record
    # slots exercise the mapping between scene key, sampler position and global ID.
    records = [
        SimpleNamespace(
            scene_key=s,
            split="train",
            h5_layout="scene_h5_link",
            result_files=(root / rows[s]["h5_path"],),
            image_file=root / "assets" / s / "floorplan_1p60.png",
        )
        for s in reversed(rows)
    ]

    class Dataset:
        def __init__(self, link_index_path, **kwargs):
            self.records = records
            self.plan = json.loads(link_index_path.read_text())
            self.index = self.plan["local_link_index"]
            assert kwargs["cache_root"] is None and kwargs["include_csi_input"]

        def __len__(self):
            return len(self.index)

        def close(self):
            pass

        def __getitem__(self, i):
            slot = self.plan["record_index"][i]
            s = records[slot].scene_key
            row = self.index[i]
            j = list(rows).index(s)
            a = arrays[s]
            h, w = 60 + j, 87 + j
            image = torch.zeros(1, 64, 96)
            image[:, :h, :w] = (51 + j) / 255
            x = torch.from_numpy(a["cfr"][row]).flatten(0, 1)
            p = x.abs().square().mean() + 1e-12
            return {
                "scene_key": s,
                "record_index": slot,
                "global_link_id": rows[s]["global_start"] + row,
                "local_link_index": row,
                "global_tx_index": a["ue_id"][row],
                "global_rx_index": a["bs_id"][row],
                "image": image,
                "valid_pixel_mask": image > 0,
                "meter_per_pixel": torch.tensor(0.1),
                "target_xy_m": a["target_xy"][row],
                "bs_xy_m": a["rx_pos"][row, :2],
                "csi_input": torch.stack((x.real, x.imag)) / p.sqrt(),
                "csi_power_db": 10 * torch.log10(p),
            }

    def power(x, eps):
        return torch.as_tensor(x).abs().square().mean((1, 2, 3)) + eps

    def features(x, eps):
        raw = torch.as_tensor(x).flatten(1, 2)
        return torch.stack((raw.real, raw.imag), 1) / power(x, eps)[:, None, None, None].sqrt()

    csi = SimpleNamespace(
        cfr_batch_power_db=lambda x, eps: 10 * torch.log10(power(x, eps)),
        cfr_batch_to_energy_norm_complex=features,
    )
    links = SimpleNamespace(
        build_scene_dataset_records=lambda *args, **kwargs: records,
        TensorLinkIndex=list,
        CfrLinkDataset=Dataset,
        cfr_link_collate_fn=torch.utils.data.default_collate,
    )
    return links, csi


def test_frozen_raw_cache_matches_all_training_inputs(tmp_path, monkeypatch):
    root, work = tmp_path / "dataset", tmp_path / "work"
    work.mkdir()
    rows, arrays, keys = _fixture(root, monkeypatch)
    if "VRL_TEST_CHECKOUT" in os.environ:
        vrl = Path(os.environ["VRL_TEST_CHECKOUT"])
    else:
        vrl = tmp_path / "consumer"
        vrl.mkdir()
        monkeypatch.setattr(pilot, "_consumer", lambda _: _standin(root, rows, arrays))
    with loaders(root, vrl, dict(reversed(rows.items())), work) as data:
        assert len(data) == 128 and list(data.keys) == keys
        with pytest.raises(RuntimeError, match="build_cache"):
            data.get("cache", [0])
        for request in ([-1], [128], [1.2], [True]):
            with pytest.raises(IndexError):
                data.get("row", request)
        with pytest.raises(ValueError, match="empty"):
            data.get("merged", [])
        with pytest.raises(ValueError, match="unknown"):
            data.get("bad", [0])
        info = data.build_cache()
        assert json.loads(json.dumps(info))["source_payload_sha256"] == pilot._PAYLOAD
        assert info["cache_bytes"] == data.cache_path.stat().st_size > info["raw_bytes"]
        assert info["global_link_ids"] == [rows[s]["global_start"] + i for s, i in keys]
        assert data.cache_path.is_relative_to(work)
        with h5py.File(data.cache_path, "r") as cache:
            assert set(cache) == {"index", *pilot._FIELDS, "bs", "csi_power_db"}
            assert cache["cfr"].shape == (128, 16, 2, 768)
            assert cache["cfr"].dtype == np.complex64
            s, i = keys[19]
            np.testing.assert_array_equal(cache["cfr"][19], arrays[s]["cfr"][i])
        with pytest.raises(RuntimeError, match="already built"):
            data.build_cache()
        requests = [list(range(i, i + 8)) for i in range(0, 128, 8)]
        for ids in requests + [[127, 9, 0, 8, 9, 127, 2, 5], [7]]:
            row = data.get("row", ids)
            assert tuple(row) == _FIELDS
            assert row["csi_input"].shape == (len(ids), 2, 32, 768)
            assert row["image"].shape == (len(ids), 1, 64, 96)
            assert (row["csi_power_db"] < -117).all()
            for mode in ("merged", "cache"):
                values = data.get(mode, ids)
                assert tuple(values) == _FIELDS
                for name, tensor in values.items():
                    assert tensor.device.type == "cpu"
                    assert tensor.dtype == (
                        torch.bool if name == "valid_pixel_mask" else torch.float32
                    )
                    atol, rtol = pilot._TOLERANCES.get(name, (0, 0))
                    torch.testing.assert_close(tensor, row[name], rtol=rtol, atol=atol)
    assert not list(work.iterdir())
    with pytest.raises(RuntimeError, match="closed"):
        data.get("merged", [0])


def test_frozen_payload_and_work_boundaries(tmp_path, monkeypatch):
    root, work, vrl = (tmp_path / n for n in ("dataset", "work", "vrl"))
    vrl.mkdir()
    work.mkdir()
    rows, arrays, _ = _fixture(root, monkeypatch)
    monkeypatch.setattr(pilot, "_consumer", lambda _: _standin(root, rows, arrays))
    for source in (root, vrl):
        with pytest.raises(ValueError, match="outside"), loaders(root, vrl, rows, source):
            pytest.fail("wrote into inputs")
    monkeypatch.setattr(pilot, "_PAYLOAD", "different")
    with pytest.raises(ValueError, match="payload changed"), loaders(root, vrl, rows, work) as data:
        data.build_cache()
    assert not list(work.iterdir())
    rows[pilot._SCENES[0]]["mtime_ns"] += 1
    with pytest.raises(ValueError, match="changed training file"), loaders(root, vrl, rows, work):
        pytest.fail("missed file replacement")
    assert not list(work.iterdir())
