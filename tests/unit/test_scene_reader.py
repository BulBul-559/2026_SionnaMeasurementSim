"""Synthetic EnvMIMO side evidence and CFR. No external datasets or Parquet needed."""

import hashlib
import multiprocessing
import os
import pickle
import shutil
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.benchmark import scene_reader as sr
from sionna_measurement_sim.benchmark.training_io import _FIELDS


@pytest.fixture
def scenes(tmp_path):
    (tmp_path / "scenes").mkdir()
    inventory, expected = [], {}
    ids = np.arange(6, dtype="<i8")
    for j, scene in enumerate(("a", "b", "c", "held_out")):
        pos = np.stack([ids + j * 10, ids, ids + 1], axis=1).astype("<f4")
        columns = {
            "link_id": ids,
            "bs_id": ids % 4,
            "ue_id": ids // 4 + 7 * j,
            "valid_mask": ids != 4,
            "csi_power_db": np.where(ids == 5, -117.01, -117).astype("<f4"),
            "tx_pos": pos,
            "rx_pos": pos + 2,
            "target_xy": pos[:, :2],
        }
        path = tmp_path / "scenes" / f"{scene}.h5"
        with h5py.File(path, "x") as h:
            h["scene_id"] = scene
            h["link/tx_role"] = "ue"
            h["link/rx_role"] = "bs"
            h["link/phy_link_direction"] = "uplink"
            h["frequency/frequencies_hz"] = 3488495000.0 + np.arange(768) * 30000
            for name, arr in columns.items():
                h[name] = arr
            # Even zero-power CFR can belong if the original m117 columns say so.
            cfr = np.broadcast_to((ids + 1j * j)[:, None, None, None], (6, 16, 2, 768)).astype(
                "<c8"
            )
            h["cfr"] = cfr
        expected[scene] = {**columns, "cfr": cfr, "bs": columns["rx_pos"]}
        stat = path.stat()
        inventory.append(
            {
                "scene_id": scene,
                "split": "val" if j == 3 else "train",
                "num_links": 6,
                "valid_link_count": 5,
                "m117_count": 4,
                "h5_path": f"scenes/{scene}.h5",
                "global_start": j * 6,
                "cfr_shape": [6, 16, 2, 768],
                "dtype": "complex64",
                "output_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
                "side_sha256": hashlib.sha256(
                    b"".join(a.tobytes() for a in columns.values())
                ).hexdigest(),
            }
        )
    return tmp_path, inventory, expected


@pytest.mark.parametrize(
    ("mode", "ranges", "fetched", "opens"), [("row", 8, 8, 5), ("merged", 3, 7, 3)]
)
def test_order_repeats_multiple_bs_lru_and_logical_bytes(
    scenes, monkeypatch, mode, ranges, fetched, opens
):
    root, inventory, expected = scenes
    batch = (
        ("b", 3),
        ("a", 0),
        ("a", 1),
        ("b", 3),
        ("c", 2),
        ("a", 3),
        ("b", 2),
        ("a", np.int64(2)),
    )
    inspected, files = [], []
    inspect, open_file = sr.inspect_open_scene, sr.open_h5_read

    def tracked_open(path):
        assert sum(bool(h.id.valid) for h in files) < 2
        files.append(open_file(path))
        return files[-1]

    def tracked_inspect(handle, row):
        inspected.append(row["scene_id"])
        return inspect(handle, row)

    monkeypatch.setattr(sr, "open_h5_read", tracked_open)
    monkeypatch.setattr(sr, "inspect_open_scene", tracked_inspect)
    with sr.SceneReader(root, inventory, max_open=2, mode=mode) as reader:
        assert not files
        got = reader.get(batch)
        assert tuple(got) == (*_FIELDS, "csi_power_db", "bs")
        for name, array in got.items():
            want = np.stack([expected[s][name][i] for s, i in batch])
            np.testing.assert_array_equal(array, want, strict=True)
        row_bytes = sum(a[0].nbytes for a in got.values())
        assert row_bytes == 196656
        assert reader.stats() == {
            "opens": opens,
            "peak_open": 2,
            "ranges": ranges,
            "fetched": fetched,
            "requested": 8,
            "payload_bytes": fetched * row_bytes,
            "requested_bytes": 8 * row_bytes,
        }
        reader.get((("a", 0),))
        reader.get((("c", 0),))
        reader.get((("b", 0),))
        assert reader.stats()["requested"] == 11
        assert sorted(inspected) == ["a", "b", "c"]
        assert reader.stats()["opens"] == len(files) > opens
    assert not any(h.id.valid for h in files)
    reader.close()
    with pytest.raises(RuntimeError, match="closed"):
        reader.get(batch)


def test_rejects_nonmembers_and_bad_inventory(scenes):
    root, inventory, _ = scenes
    with pytest.raises(ValueError, match="duplicate"):
        sr.SceneReader(root, inventory * 2)
    with pytest.raises(ValueError, match="inventory"):
        sr.SceneReader(root, [dict(inventory[0], h5_path="../other.h5")])
    with pytest.raises(ValueError, match="max_open"):
        sr.SceneReader(root, inventory, max_open=0)
    with pytest.raises(ValueError, match="mode"):
        sr.SceneReader(root, inventory, mode="random")
    with sr.SceneReader(root, inventory) as reader:
        with pytest.raises(ValueError, match="empty"):
            reader.get(())
        for scene in ("missing", "held_out"):
            with pytest.raises(ValueError, match="non-training"):
                reader.get(((scene, 0),))
        for index in (-1, 6, True, 0.1):
            with pytest.raises(IndexError, match="physical row"):
                reader.get((("a", index),))
        for index in (4, 5):
            with pytest.raises(ValueError, match="m117"):
                reader.get((("a", index),))
        assert reader.stats()["payload_bytes"] == 0


@pytest.mark.parametrize("field", ["side_sha256", "m117_count", "output_bytes", "mtime_ns"])
def test_mismatched_inventory_never_returns_rows(scenes, field):
    root, inventory, _ = scenes
    inventory[0][field] = 0
    with sr.SceneReader(root, inventory) as reader, pytest.raises(ValueError, match="scene"):
        reader.get((("a", 0),))


@pytest.mark.parametrize("evict", [False, True])
def test_same_size_same_mtime_replacement_is_detected(scenes, evict):
    root, inventory, _ = scenes
    path = root / inventory[0]["h5_path"]
    with sr.SceneReader(root, inventory, max_open=1) as reader:
        reader.get((("a", 0),))
        if evict:
            reader.get((("b", 0),))
        replacement = root / "replacement.h5"
        shutil.copy2(path, replacement)
        os.replace(replacement, path)
        assert path.stat().st_mtime_ns == inventory[0]["mtime_ns"]
        with pytest.raises(ValueError, match="drift"):
            reader.get((("a", 0),))


def test_read_invalid_cfr(scenes):
    root, inventory, _ = scenes
    path = root / inventory[0]["h5_path"]
    with h5py.File(path, "r+") as h:
        h["cfr"][3, 0, 0, 1] = complex(np.nan, 0)
    inventory[0]["mtime_ns"] = path.stat().st_mtime_ns
    with sr.SceneReader(root, inventory) as reader:
        reader.get((("a", 0),))
        with pytest.raises(ValueError, match="non-finite"):
            reader.get((("a", 3),))


def _child(reader, queue):
    with reader:
        batch = reader.get((("a", 1),))
        queue.put((os.getpid(), reader.stats()["opens"], batch["link_id"].tolist()))


def test_process_local_open_and_reject_inherited_handles(scenes, monkeypatch):
    root, inventory, _ = scenes
    ctx = multiprocessing.get_context("spawn")
    with sr.SceneReader(root, inventory) as reader:
        queue = ctx.Queue()
        process = ctx.Process(target=_child, args=(reader, queue))
        process.start()
        process.join(30)
        assert process.exitcode == 0
        assert queue.get(timeout=5) == (process.pid, 1, [1])
        queue.close()
        assert reader.stats()["opens"] == 0
        reader.get((("b", 1),))
        with pytest.raises(RuntimeError, match="another process"):
            pickle.dumps(reader)
        # Simulate a post-fork PID without actually forking the HDF5 runtime.
        with monkeypatch.context() as patch:
            patch.setattr(sr, "os", SimpleNamespace(getpid=lambda: process.pid))
            with pytest.raises(RuntimeError, match="another process"):
                reader.get((("b", 1),))
            with pytest.raises(RuntimeError, match="another process"):
                reader.close()


def test_hdf5_matrix_and_opt_in_resume(scenes):
    from sionna_measurement_sim.benchmark.scene_batches import SceneBatches
    from sionna_measurement_sim.benchmark.scene_io import _validate, compare
    from sionna_measurement_sim.benchmark.scene_plan import freeze_plan, rank_batches

    root, inventory, _ = scenes
    for i, row in enumerate(inventory):
        row["legacy_global_start"] = row["global_start"] + (1920 if i >= 1 else 0)
    plan = freeze_plan(
        root, inventory, scene_count=3, rows_per_scene=4, batch_size=4, seed=4115, grouped=True
    )
    results = compare(root, inventory, plan, limits=(1, 3), workers=2, prefetch=2, passes=2)
    baseline = results[0]["passes"][0]
    assert len(results) == 5 and baseline["ranges"] == 12
    assert all(
        p["payload_sha256"] == baseline["payload_sha256"] for r in results for p in r["passes"]
    )
    for run in results[1:]:
        for p in run["passes"]:
            assert p["ranges"] == 3 and p["requested_bytes"] == p["payload_bytes"] == 12 * 196656
            assert p["peak_handles_per_process"] <= run["max_open"]
    assert results[-1]["passes"][1]["opens"] == 0
    backwards = compare(root, inventory, plan, limits=(1, 3), workers=2, passes=1, reverse=True)
    for original, rerun in zip(results, reversed(backwards), strict=True):
        for field in ("mode", "workers", "max_open"):
            assert original[field] == rerun[field]
        repeat = rerun["passes"][0]
        assert repeat["payload_sha256"] == baseline["payload_sha256"]
        assert repeat["parent_usage"]["cpu_s"] >= 0
        assert repeat["cpu_s"] >= repeat["parent_usage"]["cpu_s"]
    cursor = next(rank_batches(plan))["next_cursor"]
    remaining = list(rank_batches(plan, cursor=cursor))
    lookup = {s["scene_id"]: s for s in inventory}
    with SceneBatches(root, inventory, batch_size=4, workers=2) as loader:
        received = list(loader.read(plan["batches"], start=cursor["next_step"]))
    assert [r.index for r in received] == [b["batch_index"] for b in remaining]
    assert [_validate(r, plan, lookup) for r in received] == baseline["batch_sha256"][1:]
    received[0].arrays["bs_id"][0] += 1
    with pytest.raises(ValueError, match="wrong training identity"):
        _validate(received[0], plan, lookup)
