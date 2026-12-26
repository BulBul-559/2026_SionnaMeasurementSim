"""Synthetic epoch plans only. No Front3D archive access required."""

import hashlib

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch
from test_training_cache import _open, _split
from test_training_cache import root as root

from sionna_measurement_sim.benchmark import training_epochs as epochs


@pytest.mark.parametrize("size", [1, 17, 64, 128])
@pytest.mark.parametrize("pattern", ["shuffle", "fixed", "block"])
def test_random_access_epoch_plan(size, pattern):
    plan = epochs.epoch_plan(size, 5, pattern=pattern)
    assert plan == epochs.epoch_plan(size, 5, pattern=pattern)
    assert sorted(i for b in plan for i in b) == list(range(size))
    if pattern == "fixed":
        assert plan == epochs.epoch_plan(size, 6, pattern=pattern)
    elif size > 1:
        assert plan != epochs.epoch_plan(size, 6, pattern=pattern)


def test_complete_loader_outputs_and_timing(root):
    report = epochs.compare_epochs(root, epochs=3)
    assert report["pilot"]["stale_links"] == []
    assert report["pilot"]["unique"] == 64
    assert report["environment"]["workers"] == 0
    assert len({row["request_sha256"] for row in report["runs"]["shuffle"]}) == 3
    for pattern, rows in report["runs"].items():
        for row in rows:
            if pattern == "fixed":
                assert row["request_sha256"] == report["pilot"]["plan_sha256"]
                assert row["payload_sha256"] == report["pilot"]["payload_sha256"]
            for stats in row["readers"].values():
                assert len(stats["batch_ms"]) == 4
                assert stats["pass_ms"] >= sum(stats["batch_ms"]) > 0
    summary = report["summary"]
    assert set(summary["shuffle"]["readers"]) == set(epochs._MODES)
    assert summary["fixed"]["readers"]["parquet_cache"]["ranges_per_epoch"] == 4
    assert summary["fixed"]["retained_pair_fraction"] == 1
    assert summary["block"]["retained_pair_fraction"] >= 7 / 15
    assert summary["shuffle"]["retained_pair_fraction"] < 7 / 15


def test_stale_parent_never_silently_rebound(root):
    _split(root, stale=True)
    with pytest.raises(ValueError, match="stale split"):
        epochs.compare_epochs(root)
    with pytest.raises(ValueError, match="not the pinned historical"):
        epochs.compare_epochs(root, historical=True)


def test_historical_guard_before_freezing_modified_selection(root, monkeypatch):
    original = epochs.tc._metadata
    monkeypatch.setattr(epochs.tc, "_metadata", lambda path, historical: original(path, False))

    def forbidden(*args, **kwargs):
        pytest.fail("selected payload read before confirming pinned IDs")

    monkeypatch.setattr(epochs.tc, "freeze", forbidden)
    with pytest.raises(ValueError, match="128-key"):
        epochs.compare_epochs(root, historical=True)


def test_projection_rejects_reordered_rows(root):
    with _open(root) as scenes:
        batches = epochs.freeze_batches(scenes, rows_per_scene=32, batch_size=16, seed=4115)
        sample = epochs.tc.freeze(root, scenes, batches)
        with epochs.tc.temporary_cache(scenes, sample) as path:
            assert epochs._index(path, sample) == sample.keys
            index = path / "index.parquet"
            with pq.ParquetFile(index) as f:
                table = f.read(use_threads=False)
            pq.write_table(table.take(np.arange(63, -1, -1)), index)
            with pytest.raises(ValueError, match="ordering"):
                epochs._index(path, sample)
        assert not path.exists()


@pytest.mark.parametrize("bad", ["scene_id", *epochs._FIELDS])
def test_same_local_id_wrong_scene_or_value_fails(root, bad):
    keys = (("a", 1), ("b", 1))
    with _open(root) as scenes:
        values, _, _ = epochs.read_batch(epochs.tc._source_fields(scenes), keys, merged=False)
        tensors = {k: torch.from_numpy(v.copy()) for k, v in values.items()}
        tensors["scene_id"] = ["a", "b"]
        if bad == "scene_id":
            tensors[bad].reverse()
        else:
            tensors[bad][0] += 1
        with pytest.raises(ValueError, match="order"):
            epochs._verify(tensors, (0, 1), keys, values, hashlib.sha256())


def test_repeated_key_preserves_order_and_value(root):
    with _open(root) as scenes:
        keys = (("a", 1), ("b", 1))
        source = epochs.tc._source_fields(scenes)
        reference = epochs.read_batch(source, keys, merged=False)[0]
        plan = ((0, 1, 0),)
        row = epochs._measure(plan, "row_collate", source, keys, keys, None, reference)
        grouped = epochs._measure(plan, "parquet_grouped", source, keys, keys, None, reference)
        assert grouped["payload_sha256"] == row["payload_sha256"]
        assert row["ranges"] == 3 and grouped["ranges"] == 2


@pytest.mark.parametrize("epochs_count", [0, 1, 13])
def test_bounded_epochs(root, epochs_count):
    with pytest.raises(ValueError, match="epochs"):
        epochs.compare_epochs(root, epochs=epochs_count)
