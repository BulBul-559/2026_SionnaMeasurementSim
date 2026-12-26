"""Functional tests for the small read-only EnvMIMO-3k I/O pilot."""

import json
from contextlib import ExitStack

import h5py
import numpy as np
import pytest

from sionna_measurement_sim.benchmark import training_io as pilot


@pytest.fixture
def root(tmp_path):
    split = tmp_path / "splits" / pilot._SPLIT
    split.mkdir(parents=True)
    (split / "train_scenes.txt").write_text("a\nb\n")
    (tmp_path / "scenes").mkdir()
    for sid, base in (("a", 0), ("b", 1000)):
        with h5py.File(tmp_path / "scenes" / f"{sid}.h5", "w") as h5:
            ids = np.arange(20)
            h5["link_id"] = ids
            h5["ue_id"] = ids // 5
            h5["bs_id"] = ids % 5
            h5["cfr"] = (base + ids[:, None, None, None] + 1j).astype(np.complex64)
            h5["target_xy"] = np.column_stack((ids + base, ids)).astype(np.float32)
            h5["valid_mask"] = ids != 4
            h5["csi_power_db"] = np.where(ids == 9, -118.0, -117.0)
    return tmp_path


@pytest.fixture
def scenes(root):
    with ExitStack() as stack:
        yield {s: stack.enter_context(h5py.File(root / "scenes" / f"{s}.h5", "r"))
               for s in ("a", "b")}


def test_read_coalesces_adjacent_rows_only_and_restores_duplicates(scenes):
    sources = {s: {k: h[k] for k in pilot._FIELDS} for s, h in scenes.items()}
    batch = (("b", 3), ("a", 0), ("a", 3), ("b", 2), ("a", 1), ("a", 0))
    a, calls, rows = pilot.read_batch(sources, batch, merged=False)
    assert calls == rows == 6
    b, calls, rows = pilot.read_batch(sources, batch, merged=True)
    assert (calls, rows) == (3, 5)
    for key in pilot._FIELDS:
        np.testing.assert_array_equal(a[key], b[key])
    expected = [1003, 0, 3, 1002, 1, 0]
    np.testing.assert_array_equal(b["target_xy"][:, 0], expected)
    np.testing.assert_array_equal(b["cfr"].real.ravel(), expected)
    with pytest.raises(IndexError):
        pilot.read_batch(sources, (("a", -1),), merged=True)


@pytest.mark.parametrize("grouped", [True, False])
def test_freeze_is_deterministic_filtered_and_preserves_ue_groups(scenes, grouped):
    params = dict(rows_per_scene=16, batch_size=12, seed=4115, grouped=grouped)
    batches = pilot.freeze_batches(scenes, **params)
    assert batches == pilot.freeze_batches(scenes, **params)
    assert list(map(len, batches)) == [12, 12, 8]
    rows = [row for batch in batches for row in batch]
    assert len(set(rows)) == 32
    assert all(row not in (4, 9) for _, row in rows)
    if grouped:
        for i in range(0, len(rows), 4):
            group = rows[i:i + 4]
            assert len({(s, r // 5) for s, r in group}) == 1
            assert len({r % 5 for _, r in group}) == 4
    report = pilot.compare(scenes, batches, rounds=2)
    assert report["requests"] == report["unique"] == 32
    assert report["merged"]["dataset_reads"] <= report["row"]["dataset_reads"]


def test_cli_only_reads_inputs_and_reports_plan(root, monkeypatch, capsys):
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr("sys.argv", [
        "pilot", "--root", str(root), "--scenes", "2", "--rows-per-scene", "8",
        "--batch-size", "8", "--duplicates", "--show-plan", "--rounds", "1",
    ])
    pilot.main()
    plan, raw = capsys.readouterr().out.split("\n", 1)
    assert all(batch[0] == batch[-1] for batch in json.loads(plan))
    result = json.loads(raw)
    assert result["requests"] == 18 and result["unique"] == 16
    assert result["merged"]["rows_read"] == 16
    assert result["row"]["rows_read"] == 18
    assert before == {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
