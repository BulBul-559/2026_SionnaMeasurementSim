"""Exercise H5, identity checks and the independent small-run I/O bound."""

import json

import pytest
from test_scene_reader import scenes  # noqa: F401

from sionna_measurement_sim.benchmark import scene_window as sw


@pytest.fixture
def study(scenes, monkeypatch):  # noqa: F811
    root, inv, _ = scenes
    for row in inv:
        row["legacy_global_start"] = row["global_start"]
    monkeypatch.setattr(sw, "_BATCH", 2)
    return root, inv


def test_window_recovers_each_minibatch_with_an_incomplete_tail(study):
    root, inv = study
    plan, sources = sw.plan_read(root, inv, 3, 11, 47)
    assert len(plan["batches"]) == 6
    assert len({key for b in plan["batches"] for key in b}) == 11
    assert all(s != "held_out" and i < 4 for b in plan["batches"] for s, i in b)
    first = sw.read_pass(root, plan, sources, 1)
    # Simulate plan serialization; tuple keys are converted to lists.
    reread = sw.read_pass(root, json.loads(json.dumps(plan)), sources, 4, first["batches_sha256"])
    assert reread["payload_sha256"] == first["payload_sha256"]
    assert (first["calls"], reread["calls"]) == (6, 2)
    assert reread["reader"]["ranges"] < first["reader"]["ranges"]
    first["batches_sha256"][-1] = "wrong"
    with pytest.raises(ValueError, match="changed payload"):
        sw.read_pass(root, plan, sources, 4, first["batches_sha256"])


@pytest.mark.parametrize("n,rows", [(257, 4096), (2, 4097), (2, 1), (True, 5), (4, 8)])
def test_refuse_over_budget_before_source_access(study, monkeypatch, n, rows):
    root, inv = study
    monkeypatch.setattr(sw, "_inspect", lambda *_: pytest.fail("opened source"))
    with pytest.raises(ValueError):
        sw.plan_read(root, inv, n, rows, 4115)


def test_drift_and_bad_order(study):
    root, inv = study
    plan, sources = sw.plan_read(root, inv, 3, 10, 4115)
    plan["global_ids"][0][0] += 1
    with pytest.raises(ValueError, match="historical ID"):
        sw.read_pass(root, plan, sources, 2)
    inv[0]["side_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="source drift"):
        sw.plan_read(root, inv, 3, 10, 4115)
