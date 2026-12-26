"""Pre-solve publication and recovery of the exact RT endpoint groups. No tracing."""

import json
import re

import pytest
import test_truth_shards
import yaml

from sionna_measurement_sim.app import truth_batch as batch
from sionna_measurement_sim.app import truth_shards as shards
from sionna_measurement_sim.config.truth_spec import TruthSpec

# Use the existing two-BS, three-UE label and configuration fixture.
setup = test_truth_shards.setup


@pytest.fixture(autouse=True)
def prevent_tracing(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected checkpoint acquisition or ray trace")

    for module in (batch, shards):
        monkeypatch.setattr(module, "_acquire", forbidden)
    monkeypatch.setattr(batch, "simulate", forbidden)
    monkeypatch.setattr(batch, "_simulate", forbidden)


def _interrupt(setup, monkeypatch, width, expected, *, first_only=False):
    config, work, output = setup
    spec = TruthSpec.model_validate(yaml.safe_load(config.read_bytes()))
    visits = []
    plans = []

    def stop(job, *args, **kwargs):
        # Check *inside* acquisition: writing the plan on exception is too late.
        (path,) = (work / "solve-plan").glob("plan-*.json")
        assert re.fullmatch(r"plan-[0-9a-f]{64}\.json", path.name)
        assert path.is_file() and not path.is_symlink()
        raw = path.read_bytes()
        record = json.loads(raw)
        assert record["ue_groups"] == expected
        assert record["bs_indices"] == [0, 1]
        assert record["seed"] == spec.seed and record["direction"] == spec.direction
        assert record["scene_id"] == spec.input.scene_id
        assert record["solver_backend"] == "cpu"
        assert re.fullmatch(r"[0-9a-f]{64}", record["request_sha256"])
        plans.append((path, raw))
        visits.append(list(job.task.spec.ue_indices))
        if first_only or len(visits) == len(expected):
            raise KeyboardInterrupt
        # A stand-in for a previously acquired slice. Never enter assembly.
        return object()

    with monkeypatch.context() as patch:
        patch.setattr(shards, "_acquire", stop)
        with pytest.raises(KeyboardInterrupt):
            shards.run_truth_shards(*setup, ue_per_shard=width)
    assert visits == (expected[:1] if first_only else expected)
    assert not output.exists() and all(plan == plans[0] for plan in plans)
    path, raw = plans[0]
    assert path.read_bytes() == raw
    return path, raw


@pytest.mark.parametrize("direction", ["uplink", "downlink"])
def test_publish_before_first_acquire_and_resume_original_groups(setup, monkeypatch, direction):
    config, _, _ = setup
    spec = yaml.safe_load(config.read_bytes())
    spec["direction"] = direction
    config.write_text(yaml.safe_dump(spec))
    groups = [[0, 1], [2]]
    pinned = _interrupt(setup, monkeypatch, 2, groups, first_only=True)
    assert _interrupt(setup, monkeypatch, None, groups) == pinned
    assert _interrupt(setup, monkeypatch, 2, groups) == pinned


def test_equivalent_widths_preserve_actual_groups(setup, monkeypatch):
    groups = [[0, 1, 2]]
    pinned = _interrupt(setup, monkeypatch, 3, groups)
    assert _interrupt(setup, monkeypatch, 4, groups) == pinned


def test_initial_request_must_define_a_grouping(setup):
    _, work, output = setup
    with pytest.raises(ValueError):
        shards.run_truth_shards(*setup, ue_per_shard=None)
    assert not list((work / "solve-plan").glob("plan-*.json"))
    assert not output.exists()


@pytest.mark.parametrize(
    "change",
    ["groups", "seed", "bs", "ue", "direction", "samples_per_src", "max_num_paths_per_src"],
)
def test_request_drift_rejected_before_acquisition(setup, monkeypatch, change):
    config, work, output = setup
    path, raw = _interrupt(setup, monkeypatch, 2, [[0, 1], [2]], first_only=True)
    spec = yaml.safe_load(config.read_bytes())
    if change == "seed":
        spec["seed"] += 1
    elif change in {"samples_per_src", "max_num_paths_per_src"}:
        spec.setdefault("rt", {})[change] = 524288
    elif change == "bs":
        spec["input"]["max_bs"] = 1
    elif change == "ue":
        spec["ue_indices"] = [0, 2]
    elif change == "direction":
        spec["direction"] = "downlink"
    config.write_text(yaml.safe_dump(spec))
    for width in [1, 3] if change == "groups" else [None, 2]:
        with pytest.raises(ValueError):
            shards.run_truth_shards(*setup, ue_per_shard=width)
        assert path.read_bytes() == raw
        assert list((work / "solve-plan").glob("plan-*.json")) == [path]
        assert not output.exists()


@pytest.mark.parametrize("damage", ["truncated", "regrouped"])
def test_damaged_plan_is_never_replaced_from_current_arguments(setup, monkeypatch, damage):
    path, raw = _interrupt(setup, monkeypatch, 2, [[0, 1], [2]], first_only=True)
    record = json.loads(raw)
    record["ue_groups"] = [[0], [1, 2]]
    bad = raw[:10] if damage == "truncated" else json.dumps(record).encode()
    path.write_bytes(bad)
    for width in (None, 2):
        with pytest.raises(ValueError):
            shards.run_truth_shards(*setup, ue_per_shard=width)
        assert path.read_bytes() == bad
        assert not setup[2].exists()


def test_unplanned_scene_checkpoints_cannot_be_adopted(setup):
    _, work, output = setup
    previous = work / "scenes" / ("a" * 64) / "t-old"
    previous.mkdir(parents=True)
    for width in (None, 2):
        with pytest.raises(ValueError):
            shards.run_truth_shards(*setup, ue_per_shard=width)
    assert previous.is_dir() and not output.exists()
    assert not list((work / "solve-plan").glob("plan-*.json"))


def test_plan_directory_must_not_be_a_symlink(setup):
    _, work, output = setup
    other = work.parent / "unrelated"
    other.mkdir()
    work.mkdir()
    (work / "solve-plan").symlink_to(other, target_is_directory=True)
    with pytest.raises(ValueError):
        shards.run_truth_shards(*setup, ue_per_shard=2)
    assert not list(other.iterdir()) and not output.exists()


def test_whole_scene_batch_refuses_fixed_shard_workspace(setup, monkeypatch):
    config, work, _ = setup
    path, raw = _interrupt(setup, monkeypatch, 2, [[0, 1], [2]], first_only=True)
    spec = TruthSpec.model_validate(yaml.safe_load(config.read_bytes()))
    task = batch.Task(scene_id=spec.input.scene_id, split="train", spec=spec)
    request = config.parent / "whole.json"
    request.write_text(batch.Batch(scenes=[task]).model_dump_json())
    with pytest.raises(ValueError):
        batch.run_truth_batch(request, work)
    assert path.read_bytes() == raw
    assert not (work / "plans").exists()
