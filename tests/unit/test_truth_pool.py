"""Whole-scene DevicePool routing, publication and cancellation on CPU fixtures."""

import json
import logging
import multiprocessing as mp
import os
import shutil
import time
from concurrent.futures import Future
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from sionna_measurement_sim.app import truth_batch as batch
from sionna_measurement_sim.runtime import devices


@pytest.fixture
def jobs(tmp_path, monkeypatch):
    for name in list(os.environ):
        if name.startswith("BASELINE_"):
            monkeypatch.delenv(name)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(devices, "_inventory", lambda: {i: f"GPU-{i}00" for i in range(6)})
    scenes = []
    for name in ("zone-z", "zone-c", "zone-b", "zone-a"):
        spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
        spec["input"].update(scene_id=name, max_ue=1)
        scenes.append({"scene_id": name, "split": "train", "spec": spec})
    source = tmp_path / "jobs.json"
    source.write_text(json.dumps({"scenes": scenes}))
    return source, tmp_path / "work"


def _first_only(source):
    scenes = json.loads(source.read_bytes())["scenes"]
    subset = source.with_name("first.json")
    subset.write_text(json.dumps({"scenes": scenes[:1]}))
    return subset


def _paths(plan):
    return [
        (plan.parent / item["truth_dir"]).resolve()
        for item in json.loads(plan.read_bytes())["scenes"]
    ]


def test_real_spawn_reuses_serial_and_publishes_in_plan_order(jobs, monkeypatch, caplog):
    source, root = jobs
    (first,) = _paths(batch.run_truth_batch(_first_only(source), root))
    with caplog.at_level(logging.INFO, logger=batch.__name__):
        plan = batch.run_truth_batch(*jobs, workers=2)
    messages = [r.args[1] for r in caplog.records if r.name == batch.__name__]
    assert len(messages) == 3
    assert 1 <= len({r["pid"] for r in messages}) <= 2
    for report in messages:
        assert report["pid"] != os.getpid()
        assert report["cuda_visible_devices"] == ""
        assert report["rt_backend"].startswith("llvm_")
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert json.loads(plan.read_bytes())["scenes"][0]["scene_id"] == "zone-z"
    paths = _paths(plan)
    assert len(paths) == 4 and paths[0] == first
    with h5py.File(first / "truth.h5") as h5:
        reference = h5["channel/cfr"][:]
    for directory in paths[1:]:
        with h5py.File(directory / "truth.h5") as h5:
            # Independent RT solves use the same CPU tolerance as test_truth_shards.
            np.testing.assert_allclose(reference, h5["channel/cfr"][:], rtol=2e-5, atol=1e-10)
            np.testing.assert_array_equal(h5["links/link_id"][:], [0])
            np.testing.assert_array_equal(h5["quality/los_exists"][:], [True])

    def unexpected(*args, **kwargs):
        pytest.fail("all verified checkpoints must be reused")

    monkeypatch.setattr(batch, "DevicePool", unexpected)
    monkeypatch.setattr(batch, "simulate", unexpected)
    assert batch.run_truth_batch(*jobs) == batch.run_truth_batch(*jobs, workers=3) == plan


def _injected_failure(spec, staged, backend, index):
    staged.mkdir()
    if spec.input.scene_id == "zone-z":
        raise RuntimeError("injected worker failure")
    time.sleep(10)
    raise AssertionError("expected sibling cancellation")


def test_worker_failure_stops_refill_reaps_and_unlocks(jobs, monkeypatch):
    _, root = jobs
    children = {p.pid for p in mp.active_children()}
    submitted = []
    original = batch.DevicePool.submit_on

    def track(pool, index, fn, spec, *args):
        submitted.append(spec.input.scene_id)
        return original(pool, index, fn, spec, *args)

    monkeypatch.setattr(batch.DevicePool, "submit_on", track)
    monkeypatch.setattr(batch, "_solve_bound", _injected_failure)
    with pytest.raises(RuntimeError, match="injected worker failure"):
        batch.run_truth_batch(*jobs, workers=2)
    assert submitted == ["zone-z", "zone-c"]
    assert {p.pid for p in mp.active_children()} <= children
    assert not list((root / "scenes").glob(".attempt-*"))
    assert not list((root / "scenes").glob("*/t-*"))
    assert not (root / "plans").exists()
    with batch._locked_workspace(root):
        with pytest.raises(RuntimeError, match="already active"):
            batch.run_truth_batch(*jobs, workers=2)


@pytest.mark.parametrize("workers", [True, 0, -1, 1.5])
def test_invalid_worker_count(jobs, workers):
    with pytest.raises(ValueError, match="positive integer"):
        batch.run_truth_batch(*jobs, workers=workers)
    assert not jobs[1].exists()


def test_conflict_and_changed_plan_cannot_publish(jobs, monkeypatch):
    source, root = jobs
    data = json.loads(source.read_bytes())
    data["scenes"][1]["split"] = "test"
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="cross-split"):
        batch.run_truth_batch(*jobs, workers=2)
    assert not (root / "scenes").exists()

    subset = _first_only(source)
    prior = batch.run_truth_batch(subset, root)
    frozen = prior.read_bytes()
    original = batch._checkpoint

    def changed(*args):
        result = original(*args)
        subset.write_bytes(subset.read_bytes() + b"\n")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(batch, "_checkpoint", changed)
        with pytest.raises(ValueError, match="changed during"):
            batch.run_truth_batch(subset, root, workers=2)
    (saved,) = _paths(prior)
    other = shutil.copytree(saved, saved.with_name("duplicate"))
    manifest = other / "manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    other.rename(saved.with_name(f"t-{batch.checksum(manifest)}-second"))
    with pytest.raises(ValueError, match="ambiguous valid"):
        batch.run_truth_batch(subset, root, workers=2)
    assert prior.read_bytes() == frozen


def test_parallel_cuda_needs_full_lease_and_mask(jobs, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    with pytest.raises(RuntimeError, match="scheduler GPU lease"):
        batch.run_truth_batch(*jobs, device="cuda", workers=2)
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", "5,2")
    for options in [dict(device="cuda:0"), dict(device="cuda", gpu_ids=(0, 2))]:
        with pytest.raises(RuntimeError, match="Insufficient authorized"):
            batch.run_truth_batch(*jobs, workers=2, **options)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(RuntimeError, match="Insufficient authorized"):
        batch.run_truth_batch(*jobs, device="cuda", workers=2)
    assert not (jobs[1] / "scenes").exists()


@pytest.mark.parametrize("spoof", [False, True])
def test_simulated_noncontiguous_lease_bounds_and_refill(jobs, monkeypatch, spoof):
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", "5,2")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    seen = []
    # Leave the first slot busy until all other scenes finish on the second one.
    first = Future()

    def submit(pool, index, fn, spec, staged, backend, physical):
        assert index == physical and backend == "cuda"
        seen.append(index)
        if len(seen) == 1:
            return first
        if len(seen) == 4:
            first.set_result(("zone-z", {"physical_gpu_id": 5, "gpu_uuid": "GPU-500"}))
        task = Future()
        report = {"physical_gpu_id": 2, "gpu_uuid": "GPU-000" if spoof else "GPU-200"}
        task.set_result((spec.input.scene_id, report))
        return task

    monkeypatch.setattr(batch.DevicePool, "submit_on", submit)
    monkeypatch.setattr(batch, "_commit", lambda job, bucket, staged, ref: ref)
    monkeypatch.setattr(batch, "_publish", lambda root, tasks, refs, *args: refs)
    options = dict(workers=2, device="cuda", gpu_ids=(0, 2, 3, 5))
    if spoof:
        with pytest.raises(RuntimeError, match="unexpected device"):
            batch.run_truth_batch(*jobs, **options)
        assert seen == [5, 2]
    else:
        result = batch.run_truth_batch(*jobs, **options)
        assert seen == [5, 2, 2, 2]
        assert result == ["zone-z", "zone-c", "zone-b", "zone-a"]
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "2,5"


def test_asset_changed_after_parallel_cache_hit(jobs, monkeypatch):
    source, root = jobs
    subset = _first_only(source)
    data = json.loads(subset.read_bytes())
    settings = data["scenes"][0]["spec"]["input"]
    labels = source.with_name("label.json")
    shutil.copyfile(settings["label_file"], labels)
    settings["label_file"] = str(labels)
    subset.write_text(json.dumps(data))
    original_plan = batch.run_truth_batch(subset, root)
    original = batch._checkpoint

    def change_asset(*args):
        bucket, ref = original(*args)
        assert ref is not None
        labels.write_bytes(labels.read_bytes() + b"\n")
        return bucket, ref

    monkeypatch.setattr(batch, "_checkpoint", change_asset)
    with pytest.raises(ValueError, match="changed during"):
        batch.run_truth_batch(subset, root, workers=2)
    assert list((root / "plans").glob("*/plan.json")) == [original_plan]


def test_bad_device_does_not_pin_fresh_or_cached_scene(jobs, monkeypatch):
    source, root = jobs
    request = _first_only(source)
    with pytest.raises(ValueError, match="Unsupported runtime device"):
        batch.run_truth_batch(request, root, device="cuad")
    assert not (root / "pending-scenes.json").exists()
    assert not (root / "scenes").exists()
    prior = batch.run_truth_batch(request, root)
    pin = batch.checksum(prior)
    monkeypatch.setattr(batch, "simulate", lambda *a, **kw: pytest.fail("recomputed cached T"))
    with pytest.raises(ValueError, match="Unsupported runtime device"):
        batch.run_truth_batch(request, root, device="cpu:bad")
    assert not (root / "pending-scenes.json").exists()
    assert batch.run_truth_batch(request, root) == prior
    assert batch.checksum(prior) == pin


def test_rejected_parallel_device_does_not_block_cpu_retry(jobs, monkeypatch):
    source, root = jobs
    request = _first_only(source)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    with pytest.raises(RuntimeError, match="scheduler GPU lease"):
        batch.run_truth_batch(request, root, device="cuda", workers=2)
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", "5")
    with pytest.raises(RuntimeError, match="Insufficient authorized"):
        batch.run_truth_batch(request, root, device="cuda", workers=2)
    assert not (root / "pending-scenes.json").exists()
    assert not (root / "scenes").exists()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert batch.run_truth_batch(request, root).is_file()
