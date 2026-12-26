"""No CUDA calls or hardware probes. Real spawn coverage uses masked CPU workers."""

import multiprocessing as mp
import os
import sys
import time
from collections import deque
from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from sionna_measurement_sim.app import scene_index
from sionna_measurement_sim.config.schema import OutputGpuSchedulerConfig, OutputShardingConfig
from sionna_measurement_sim.rt import truth_pipeline as rt
from sionna_measurement_sim.runtime import devices, workers
from sionna_measurement_sim.runtime.devices import (
    DevicePlan,
    DevicePool,
    GPUAdmission,
    current_device_report,
    resolve_device_plan,
    run_on_device,
)


@pytest.fixture(autouse=True)
def _no_hardware(monkeypatch):
    for key in list(os.environ):
        if key.startswith("BASELINE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(devices, "_inventory", lambda: {i: f"GPU-{i}00" for i in range(8)})
    monkeypatch.setattr(devices, "_query", lambda *args: pytest.fail("real GPU query"))


def _assign(monkeypatch, ids="5,2", mask="5,2"):
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", ids)
    monkeypatch.setenv("BASELINE_SCHEDULER_GPU_INDICES", ids)
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDEX", ids.split(",")[0])
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_COUNT", str(len(ids.split(","))))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)


def test_intersection_preserves_lease_order_and_uuid_identity(monkeypatch):
    _assign(monkeypatch, mask="GPU-200,5")
    assert resolve_device_plan("cuda", gpu_ids=range(8)).gpu_ids == (5, 2)
    assert resolve_device_plan("cuda:0").gpu_ids == (2,)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    plan = resolve_device_plan("cuda", gpu_ids=range(8))
    assert plan.devices == ((2, "GPU-200"),)
    assert plan.excluded == (0, 1, 3, 4, 5, 6, 7)
    with pytest.raises(RuntimeError, match="Insufficient"):
        resolve_device_plan("cuda", min_gpus=2)
    with pytest.raises(RuntimeError, match="Insufficient"):
        resolve_device_plan("cuda", gpu_ids=[0])
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert resolve_device_plan("cuda", min_gpus=2).gpu_ids == (5, 2)


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("BASELINE_ASSIGNED_GPU_COUNT", "1", "count"),
        ("BASELINE_ASSIGNED_GPU_INDEX", "2", "Conflicting"),
        ("BASELINE_SCHEDULER_GPU_INDICES", "2,5", "Conflicting"),
        ("BASELINE_ASSIGNED_GPU_INDICES", "5,5", "Duplicate"),
        ("CUDA_VISIBLE_DEVICES", "", "hides all"),
        ("CUDA_VISIBLE_DEVICES", "-1", "hides all"),
        ("CUDA_VISIBLE_DEVICES", "GPU-absent", "UUID"),
        ("CUDA_VISIBLE_DEVICES", "5,GPU-500", "Duplicate"),
        ("CUDA_VISIBLE_DEVICES", "9", "Missing"),
    ],
)
def test_invalid_leases_fail_closed(monkeypatch, field, value, message):
    _assign(monkeypatch)
    monkeypatch.setenv(field, value)
    with pytest.raises((ValueError, RuntimeError), match=message):
        resolve_device_plan("cuda")


def test_standalone_and_managed_without_lease(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert resolve_device_plan("cuda", gpu_ids=[3, 1]).gpu_ids == (3, 1)
    with pytest.raises(RuntimeError, match="Missing"):
        resolve_device_plan("cuda", gpu_ids=[9])
    monkeypatch.setenv("BASELINE_TASK_ROOT", "job")
    with pytest.raises(RuntimeError, match="requires a scheduler"):
        resolve_device_plan("cuda")
    assert not resolve_device_plan("cpu").gpu_ids
    with pytest.raises(ValueError, match="require_gpu"):
        resolve_device_plan("cpu", require_gpu=True)


def test_wrong_physical_device_cannot_rewrite_parent_mask(monkeypatch, tmp_path):
    _assign(monkeypatch, "3", "3")
    plan = resolve_device_plan("cuda", gpu_ids=range(8))
    assert plan.gpu_ids == (3,)
    config = rt.RTTruthRunConfig(tmp_path, tmp_path, tmp_path, device="cuda")
    for worker in (rt._run_shard_worker, rt._run_shard_worker_prepare):
        with pytest.raises(RuntimeError, match="not bound"):
            worker(config, 0)
    with pytest.raises(RuntimeError, match="not bound"):
        rt._run_bundle_worker(config, 0, [], 0)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "3"


def test_spawn_initializer_verifies_uuid_and_retry_keeps_binding(monkeypatch, tmp_path):
    _assign(monkeypatch)
    monkeypatch.delitem(sys.modules, "sionna.rt", raising=False)
    monkeypatch.setattr(workers, "_report", None)
    logical = []
    cuda = SimpleNamespace(
        is_initialized=lambda: False,
        device_count=lambda: 1,
        set_device=logical.append,
        get_device_properties=lambda _: SimpleNamespace(uuid="200"),
    )
    fake = SimpleNamespace(cuda=cuda, are_deterministic_algorithms_enabled=lambda: False)
    monkeypatch.setitem(sys.modules, "torch", fake)
    with pytest.raises(RuntimeError, match="UUID mismatch"):
        workers._bind(5, "GPU-500", False, False, os.getppid())
    workers._bind(2, "GPU-200", False, False, os.getppid())
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-200"
    assert logical == [0, 0]
    config = rt.RTTruthRunConfig(tmp_path, tmp_path, tmp_path, device="cuda")
    assert rt._worker_config(config, 2).device == "cuda:0"
    assert rt._attempt_plan(config, 2).devices == ((2, "GPU-200"),)
    with pytest.raises(RuntimeError, match="not bound"):
        rt._attempt_plan(config, 5)


def test_device_pool_routes_by_physical_index(monkeypatch):
    _assign(monkeypatch)
    pools = []

    class FakePool:
        def __init__(self, **options):
            self.options = options
            pools.append(self)

        def submit(self, fn, *args):
            return self.options["initargs"][:2]

        def shutdown(self):
            self.stopped = True

    monkeypatch.setattr(workers, "ProcessPoolExecutor", FakePool)
    with DevicePool(resolve_device_plan("cuda")) as pool:
        for index in (5, 2, 5):
            assert pool.submit_on(index, int) == (index, f"GPU-{index}00")
        with pytest.raises(RuntimeError, match="outside"):
            pool.submit_on(0, int)
    assert len(pools) == 2
    assert all(p.options["max_workers"] == 1 and p.stopped for p in pools)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,2"


@pytest.mark.parametrize(("parallel", "expected"), [(1, [5, 5, 5]), (6, [5, 2, 5])])
def test_fixed_shards_use_authorized_workers(monkeypatch, tmp_path, parallel, expected):
    _assign(monkeypatch)
    config = rt.RTTruthRunConfig(
        tmp_path, tmp_path, tmp_path, device="cuda",
        output_sharding_config=OutputShardingConfig(
            enabled=True, parallel_workers=parallel, gpu_ids=list(range(8))
        ),
    )
    seen = []

    def submit(self, index, fn, *args):
        assert index in self.plan.gpu_ids
        seen.append(index)
        task = Future()
        task.set_result({"results": [], "attempts": []})
        return task

    monkeypatch.setattr(rt, "_build_shard_specs", lambda _: [1, 2, 3])
    monkeypatch.setattr(DevicePool, "submit_on", submit)
    monkeypatch.setattr(rt, "finalize_sharded_rt_truth_run", lambda *a, **kw: kw)
    result = rt.run_sharded_rt_truth_pipeline(config)
    assert result["scheduler_runtime"]["candidate_gpu_ids"] == [5, 2]
    assert seen == expected
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "5,2"


@pytest.mark.parametrize("cross_scene", [False, True])
def test_busy_memory_deadline_bounds_both_loops(monkeypatch, tmp_path, cross_scene):
    _assign(monkeypatch, "5,2", "2")
    scheduler = OutputGpuSchedulerConfig(enabled=True, wait_timeout_s=0.02, scan_interval_s=10)
    config = rt.RTTruthRunConfig(
        tmp_path, tmp_path, tmp_path, device="cuda",
        output_sharding_config=OutputShardingConfig(
            enabled=True, gpu_ids=list(range(8)), gpu_scheduler=scheduler
        ),
    )
    seen = []
    monkeypatch.setattr(
        rt, "_query_gpu_free_memory_ratios", lambda ids: seen.append(ids) or {2: 0.1},
    )
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="GPU wait exceeded"):
        if cross_scene:
            tasks = deque([SimpleNamespace(scene=SimpleNamespace(config=config))])
            scene_index._run_pipeline_shard_scheduler(
                tasks, stop_on_failure=True, manifest=None, counts={}
            )
        else:
            rt._run_shard_specs_with_dynamic_gpu_scheduler(
                config, [None], parallel_workers=1, plan=rt._device_plan(config)
            )
    assert time.monotonic() - start < 2
    assert seen and all(ids == [2] for ids in seen)


def test_missing_probe_is_not_treated_as_a_busy_card():
    gate = GPUAdmission([5, 2], OutputGpuSchedulerConfig())
    with pytest.raises(RuntimeError, match="No memory data"):
        gate.select({5: 0.95}, set())
    assert gate.select({5: 0.8, 2: 0.8}, set()) == 5
    assert gate.select({5: 0.8, 2: 0.8}, {5}) == 2


def test_masked_cpu_spawn_and_cancel_reaps_worker():
    plan = resolve_device_plan("cpu", torch_deterministic=True)
    assert run_on_device(plan, current_device_report)["torch_deterministic"]
    with pytest.raises(KeyboardInterrupt), DevicePool(DevicePlan()) as pool:
        report = pool.submit_on(None, current_device_report).result(timeout=45)
        assert report["torch_device"] == "cpu"
        assert report["pid"] != os.getpid()
        pool.submit_on(None, time.sleep, 30)
        raise KeyboardInterrupt
    assert report["pid"] not in {p.pid for p in mp.active_children()}
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
