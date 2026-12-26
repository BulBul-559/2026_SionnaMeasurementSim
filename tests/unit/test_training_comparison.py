"""Short training harness invariants. No scheduler calls or GPU allocation."""

from types import SimpleNamespace

import pytest
import torch

from scripts import benchmark_vision_training as bench
from sionna_measurement_sim.runtime import devices


def test_training_order_balances_positions_and_uses_full_passes():
    rounds = list(bench._orders())
    assert len(rounds) == 3 and rounds == list(bench._orders())
    for mode in bench.MODES:
        assert sorted(modes.index(mode) for _, modes, _ in rounds) == [0, 1, 2]
    for _, _, batches in rounds:
        assert len(batches) == 16 and all(len(batch) == 8 for batch in batches)
        assert sorted(x for batch in batches for x in batch) == list(range(128))
    assert len({tuple(batches[0]) for _, _, batches in rounds}) == 3


@pytest.mark.parametrize(
    "managed,count,indices,valid",
    [
        (False, "1", "3", False),
        (True, "1", "2", False),
        (True, "2", "3", False),
        (True, "1", "3", True),
    ],
)
def test_standalone_requires_matching_scheduler_lease(monkeypatch, managed, count, indices, valid):
    plan = SimpleNamespace(managed=managed, devices=((3, "GPU-fake"),), gpu_ids=(3,))
    monkeypatch.setattr(devices, "resolve_device_plan", lambda *a, **kw: plan)
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_COUNT", count)
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", indices)
    if valid:
        assert bench._lease() == (3, "GPU-fake")
    else:
        with pytest.raises(RuntimeError, match="assignment"):
            bench._lease()


def test_worker_pid_must_not_use_second_gpu(monkeypatch):
    monkeypatch.setattr(bench.os, "getpid", lambda: 1234)
    monkeypatch.setattr(
        bench.subprocess, "check_output", lambda *a, **k: "GPU-a, 1234, 8\nGPU-b, 11, 9"
    )
    assert bench._witness("GPU-a")["sample_memory_mib"] == 8
    with pytest.raises(RuntimeError, match="leased GPU"):
        bench._witness("GPU-b")
    monkeypatch.setattr(
        bench.subprocess, "check_output", lambda *a, **k: "GPU-a, 1234, 8\nGPU-b, 1234, 9"
    )
    with pytest.raises(RuntimeError, match="leased GPU"):
        bench._witness("GPU-a")


def test_reject_different_input_batches():
    class Data:
        wrong = False

        def get(self, mode, indices):
            a = torch.tensor(indices)
            if self.wrong and mode == "cache" and indices[-1] == 127:
                a = a.flip(0)
            return {f"k{i}": a for i in range(7)}

    data = Data()
    assert len(bench._compare_inputs(data)) == 64
    data.wrong = True
    with pytest.raises(ValueError, match="input mismatch"):
        bench._compare_inputs(data)
