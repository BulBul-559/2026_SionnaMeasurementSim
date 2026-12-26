"""Probe-only failures. No real GPU or Scheduler needed, including on CUDA hosts."""

from __future__ import annotations

import os
import subprocess
from types import SimpleNamespace

import pytest

from scripts import pool_probe as probe

PAIR = ((5, "GPU-A"), (2, "GPU-B"))


@pytest.fixture(autouse=True)
def no_real_gpu(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected GPU query")

    monkeypatch.setattr(probe.subprocess, "check_output", forbidden)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    for key in list(os.environ):
        if key.startswith(("BASELINE_ASSIGNED_GPU_", "BASELINE_SCHEDULER_GPU_")):
            monkeypatch.delenv(key)
    monkeypatch.setattr(probe, "_POLL_SECONDS", 0.01)


def test_lease_precedes_mask_intersection(monkeypatch):
    with pytest.raises(RuntimeError, match="exactly two"):
        probe.scheduler_pair()
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", "5,2,7")
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_COUNT", "3")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,2")
    with pytest.raises(RuntimeError, match="exactly two"):
        probe.scheduler_pair()
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_INDICES", "5,2")
    monkeypatch.setenv("BASELINE_ASSIGNED_GPU_COUNT", "2")
    monkeypatch.setenv("BASELINE_SCHEDULER_GPU_INDICES", "5,2")
    assert probe.scheduler_pair() == (5, 2)
    monkeypatch.setenv("BASELINE_SCHEDULER_GPU_INDICES", "2,5")
    with pytest.raises(ValueError, match="Conflicting"):
        probe.scheduler_pair()


def _report(index=5, uuid="GPU-A", pid=12345):
    return dict(
        pid=pid,
        cuda_visible_devices=uuid,
        physical_gpu_id=index,
        gpu_uuid=uuid,
        logical_gpu_id=0,
        torch_device="cuda:0",
        rt_backend="cuda_ad_mono_polarized",
        probe=dict(
            start_ticks=35,
            rss_peak_kib=100,
            sampled_uuid=uuid,
            sampled_pid=pid,
            positive_samples=2,
            process_memory_sample_peak_mib=123,
        ),
    )


def test_per_pid_peak_skips_unrelated_processes(monkeypatch):
    data = iter(["GPU-B,22,[N/A]", "GPU-A,17,820\nGPU-B,22,925", "GPU-A,17,740"])

    def query(cmd, *, timeout, text):
        assert cmd[0] == "nvidia-smi" and "compute-apps" in cmd[1]
        assert 0 < timeout <= 5 and text
        return next(data)

    monkeypatch.setattr(probe.subprocess, "check_output", query)
    sampler = probe._Sampler(17, "GPU-A")
    sampler._sample(final=False)
    sampler._sample(final=False)
    sampler._sample(final=True)
    assert (sampler.peak_mib, sampler.samples, sampler.misses) == (820, 2, 1)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [(17, "GPU-A", "0")],
        [(17, "GPU-A", "[N/A]")],
        [(17, "GPU-B", "700")],
        [(17, "GPU-A", "800"), (17, "GPU-B", "900")],
    ],
)
def test_missing_or_foreign_context_fails_closed(monkeypatch, rows):
    monkeypatch.setattr(probe, "_gpu_rows", lambda pids: rows)
    with pytest.raises(RuntimeError):
        probe._Sampler(17, "GPU-A")._sample(final=True)


def test_sampling_exception_and_solver_error_both_reap_thread(monkeypatch):
    def error(pids):
        raise subprocess.TimeoutExpired("query", 4)

    monkeypatch.setattr(probe, "_gpu_rows", error)
    with pytest.raises(RuntimeError, match="GPU probe failed"):
        with probe._Sampler(17, "GPU-A") as monitor:
            monitor.thread.join(timeout=1)
    assert not monitor.thread.is_alive()
    with pytest.raises(ValueError, match="solver"):
        with probe._Sampler(17, "GPU-A") as monitor:
            raise ValueError("solver")
    assert not monitor.thread.is_alive()


def test_stuck_monitor_is_bounded():
    joins = []
    monitor = probe._Sampler(17, "GPU-A")
    monitor.thread = SimpleNamespace(
        start=lambda: None, join=lambda timeout: joins.append(timeout), is_alive=lambda: True
    )
    with pytest.raises(RuntimeError, match="stop in time"), monitor:
        pass
    assert joins == [probe._QUERY_TIMEOUT + 1] and monitor.stop.is_set()


def test_real_worker_pid_and_cpu_rss():
    def solve(n):
        return n, dict(pid=os.getpid(), cuda_visible_devices="")

    ref, report = probe.measured_solve(solve, None, 13)
    assert ref == 13
    assert report["probe"]["rss_peak_kib"] > 0
    assert report["probe"]["start_ticks"] == probe._start_ticks(os.getpid())


def test_both_rounds_and_exit_drain(monkeypatch):
    monkeypatch.setattr(probe, "_start_ticks", lambda pid: None)
    a, b = _report(), _report(2, "GPU-B", 12346)
    snapshots = iter([[(12345, "GPU-A", "234")], [], []])
    monkeypatch.setattr(probe, "_gpu_rows", lambda pids: next(snapshots))
    assert probe.verify_round([a, b], PAIR, 2)["cuda_exit_checks"] == 2
    assert probe.verify_round([a], PAIR, 1)["exited_pids"] == [a["pid"]]
    with pytest.raises(RuntimeError, match="binding"):
        probe.verify_round([b], PAIR, 1)
    with pytest.raises(RuntimeError, match="distinct"):
        probe.verify_round([a, a], PAIR, 2)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("physical_gpu_id", 2),
        ("cuda_visible_devices", "GPU-B"),
        ("gpu_uuid", "GPU-B"),
        ("logical_gpu_id", 1),
        ("rt_backend", "llvm_ad_mono_polarized"),
        ("sampled_pid", 12349),
        ("sampled_uuid", "GPU-B"),
        ("positive_samples", 0),
        ("process_memory_sample_peak_mib", 0),
        ("rss_peak_kib", 0),
    ],
)
def test_invalid_resume_witness(monkeypatch, key, value):
    monkeypatch.setattr(probe, "_start_ticks", lambda pid: None)
    report = _report()
    (report if key in report else report["probe"])[key] = value
    with pytest.raises(RuntimeError):
        probe.verify_round([report], PAIR, 1)


def test_live_or_stale_process_blocks_verification(monkeypatch):
    monkeypatch.setattr(probe, "_start_ticks", lambda pid: 35)
    with pytest.raises(RuntimeError, match="still present"):
        probe.verify_round([_report()], PAIR, 1)
    monkeypatch.setattr(probe, "_start_ticks", lambda pid: None)
    checks = []

    def stale(pids):
        checks.append(pids)
        return [(12345, "GPU-A", "400")]

    monkeypatch.setattr(probe, "_gpu_rows", stale)
    with pytest.raises(RuntimeError, match="still listed"):
        probe.verify_round([_report()], PAIR, 1)
    assert len(checks) == probe._DRAIN_ATTEMPTS


def test_simulated_cuda_solve_through_exit(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-A")
    pid = os.getpid()
    monkeypatch.setattr(probe, "_gpu_rows", lambda pids: [(pid, "GPU-A", "431")])

    def solve(n):
        report = _report(pid=pid)
        report.pop("probe")
        return n, report

    ref, report = probe.measured_solve(solve, PAIR[0], 11)
    assert ref == 11
    evidence = report["probe"]
    assert evidence["sampled_pid"] == pid and evidence["sampled_uuid"] == "GPU-A"
    assert evidence["process_memory_sample_peak_mib"] == 431
    assert evidence["positive_samples"] >= 1
    monkeypatch.setattr(probe.os, "getpid", lambda: pid + 1)
    monkeypatch.setattr(probe, "_start_ticks", lambda pid: None)
    monkeypatch.setattr(probe, "_gpu_rows", lambda pids: [])
    assert probe.verify_round([report], PAIR, 1)["exited_pids"] == [pid]
