"""Read synthetic kernel counters only. No dataset or mount privileges required."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest

from sionna_measurement_sim.benchmark import read_window


@pytest.fixture
def kernel(tmp_path, monkeypatch):
    proc, block = tmp_path / "proc", tmp_path / "block"
    (proc / "self").mkdir(parents=True)
    (proc / "pressure").mkdir()
    device = tmp_path.stat().st_dev
    key = f"{os.major(device)}:{os.minor(device)}"
    stats = block / key / "stat"
    stats.parent.mkdir(parents=True)
    monkeypatch.setattr(read_window, "_PROC", proc)
    monkeypatch.setattr(read_window, "_BLOCK", block)
    return tmp_path, proc, stats


def test_scope_units_and_clock(kernel, monkeypatch):
    root, proc, stats = kernel
    now = iter((13.5, 16.0))
    cpu = iter((0.5, 0.75))
    monkeypatch.setattr(
        read_window,
        "time",
        SimpleNamespace(monotonic=lambda: next(now), process_time=lambda: next(cpu)),
    )
    (proc / "self/io").write_text("rchar: 999\nread_bytes: 10\nwrite_bytes: 7")
    (proc / "self/smaps_rollup").write_text("Pss: 520 kB\nPss_File: 123 kB")
    (proc / "meminfo").write_text("MemAvailable: 8000 kB\nDirty: 10 kB")
    (proc / "pressure/io").write_text("some avg10=0.01 total=988\nfull avg10=0 total=100")
    stats.write_text("5 0 1024 4 2 0 0 23 1 97 175")
    before = read_window.snapshot(root)
    (proc / "self/io").write_text("rchar: 9191\nread_bytes: 4106")
    (proc / "self/smaps_rollup").write_text("Pss: 512 kB")
    (proc / "meminfo").write_text("MemAvailable: 8500 kB\nDirty: 6 kB")
    (proc / "pressure/io").write_text("full total=130\nsome total=1000 avg60=0.10")
    stats.write_text("7 0 1048 8 9 0 0 88 0 118 201")
    after = read_window.snapshot(root)
    assert read_window.delta(before, after) == {
        "pid": os.getpid(),
        "device": stats.parent.name,
        "elapsed_s": 2.5,
        "cpu_s": 0.25,
        "read_bytes": 4096,
        "rchar": 8192,
        "device_read_bytes": 24 * 512,
        "device_busy_ms": 21,
        "psi_some_us": 12,
        "pss_kib_start": 520,
        "pss_kib_end": 512,
        "mem_available_kib_start": 8000,
        "mem_available_kib_end": 8500,
        "dirty_kib_start": 10,
        "dirty_kib_end": 6,
        "counter_regressions": [],
    }


def test_missing_and_partial_support_is_not_zero(kernel):
    root, proc, stats = kernel
    (proc / "self/io").write_text("rchar: 0\nread_bytes: 100")
    (proc / "pressure/io").write_text("full total=91")
    (proc / "meminfo").write_text("Dirty: 4 MB\nMemAvailable: 0 kB")
    before = read_window.snapshot(root)
    (proc / "self/io").write_text("rchar: 0\nread_bytes: N/A")
    (proc / "self/smaps_rollup").write_text("Pss: 43 kB")
    stats.write_text("5 0 50 94 0 0 2 1 0 100 94")
    after = read_window.snapshot(root)
    result = read_window.delta(before, after)
    assert result["rchar"] == 0 and result["mem_available_kib_start"] == 0
    assert result["read_bytes"] is None and result["psi_some_us"] is None
    assert result["device_read_bytes"] is None and result["device_busy_ms"] is None
    assert result["pss_kib_start"] is None and result["pss_kib_end"] == 43
    assert result["dirty_kib_end"] is None and result["counter_regressions"] == []
    json.dumps(result, allow_nan=False)


def test_regressions_are_reported_without_changing_gauges():
    start = dict(read_bytes=32, device_busy_ms=59, cpu_s=1.0, dirty_kib=600)
    end = dict(read_bytes=0, device_busy_ms=10, cpu_s=1.5, dirty_kib=42)
    result = read_window.delta(start, end)
    assert result["counter_regressions"] == ["read_bytes", "device_busy_ms"]
    assert result["read_bytes"] is None and result["device_busy_ms"] is None
    assert result["cpu_s"] == 0.5 and result["dirty_kib_end"] == 42


@pytest.mark.parametrize("field", ["pid", "device"])
def test_process_or_mount_change_rejected(field):
    with pytest.raises(ValueError, match=field):
        read_window.delta({field: 1}, {field: 2})


def test_ambiguous_short_partition_stats_are_unavailable(kernel):
    root, _, stats = kernel
    stats.write_text("6 842 2 136")
    result = read_window.snapshot(root)
    assert result["device_read_bytes"] is None
    assert result["device_busy_ms"] is None
