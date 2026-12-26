"""Pass counters must count validation exactly once and preserve unknowns."""

import pytest

from sionna_measurement_sim.benchmark.scene_io import _deltas, _pass_usage


def _proc(pid=1, total=10):
    return dict(
        pid=pid,
        read_bytes=total,
        rchar=total * 2,
        cpu_s=total / 10,
        peak_rss_kib=125,
        peak_open=4,
        opens=total,
    )


@pytest.mark.parametrize("workers", [0, 1])
def test_parent_validation_and_worker_cost_counted_once(workers):
    prev = {"processes": [_proc()]}
    after = {"processes": [_proc(total=20)]}
    report = _deltas(after, prev)
    _pass_usage(report, _proc(10, 3), dict(_proc(10, 18), peak_rss_kib=140), workers=workers)
    assert report["opens"] == 10
    assert report["read_bytes"] == 15 + workers * 10
    assert report["parent_usage"]["rchar"] == 30
    assert report["workers_usage"]["cpu_s"] == workers
    assert report["cpu_s"] == 1.5 + workers
    assert report["max_process_rss_kib"] == 140


def test_new_worker_has_its_own_startup_baseline():
    report = _deltas({"processes": [_proc(1, 21), _proc(2, 9)]}, {"processes": [_proc(1, 18)]})
    assert report["read_bytes"] == 12
    assert report["rchar"] == 24


def test_unknown_previous_io_not_assumed_zero():
    first = _proc()
    del first["read_bytes"]
    report = _deltas({"processes": [_proc(total=20)]}, {"processes": [first]})
    assert report["read_bytes"] is None
    parent = _proc(10, 3)
    del parent["rchar"]
    _pass_usage(report, parent, _proc(10, 18), workers=1)
    assert report["workers_usage"]["read_bytes"] is None
    assert report["parent_usage"]["rchar"] is None
    assert report["read_bytes"] is report["rchar"] is None
    assert report["opens"] == 10


def test_pid_change_rejected():
    with pytest.raises(ValueError, match="reader processes changed"):
        _deltas({"processes": [_proc(2)]}, {"processes": [_proc(1)]})
