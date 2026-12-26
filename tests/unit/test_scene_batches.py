"""Spawn and cancellation tests. No external files or model required."""

import multiprocessing as mp
import os
import pickle
import socket
import time
from types import SimpleNamespace

import numpy as np
import pytest

from sionna_measurement_sim.benchmark.scene_batches import _LAYOUT, SceneBatches


class Dummy:
    def __init__(self, **options):
        self.count = 0
        self.pid = os.getpid()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        assert self.pid == os.getpid()

    def stats(self):
        return {"requested": self.count}

    def get(self, keys):
        kind = keys[0][0]
        if kind == "abort":
            os._exit(7)
        if kind == "bad":
            raise ValueError("wrong source")
        if kind == "delay":
            time.sleep(0.2)
        if kind == "stall":
            time.sleep(5)
        self.count += len(keys)
        a = np.zeros(len(keys), dtype=_LAYOUT)
        a["link_id"] = [k[1] for k in keys]
        a["cfr"] = a["link_id"][:, None, None, None] + 2j
        result = {k: a[k] for k in a.dtype.names}
        if kind == "missing":
            result.pop("bs")
        if kind == "type":
            result["cfr"] = result["cfr"].astype("c16")
        return result


def pool(tmp_path, **kwargs):
    return SceneBatches(tmp_path, [], batch_size=3, reader_cls=Dummy, **kwargs)


@pytest.mark.parametrize(("workers", "prefetch"), [(0, 1), (1, 1), (2, 2), (1, 8)])
def test_two_epochs_resume_out_of_order_and_immutable_buffers(tmp_path, workers, prefetch):
    batches = [[("delay" if j == 0 else "ok", j), ("ok", j)] for j in range(5)] + [[("ok", 5)]]
    before = {p.pid for p in mp.active_children()}
    with pool(tmp_path, workers=workers, prefetch=prefetch) as p:
        all_batches = list(p.read(batches))
        after = list(p.read(batches, start=3))
        assert not list(p.read(batches, start=len(batches)))
        assert [r.index for r in after] == [3, 4, 5]
        for record in all_batches + after:
            assert tuple(batches[record.index]) == record.keys
            assert (record.arrays["link_id"] == record.index).all()
            assert (record.arrays["cfr"] == record.index + 2j).all()
        stats = p.stats()
        assert stats["peak_inflight"] <= workers * prefetch
        assert stats["buffer_bytes"] == workers * prefetch * 3 * 196656
        assert sum(w["requested"] for w in stats["processes"]) == 16
        pids = {w["pid"] for w in stats["processes"]}
        assert len(pids) == max(1, workers)
        assert (os.getpid() in pids) == (workers == 0)
    assert {p.pid for p in mp.active_children()} <= before
    with pytest.raises(RuntimeError):
        list(p.read(batches))


@pytest.mark.parametrize("failure", ["bad", "abort", "missing", "type"])
def test_worker_failure_is_reported_and_reaped(tmp_path, failure):
    before = {p.pid for p in mp.active_children()}
    with pytest.raises((RuntimeError, ConnectionError)), pool(tmp_path, workers=1) as p:
        list(p.read([[(failure, 1)]]))
    assert {p.pid for p in mp.active_children()} <= before


def test_timeout_and_unconsumed_batches(tmp_path):
    before = {p.pid for p in mp.active_children()}
    with pool(tmp_path, workers=1) as p:
        p.timeout_s = 0.01
        with pytest.raises(TimeoutError):
            list(p.read([[("delay", 0)]]))
    with pool(tmp_path, workers=2, prefetch=2) as p:
        it = p.read([[("ok", i)] for i in range(15)])
        assert next(it).index == 0
        it.close()
        with pytest.raises(RuntimeError):
            next(p.read([[("ok", 0)]]))
    assert {p.pid for p in mp.active_children()} <= before


@pytest.mark.parametrize(
    "bad",
    [
        dict(workers=-1),
        dict(workers=True),
        dict(timeout_s=float("inf")),
        dict(prefetch=0),
        dict(workers=1, max_buffer_bytes=2),
        dict(mode="x"),
    ],
)
def test_bounds(tmp_path, bad):
    with pytest.raises(ValueError):
        pool(tmp_path, **bad)


def test_bad_request_before_reading(tmp_path):
    with pool(tmp_path) as p:
        with pytest.raises(ValueError, match="batch exceeds"):
            list(p.read([[("ok", 0)] * 4]))
        with pytest.raises(ValueError, match="completed batch"):
            list(p.read([], start=-1))


def test_cannot_relabel_inflight_batches(tmp_path):
    batches = [[["ok", i]] for i in range(6)]
    with pool(tmp_path, workers=1, prefetch=2) as p:
        it = p.read(batches)
        assert next(it).keys == (("ok", 0),)
        batches[1][0][0] = "different"
        with pytest.raises(ValueError, match="changed during prefetch"):
            next(it)


def test_prefill_limits_blocked_send_and_full_depth_cleanup(tmp_path):
    with pytest.raises(ValueError, match="prefetch"):
        SceneBatches(tmp_path, [], workers=1, batch_size=1, prefetch=512)
    before = {p.pid for p in mp.active_children()}
    with pool(tmp_path, workers=1, prefetch=8) as p:
        with pytest.raises(ValueError, match="64 KiB"):
            list(p.read([[("x" * 65536, 1)]]))
    with pool(tmp_path, workers=1, prefetch=8) as p:
        # A sleeping worker will not drain the command socket. Keep individual
        # packets below the limit, but their sum above the socket send buffer.
        p._workers[0][1].setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 65536)
        p.timeout_s = 0.05
        jobs = [[("stall", 0)]] + [[("x" * 60000, j)] for j in range(7)]
        with pytest.raises(TimeoutError, match="send timeout"):
            list(p.read(jobs))
    assert {p.pid for p in mp.active_children()} <= before


@pytest.mark.parametrize("workers", [0, 1])
def test_pool_owner_and_suspended_iterator(tmp_path, monkeypatch, workers):
    from sionna_measurement_sim.benchmark import scene_batches

    with pool(tmp_path, workers=workers) as p:
        it = p.read([[("ok", i)] for i in range(3)])
        assert next(it).index == 0
        with pytest.raises(RuntimeError, match="another process"):
            pickle.dumps(p)
        with monkeypatch.context() as patch:
            patch.setattr(scene_batches, "os", SimpleNamespace(getpid=lambda: -1))
            with pytest.raises(RuntimeError, match="another process"):
                p.close()
            with pytest.raises(RuntimeError, match="another process"):
                next(it)
        # The owner can still close its own handles and workers.
        p.close()


@pytest.mark.parametrize("workers", [0, 1])
def test_close_at_last_yield_cannot_reopen_pool(tmp_path, workers):
    with pool(tmp_path, workers=workers) as p:
        it = p.read([[("ok", 0)]])
        assert next(it).index == 0
        p.close()
        with pytest.raises(RuntimeError, match="closed"):
            next(it)
        with pytest.raises(RuntimeError, match="not ready"):
            next(p.read([[("ok", 0)]]))


def test_stuck_worker_has_bounded_joins_and_can_be_reaped_later(tmp_path):
    events = []

    class Stuck:
        pid = 42
        alive = True

        def join(self, timeout):
            assert 0 <= timeout <= 2
            events.append("join")

        def is_alive(self):
            return self.alive

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

        def close(self):
            events.append("close")

    p = pool(tmp_path, workers=1)
    stuck = Stuck()
    with socket.socket(socket.AF_UNIX) as sock:
        p._workers.append((stuck, sock, []))
        with pytest.raises(TimeoutError, match="42"):
            p.close()
        assert events == ["join", "terminate", "join", "kill", "join"]
        stuck.alive = False
        p.close()
        assert events[-2:] == ["join", "close"]
