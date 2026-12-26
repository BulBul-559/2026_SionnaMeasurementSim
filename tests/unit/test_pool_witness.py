"""Only synthetic SQLite state and mock procfs, also on Linux CUDA hosts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing

import pytest

from scripts import pool_witness as witness


@pytest.fixture(autouse=True)
def proc(tmp_path, monkeypatch):
    root = tmp_path / "proc"
    root.mkdir()
    monkeypatch.setattr(witness, "_PROC", root)
    monkeypatch.setattr(witness, "_DRAIN_SECONDS", 0.0)
    monkeypatch.setattr(witness, "_gpu_rows", lambda pids: pytest.fail("unexpected GPU access"))
    return root


@pytest.fixture
def store(tmp_path):
    path = tmp_path / "lease #read?only.db"
    with closing(sqlite3.connect(path)) as conn:
        conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE lease_groups (lease_id INTEGER PRIMARY KEY, owner_id TEXT,
                task_id TEXT, pid INTEGER, exclusive INTEGER);
            CREATE TABLE gpu_waiters (owner_id TEXT, task_id TEXT);
            CREATE TABLE lease_gpus (lease_id INTEGER, gpu_index INTEGER);
            INSERT INTO lease_groups VALUES (11,'owner','task',152,1),(12,'other','task',153,1);
            INSERT INTO lease_gpus VALUES (11,5),(11,2),(12,8);
            INSERT INTO gpu_waiters VALUES ('other','task');
            """
        )
        yield path, conn


def _observe(path, ids=(5, 2), active=True):
    return witness.observe(path, "owner", "task", expected_ids=ids, active=active)


def test_read_only_wal_scoped_and_order_independent(store, monkeypatch):
    path, writer = store
    connect = sqlite3.connect

    def readonly(uri, /, **opts):
        assert uri.endswith("?mode=ro") and opts["uri"]
        return connect(uri, **opts)

    monkeypatch.setattr(witness.sqlite3, "connect", readonly)
    info = _observe(path)
    assert (info["lease_count"], info["waiter_count"], info["lease_id"]) == (1, 0, 11)
    assert info["indices"] == [2, 5] and info["pid"] == 152 and info["exclusive"] is True
    assert "other" not in json.dumps(info)
    writer.executescript(
        "DELETE FROM lease_gpus WHERE lease_id=11; DELETE FROM lease_groups WHERE lease_id=11;"
    )
    for ids, active in [((5, 2), False), ((), True), ((), False)]:
        released = _observe(path, ids, active)
        assert released["lease_count"] == released["waiter_count"] == 0
        assert released["indices"] == [] and released["lease_id"] is None
    with pytest.raises(RuntimeError, match="0 leases"):
        _observe(path)


def test_never_creates_store(tmp_path):
    path = tmp_path / "missing.db"
    with pytest.raises(FileNotFoundError):
        _observe(path, (), False)
    assert not path.exists()


@pytest.mark.parametrize("ids", [(5, 5), (-1,), (True,)])
def test_reject_invalid_ids(store, ids):
    with pytest.raises(ValueError):
        _observe(store[0], ids)


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE lease_groups SET exclusive=0 WHERE lease_id=11",
        "INSERT INTO lease_groups VALUES (15,'owner','task',155,1)",
        "INSERT INTO gpu_waiters VALUES ('owner','task')",
        "DELETE FROM lease_gpus WHERE gpu_index=2",
        "UPDATE lease_gpus SET gpu_index=6 WHERE gpu_index=2",
        "INSERT INTO lease_gpus VALUES (12,2)",
    ],
)
def test_reject_invalid_lease(store, sql):
    path, writer = store
    writer.executescript(sql)
    with pytest.raises(RuntimeError):
        _observe(path)


def test_cpu_and_finished_reject_residue(store):
    path, writer = store
    for ids, active in [((5, 2), False), ((), True), ((), False)]:
        with pytest.raises(RuntimeError, match="1 leases"):
            _observe(path, ids, active)
    writer.executescript(
        "DELETE FROM lease_groups WHERE lease_id=11; INSERT INTO gpu_waiters VALUES "
        "('owner','task');"
    )
    with pytest.raises(RuntimeError, match="1 waiters"):
        _observe(path, (), False)


def _write(root, pid, group, ticks, state="S"):
    folder = root / str(pid)
    folder.mkdir(exist_ok=True)
    fields = [state, "1", str(group), *(["0"] * 16), str(ticks), "0"]
    (folder / "stat").write_bytes(
        str(pid).encode() + b" (name ) spaced\xff) " + " ".join(fields).encode()
    )


def test_members_including_zombie_and_vanished_process(proc):
    _write(proc, 9, 9, 128)
    _write(proc, 11, 9, 130, "Z")
    _write(proc, 12, 12, 134)
    (proc / "self").mkdir()
    (proc / "13").mkdir()
    assert witness.processes(9) == {9: 128, 11: 130}
    with pytest.raises(RuntimeError, match="not drained"):
        witness.drain(9, {9: 128}, cuda=False)


def test_reject_escaped_process_and_accept_pid_reuse(proc):
    _write(proc, 19, 26, 125)
    with pytest.raises(RuntimeError, match="live="):
        witness.drain(9, {19: 125}, cuda=False)
    _write(proc, 19, 26, 126)
    assert witness.drain(9, {19: 125}, cuda=False)["cuda_checked"] is False


def test_invalid_group_or_empty_capture():
    with pytest.raises(ValueError):
        witness.processes(0)
    with pytest.raises(ValueError):
        witness.drain(9, {}, cuda=True)


def test_cuda_residue_fails_closed(monkeypatch):
    monkeypatch.setattr(witness, "_gpu_rows", lambda pids: [(9, "GPU-A", "[N/A]")])
    with pytest.raises(RuntimeError, match="CUDA rows=1"):
        witness.drain(9, {9: 120}, cuda=True)


def test_waits_for_late_child_and_cuda_visibility(monkeypatch):
    groups = iter([{11: 130}, {}, {}])
    captured = []
    monkeypatch.setattr(witness, "processes", lambda pgid: next(groups))
    monkeypatch.setattr(witness, "_DRAIN_SECONDS", 10)
    monkeypatch.setattr(witness, "_POLL_SECONDS", 0)

    def rows(pids):
        captured.append(pids)
        return [(11, "GPU-A", "20")] if len(captured) == 1 else []

    monkeypatch.setattr(witness, "_gpu_rows", rows)
    result = witness.drain(9, {9: 129}, cuda=True)
    assert captured == [{9, 11}, {9, 11}]
    assert result["attempts"] == 3 and result["known_pids"] == [9, 11]
    assert result["cuda_checked"] and result["processes_remaining"] == 0
