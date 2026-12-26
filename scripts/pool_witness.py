"""Read-only evidence from the public Scheduler lease schema and Linux process stats."""

from __future__ import annotations

import sqlite3
import time
from contextlib import closing
from pathlib import Path

from scripts.pool_probe import _gpu_rows

_PROC = Path("/proc")
_DRAIN_SECONDS = 10.0
_POLL_SECONDS = 0.25


def observe(
    store: Path,
    owner: str,
    task_id: str,
    *,
    expected_ids: tuple[int, ...],
    active: bool,
) -> dict:
    """Verify one task-level registration in one SQLite snapshot, including live WAL data."""
    if not owner.strip() or not task_id.strip() or type(active) is not bool:
        raise ValueError("explicit owner, task and phase required")
    if any(type(i) is not int or i < 0 for i in expected_ids) or len(set(expected_ids)) != len(
        expected_ids
    ):
        raise ValueError("expected distinct non-negative physical GPU IDs")

    # Do not instantiate the Scheduler store, which also initializes and maintains the DB.
    key = (owner, task_id)
    uri = store.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2.0)) as conn:
        conn.execute("BEGIN")
        leases = conn.execute(
            "SELECT lease_id, pid, exclusive FROM lease_groups WHERE owner_id=? AND task_id=?",
            key,
        ).fetchall()
        waiters = conn.execute(
            "SELECT COUNT(*) FROM gpu_waiters WHERE owner_id=? AND task_id=?", key
        ).fetchone()[0]
        if waiters or len(leases) != int(active and bool(expected_ids)):
            raise RuntimeError(f"unexpected registration: {len(leases)} leases, {waiters} waiters")
        indices = []
        lease_id = pid = exclusive = None
        if leases:
            lease_id, pid, exclusive = leases[0]
            if exclusive != 1 or pid <= 0 or lease_id <= 0:
                raise RuntimeError("expected an exclusive lease with valid owner PID")
            indices = [
                row[0]
                for row in conn.execute(
                    "SELECT gpu_index FROM lease_gpus WHERE lease_id=? ORDER BY gpu_index",
                    (lease_id,),
                )
            ]
            # lease_gpus has no ordinal. Device order belongs to the task environment.
            if indices != sorted(expected_ids):
                raise RuntimeError(f"physical GPU set mismatch: registered {indices}")
            # Check only for conflicting use of these cards. No foreign identities are read.
            if conn.execute(
                "SELECT 1 FROM lease_gpus WHERE lease_id != ? AND gpu_index IN "
                "(SELECT gpu_index FROM lease_gpus WHERE lease_id=?) LIMIT 1",
                (lease_id, lease_id),
            ).fetchone():
                raise RuntimeError("overlapping exclusive GPU registrations")
    return {
        "owner_id": owner,
        "task_id": task_id,
        "active": active,
        "lease_count": len(leases),
        "waiter_count": waiters,
        "lease_id": lease_id,
        "pid": pid,
        "exclusive": bool(exclusive) if leases else None,
        "indices": indices,
        "observed_at_s": time.time(),
    }


def _stat(pid: int) -> tuple[int, int] | None:
    try:
        raw = (_PROC / str(pid) / "stat").read_bytes()
    except (FileNotFoundError, ProcessLookupError):
        return None
    # comm may contain spaces, ')' and arbitrary bytes. Read group and birth in one syscall.
    fields = raw.rsplit(b")", 1)[-1].split()
    if len(fields) < 20 or not raw.startswith(f"{pid} (".encode()) or b")" not in raw:
        raise RuntimeError(f"invalid stat for PID {pid}")
    return int(fields[2]), int(fields[19])  # pgrp (5), starttime (22)


def processes(pgid: int) -> dict[int, int]:
    """Return PID -> kernel start ticks for one process group, including zombies."""
    if type(pgid) is not int or pgid <= 0:
        raise ValueError("positive process group required")
    members = {}
    for path in _PROC.iterdir():
        if path.name.isdecimal():
            pid = int(path.name)
            stat = _stat(pid)
            if stat is not None and stat[0] == pgid:
                members[pid] = stat[1]
    return members


def drain(pgid: int, members: dict[int, int], *, cuda: bool) -> dict:
    """Observe exit only. Never signal, reap or otherwise alter a process."""
    if not members or any(
        type(pid) is not int or pid <= 0 or type(ticks) is not int or ticks <= 0
        for pid, ticks in members.items()
    ):
        raise ValueError("record live PID and start ticks before waiting for exit")
    if type(cuda) is not bool:
        raise ValueError("explicit CUDA check mode required")
    start = time.monotonic()
    deadline = start + _DRAIN_SECONDS
    known = set(members.items())
    attempts = 0
    while True:
        attempts += 1
        group = processes(pgid)
        known.update(group.items())
        # Include a known child that left the group. PID reuse is not a surviving worker.
        present = {
            pid for pid, ticks in known if (stat := _stat(pid)) is not None and stat[1] == ticks
        }
        pids = {pid for pid, _ in known}
        gpu = _gpu_rows(pids) if cuda and not group and not present else []
        if not group and not present and not gpu:
            return {
                "pgid": pgid,
                "known_pids": sorted(pids),
                "processes_remaining": 0,
                "cuda_checked": cuda,
                "attempts": attempts,
                "elapsed_s": time.monotonic() - start,
            }
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"group {pgid} not drained: members={sorted(group)}, "
                f"live={sorted(present)}, CUDA rows={len(gpu)}"
            )
        time.sleep(min(remaining, _POLL_SECONDS))
