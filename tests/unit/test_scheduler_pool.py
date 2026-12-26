"""Offline evidence checks. No Scheduler, solver, process launches or GPU queries."""

from __future__ import annotations

import fcntl

import pytest

from scripts import check_scheduler_pool as pool
from scripts import pool_interrupt as worker
from scripts import pool_probe


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected subprocess")

    monkeypatch.setattr(pool.subprocess, "Popen", forbidden)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


@pytest.mark.parametrize(("device", "count"), [("cpu", 0), ("cuda", 2)])
def test_isolated_requests_pause_only_first(tmp_path, device, count):
    tasks = []
    for stage in ("first", "resume"):
        task_id = pool.queue(tmp_path, stage, device)
        queue = worker.read(tmp_path / stage / "queue.json")
        assert queue["scheduler"]["gpu"]["enabled"] is bool(count)
        (task,) = queue["tasks"]
        assert task["task_id"] == task_id
        assert task["resources"]["gpu_count"] == count
        assert task["resources"]["gpu_exclusive"] is bool(count)
        (step,) = task["steps"]
        assert step["argv"][-3:] == [str(tmp_path), stage, device]
        if stage == "first":
            request = step["interrupt"]
            assert request["request_argv"][-3:] == [str(tmp_path), "ack", device]
            assert request["require_new_checkpoint"] is True
            assert request["checkpoint_check"]["path"] == str(tmp_path / "ack.json")
        else:
            assert "interrupt" not in step
        tasks.append(task)
    assert tasks[0]["task_id"] != tasks[1]["task_id"]
    assert tasks[0]["task_root"] != tasks[1]["task_root"]


@pytest.mark.parametrize(
    ("field", "bad"),
    [
        ("task_id", "other"),
        ("step", "other"),
        ("pid", 99),
        ("process_exit_code", 0),
        ("interrupt.process_exit_code", -9),
        ("interrupt.reason", "timeout"),
        ("interrupt.request.exit_code", 1),
        ("interrupt.verification.verified", False),
        ("interrupt.verification.require_new_checkpoint", False),
        ("interrupt.verification.fresh_paths", ["/other/ack.json"]),
        ("interrupt.verification.fresh_paths", "substring"),
    ],
)
def test_only_verified_termination_of_expected_task(tmp_path, field, bad):
    ack = tmp_path / "ack.json"
    terminal = dict(state="interrupted_resumable", process_exit_code=-15)
    record = dict(
        task_id="probe",
        step="solve",
        pid=17,
        **terminal,
        interrupt=dict(
            **terminal,
            reason="task_pause",
            terminate_signal="SIGTERM",
            request=dict(exit_code=0),
            verification=dict(verified=True, require_new_checkpoint=True, fresh_paths=[str(ack)]),
        ),
    )
    pool.check_step(record, "probe", 17, ack)
    *parents, name = field.split(".")
    item = record
    for key in parents:
        item = item[key]
    item[name] = f"{ack}.other" if bad == "substring" else bad
    with pytest.raises(RuntimeError):
        pool.check_step(record, "probe", 17, ack)


@pytest.mark.parametrize("first", [True, False])
def test_terminal_state_is_checked_independently_from_step_exit(first):
    good = dict(
        state="paused_tasks" if first else "completed",
        running_tasks=[],
        failed_tasks=0,
        deleted_tasks=0,
        task_count=1,
        paused_tasks=int(first),
        completed_tasks=int(not first),
    )
    pool.check_terminal(good, 0, first)
    for bad in ({"state": "failed"}, {"deleted_tasks": 1}, {"running_tasks": ["probe"]}):
        with pytest.raises(RuntimeError):
            pool.check_terminal({**good, **bad}, 0, first)
    with pytest.raises(RuntimeError):
        pool.check_terminal(good, 1, first)


def test_resume_requires_success():
    step = dict(task_id="resume", step="solve", pid=18, state="completed", process_exit_code=0)
    pool.check_step(step, "resume", 18, None)
    for change in (dict(state="failed"), dict(process_exit_code=-15)):
        with pytest.raises(RuntimeError):
            pool.check_step(step | change, "resume", 18, None)


@pytest.fixture
def paused(tmp_path, monkeypatch):
    work = tmp_path / "A"
    target = work / "scenes/direct/t-direct"
    target.mkdir(parents=True)
    (work / ".truth_batch.lock").touch()
    for path in (tmp_path / "jobs.json", work / "pending-scenes.json", target / "manifest.json"):
        worker.emit(path, original=True)
    worker.emit(tmp_path / "saved.json", **worker.checkpoint(tmp_path))
    for name, pid in (("direct", 11), ("reflections", 12)):
        worker.emit(tmp_path / f"{name}.json", pid=pid, probe=dict(start_ticks=pid + 10))
    monkeypatch.setattr(pool_probe, "_start_ticks", lambda pid: pid + 10)
    worker.emit(tmp_path / "entered.json", pid=12)
    return tmp_path


@pytest.mark.parametrize("failure", ["pid_reuse", "returned", "checkpoint_changed"])
def test_never_acknowledge_stale_pause(paused, monkeypatch, failure):
    if failure == "pid_reuse":
        monkeypatch.setattr(pool_probe, "_start_ticks", lambda pid: pid + 11)
    elif failure == "returned":
        worker.emit(paused / "returned.json", time_ns=1)
    else:
        (paused / "jobs.json").write_text("{}")
    with pytest.raises(RuntimeError):
        worker.acknowledge(paused)
    assert not (paused / "ack.json").exists()


@pytest.mark.parametrize(
    "changed",
    [
        "A/scenes/direct/t-direct/manifest.json",
        "A/pending-scenes.json",
        "A/plans/v1/plan.json",
        "returned.json",
    ],
)
def test_pause_rechecks_checkpoint_and_unfinished_solve(paused, changed):
    worker.acknowledge(paused)
    assert pool.check_workspace(paused, first=True)["lock_free"]
    path = paused / changed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    with pytest.raises(RuntimeError):
        pool.check_workspace(paused, first=True)


def test_recovered_plan_pin_and_workspace_lock(paused):
    work = paused / "A"
    plan = work / "plans/v1/plan.json"
    plan.parent.mkdir(parents=True)
    worker.emit(plan, scenes=["direct", "reflections"])
    worker.emit(paused / "recovered.json", plan_sha256=worker.sha(plan))
    with (work / ".truth_batch.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for first in (True, False):
            with pytest.raises(BlockingIOError):
                pool.check_workspace(paused, first)
    assert pool.check_workspace(paused, first=False)["lock_free"]
    plan.write_text("{}")
    with pytest.raises(RuntimeError, match="plan"):
        pool.check_workspace(paused, first=False)
