"""Run two isolated standalone Scheduler jobs. Only the fresh first task gets paused."""

from __future__ import annotations

import argparse
import fcntl
import os
import subprocess
import tempfile
import time
from pathlib import Path

from scripts.pool_interrupt import checkpoint, emit, read, sha
from scripts.pool_probe import verify_round

ROOT = Path(__file__).resolve().parents[1]


def queue(root, stage, device):
    q = root / stage
    q.mkdir()
    task_id = f"{root.name}_{stage}"
    cuda = device == "cuda"

    def cmd(phase, limit):
        return [
            "/usr/bin/timeout",
            "-k",
            "5s",
            f"{limit}s",
            str(ROOT / ".venv/bin/python"),
            "-B",
            str(ROOT / "scripts/pool_interrupt.py"),
            str(root),
            phase,
            device,
        ]

    step = dict(name="solve", argv=cmd(stage, 260))
    if stage == "first":
        step["interrupt"] = dict(
            on_task_pause=True,
            request_argv=cmd("ack", 12),
            checkpoint_check=dict(type="file_exists", path=str(root / "ack.json"), min_size=1),
            require_new_checkpoint=True,
            grace_period_s=3,
            terminate_signal="SIGTERM",
            terminate_grace_s=5,
        )
    task = dict(
        task_id=task_id,
        task_root=str(q / "task"),
        resources=dict(gpu_count=2 if cuda else 0, gpu_exclusive=cuda, gpu_max_tasks_per_gpu=1),
        steps=[step],
    )
    gpu = dict(
        enabled=cuda,
        allowed_indices=[],
        min_free_memory_mb=24000,
        max_utilization_pct=0,
        scan_interval_s=1,
        idle_required_s=5,
        wait_timeout_s=30,
        max_tasks_per_gpu=1,
    )
    emit(
        q / "queue.json",
        schema_version="baseline_queue_v1",
        queue_name=task_id,
        scheduler=dict(max_workers=1, dispatch_policy="fifo", gpu=gpu),
        tasks=[task],
    )
    return task_id


def check_step(step, task, pgid, ack):
    if step["task_id"] != task or step["step"] != "solve" or step["pid"] != pgid:
        raise RuntimeError("unexpected step identity")
    if ack is None:
        if step["state"] != "completed" or step["process_exit_code"] != 0:
            raise RuntimeError("resume did not complete")
        return
    interrupt = step["interrupt"]
    verify = interrupt["verification"]
    if not (
        step["state"] == interrupt["state"] == "interrupted_resumable"
        and step["process_exit_code"] == interrupt["process_exit_code"] == -15
        and interrupt["reason"] == "task_pause"
        and interrupt["terminate_signal"] == "SIGTERM"
        and interrupt["request"]["exit_code"] == 0
        and verify["verified"] is True
        and verify["require_new_checkpoint"] is True
        and isinstance(verify["fresh_paths"], list)
        and str(ack) in verify["fresh_paths"]
    ):
        raise RuntimeError("not a verified Scheduler termination")


def check_terminal(status, rc, first):
    expected = ("paused_tasks", 1, 0) if first else ("completed", 0, 1)
    if (
        rc != 0
        or status["running_tasks"]
        or status["failed_tasks"]
        or status["deleted_tasks"]
        or status["task_count"] != 1
        or (status["state"], status["paused_tasks"], status["completed_tasks"]) != expected
    ):
        raise RuntimeError("unexpected terminal state")


def check_workspace(root, first):
    work = root / "A"
    with (work / ".truth_batch.lock").open("rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if first:
            if (root / "returned.json").exists():
                raise RuntimeError("solver had already returned")
            if checkpoint(root) != read(root / "ack.json")["checkpoint"] or checkpoint(
                root
            ) != read(root / "saved.json"):
                raise RuntimeError("incomplete checkpoint at pause")
        else:
            paths = list((work / "plans").glob("*/plan.json"))
            if len(paths) != 1 or sha(paths[0]) != read(root / "recovered.json")["plan_sha256"]:
                raise RuntimeError("wrong final plan")
    return {
        "lock_free": True,
        "private_attempts": [p.name for p in (work / "scenes").glob(".attempt-*")],
    }


def phase(root, stage, args):
    from scripts.pool_witness import drain, observe, processes

    first = stage == "first"
    cuda = args.device == "cuda"
    task = queue(root, stage, args.device)
    q = root / stage
    store = args.home / "gpu_leases.sqlite3"
    cli = [str(args.scheduler / ".venv/bin/python"), "-B", "-m", "baseline_scheduler"]
    common = [str(q / "queue.json"), "--baseline-root", str(q)]
    run = q / "run"
    opts = dict(cwd=args.scheduler)
    with (q / "preflight.json").open("x") as fd:
        subprocess.run([*cli, "validate", *common], stdout=fd, check=True, **opts)
    check = read(q / "preflight.json")
    if not (
        check["valid"]
        and check["task_count"] == 1
        and check["resolved_scheduler"]["gpu"]["enabled"] == cuda
    ):
        raise RuntimeError("Scheduler rejected queue")
    cmd = [
        *cli,
        "run",
        *common,
        "--lease-owner-id",
        task,
        "--lease-store",
        str(store),
        "--queue-run-root",
        str(run),
    ]
    members = {}
    live = None
    with (
        (q / "runner.log").open("x") as fd,
        subprocess.Popen(cmd, stdout=fd, stderr=subprocess.STDOUT, **opts) as runner,
    ):
        print(stage, "runner", runner.pid, flush=True)
        while runner.poll() is None:
            meta = root / f"{stage}.json"
            if meta.is_file():
                spec = read(meta)
                group = spec["pgid"]
                ids = tuple(spec["ids"])
                if len(ids) != (2 if cuda else 0) or group == os.getpgid(0):
                    raise RuntimeError("unexpected group")
                if live is None:
                    live = observe(store, task, task, expected_ids=ids, active=True)
                    if cuda and live["pid"] != runner.pid:
                        raise RuntimeError("unrelated lease owner")
                    emit(q / "active.json", **live)
                    print("registered", ids, flush=True)
                members.update(processes(group))
                if (
                    first
                    and (root / "saved.json").exists()
                    and (root / "reflections.json").exists()
                ):
                    for name in ["direct", "reflections"]:
                        rep = read(root / f"{name}.json")
                        if members.get(rep["pid"]) != rep["probe"]["start_ticks"]:
                            raise RuntimeError("worker outside task process group")
                    if spec["pid"] not in members or group not in members:
                        raise RuntimeError("coordinator missing")
                    emit(q / "members.json", members=members)
                    with (q / "pause.log").open("x") as log:
                        subprocess.run(
                            [*cli, "task", "pause", "--queue-run-root", str(run), task],
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=12,
                            **opts,
                        )
                    print("pause requested", task, flush=True)
                    break
            time.sleep(0.15)
        rc = runner.wait()
    released = observe(store, task, task, expected_ids=(), active=False)
    emit(q / "released.json", **released)
    if live is None:
        raise RuntimeError(f"no live worker in {q}, runner exit {rc}")
    drained = drain(group, members, cuda=cuda)
    emit(q / "drained.json", **drained)
    files = list(q.rglob("step.json"))
    if len(files) != 1:
        raise RuntimeError("missing or ambiguous step")
    step = read(files[0])
    check_step(step, task, group, root / "ack.json" if first else None)
    status = read(run / "queue_status.json")
    check_terminal(status, rc, first)
    workspace = check_workspace(root, first)
    outcome = dict(
        lease=live,
        released=released,
        drained=drained,
        workspace=workspace,
        step_sha256=sha(files[0]),
        state=step["state"],
        process_exit_code=step["process_exit_code"],
        runner_exit=rc,
        queue_state=status["state"],
        devices=spec["devices"],
        pgid=group,
    )
    if first:
        reports = [read(root / f"{n}.json") for n in ("direct", "reflections")]
        outcome["workers"] = reports
        outcome["exited"] = verify_round(reports, tuple(spec["devices"]), 2)
    else:
        outcome["recovered"] = read(root / "recovered.json")
        if cuda:
            injected = read(root / "before-commit/verified.json")
            if injected["submissions"] != [2, 1, 0] or injected["scheduler_pair"] != list(ids):
                raise RuntimeError("commit probe failed")
            outcome["commit_probe_sha256"] = sha(root / "before-commit/verified.json")
    emit(q / "verified.json", **outcome)
    print("verified", stage, step["state"], status["state"], flush=True)
    return outcome


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheduler", type=Path, required=True)
    p.add_argument("--home", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    args.home = args.home.resolve(strict=True)
    args.scheduler = args.scheduler.resolve(strict=True)
    if not (args.home / "gpu_leases.sqlite3").is_file():
        raise FileNotFoundError("shared lease store required")
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    root = Path(tempfile.mkdtemp(dir=args.home / "standalone_runs", prefix="sionnasim_pool_"))
    print(root, flush=True)
    first = phase(root, "first", args)
    resume = phase(root, "resume", args)
    emit(
        root / "verified.json",
        device=args.device,
        first=first,
        resume=resume,
        checkpoint=read(root / "saved.json"),
        submissions=[len(first["workers"]), *resume["recovered"]["submissions"]],
    )
    print("report", sha(root / "verified.json"), flush=True)


if __name__ == "__main__":
    main()
