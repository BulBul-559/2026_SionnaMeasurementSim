"""Two-scene, real Scheduler interrupt fixture. Only use via check_scheduler_pool."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def emit(path: Path, **record):
    # A reader of the rendezvous never sees a half-written JSON file.
    tmp = path.with_suffix(".writing")
    with tmp.open("x") as fd:
        json.dump(record, fd, allow_nan=False)
    os.link(tmp, path)
    tmp.unlink()


def read(path):
    return json.loads(path.read_bytes())


def wait_file(path, limit):
    until = time.monotonic() + limit
    while not path.is_file():
        if time.monotonic() >= until:
            raise TimeoutError(path)
        time.sleep(0.005)
    return read(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(root):
    work = root / "A"
    saved = list((work / "scenes").glob("*/t-*"))
    if len(saved) != 1 or list((work / "plans").glob("*/plan.json")):
        raise RuntimeError("expected one checkpoint and no plan")
    target = saved[0]
    return dict(
        directory=str(target),
        files={p.name: sha(p) for p in target.iterdir() if p.is_file()},
        jobs=sha(root / "jobs.json"),
        pending=sha(work / "pending-scenes.json"),
    )


def acknowledge(root):
    # Scheduler invokes this as a short independent process in the same lease.
    from scripts.pool_probe import _start_ticks

    state = checkpoint(root)
    if state != read(root / "saved.json"):
        raise RuntimeError("checkpoint changed before pause")
    for name in ("direct", "reflections"):
        report = read(root / f"{name}.json")
        if _start_ticks(report["pid"]) != report["probe"]["start_ticks"]:
            raise RuntimeError("missing live worker")
    emit(root / "release.json", time_ns=time.monotonic_ns())
    entered = wait_file(root / "entered.json", 5)
    if entered["pid"] != report["pid"] or (root / "returned.json").exists():
        raise RuntimeError("solver not in flight")
    emit(root / "ack.json", checkpoint=state, entered=entered)


def gated_solve(root, solve, pair, *args):
    """Rendezvous immediately before a real PathSolver call in the second child."""
    import resource

    from scripts.pool_probe import _Sampler, _start_ticks, measured_solve
    from sionna_measurement_sim.adapters.sionna_rt import rt_solver
    from sionna_measurement_sim.runtime.devices import current_device_report

    if args[0].input.scene_id == "direct":
        result = measured_solve(solve, pair, *args)
        emit(root / "direct.json", **result[1])
        return result
    build = rt_solver._build_scene

    def scene(*a, **kw):
        sc, modules, tx, rx = build(*a, **kw)
        factory = modules["PathSolver"]

        def instrumented():
            solver = factory()

            def invoke(**inputs):
                import mitsuba as mi

                pid = os.getpid()
                info = dict(current_device_report(), rt_backend=mi.variant())
                probe = dict(
                    start_ticks=_start_ticks(pid),
                    rss_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
                if pair is not None:
                    sample = _Sampler(pid, pair[1])
                    sample._sample(final=True)
                    probe.update(
                        sampled_pid=pid,
                        sampled_uuid=sample.uuid,
                        process_memory_sample_peak_mib=sample.peak_mib,
                        positive_samples=sample.samples,
                    )
                emit(root / "reflections.json", **info, probe=probe)
                wait_file(root / "release.json", 150)
                emit(root / "entered.json", pid=pid, time_ns=time.monotonic_ns())
                try:
                    return solver(**inputs)
                finally:
                    emit(root / "returned.json", time_ns=time.monotonic_ns())

            return invoke

        return sc, dict(modules, PathSolver=instrumented), tx, rx

    with patch.object(rt_solver, "_build_scene", scene):
        solve(*args)
    raise RuntimeError("missed interrupt window")


def fixture(root):
    import yaml

    from sionna_measurement_sim.io.stage_store import write_record

    raw = yaml.safe_load(Path("config/stages/truth.yaml").read_bytes())
    if (raw["input"]["max_bs"], raw["input"]["max_ue"], raw["grid"]["count"], raw["snapshots"]) != (
        1,
        2,
        48,
        2,
    ):
        raise ValueError("requires original fixture")
    scenes = []
    for depth, name in enumerate(("direct", "reflections")):
        spec = dict(raw, rt={"max_depth": depth}, input=dict(raw["input"], scene_id=name))
        scenes.append(dict(scene_id=name, split="validation", spec=spec))
    write_record(root / "jobs.json", dict(scenes=scenes))


def run(root, phase, device):
    from scripts.pool_probe import measured_solve, scheduler_pair, verify_round
    from sionna_measurement_sim.app import truth_batch as batch
    from sionna_measurement_sim.io.stage_store import open_truth

    ids = scheduler_pair() if device == "cuda" else ()
    plan = batch.resolve_device_plan(device, min_gpus=2)
    if plan.gpu_ids != ids or (ids and not plan.managed):
        raise RuntimeError("device plan differs from lease")
    emit(root / f"{phase}.json", pid=os.getpid(), pgid=os.getpgid(0), ids=ids, devices=plan.devices)
    if phase == "first":
        fixture(root)
    elif checkpoint(root) != read(root / "saved.json"):
        raise RuntimeError("checkpoint changed before resume")

    submitted = []
    submit = batch.DevicePool.submit_on
    commit = batch._commit

    def track(pool, slot, fn, *args):
        if pool.plan.devices != plan.devices:
            raise RuntimeError("device plan changed")
        pair = (slot, dict(plan.devices)[slot]) if ids else None
        call = (gated_solve, root) if phase == "first" else (measured_solve,)
        future = submit(pool, slot, *call, fn, pair, *args)
        submitted.append((args[0].input.scene_id, future))
        return future

    def remember(job, *args):
        result = commit(job, *args)
        if job.task.scene_id != "direct" or open_truth(result.directory) != result:
            raise RuntimeError("invalid first commit")
        emit(root / "saved.json", **checkpoint(root))
        return result

    def solve():
        return batch.run_truth_batch(root / "jobs.json", root / "A", device=device, workers=2)

    with patch.object(batch.DevicePool, "submit_on", track):
        if phase == "first":
            with patch.object(batch, "_commit", remember):
                solve()
            raise RuntimeError("no interruption")
        result = solve()
        if [s for s, _ in submitted] != ["reflections"]:
            raise RuntimeError("unexpected recovery work")
        report = submitted[0][1].result()[1]
        exited = verify_round([report], plan.devices, 1)
        pin = sha(result)
        if solve() != result or sha(result) != pin or len(submitted) != 1:
            raise RuntimeError("plan not reused")
    rows = read(result)["scenes"]
    if [r["scene_id"] for r in rows] != ["direct", "reflections"] or (
        root / "A/pending-scenes.json"
    ).exists():
        raise RuntimeError("incomplete recovery")
    saved = read(root / "saved.json")
    for row in rows:
        target = (result.parent / row["truth_dir"]).resolve()
        if open_truth(target).manifest_sha256 != row["manifest_sha256"]:
            raise RuntimeError("corrupt truth")
        if row["scene_id"] == "direct" and (
            str(target) != saved["directory"]
            or {p.name: sha(p) for p in target.iterdir() if p.is_file()} != saved["files"]
        ):
            raise RuntimeError("first truth changed")
    emit(
        root / "recovered.json",
        resumed=report,
        exited=exited,
        plan=str(result),
        plan_sha256=pin,
        submissions=[1, 0],
    )
    if ids:
        from scripts.check_truth_pool import check

        check(root / "before-commit", device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("phase", choices=("first", "resume", "ack"))
    parser.add_argument("device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.phase == "ack":
        acknowledge(args.root)
    else:
        run(args.root, args.phase, args.device)
