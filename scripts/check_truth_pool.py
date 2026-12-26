"""Inject a coordinator failure on two tiny fixture scenes. CUDA requires a Scheduler lease."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from unittest.mock import patch

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class InterruptedCommit(RuntimeError):
    pass


def check(out: Path, device: str):
    from scripts.pool_probe import measured_solve, scheduler_pair, verify_round
    from sionna_measurement_sim.app import truth_batch as batch
    from sionna_measurement_sim.io.stage_store import checksum, open_truth, write_record

    raw = yaml.safe_load(Path("config/stages/truth.yaml").read_bytes())
    if (raw["input"]["max_bs"], raw["input"]["max_ue"], raw["grid"]["count"], raw["snapshots"]) != (
        1,
        2,
        48,
        2,
    ):
        raise ValueError("requires the original two-link fixture")
    lease = scheduler_pair() if device == "cuda" else ()
    plan = batch.resolve_device_plan(device, min_gpus=2)
    if device == "cuda" and (not plan.managed or plan.gpu_ids != lease):
        raise RuntimeError("effective device plan differs from Scheduler pair")
    out.mkdir(parents=True, exist_ok=False)
    jobs, work = out / "jobs.json", out / "A"
    names = ["direct", "reflections"]
    scenes = []
    for depth, name in enumerate(names):
        spec = dict(raw, rt={"max_depth": depth}, input=dict(raw["input"], scene_id=name))
        scenes.append({"scene_id": name, "split": "validation", "spec": spec})
    write_record(jobs, {"scenes": scenes})

    original_commit = batch._commit
    submit = batch.DevicePool.submit_on
    futures = []
    saved = {}
    rejected = []

    def track(pool, slot, fn, *args):
        if pool.plan.devices != plan.devices:
            raise RuntimeError("device plan changed during recovery")
        pair = (slot, dict(plan.devices)[slot]) if slot is not None else None
        future = submit(pool, slot, measured_solve, fn, pair, *args)
        futures.append((args[0].input.scene_id, future))
        return future

    def interrupt(job, bucket, staged, ref):
        if saved:
            rejected.append(job.task.scene_id)
            raise InterruptedCommit()
        done = original_commit(job, bucket, staged, ref)
        saved[job.task.scene_id] = done
        return done

    def run():
        return batch.run_truth_batch(jobs, work, device=device, workers=2)

    with patch.object(batch.DevicePool, "submit_on", track):
        with patch.object(batch, "_commit", interrupt):
            try:
                run()
            except InterruptedCommit:
                pass
            else:
                raise RuntimeError("failure injection did not fire")
        if (
            len(futures) != 2
            or len(saved) != 1
            or len(rejected) != 1
            or list((work / "plans").glob("*/plan.json"))
        ):
            raise RuntimeError("partial result leaked or checkpoint missing")
        reports = [dict(scene_id=name, **future.result()[1]) for name, future in futures]
        first_exit = verify_round(reports, plan.devices, expected=2)
        counts = [len(futures)]
        result = run()
        if [name for name, _ in futures[2:]] != rejected:
            raise RuntimeError("unexpected work during recovery")
        counts.append(len(futures) - sum(counts))
        sha = checksum(result)
        resume = dict(scene_id=futures[2][0], **futures[2][1].result()[1])
        resume_exit = verify_round([resume], plan.devices, expected=1)
        if run() != result or checksum(result) != sha or len(futures) != 3:
            raise RuntimeError("completed checkpoints were not reused")

    counts.append(len(futures) - sum(counts))
    entries = json.loads(result.read_bytes())["scenes"]
    if [e["scene_id"] for e in entries] != names:
        raise RuntimeError("unexpected result order")
    for item in entries:
        ref = open_truth(result.parent / item["truth_dir"])
        if (
            ref.manifest_sha256 != item["manifest_sha256"]
            or saved.get(item["scene_id"], ref) != ref
        ):
            raise RuntimeError("checkpoint not preserved")
    record = dict(
        device=device,
        first=reports,
        resumed=resume,
        preserved=list(saved),
        failed_commit=rejected,
        plan=str(result),
        plan_sha256=sha,
        submissions=counts,
        device_plan=plan.summary(),
        scheduler_pair=list(lease),
        parent_mask=os.getenv("CUDA_VISIBLE_DEVICES"),
        coordinator_pid=os.getpid(),
        first_exit=first_exit,
        resume_exit=resume_exit,
        fault="before_second_commit",
        scheduler_release_verified=False,
        scheduler_cancel_verified=False,
    )
    write_record(out / "verified.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = p.parse_args()
    out = args.output.resolve()
    os.chdir(ROOT)
    print(json.dumps(check(out, args.device)))


if __name__ == "__main__":
    main()
