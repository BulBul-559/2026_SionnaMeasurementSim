"""Checkpoint one V3 truth simulation using fixed, non-overlapping UE solves."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import yaml

from sionna_measurement_sim.app.truth_batch import (
    Batch,
    Task,
    _acquire,
    _inputs,
    _Job,
    _locked_workspace,
    _prepare,
    _verify,
)
from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.domain.stages import TruthData, TruthRef
from sionna_measurement_sim.io.solve_groups import SolvePlan, bind_groups
from sionna_measurement_sim.io.stage_provenance import producer
from sionna_measurement_sim.io.stage_shards import Piece, publish_assembled
from sionna_measurement_sim.io.stage_store import checksum
from sionna_measurement_sim.runtime.devices import resolve_device_plan


def _partition(job: _Job, root: Path, width: int | None) -> tuple[SolvePlan, list[_Job]]:
    spec = job.task.spec
    uplink = spec.direction == "uplink"
    if not uplink and spec.bs.orientation_mode != "fixed":
        raise ValueError("downlink sharding requires fixed BS pointing")
    ids = job.tx if uplink else job.rx
    plan = bind_groups(
        root,
        spec=spec.model_dump(mode="json"),
        inputs=job.inputs,
        solver_backend=job.backend,
        ue_indices=ids.tolist(),
        bs_indices=(job.rx if uplink else job.tx).tolist(),
        width=width,
    )
    result = []
    start = 0
    for group in plan.groups:
        selection = slice(start, start + len(group))
        start += len(group)
        indices = ids[selection]
        sub = TruthSpec.model_validate(dict(spec.model_dump(), ue_indices=group))
        task = job.task.model_copy(update={"spec": sub})
        if uplink:
            part = replace(job, task=task, tx=indices, tx_positions=job.tx_positions[selection])
        else:
            part = replace(job, task=task, rx=indices, rx_positions=job.rx_positions[selection])
        result.append(part)
    return plan, result


def _assemble(
    full: _Job,
    jobs: list[_Job],
    refs: list[TruthRef],
    output: Path,
    source: Path,
    frozen: bytes,
    plan: SolvePlan,
) -> TruthRef:
    spec = full.task.spec
    parts = []
    pieces = []
    common = None
    for job, ref in zip(jobs, refs, strict=True):
        current, _ = _verify(job, ref.directory, ref.manifest_sha256)
        recipe = json.loads((ref.directory / "manifest.json").read_bytes())["recipe"]
        indices = recipe.pop("spec")["ue_indices"]
        if current != ref or (common is not None and recipe != common):
            raise ValueError("incompatible truth shards")
        common = recipe
        parts.append(
            {
                "ue_indices": indices,
                "truth_id": ref.truth_id,
                "manifest_sha256": ref.manifest_sha256,
            }
        )
        pieces.append(Piece(ref, len(indices)))
    if not parts:
        raise ValueError("no shards")
    combined = dict(
        common,
        spec=spec.model_dump(mode="json"),
        sharding={
            "policy": "fixed_ue_solves_v1",
            "solve_plan_sha256": plan.sha256,
            "seed_per_solve": spec.seed,
            "parts": parts,
        },
    )

    def recheck() -> None:
        plan.verify()
        if (
            source.read_bytes() != frozen
            or producer("truth") != full.producer
            or _inputs(spec) != full.inputs
        ):
            raise ValueError("inputs, producer or plan changed during assembly")
        for ref in refs:
            manifest = ref.directory / "manifest.json"
            payload = ref.directory / "truth.h5"
            if (
                ref.directory.resolve() != ref.directory
                or manifest.is_symlink()
                or payload.is_symlink()
                or checksum(manifest) != ref.manifest_sha256
                or checksum(payload) != json.loads(manifest.read_bytes())["file"]["sha256"]
            ):
                raise ValueError("shard changed during assembly")

    return publish_assembled(
        output, TruthData({}, combined, spec.products), pieces, full.tx, full.rx, recheck
    )


def run_truth_shards(
    config: Path,
    work_dir: Path,
    output_dir: Path,
    ue_per_shard: int | None = None,
    *,
    device: str = "cpu",
    gpu_ids: tuple[int, ...] = (),
) -> TruthRef:
    """Resume verified slices only. A different partition defines a new experiment."""
    if ue_per_shard is not None and (type(ue_per_shard) is not int or ue_per_shard < 1):
        raise ValueError("ue_per_shard must be a positive integer")
    dest = Path(output_dir)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    root = Path(work_dir).resolve()
    target = dest.resolve()
    if target.is_relative_to(root) or root.is_relative_to(target):
        raise ValueError("use separate work and publication directories")
    resolve_device_plan(device, gpu_ids=gpu_ids)
    source = Path(config)
    frozen = source.read_bytes()
    spec = TruthSpec.model_validate(yaml.safe_load(frozen))
    task = Task(scene_id=spec.input.scene_id, split="unsplit", spec=spec)
    with _locked_workspace(root):
        (full,) = _prepare(Batch(scenes=[task]), device)
        plan, jobs = _partition(full, root, ue_per_shard)
        refs = [_acquire(job, root, device, gpu_ids) for job in jobs]
        plan.verify()
        return _assemble(full, jobs, refs, target, source, frozen, plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--ue-per-shard", type=int, help="Required initially. Omit to resume the fixed groups."
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[])
    args = parser.parse_args()
    ref = run_truth_shards(
        args.config,
        args.work_dir,
        args.output_dir,
        args.ue_per_shard,
        device=args.device,
        gpu_ids=tuple(args.gpu_ids),
    )
    print(json.dumps({"truth_id": ref.truth_id, "manifest_sha256": ref.manifest_sha256}))


if __name__ == "__main__":
    main()
