"""Resume independent whole-scene V3 simulations. Only finished cohorts have a QA plan."""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
from collections import deque
from concurrent.futures import FIRST_COMPLETED, wait
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from sionna_measurement_sim.app.simulate import _simulate, simulate
from sionna_measurement_sim.config.truth_spec import TruthSpec
from sionna_measurement_sim.domain.stages import TruthRef
from sionna_measurement_sim.domain.topology import (
    resolve_link_roles,
    resolve_role_topology,
    resolved_global_indices,
)
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.label_parser import load_role_topology_from_label
from sionna_measurement_sim.io.manifest import scene_input_digests
from sionna_measurement_sim.io.solve_groups import (
    PendingScenes,
    bind_scenes,
    reject_shard_workspace,
)
from sionna_measurement_sim.io.split_identity import SplitIdentity
from sionna_measurement_sim.io.stage_provenance import producer
from sionna_measurement_sim.io.stage_store import (
    canonical,
    checksum,
    digest,
    open_truth,
    publication,
    write_record,
)
from sionna_measurement_sim.postprocess.stage_qa import Plan, Scene, _axis_digest
from sionna_measurement_sim.runtime.devices import (
    DevicePlan,
    DevicePool,
    current_device_report,
    require_worker_device,
    resolve_device_plan,
)


class Task(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    scene_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    spec: TruthSpec


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenes: list[Task] = Field(min_length=1)


@dataclass(frozen=True)
class _Job:
    task: Task
    inputs: dict[str, str]
    producer: dict
    tx: np.ndarray
    rx: np.ndarray
    tx_positions: np.ndarray
    rx_positions: np.ndarray
    backend: str

    @property
    def identity(self) -> str:
        return digest(
            {
                "spec": self.task.spec.model_dump(mode="json"),
                "inputs": self.inputs,
                "producer": self.producer,
                "solver_backend": self.backend,
            }
        )


def _inputs(spec: TruthSpec) -> dict[str, str]:
    return scene_input_digests(Path(spec.input.scene_file), Path(spec.input.label_file))


def _prepare(batch: Batch, device: str = "cpu") -> list[_Job]:
    jobs = []
    seen = set()
    sources = SplitIdentity(batch.scenes)
    current = producer("truth")
    for task in batch.scenes:
        spec = task.spec
        if task.scene_id != spec.input.scene_id or task.scene_id in seen:
            raise ValueError(f"duplicate or inconsistent scene ID: {task.scene_id}")
        seen.add(task.scene_id)
        inputs = _inputs(spec)
        inp = spec.input
        sources.check(task, inputs, inp.model_dump())
        topology = load_role_topology_from_label(
            inp.label_file,
            max_bs=inp.max_bs,
            max_ue=inp.max_ue,
            ue_indices=spec.ue_indices,
        )
        tx, rx = resolved_global_indices(topology, resolve_link_roles(spec.direction))
        if not len(tx) or not len(rx):
            raise ValueError(f"empty link plan: {task.scene_id}")
        physical = resolve_role_topology(topology, resolve_link_roles(spec.direction))
        jobs.append(
            _Job(
                task,
                inputs,
                current,
                tx,
                rx,
                physical.tx_positions_m,
                physical.rx_positions_m,
                device.partition(":")[0],
            )
        )
    return jobs


def _verify(job: _Job, directory: Path, pinned: str) -> tuple[TruthRef, str]:
    """Reopen the entire publication and check coverage against the input label file."""
    manifest = directory / "manifest.json"
    if directory.is_symlink() or manifest.is_symlink() or checksum(manifest) != pinned:
        raise ValueError("missing or inconsistent manifest pin")
    ref = open_truth(directory)
    record = json.loads(manifest.read_bytes())
    recipe = record["recipe"]
    spec = job.task.spec
    if (
        ref.manifest_sha256 != pinned
        or record["producer"] != job.producer
        or recipe["inputs"] != job.inputs
        or recipe["spec"] != spec.model_dump(mode="json")
        or recipe.get("solver_backend") != job.backend
        or "sharding" in recipe
        or recipe["links"] != "tx_major_rx_minor"
        or recipe["time_model"] != "frozen_geometry_doppler"
        or tuple(record["products"]) != spec.products
        or recipe["gain_normalization"] != "none"
        or recipe["coefficient_reference"] != "baseband_including_carrier_phase"
    ):
        raise ValueError(f"wrong truth identity: {job.task.scene_id}")
    with open_h5_read(directory / "truth.h5") as h5:
        axis = _axis_digest(h5, recipe)
        shape = (len(job.tx), len(job.rx))
        if (
            h5["scene/coordinate_system"].asstr()[()] != spec.input.coordinate_system
            or h5["scene/map_id"].asstr()[()] != spec.input.map_id
            or not np.all(h5["links/scene_id"].asstr()[:] == job.task.scene_id)
            or not np.all(h5["links/tx_id"][:].reshape(shape) == job.tx[:, None])
            or not np.all(h5["links/rx_id"][:].reshape(shape) == job.rx[None, :])
        ):
            raise ValueError(f"incomplete endpoint coverage: {job.task.scene_id}")
        for endpoint, expected in [
            ("tx", job.tx_positions[:, None, :]),
            ("rx", job.rx_positions[None, :, :]),
        ]:
            if not np.all(h5[f"devices/{endpoint}_positions_m"][:].reshape(*shape, 3) == expected):
                raise ValueError("wrong endpoint positions")
    return ref, axis


def _checkpoint(job: _Job, root: Path) -> tuple[Path, TruthRef | None]:
    """The manifest digest in the committed directory name pins even interrupted batches."""
    bucket = root / "scenes" / job.identity
    bucket.mkdir(parents=True, exist_ok=True)
    if bucket.resolve() != bucket:
        raise ValueError("indirect scene directory")
    saved = None
    for candidate in sorted(bucket.glob("t-*")):
        pin = candidate.name.split("-")[1]
        try:
            ref = _verify(job, candidate, pin)[0]
        except (FileNotFoundError, NotADirectoryError, ValueError, KeyError, TypeError):
            # Stale/corrupt versions stay in place, including their original manifest pin.
            continue
        if saved is not None and saved.manifest_sha256 != ref.manifest_sha256:
            raise ValueError(f"ambiguous valid publications for {job.identity}")
        saved = ref
    return bucket, saved


def _commit(job: _Job, bucket: Path, staged: Path, ref: TruthRef) -> TruthRef:
    """Only the locked coordinator can turn an attempt into a resumable checkpoint."""
    if _verify(job, staged, ref.manifest_sha256)[0] != ref:
        raise ValueError("unexpected simulator publication")
    target = bucket / f"t-{ref.manifest_sha256}-{uuid4().hex}"
    staged.rename(target)
    return TruthRef(target, ref.truth_id, ref.manifest_sha256)


def _acquire(job: _Job, root: Path, device: str, gpu_ids: tuple[int, ...]) -> TruthRef:
    bucket, saved = _checkpoint(job, root)
    if saved is not None:
        return saved
    with TemporaryDirectory(dir=bucket, prefix=".attempt-") as attempt:
        staged = Path(attempt) / "truth"
        ref = simulate(job.task.spec, staged, device=device, gpu_ids=gpu_ids)
        return _commit(job, bucket, staged, ref)


def _solve_bound(
    spec: TruthSpec, staged: Path, backend: str, index: int | None
) -> tuple[TruthRef, dict]:
    """DevicePool owns the binding. Running simulate() here would spawn a nested pool."""
    require_worker_device(backend, index)
    ref = _simulate(spec, staged, backend)
    import mitsuba as mi

    report = dict(current_device_report(), rt_backend=mi.variant())
    if not mi.variant().startswith("cuda_" if backend == "cuda" else "llvm_"):
        raise RuntimeError(f"unexpected RT backend: {report}")
    return ref, report


def _parallel(
    jobs: list[_Job], root: Path, plan: DevicePlan, workers: int
) -> list[TruthRef]:
    refs = {}
    todo = deque()
    for pos, job in enumerate(jobs):
        bucket, saved = _checkpoint(job, root)
        if saved is None:
            todo.append((pos, bucket))
        else:
            refs[pos] = saved
    if not todo:
        return [refs[i] for i in range(len(jobs))]

    width = min(workers, len(todo))
    available = deque(plan.gpu_ids[:width] if plan.devices else [None] * width)
    expected_uuids = dict(plan.devices)
    pending = {}
    # On cancellation first reap the workers, then remove private attempts, then unlock.
    with (
        TemporaryDirectory(dir=root / "scenes", prefix=".attempt-") as scratch,
        DevicePool(plan, cpu_workers=width) as pool,
    ):
        while todo or pending:
            # A sibling can finish (or fail) while the coordinator validates a result.
            while available and todo and not any(f.done() for f in pending):
                index = available.popleft()
                pos, bucket = todo.popleft()
                job = jobs[pos]
                staged = Path(scratch) / str(pos)
                future = pool.submit_on(
                    index, _solve_bound, job.task.spec, staged, job.backend, index
                )
                pending[future] = (pos, bucket, staged, index)
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            # Drain this whole completion set before refilling any slot.
            for future in done:
                pos, bucket, staged, index = pending.pop(future)
                ref, report = future.result()
                binding = report["physical_gpu_id"], report["gpu_uuid"]
                if binding != (index, expected_uuids.get(index)):
                    raise RuntimeError(f"unexpected device binding: {report}")
                job = jobs[pos]
                refs[pos] = _commit(job, bucket, staged, ref)
                logging.getLogger(__name__).info("scene=%s worker=%s", job.task.scene_id, report)
                available.append(index)
    return [refs[i] for i in range(len(jobs))]


def _publish(
    root: Path,
    jobs: list[_Job],
    refs: list[TruthRef],
    source: Path,
    frozen: bytes,
    pending: PendingScenes,
) -> Path:
    """Publish only after a second validation pass, including hits from previous runs."""
    scenes = []
    axis = None
    plans = root / "plans"
    for job, ref in zip(jobs, refs, strict=True):
        current, key = _verify(job, ref.directory, ref.manifest_sha256)
        if current != ref or (axis is not None and axis != key):
            raise ValueError(f"truth changed or incompatible axes: {job.task.scene_id}")
        axis = key
        scenes.append(
            Scene(
                scene_id=job.task.scene_id,
                split=job.task.split,
                expected_links=len(job.tx) * len(job.rx),
                manifest_sha256=ref.manifest_sha256,
                truth_dir=Path(os.path.relpath(ref.directory, plans / "version")),
            )
        )
    if (
        any(_inputs(job.task.spec) != job.inputs for job in jobs)
        or producer("truth") != jobs[0].producer
        or source.read_bytes() != frozen
    ):
        raise ValueError("inputs, producer or plan changed during batch")
    record = Plan(scenes=scenes).model_dump(mode="json")
    plans.mkdir(parents=True, exist_ok=True)
    if plans.resolve() != plans:
        raise ValueError("indirect plan directory")
    prefix = digest(record)
    for existing in sorted(plans.glob(prefix + "-*/plan.json")):
        if existing.resolve() != existing:
            continue
        try:
            if existing.read_bytes() == canonical(record) + b"\n":
                return existing
        except (FileNotFoundError, IsADirectoryError):
            continue
    destination = plans / f"{prefix}-{uuid4().hex}"
    with publication(destination) as target:
        write_record(target / "plan.json", record)
        pending.verify()
    return destination / "plan.json"


@contextmanager
def _locked_workspace(work_dir: Path):
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".truth_batch.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"truth batch already active: {root}") from exc
        yield root


def run_truth_batch(
    plan_path: Path,
    work_dir: Path,
    *,
    device: str = "cpu",
    gpu_ids: tuple[int, ...] = (),
    workers: int = 1,
) -> Path:
    """Run under a single workspace lock. Parallel execution is opt-in."""
    if type(workers) is not int or workers < 1:
        raise ValueError("workers must be a positive integer")
    source = Path(plan_path)
    with _locked_workspace(work_dir) as root:
        reject_shard_workspace(root)
        frozen = source.read_bytes()
        request = Batch.model_validate_json(frozen)
        # Reject invalid devices before persisting a backend, even for an all-hit
        # serial request. The parallel pool uses this exact authorized mapping.
        device_plan = resolve_device_plan(device, gpu_ids=gpu_ids, min_gpus=workers)
        if workers > 1 and device_plan.devices and not device_plan.managed:
            raise RuntimeError("parallel CUDA requires a scheduler GPU lease")
        jobs = _prepare(request, device)
        pending = bind_scenes(
            root,
            {
                job.task.scene_id: {
                    "split": job.task.split,
                    "tx_ids": job.tx.tolist(),
                    "rx_ids": job.rx.tolist(),
                    "seed": job.task.spec.seed,
                    "solver_backend": job.backend,
                    "request_sha256": digest(
                        {"spec": job.task.spec.model_dump(mode="json"), "inputs": job.inputs}
                    ),
                }
                for job in jobs
            },
        )
        if workers == 1:
            refs = [_acquire(job, root, device, gpu_ids) for job in jobs]
        else:
            refs = _parallel(jobs, root, device_plan, workers)
        pending.verify()
        plan = _publish(root, jobs, refs, source, frozen, pending)
        pending.complete()
        return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-ids", type=int, nargs="+", default=[])
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Parallel scene slots. CUDA needs one leased physical GPU per slot.",
    )
    args = parser.parse_args()
    if args.workers > 1:
        logging.basicConfig(level=logging.INFO)
    path = run_truth_batch(
        args.plan,
        args.work_dir,
        device=args.device,
        gpu_ids=tuple(args.gpu_ids),
        workers=args.workers,
    )
    print(json.dumps({"plan": str(path), "sha256": checksum(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
