"""Coordinate a sealed matrix of independent V3 observations without modifying A."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import h5py
import numpy as np

from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.observation_index import frame_ranges
from sionna_measurement_sim.domain.stages import ObservationData, ObsRef, TruthRef
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.split_identity import SplitIdentity
from sionna_measurement_sim.io.stage_alignment import planned_ids
from sionna_measurement_sim.io.stage_provenance import producer
from sionna_measurement_sim.io.stage_store import (
    canonical,
    checksum,
    digest,
    open_obs,
    open_truth,
    publication,
    write_record,
)
from sionna_measurement_sim.postprocess.stage_qa import Plan, Scene

_SCHEMA = "sionna_observation_batch_v1"
_SHA = re.compile("[a-f0-9]{64}")


@dataclass(frozen=True)
class ObservationEntry:
    scene_id: str
    split: str
    recipe_id: str
    spec: dict
    selected_observation_ids: tuple[int, ...] | None
    truth: TruthRef
    obs: ObsRef

    @property
    def trial_id(self) -> int:
        return self.spec["trial_id"]


@dataclass(frozen=True)
class ObservationBatch:
    plan: Path
    plan_sha256: str
    entries: tuple[ObservationEntry, ...]


def _pinned(path: Path, pin: str) -> dict:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != pin:
        raise ValueError(f"digest mismatch: {path}")
    record = json.loads(raw)
    if not isinstance(record, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return record


def _recipes(rows: list[dict], *, frozen: bool = False) -> dict[str, dict]:
    if not isinstance(rows, list) or not rows:
        raise ValueError("require a nonempty observation recipe list")
    result = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) not in (
            {"spec"},
            {"spec", "selected_observation_ids"},
        ):
            raise ValueError("invalid observation recipe fields")
        parsed = parse_observation(row["spec"])
        # Read old releases under their own declaration. A later optional field
        # must not silently change an existing recipe digest or observation ID.
        spec = row["spec"] if frozen else parsed.model_dump(mode="json")
        if not frozen and "groups" in spec:
            spec["groups"] = sorted(sorted(g) for g in spec["groups"])
        item = {"spec": spec}
        if "selected_observation_ids" in row:
            ids = row["selected_observation_ids"]
            if not isinstance(ids, list) or not ids:
                raise ValueError("empty or invalid selected_observation_ids")
            planned_ids(row, len(ids))
            if len(set(ids)) != len(ids):
                raise ValueError("repeated selected observation")
            item["selected_observation_ids"] = ids
        key = digest(item)
        if key in result:
            raise ValueError("duplicate observation recipe")
        result[key] = item
    return result


def _cohort(plan: Path, pin: str, recipes: dict[str, dict]) -> list[tuple[Scene, TruthRef]]:
    """Verify A once per scene, including plan membership and split disjointness."""
    cohort = Plan.model_validate(_pinned(plan, pin))
    sources = SplitIdentity(cohort.scenes)
    scenes, truths, result = set(), set(), []
    for item in cohort.scenes:
        directory = (plan.parent / item.truth_dir).resolve(strict=True)
        manifest = directory / "manifest.json"
        if manifest.is_symlink():
            raise ValueError("indirect truth manifest")
        record = _pinned(manifest, item.manifest_sha256)
        parent = open_truth(directory)
        if (
            item.scene_id in scenes
            or parent.truth_id in truths
            or item.manifest_sha256 != parent.manifest_sha256
        ):
            raise ValueError("duplicate or changed scene in A plan")
        scenes.add(item.scene_id)
        truths.add(parent.truth_id)
        recipe = record["recipe"]
        if "spec" in recipe and recipe["spec"]["input"]["scene_id"] != item.scene_id:
            raise ValueError("truth recipe scene ID mismatch")
        inputs = recipe.get("inputs")
        if inputs and (
            not isinstance(inputs, dict)
            or not all(isinstance(v, str) and _SHA.fullmatch(v) for v in inputs.values())
        ):
            raise ValueError("invalid source digests")
        sources.check_recipe(item, recipe)
        with open_h5_read(directory / "truth.h5") as t:
            nl = len(t["links/link_id"])
            # open_truth has already checked that all rows belong to one scene.
            if t["links/scene_id"].asstr()[0] != item.scene_id:
                raise ValueError("truth scene ID mismatch")
            if item.expected_links is not None and nl != item.expected_links:
                raise ValueError("planned link count mismatch")
            if t["links/direction"].asstr()[()] != "uplink":
                raise ValueError("observation batch requires uplink truth")
            n = nl * len(t["axes/time_s"])
            for row in recipes.values():
                spec = row["spec"]
                if spec.get("channel_evolution") == "path_doppler":
                    from sionna_measurement_sim.io.channel_source import require_doppler

                    require_doppler(t)
                if spec.get("iq") or spec["protocol"].startswith("nr_pusch"):
                    if "channel/cir" not in t:
                        raise ValueError("observation requires published CIR")
                elif "channel/cfr" not in t and "channel/cir" not in t:
                    raise ValueError("truth has no channel product")
                if "selected_observation_ids" in row:
                    # Cheap preflight for two-UE plans. open_obs reconstructs the
                    # real group, endpoint and snapshot associations before use.
                    size = n // 2 if "groups" in spec else n
                    if max(row["selected_observation_ids"]) >= size:
                        raise ValueError(f"selected observation outside plan: {item.scene_id}")
        result.append((item, parent))
    return result


def _verified(path: Path, pin: str, truth: TruthRef, request: dict, version: dict) -> ObsRef:
    manifest = path / "manifest.json"
    if path.is_symlink() or manifest.is_symlink():
        raise ValueError("indirect observation artifact")
    record = _pinned(manifest, pin)
    actual = record["recipe"]
    keys = ("spec", "selected_observation_ids")
    if (
        record["producer"] != version
        or actual["replay"] is not None
        or canonical({k: actual[k] for k in keys if k in actual}) != canonical(request)
    ):
        raise ValueError("wrong observation recipe or producer")
    ref = open_obs(path, truth)
    if ref.manifest_sha256 != pin:
        raise ValueError("observation changed during validation")
    return ref


def _row(base: Path, item: Scene, recipe_id: str, obs: ObsRef) -> dict:
    return {
        "scene_id": item.scene_id,
        "split": item.split,
        "recipe_id": recipe_id,
        "truth_id": obs.truth_id,
        "truth_manifest_sha256": obs.truth_manifest_sha256,
        "obs_dir": os.path.relpath(obs.directory, base),
        "obs_id": obs.obs_id,
        "obs_manifest_sha256": obs.manifest_sha256,
    }


def _relative(base: Path, value: str) -> Path:
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise ValueError("batch references must be relative paths")
    resolved = Path(os.path.abspath(base / value)).resolve(strict=True)
    if os.path.relpath(resolved, base) != value:
        raise ValueError("indirect batch reference")
    return resolved


def _inspect(base: Path, record: dict) -> ObservationBatch:
    """Reconstruct the expected matrix. Never treat the row list as a coverage plan."""
    if (
        set(record)
        != {
            "schema",
            "plan",
            "plan_sha256",
            "recipes",
            "recipes_sha256",
            "producer",
            "coordinator_sha256",
            "entries",
        }
        or record["schema"] != _SCHEMA
    ):
        raise ValueError("invalid observation batch schema")
    version = record["producer"]
    if (
        version["source_scope"] != "obs"
        or not _SHA.fullmatch(version["source_sha256"])
        or not _SHA.fullmatch(record["coordinator_sha256"])
    ):
        raise ValueError("invalid frozen observation producer")
    recipes = _recipes(record["recipes"], frozen=True)
    if digest(list(recipes.values())) != record["recipes_sha256"]:
        raise ValueError("observation recipe plan changed")
    plan = _relative(base, record["plan"])
    parents = _cohort(plan, record["plan_sha256"], recipes)
    rows = record["entries"]
    if not isinstance(rows, list) or len(rows) != len(parents) * len(recipes):
        raise ValueError("incomplete scene and recipe matrix")
    selections = {
        key: tuple(r["selected_observation_ids"]) if "selected_observation_ids" in r else None
        for key, r in recipes.items()
    }
    entries = []
    seen = set()
    for scene, truth in parents:
        for key, request in recipes.items():
            row = rows[len(entries)]
            path = _relative(base, row["obs_dir"])
            obs = _verified(path, row["obs_manifest_sha256"], truth, request, version)
            if obs.obs_id in seen or row != _row(base, scene, key, obs):
                raise ValueError("duplicate or mismatched observation batch entry")
            seen.add(obs.obs_id)
            entries.append(
                ObservationEntry(
                    scene.scene_id,
                    scene.split,
                    key,
                    request["spec"],
                    selections[key],
                    truth,
                    obs,
                )
            )
    if checksum(plan) != record["plan_sha256"]:
        raise ValueError("truth plan changed during validation")
    return ObservationBatch(plan, record["plan_sha256"], tuple(entries))


def open_observation_batch(index: Path, pin: str) -> ObservationBatch:
    """Read a pinned historical batch without importing a PHY or checking today's producer."""
    path = Path(index).resolve(strict=True)
    try:
        batch = _inspect(path.parent, _pinned(path, pin))
    except (KeyError, TypeError) as exc:
        raise ValueError("malformed observation batch") from exc
    if checksum(path) != pin:
        raise ValueError("index changed during validation")
    return batch


def _crop(truth: TruthRef, full: ObsRef, ids: list[int], output: Path, block_frames: int) -> ObsRef:
    """Read full O in sorted HDF5 blocks, restoring the requested frame order."""
    from sionna_measurement_sim.io.observation_stream import _shared, publish_blocks

    manifest = full.directory / "manifest.json"
    recipe = dict(_pinned(manifest, full.manifest_sha256)["recipe"], selected_observation_ids=ids)
    with open_h5_read(full.directory / "obs.h5") as source:
        shared = {}
        variable = {}

        def collect(key, ds):
            if not isinstance(ds, h5py.Dataset) or key.startswith(("meta/", "source/")):
                return
            if _shared(key) or ds.ndim == 0:
                shared[key] = ds[()]
            else:
                variable[key] = ds

        source.visititems(collect)

        def blocks():
            for section in frame_ranges(len(ids), block_frames):
                rows, inverse = np.unique(ids[section], return_inverse=True)
                fields = {**shared, **{k: ds[rows][inverse] for k, ds in variable.items()}}
                yield ObservationData(fields, recipe, truth)

        stream = blocks()
        return publish_blocks(output, next(stream), stream, len(ids), replay=full)


def _directory(path: Path) -> Path:
    if path.is_symlink():
        raise ValueError("indirect batch workspace")
    path.mkdir(exist_ok=True)
    return path


@contextmanager
def _locked(root: Path) -> Iterator[None]:
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root / ".observation_batch.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("observation batch already active") from exc
        yield


def _compute(spec: dict, truth: TruthRef, target: Path, blocks: Path, limit: int) -> ObsRef:
    from sionna_measurement_sim.app.observe import observe

    return observe(
        parse_observation(spec), truth.directory, target, block_frames=limit, work_dir=blocks
    )


def _acquire(
    root: Path, truth: TruthRef, request: dict, version: dict, coordinator: str, limit: int
) -> ObsRef:
    key = digest(
        {
            "source": truth.manifest_sha256,
            "request": request,
            "producer": version,
            "coordinator": coordinator,
        }
    )
    bucket = _directory(_directory(root / "observations") / key)
    found = None
    for path in sorted(bucket.glob("o-*")):
        try:
            ref = _verified(path, path.name.split("-")[1], truth, request, version)
        except (
            FileNotFoundError,
            NotADirectoryError,
            IsADirectoryError,
            ValueError,
            KeyError,
            TypeError,
        ):
            # Keep incomplete, corrupt and incompatible attempts for diagnosis.
            continue
        if found is not None and found.manifest_sha256 != ref.manifest_sha256:
            raise ValueError("ambiguous valid observations")
        found = ref
    if found is not None:
        return found

    with TemporaryDirectory(dir=bucket, prefix=".attempt-") as tmp:
        target = Path(tmp) / "obs"
        spec = request["spec"]
        if "selected_observation_ids" in request:
            full = _acquire(root, truth, {"spec": spec}, version, coordinator, limit)
            ref = _crop(truth, full, request["selected_observation_ids"], target, limit)
        else:
            ref = _compute(spec, truth, target, _directory(bucket / "blocks"), limit)
        if _verified(target, ref.manifest_sha256, truth, request, version) != ref:
            raise ValueError("wrong observation publication")
        destination = bucket / f"o-{ref.manifest_sha256}-{uuid4().hex}"
        target.rename(destination)
        return ObsRef(
            destination, ref.obs_id, ref.manifest_sha256, truth.truth_id, truth.manifest_sha256
        )


def _preflight_encoders(requests):
    """Do not load Sionna PHY when inspecting prior releases or for SRS-only jobs."""
    seen = set()
    for request in requests.values():
        spec = request["spec"]
        if not spec["protocol"].startswith("nr_pusch"):
            continue
        key = digest(
            {
                k: spec.get(k)
                for k in (
                    "protocol",
                    "num_prb",
                    "spacing_hz",
                    "pusch",
                    "layers",
                    "tx_ports",
                    "tpmi",
                )
            }
        )
        if key in seen:
            continue
        from sionna_measurement_sim.phy.offline_grid import preflight_pusch
        from sionna_measurement_sim.runtime.devices import resolve_device_plan, run_on_device

        run_on_device(resolve_device_plan("cpu"), preflight_pusch, parse_observation(spec))
        seen.add(key)


def run_observation_batch(
    plan: Path,
    recipes: Path,
    work_dir: Path,
    *,
    plan_sha256: str,
    block_frames: int = 64,
) -> tuple[Path, str]:
    """Publish only after all scene × recipe entries pass a second, independent check."""
    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer")
    plan = Path(plan).resolve(strict=True)
    source = Path(recipes).resolve(strict=True)
    raw = source.read_bytes()
    config = json.loads(raw)
    if not isinstance(config, dict) or set(config) != {"recipes"}:
        raise ValueError("expected a recipes document")
    requests = _recipes(config["recipes"])
    root = Path(work_dir).resolve()
    if Path(work_dir).is_symlink():
        raise ValueError("indirect batch workspace")
    if plan.parent.parent.name == "plans" and root.is_relative_to(plan.parent):
        raise ValueError("workspace must be outside the published A plan directory")
    cohort = Plan.model_validate(_pinned(plan, plan_sha256))
    for item in cohort.scenes:
        directory = (plan.parent / item.truth_dir).resolve(strict=True)
        if root.is_relative_to(directory) or directory.is_relative_to(root):
            raise ValueError("workspace must be separate from truth publications")

    with _locked(root):
        version = producer("obs")
        coordinator = checksum(Path(__file__))
        parents = _cohort(plan, plan_sha256, requests)
        _preflight_encoders(requests)
        indexes = _directory(root / "indexes")
        base = indexes / "version"  # one level below indexes, same as the published index
        rows = []
        for scene, truth in parents:
            for key, request in requests.items():
                obs = _acquire(root, truth, request, version, coordinator, block_frames)
                rows.append(_row(base, scene, key, obs))
        normalized = list(requests.values())
        record = {
            "schema": _SCHEMA,
            "plan": os.path.relpath(plan, base),
            "plan_sha256": plan_sha256,
            "producer": version,
            "coordinator_sha256": coordinator,
            "recipes": normalized,
            "recipes_sha256": digest(normalized),
            "entries": rows,
        }

        def confirm() -> None:
            _inspect(base, record)
            if (
                source.read_bytes() != raw
                or producer("obs") != version
                or checksum(Path(__file__)) != coordinator
            ):
                raise ValueError("recipe input or producer changed during batch")

        pin = hashlib.sha256(canonical(record) + b"\n").hexdigest()
        for path in sorted(indexes.glob(f"{pin}-*/index.json")):
            if path.resolve() == path and path.is_file() and checksum(path) == pin:
                confirm()
                if checksum(path) != pin:
                    raise ValueError("index changed during validation")
                return path, pin
        destination = indexes / f"{pin}-{uuid4().hex}"
        with publication(destination) as stage:
            write_record(stage / "index.json", record)
            confirm()
            if checksum(stage / "index.json") != pin:
                raise ValueError("incomplete observation index write")
        return destination / "index.json", pin


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--recipes", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--block-frames", type=int, default=64)
    args = parser.parse_args()
    path, sha = run_observation_batch(
        args.plan,
        args.recipes,
        args.work_dir,
        plan_sha256=args.plan_sha256,
        block_frames=args.block_frames,
    )
    print(json.dumps({"index": str(path), "sha256": sha}, ensure_ascii=False))


if __name__ == "__main__":
    main()
