"""Commit a physical UE partition before the first solve in a locked V3 workspace."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .stage_store import canonical, digest, publication, write_record

_DIR = "solve-plan"
_PENDING = "pending-scenes.json"
_NEW = "use a new work directory for a new solve version"


def reject_shard_workspace(root: Path) -> None:
    """An unsharded batch cannot claim the workspace of an interrupted UE job."""
    path = root / _DIR
    if path.exists() or path.is_symlink():
        raise ValueError(f"fixed UE solve plan already present; {_NEW}")


def _read(folder: Path) -> bytes:
    if folder.is_symlink() or not folder.is_dir():
        raise ValueError("missing or indirect fixed UE solve plan")
    files = list(folder.iterdir())
    if len(files) != 1 or files[0].is_symlink() or not files[0].is_file():
        raise ValueError("missing, ambiguous or indirect fixed UE solve plan")
    data = files[0].read_bytes()
    if files[0].name != f"plan-{hashlib.sha256(data).hexdigest()}.json":
        raise ValueError("fixed UE solve plan digest mismatch")
    return data


@dataclass(frozen=True)
class SolvePlan:
    folder: Path
    content: bytes
    groups: tuple[tuple[int, ...], ...]

    @property
    def sha256(self):
        return hashlib.sha256(self.content).hexdigest()

    def verify(self) -> None:
        if _read(self.folder) != self.content:
            raise ValueError("fixed UE solve plan changed during assembly")


def bind_groups(
    root: Path,
    *,
    spec: dict,
    inputs: dict,
    solver_backend: str,
    ue_indices: list[int],
    bs_indices: list[int],
    width: int | None,
) -> SolvePlan:
    """Caller holds the workspace lock. Match the actual groups, not a width flag."""
    pending = root / _PENDING
    if pending.exists() or pending.is_symlink():
        raise ValueError(f"unfinished whole-scene batch; {_NEW}")
    folder = root / _DIR
    previous = None
    if folder.is_symlink() or folder.exists():
        previous = _read(folder)
        if width is None:
            try:
                width = len(json.loads(previous)["ue_groups"][0])
            except (ValueError, TypeError, IndexError, KeyError) as exc:
                raise ValueError("invalid fixed UE solve plan") from exc
    elif any((root / name).exists() or (root / name).is_symlink() for name in ("scenes", "plans")):
        raise ValueError(f"prior checkpoints have no fixed UE solve plan; {_NEW}")
    if type(width) is not int or width < 1:
        raise ValueError("ue_per_shard must be a positive integer for a new solve plan")
    if not ue_indices or not bs_indices:
        raise ValueError("empty fixed endpoint selection")
    groups = tuple(tuple(ue_indices[i : i + width]) for i in range(0, len(ue_indices), width))
    record = dict(
        schema="sionna_ue_group_plan_v1",
        scene_id=spec["input"]["scene_id"],
        direction=spec["direction"],
        seed=spec["seed"],
        solver_backend=solver_backend,
        ue_groups=groups,
        bs_indices=bs_indices,
        request_sha256=digest({"spec": spec, "inputs": inputs}),
    )
    plan = SolvePlan(folder, canonical(record) + b"\n", groups)
    if previous is None:
        with publication(folder) as tmp:
            write_record(tmp / f"plan-{plan.sha256}.json", record)
    elif plan.content != previous:
        raise ValueError(
            f"fixed UE solve plan conflicts with requested groups, seed or inputs; {_NEW}"
        )
    plan.verify()
    return plan


@dataclass(frozen=True)
class PendingScenes:
    """Only unfinished whole-scene requests are pinned across restarts."""

    path: Path
    content: bytes

    def verify(self) -> None:
        if (
            self.path.is_symlink()
            or not self.path.is_file()
            or self.path.read_bytes() != self.content
        ):
            raise ValueError(f"unfinished whole-scene solve plan conflicts or changed; {_NEW}")

    def complete(self) -> None:
        # The published QA plan now pins every completed whole-scene solve.
        self.verify()
        self.path.unlink()


def bind_scenes(root: Path, scenes: dict) -> PendingScenes:
    """Commit the ordered endpoints within a scene, independent of dispatch order."""
    path = root / _PENDING
    record = {"schema": "sionna_pending_scenes_v1", "scenes": scenes}
    marker = PendingScenes(path, canonical(record) + b"\n")
    if not path.is_symlink() and not path.exists():
        with TemporaryDirectory(dir=root, prefix=".batch-") as tmp:
            staged = Path(tmp) / _PENDING
            write_record(staged, record)
            os.link(staged, path)
    marker.verify()
    return marker
