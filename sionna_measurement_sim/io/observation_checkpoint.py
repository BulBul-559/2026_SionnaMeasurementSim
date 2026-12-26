"""Private local checkpoints for complete, independent observation frame blocks."""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from sionna_measurement_sim.domain.stages import ObservationData, ObsRef, TruthRef
from sionna_measurement_sim.io.stage_provenance import producer
from sionna_measurement_sim.io.stage_store import checksum, digest, publication, write_record

_LOG = logging.getLogger(__name__)


def _validate(block, plan, indices):
    if block.recipe["spec"] != plan["spec"]:
        raise ValueError("wrong observation checkpoint recipe")
    for name, expected in indices.items():
        if not np.array_equal(block.fields[name], expected):
            raise ValueError(f"wrong observation checkpoint index: {name}")


class FrameCache:
    """Never edit prior attempts. A local writer lock guards one workspace."""

    def __init__(self, directory, plan, parent):
        self.plan = plan
        self.fingerprint = digest(plan)
        self.parent = parent
        self.directory = directory / self.fingerprint
        if not self.directory.exists():
            with publication(self.directory) as stage:
                write_record(stage / "plan.json", plan)
        self.check_plan()

    def check_plan(self):
        if (
            self.directory.is_symlink()
            or json.loads((self.directory / "plan.json").read_bytes()) != self.plan
        ):
            raise ValueError("checkpoint plan changed")
        if producer("obs") != self.plan["producer"]:
            raise ValueError("producer changed during observation")

    def _read(self, directory, section, indices):
        metadata = directory / "receipt.json"
        payload = directory / "frames.npz"
        if directory.is_symlink() or metadata.is_symlink() or payload.is_symlink():
            raise ValueError("unexpected checkpoint symlink")
        # Missing or corrupted bytes never qualify for recovery. Retain the
        # bad attempt, and let a fresh immutable attempt replace its function.
        try:
            raw = metadata.read_bytes()
            sha = checksum(payload)
        except FileNotFoundError:
            return None
        if hashlib.sha256(raw).hexdigest() != directory.name.split("-")[0]:
            return None
        receipt = json.loads(raw)
        if (
            receipt["plan"] != self.fingerprint
            or receipt["start"] != section.start
            or receipt["stop"] != section.stop
            or receipt["payload"] != sha
        ):
            return None
        with np.load(payload, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files}
        if checksum(payload) != sha or metadata.read_bytes() != raw:
            raise ValueError("observation checkpoint changed during read")
        block = ObservationData(values, receipt["recipe"], self.parent)
        _validate(block, self.plan, indices)
        return block, sha

    def acquire(self, section, indices, compute):
        path = self.directory / f"block-{section.start:012d}-{section.stop:012d}"
        if path.is_symlink():
            raise ValueError("unexpected checkpoint range symlink")
        selected = None
        for attempt in sorted(path.glob("*-*")):
            if attempt.name.startswith(".") or not attempt.is_dir():
                continue
            found = self._read(attempt, section, indices)
            if found is None:
                _LOG.warning("ignoring incomplete observation checkpoint %s", attempt)
                continue
            if selected and (found[1] != selected[1] or found[0].recipe != selected[0].recipe):
                raise ValueError("conflicting observation checkpoints")
            selected = found
        if selected:
            return selected[0]
        block = compute()
        if block.parent != self.parent:
            raise ValueError("observation checkpoint parent changed")
        _validate(block, self.plan, indices)
        arrays = {k: np.asarray(v) for k, v in block.fields.items()}
        if any(v.dtype.hasobject for v in arrays.values()):
            raise TypeError("observation checkpoints require plain numeric or string arrays")
        # Publish a new attempt only after payload and receipt have closed.
        # A hidden temporary directory is never a recovery candidate.
        path.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=path, prefix=".pending-") as tmp:
            stage = Path(tmp) / "attempt"
            stage.mkdir()
            payload = stage / "frames.npz"
            np.savez(payload, **arrays)
            receipt = {
                "plan": self.fingerprint,
                "start": section.start,
                "stop": section.stop,
                "payload": checksum(payload),
                "recipe": block.recipe,
            }
            metadata = stage / "receipt.json"
            write_record(metadata, receipt)
            attempt = path / (checksum(metadata) + "-" + uuid4().hex)
            stage.rename(attempt)
        return block


@contextmanager
def checkpoint_store(
    work_dir: Path,
    output: Path,
    spec,
    parent: TruthRef,
    clean: ObsRef | None,
    count: int,
    block_frames: int,
) -> Iterator[FrameCache]:
    import fcntl
    import os

    root = work_dir.resolve()
    other = [parent.directory, output.resolve()]
    if clean:
        other.append(clean.directory)
    if any(root.is_relative_to(p) or p.is_relative_to(root) for p in other):
        raise ValueError("checkpoint workspace must be separate from inputs and output")
    plan = {
        "format": "independent_observation_blocks_v1",
        "truth_manifest": parent.manifest_sha256,
        "replay_manifest": clean.manifest_sha256 if clean else None,
        "spec": spec.model_dump(mode="json"),
        "producer": producer("obs"),
        "count": count,
        "block_frames": block_frames,
    }
    root.mkdir(parents=True, exist_ok=True)
    flags = os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW
    with os.fdopen(os.open(root / ".observe.lock", flags, 0o600), "r+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("observation workspace already active") from exc
        cache = FrameCache(root, plan, parent)
        yield cache
