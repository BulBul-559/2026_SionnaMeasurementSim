"""Immutable single-stage publications. A directory is visible only after validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np

from sionna_measurement_sim.domain.stages import ObservationData, ObsRef, TruthData, TruthRef
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_contract import (
    JOINT_ORDERS,
    MIMO_ORDERS,
    OBS,
    ORDERS,
    TRUTH,
    VERSION,
    validate_stage,
)
from sionna_measurement_sim.io.stage_provenance import producer


def canonical(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode()


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def checksum(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@contextmanager
def publication(directory: Path) -> Iterator[Path]:
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"publication already exists: {directory}")
    with TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}-") as tmp:
        staged = Path(tmp) / "stage"
        staged.mkdir()
        yield staged
        if directory.exists() or directory.is_symlink():
            raise FileExistsError(f"concurrent publication: {directory}")
        # Same filesystem. Concurrent producers cannot replace a populated directory.
        staged.rename(directory)


def write_record(path: Path, record: dict) -> None:
    with path.open("xb") as target:
        target.write(canonical(record) + b"\n")
        target.flush()
        os.fsync(target.fileno())


def _put(h5: h5py.File, name: str, data: Any) -> None:
    values = np.asarray(data)
    if values.dtype.kind in "UO":
        values = values.astype(h5py.string_dtype("utf-8"))
    ds = h5.create_dataset(name, data=values)
    _attributes(ds, name)


def _attributes(ds: h5py.Dataset, name: str) -> None:
    if name in ORDERS:
        ds.attrs["index_order"] = ORDERS[name]
    if name.endswith("_hz"):
        ds.attrs["unit"] = "Hz"
    elif name.endswith("_s"):
        ds.attrs["unit"] = "s"
    elif name.endswith("_m"):
        ds.attrs["unit"] = "m"
    elif name.endswith("_rad"):
        ds.attrs["unit"] = "rad"
    elif name.endswith("_db"):
        ds.attrs["unit"] = "dB"


def _validate_parent(o: h5py.File, parent: TruthRef, recipe: dict) -> None:
    """TruthRef comes from open_truth. Recheck its binding without rescanning channels."""
    from sionna_measurement_sim.io.stage_alignment import aligned_frames

    path = parent.directory / "truth.h5"
    if (
        o["source/truth_id"].asstr()[()] != parent.truth_id
        or o["source/manifest_sha256"].asstr()[()] != parent.manifest_sha256
        or path.is_symlink()
        or checksum(parent.directory / "manifest.json") != parent.manifest_sha256
    ):
        raise ValueError("observation references a different truth publication")
    with open_h5_read(path) as t:
        if t["meta/truth_id"].asstr()[()] != parent.truth_id:
            raise ValueError("wrong parent artifact identity")
        for _ in aligned_frames(t, o, recipe):
            pass


def _publish(
    directory: Path,
    data: TruthData | ObservationData,
    *,
    stream: Callable[[h5py.File], None] | None = None,
) -> None:
    truth = isinstance(data, TruthData)
    stage = "truth" if truth else "obs"
    contract = TRUTH if truth else OBS
    spec = data.recipe
    filename = f"{stage}.h5"
    identity = f"{stage}_id"
    with publication(directory) as target:
        path = target / filename
        products = list(data.products) if truth else ["cfr_est"]
        if not truth and "signal/rx_grid" in data.fields:
            products.append("rx_grid")
        if not truth and "signal/rx_iq" in data.fields:
            products.append("rx_iq")
        if not truth and "estimates/decoded_bits" in data.fields:
            products.append("decoded_bits")
        if not truth and "members/link_id" in data.fields:
            products.append("members")
        manifest = {
            "schema_version": VERSION,
            "contract_name": contract,
            "products": products,
            "recipe": spec,
            "producer": producer(stage),
        }
        if not truth:
            manifest["source"] = {
                "truth_id": data.parent.truth_id,
                "manifest_sha256": data.parent.manifest_sha256,
            }
        manifest[identity] = digest(manifest)
        if not truth and spec["spec"]["protocol"].startswith("nr_pusch") != (
            "decoded_bits" in products
        ):
            raise ValueError("protocol and observation products disagree")
        with h5py.File(path, "x") as h5:
            for key in ("contract_name", "schema_version", "products", identity):
                _put(h5, "meta/" + key, manifest[key])
            _put(h5, "meta/recipe_sha256", digest(spec))
            for key, value in manifest.get("source", {}).items():
                _put(h5, "source/" + key, value)
            if stream is None:
                for key, value in data.fields.items():
                    _put(h5, key, value)
                    if "members" in products and key in JOINT_ORDERS:
                        h5[key].attrs["index_order"] = JOINT_ORDERS[key]
            else:
                if truth and data.fields:
                    raise ValueError("stream requires a separate truth payload")
                stream(h5)
            if not truth and spec["spec"]["protocol"] == "nr_pusch_mimo":
                for key, order in MIMO_ORDERS.items():
                    if key in h5:
                        h5[key].attrs["index_order"] = order
        with open_h5_read(path) as h5:
            validate_stage(h5, contract)
            if not truth:
                if h5["meta/recipe_sha256"].asstr()[()] != digest(spec):
                    raise ValueError("observation recipe changed during publication")
                _validate_parent(h5, data.parent, spec)
        manifest["file"] = {"name": filename, "sha256": checksum(path)}
        write_record(target / "manifest.json", manifest)


def _read(directory: Path, contract: str, *, parent: TruthRef | None = None) -> tuple[dict, str]:
    stage = "truth" if contract == TRUTH else "obs"
    directory = Path(directory)
    manifest = (directory / "manifest.json").read_bytes()
    record = json.loads(manifest)
    if record.get("contract_name") != contract or record.get("schema_version") != VERSION:
        raise ValueError(f"expected {contract} v{VERSION} publication")
    identity = f"{stage}_id"
    expected = digest({k: v for k, v in record.items() if k not in ("file", identity)})
    if record[identity] != expected:
        raise ValueError("publication identity does not match recipe")
    path = directory / f"{stage}.h5"
    if path.is_symlink() or record["file"] != {"name": path.name, "sha256": checksum(path)}:
        raise ValueError("file identity or checksum mismatch")
    with open_h5_read(path) as h5:
        validate_stage(h5, contract)
        if h5[f"meta/{identity}"].asstr()[()] != expected:
            raise ValueError("wrong artifact identity")
        if h5["meta/recipe_sha256"].asstr()[()] != digest(record["recipe"]):
            raise ValueError("recipe mismatch")
        if h5["meta/products"].asstr()[:].tolist() != record["products"]:
            raise ValueError("product manifest mismatch")
        if contract == OBS:
            proto = record["recipe"]["spec"]["protocol"]
            if proto.startswith("nr_pusch") != ("decoded_bits" in record["products"]):
                raise ValueError("protocol and observation products disagree")
            if proto != h5["resources/protocol"].asstr()[()]:
                raise ValueError("wrong observation protocol")
            for k in ("truth_id", "manifest_sha256"):
                if h5["source/" + k].asstr()[()] != record["source"][k]:
                    raise ValueError("wrong parent reference")
            if parent is not None:
                if set(record["source"]) != {"truth_id", "manifest_sha256"}:
                    raise ValueError("wrong parent reference")
                _validate_parent(h5, parent, record["recipe"])
    return record, hashlib.sha256(manifest).hexdigest()


def open_truth(directory: Path) -> TruthRef:
    path = Path(directory).resolve()
    record, sha = _read(path, TRUTH)
    return TruthRef(path, record["truth_id"], sha)


def read_observation_manifest(directory: Path) -> tuple[dict, str]:
    """Verify the complete O publication and its source declaration without opening T.

    Returns the manifest and its SHA-256. Use open_obs for a verified parent match.
    """
    return _read(Path(directory).resolve(), OBS)


def open_obs(directory: Path, parent: TruthRef) -> ObsRef:
    path = Path(directory).resolve()
    record, sha = _read(path, OBS, parent=parent)
    return ObsRef(path, record["obs_id"], sha, parent.truth_id, parent.manifest_sha256)


def publish_truth(directory: Path, data: TruthData) -> TruthRef:
    _publish(directory, data)
    return open_truth(directory)


def publish_obs(directory: Path, data: ObservationData) -> ObsRef:
    if Path(directory).resolve().is_relative_to(data.parent.directory):
        raise ValueError("observation publication must be separate from parent")
    if open_truth(data.parent.directory) != data.parent:
        raise ValueError("truth changed while computing observations")
    _publish(directory, data)
    return open_obs(directory, data.parent)
