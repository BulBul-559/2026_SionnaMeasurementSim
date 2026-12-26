"""Invariants shared by the offline uplink scene builders."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import h5py
import numpy as np

from sionna_measurement_sim import __version__
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.manifest import file_sha256, json_sha256, write_manifest


def read_global_indices(
    h5: h5py.File,
    role: str,
    entry: dict[str, Any],
    expected: int,
) -> np.ndarray:
    key = f"global_{role}_indices"
    path = f"shard/{key}"
    values = np.asarray(h5[path][()] if path in h5 else entry.get(key, []))
    if (
        expected < 1
        or values.shape != (expected,)
        or values.dtype.kind not in "iu"
        or np.any(values < 0)
        or np.unique(values).size != expected
    ):
        raise ValueError(f"{h5.filename}: missing or invalid {key}")
    if key in entry and not np.array_equal(values, entry[key]):
        raise ValueError(f"{h5.filename}: {key} disagrees with manifest")
    return values.astype(np.int64, copy=False)


class UplinkShardCheck:
    """One fixed BS axis and disjoint global UE sets, including fallback leaves."""

    def __init__(self, scene_id: str | None = None) -> None:
        self.scene_id = scene_id
        self.ue_ids: set[int] = set()
        self.reference: dict[str, Any] | None = None
        self.parents: set[int] = set()
        self.count: int | None = None

    def add(self, h5: h5py.File, entry: dict[str, Any], *, labels: bool = False) -> None:
        if "bundle" in h5 or entry.get("bundle_fragment_id"):
            raise ValueError("Bundle input needs a fragment reader; use independent shards")
        if (
            h5["link/tx_role"].asstr()[()] != "ue"
            or h5["link/rx_role"].asstr()[()] != "bs"
            or h5["link/phy_link_direction"].asstr()[()] != "uplink"
        ):
            raise ValueError(f"{h5.filename}: scene export requires uplink UE->BS shards")
        tx = read_global_indices(h5, "tx", entry, len(h5["topology/tx_positions_m"]))
        rx = read_global_indices(h5, "rx", entry, len(h5["topology/rx_positions_m"]))
        for name, expected in (("global_ue_indices", tx), ("global_bs_indices", rx)):
            if name in entry and not np.array_equal(expected, entry[name]):
                raise ValueError(f"{h5.filename}: {name} disagrees with TX/RX ids")
        if entry.get("ue_count", len(tx)) != len(tx):
            raise ValueError(f"{h5.filename}: ue_count disagrees with topology")
        if self.ue_ids.intersection(tx):
            raise ValueError(f"{h5.filename}: duplicate global UE identity")
        self.ue_ids.update(tx.tolist())
        if "shard/shard_count" in h5:
            count = int(h5["shard/shard_count"][()])
            index = int(h5["shard/shard_index"][()])
            if (
                self.count not in (None, count)
                or not 0 <= index < count
                or entry.get("shard_index", index) != index
            ):
                raise ValueError(f"{h5.filename}: inconsistent shard identity")
            self.count = count
            self.parents.add(index)

        frequency = h5["frequency/frequencies_hz"][()]
        if (
            frequency.ndim != 1
            or not frequency.size
            or not np.isfinite(frequency).all()
            or np.any(np.diff(frequency) <= 0)
            or len(frequency) != int(h5["frequency/num_subcarriers"][()])
        ):
            raise ValueError(f"{h5.filename}: invalid frequency axis")
        fields = {
            "global_rx_indices": rx,
            "topology/rx_positions_m": h5["topology/rx_positions_m"][()],
        }
        for group in ("frequency", "antenna", "link"):
            for name, dataset in h5[group].items():
                if isinstance(dataset, h5py.Dataset):
                    fields[f"{group}/{name}"] = dataset[()]
        for key in (
            "scene/scene_id",
            "input/label_file",
            "input/scene_file",
            "motion/snapshot_id",
            "meta/schema_version",
            "meta/output_profile",
            "meta/output_products",
        ):
            if key in h5:
                fields[key] = h5[key][()]
        if self.scene_id and "scene/scene_id" in h5:
            if h5["scene/scene_id"].asstr()[()] != self.scene_id:
                raise ValueError(f"{h5.filename}: source scene id mismatch")
        if "meta/config_snapshot" in h5:
            snapshot = json.loads(h5["meta/config_snapshot"].asstr()[()])
            for key in (
                "seed",
                "normalize_delays",
                "normalize_cfr",
                "synthetic_array",
                "max_depth",
                "sampling_frequency_hz",
                "num_time_steps",
                "bs_velocity_mps",
                "ue_velocity_mps",
                "los",
                "specular_reflection",
                "diffuse_reflection",
                "refraction",
                "diffraction",
            ):
                fields[f"config/{key}"] = snapshot.get(key)
        if self.reference is None:
            self.reference = fields
        elif self.reference.keys() != fields.keys():
            raise ValueError(f"{h5.filename}: inconsistent physical metadata fields")
        else:
            for key, value in fields.items():
                if not np.array_equal(self.reference[key], value):
                    raise ValueError(f"{h5.filename}: inconsistent {key} across shards")

        if labels:
            group = h5["labels/link"]
            rows = np.arange(len(tx) * len(rx))
            for name, expected in (
                ("tx_index", rows // len(rx)),
                ("rx_index", rows % len(rx)),
                ("global_tx_index", np.repeat(tx, len(rx))),
                ("global_rx_index", np.tile(rx, len(tx))),
            ):
                if not np.array_equal(group[name][()], expected):
                    raise ValueError(f"{h5.filename}: labels/link/{name} disagrees with topology")
        else:
            shape = h5["channel/truth/cfr"].shape
            if (
                shape[:2] != (len(tx), len(rx))
                or shape[-1] != len(frequency)
                or h5["channel/truth/has_geometric_signal"].shape != shape[:2]
            ):
                raise ValueError(f"{h5.filename}: CFR axes disagree with topology or frequency")

    def finish(self) -> None:
        if not self.ue_ids or (self.count is not None and len(self.parents) != self.count):
            raise ValueError("Incomplete shard coverage in scene manifest")


def source_digest(
    config: Any,
    manifest: dict[str, Any],
    paths: tuple[Path, ...],
    assets: Any,
) -> str:
    """Bind reuse to the source files, manifest, associated assets and output settings."""
    run = config.run
    if manifest.get("scene_id") != run.scene_id:
        raise ValueError("Source scene disagrees with requested scene")
    files = {str(path): file_sha256(path) for path in paths}
    if len(files) != len(paths):
        raise ValueError("Repeated source H5 in scene manifest")
    receipt_path = run.run_dir / "scene_publication.json"
    if receipt_path.exists():
        saved = json.loads(receipt_path.read_text(encoding="utf-8"))
        expected = {str(Path(k)): v for k, v in saved["artifacts_sha256"].items()}
        if saved["manifest_sha256"] != file_sha256(run.manifest_path) or expected != files:
            raise ValueError("Source manifest or H5 changed after publication")
    params = asdict(config)
    for name in ("run", "output_root", "skip_existing", "overwrite", "validate", "previous"):
        params.pop(name)
    return json_sha256(
        {
            "version": __version__,
            "settings": params,
            "source": manifest,
            "files": files,
            "assets": {str(p): file_sha256(p) for p in asdict(assets).values() if p is not None},
        }
    )


def check_reusable_output(path: Path, digest: str) -> None:
    with open_h5_read(path) as h5:
        if h5.attrs.get("source_sha256") != digest:
            raise ValueError(f"Unverified or mismatched source for existing {path}")


def _stamp(path: Path) -> tuple[int, ...]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"Expected regular artifact: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _hash(path: Path, stamps: dict) -> str:
    before = _stamp(path)
    pin = file_sha256(path)
    if before != _stamp(path):
        raise ValueError(f"Scene artifact changed while hashing: {path}")
    stamps[path] = before
    return pin


def source_stamps(config, manifest, paths, assets):
    """Track source identity through indexing without rereading the entire channel."""
    source = config.run.manifest_path
    files = [source, *paths, *(p for p in asdict(assets).values() if p is not None)]
    receipt = config.run.run_dir / "scene_publication.json"
    if receipt.exists():
        files.append(receipt)
    stamps = {p: _stamp(p.resolve(strict=True)) for p in files}
    if json.loads(source.read_bytes()) != manifest:
        raise ValueError("Source manifest changed during discovery")
    return stamps


def scene_receipt(config, path: Path, assets, sources) -> dict:
    """Hash each completed file once. For reuse require an external, prior manifest pin."""
    if config.previous and not (config.previous[1] or {}).get("h5_sha256"):
        raise ValueError(f"Unverified scene output, rebuild with --overwrite: {path}")
    stamps = {}
    hashes = {"h5_sha256": _hash(path, stamps), "assets_sha256": {}}
    if config.copy_assets:
        folder = path.parent.parent / "assets" / config.run.scene_id
        for source in asdict(assets).values():
            if source is not None:
                pin = _hash(folder / source.name, stamps)
                if pin != file_sha256(source):
                    raise ValueError(f"Changed copied asset: {source.name}")
                hashes["assets_sha256"][source.name] = pin
    if config.previous:
        expected = config.previous[1]
        if hashes != expected:
            raise ValueError(f"Unverified or changed scene output: {path}")
    return {"pins": hashes, "stamps": stamps, "sources": sources}


def _install(root: Path, stage: Path, files: list[Path]) -> None:
    """Retire the success marker before mutations. Restore it last on caught errors."""
    backup = stage / ".previous"
    backup.mkdir()
    saved, installed = [], []
    marker = root / "manifest.json"

    def preserve(path):
        if path.is_symlink():
            raise ValueError(f"Indirect output: {path}")
        if path.exists():
            _stamp(path)
            old = backup / path.relative_to(root)
            old.parent.mkdir(parents=True, exist_ok=True)
            os.replace(path, old)
            saved.append((old, path))

    try:
        preserve(marker)
        for src in files:
            dst = root / src.relative_to(stage)
            dst.parent.mkdir(parents=True, exist_ok=True)
            preserve(dst)
            os.replace(src, dst)
            installed.append(dst)
        os.replace(stage / "manifest.json", marker)
    except BaseException:
        try:
            for path in reversed(installed):
                path.unlink(missing_ok=True)
            for old, path in reversed(saved):
                os.replace(old, path)
        except OSError as error:
            recovery = root / (stage.name + ".recovery")
            backup.rename(recovery)
            raise RuntimeError(f"Failed rollback, prior files retained in {recovery}") from error
        raise


def _previous(root: Path, runs, overwrite: bool) -> dict:
    path = root / "manifest.json"
    pins = {}
    if path.is_symlink():
        raise ValueError("Indirect dataset manifest")
    if not overwrite and path.exists():
        for row in json.loads(path.read_bytes())["scenes"]:
            name = row["scene_id"]
            if name in pins or row["h5_path"] != f"scenes/{name}.h5":
                raise ValueError(f"Ambiguous scene in prior manifest: {name}")
            pins[name] = {k: row.get(k) for k in ("h5_sha256", "assets_sha256")}
    prior = {}
    for run in runs:
        name = run.scene_id
        if not name or name in {".", ".."} or Path(name).name != name:
            raise ValueError(f"Invalid scene name: {name}")
        scene = root / "scenes" / f"{name}.h5"
        if any(
            p.is_symlink() for p in (scene.parent, scene, root / "assets", root / "assets" / name)
        ):
            raise ValueError(f"Indirect scene output: {name}")
        if not overwrite and (scene.exists() or name in pins):
            prior[name] = (scene, pins.get(name))
    return prior


def _publish(root, stage, result):
    files = []
    indexes = {}
    stamps = {}
    for field in (
        "link_index_path",
        "link_index_parquet_path",
        "room_index_path",
        "room_index_parquet_path",
    ):
        path = getattr(result, field)
        if path is not None:
            indexes[field] = root / path.name
            files.append(path)
    manifest = result.manifest_path
    successful = manifest.name == "manifest.json"
    if successful:
        record = json.loads(manifest.read_bytes())
        if result.failed or len(record["scenes"]) != len(result.scene_results):
            raise ValueError("Incomplete scene export")
        for row, scene in zip(record["scenes"], result.scene_results, strict=True):
            if row["scene_id"] != scene.scene_id:
                raise ValueError("Wrong scene in staged manifest")
            row.update(scene.receipt["pins"])
            stamps.update(scene.receipt["stamps"])
            if any(
                _stamp(p.resolve(strict=True)) != before
                for p, before in scene.receipt["sources"].items()
            ):
                raise ValueError("Scene input changed during export")
            if scene.status == "completed":
                files.extend(scene.receipt["stamps"])
        record["index_sha256"] = {p.name: _hash(p, stamps) for p in files if p.parent == stage}
        write_manifest(manifest, record)
        if json.loads(manifest.read_bytes()) != record:
            raise ValueError("Staged manifest changed")
        if any(_stamp(p) != before for p, before in stamps.items()):
            raise ValueError("Scene artifact changed during export")
        _install(root, stage, files)
    else:
        os.replace(manifest, root / manifest.name)
    results = tuple(
        replace(
            r,
            h5_path=root / "scenes" / r.h5_path.name if r.h5_path and successful else None,
            receipt={},
        )
        for r in result.scene_results
    )
    return replace(
        result,
        output_root=root,
        manifest_path=root / manifest.name,
        scene_results=results,
        **indexes,
    )


def export_dataset(config, runs, build):
    """A directory lock covers validation, all workers and manifest-last publication."""
    import fcntl

    if not runs:
        raise ValueError("No matching scene runs")
    root = Path(config.output_root)
    if any(root.resolve().is_relative_to(r.run_dir.resolve()) for r in runs):
        raise ValueError("Use a separate output directory outside source runs")
    root.mkdir(parents=True, exist_ok=True)
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"Scene export already active at {root}") from error
        prior = _previous(root, runs, config.overwrite)
        with TemporaryDirectory(dir=root, prefix=".scene-export-") as work:
            stage = Path(work)
            result = build(config, runs, stage, prior)
            return _publish(root, stage, result)
    finally:
        os.close(fd)
