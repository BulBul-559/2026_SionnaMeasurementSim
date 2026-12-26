"""Compile pin-verified, scene-split V3 publications into a metadata-only Parquet index."""

from __future__ import annotations

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sionna_measurement_sim.io.cohort_axes import channel_axes
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.split_identity import SplitIdentity
from sionna_measurement_sim.io.stage_alignment import aligned_frames
from sionna_measurement_sim.io.stage_store import (
    canonical,
    checksum,
    digest,
    open_obs,
    open_truth,
    publication,
    write_record,
)
from sionna_measurement_sim.postprocess.stage_qa import Plan

SCHEMA = "sionna_training_index_v1"
# A v1 reader would silently use H as the target when TX ports == layers.
MIMO_SCHEMA = "sionna_training_index_v2"
MODES = ("truth", "obs", "paired")
BLOCK = 4096
FIELDS = pa.schema(
    [
        ("artifact", pa.int32()),
        ("scene_id", pa.string()),
        ("split", pa.string()),
        ("truth_id", pa.string()),
        ("obs_id", pa.string()),
        ("truth_manifest_sha256", pa.string()),
        ("obs_manifest_sha256", pa.string()),
        ("observation_id", pa.int64()),
        ("trial_id", pa.int64()),
        ("frame_id", pa.int64()),
        ("snapshot_id", pa.int64()),
        ("rx_id", pa.int64()),
        ("group_id", pa.int64()),
        ("link_ids", pa.list_(pa.int64())),
        ("truth_rows", pa.list_(pa.int64())),
        ("obs_row", pa.int64()),
    ]
)


def _manifest(ref):
    return json.loads((ref.directory / "manifest.json").read_bytes())


def _file(root, ref, name):
    info = _manifest(ref)["file"]
    return {
        "path": os.path.relpath(ref.directory / name, root),
        "sha256": info["sha256"],
        "manifest_sha256": ref.manifest_sha256,
    }


def _rows(t, o, recipe):
    if o is None:
        n = len(t["links/link_id"])
        for snapshot in range(len(t["axes/time_s"])):
            for start in range(0, n, BLOCK):
                end = min(start + BLOCK, n)
                yield {
                    "snapshot_id": [snapshot] * (end - start),
                    "rx_id": t["links/rx_id"][start:end],
                    "link_ids": t["links/link_id"][start:end][:, None].tolist(),
                    "truth_rows": (snapshot * n + np.arange(start, end))[:, None].tolist(),
                }
        return
    for section, frames in aligned_frames(t, o, recipe, block_frames=BLOCK):
        count = section.stop - section.start
        yield {
            **{
                k.split("/")[1]: v
                for k, v in frames.index.items()
                if k.startswith("index/") and k != "index/link_id"
            },
            "link_ids": frames.links.reshape(count, -1).tolist(),
            "truth_rows": frames.physical_rows.reshape(count, -1).tolist(),
            "obs_row": range(section.start, section.stop),
        }


def _write(writer, meta, item, parent, child, t, o, output):
    if "channel/cfr" not in t and "channel/cir" not in t:
        raise ValueError("training CSI requires published CFR or CIR")
    recipe = _manifest(child)["recipe"] if child else None
    axes = channel_axes(t, o, _manifest(parent)["recipe"])
    reference = (
        recipe["source"] if child else ("exact_cfr" if "channel/cfr" in t else "sampled_cir")
    )
    axes["reference"] = (
        "ideal_continuous_delay" if reference == "cir_fir" else "ideal_frequency_response"
    )
    if recipe and recipe.get("time_reference") == "tx_cp_start":
        axes["reference"] = "ideal_at_tx_cp_start"
    if axes != meta.setdefault("axes", axes):
        raise ValueError("incompatible channel axes or reference in training cohort")
    if axes.get("protocol") == "nr_pusch_mimo":
        meta["schema"] = MIMO_SCHEMA
    entry = {"source": reference, "split": item.split, "count": 0}
    if meta["mode"] != "obs":
        entry["truth"] = _file(output, parent, "truth.h5")
    if child:
        entry["obs"] = _file(output, child, "obs.h5")
    constants = {
        "artifact": len(meta["artifacts"]),
        "scene_id": item.scene_id,
        "split": item.split,
        "truth_id": parent.truth_id,
        "truth_manifest_sha256": parent.manifest_sha256,
        "obs_id": child.obs_id if child else None,
        "obs_manifest_sha256": child.manifest_sha256 if child else None,
    }
    for values in _rows(t, o, recipe):
        n = len(values["snapshot_id"])
        columns = {
            name: values[name] if name in values else [constants.get(name)] * n
            for name in FIELDS.names
        }
        writer.write_table(pa.Table.from_pydict(columns, schema=FIELDS), row_group_size=n)
        meta["blocks"].append([len(meta["artifacts"]), n])
        entry["count"] += n
    meta["artifacts"].append(entry)


def _check_scene(item, t, recipe, sources):
    n = len(t["links/link_id"])
    if item.expected_links is not None and item.expected_links != n:
        raise ValueError("planned link count mismatch")
    for j in range(0, n, BLOCK):
        if not np.all(t["links/scene_id"].asstr()[j : j + BLOCK] == item.scene_id):
            raise ValueError("scene ID disagrees with plan")
    if "spec" in recipe and recipe["spec"]["input"]["scene_id"] != item.scene_id:
        raise ValueError("scene ID disagrees with source")
    sources.check_recipe(item, recipe)


def _check_recipe_overlap(entries):
    """A crop and its full O have different IDs but can contain identical examples."""
    # B already verified a rectangular matrix with the same selectors in every scene.
    columns = {e.recipe_id: e for e in entries}
    covered: dict[str, set[int] | None] = {}
    for entry in columns.values():
        key = digest({k: v for k, v in entry.spec.items() if k != "save_rx"})
        ids = entry.selected_observation_ids
        previous = covered.get(key)
        if key in covered and (previous is None or ids is None or not previous.isdisjoint(ids)):
            raise ValueError("overlapping training recipes. Select disjoint --recipe-id columns")
        if ids is None:
            covered[key] = None
        elif previous is None:
            covered[key] = set(ids)
        else:
            previous.update(ids)


def _verify_table(path: Path, blocks: list) -> None:
    with pq.ParquetFile(path) as table:
        if (
            table.schema_arrow != FIELDS
            or table.num_row_groups != len(blocks)
            or any(table.metadata.row_group(i).num_rows != n for i, (_, n) in enumerate(blocks))
        ):
            raise ValueError("training Parquet schema or row group count mismatch")


def build_batch_index(
    index: Path,
    pin: str,
    output: Path,
    *,
    mode: str,
    recipe_ids: tuple[str, ...] | None = None,
) -> str:
    """Check the entire scene x recipe manifest before selecting complete recipe columns."""
    from sionna_measurement_sim.app.observation_batch import open_observation_batch

    if mode not in ("paired", "obs"):
        raise ValueError("an observation batch needs obs or paired mode")
    batch = open_observation_batch(index, pin)
    available = list(dict.fromkeys(e.recipe_id for e in batch.entries))
    chosen = available if recipe_ids is None else list(recipe_ids)
    if not chosen or len(set(chosen)) != len(chosen) or not set(chosen) <= set(available):
        raise ValueError("empty, duplicate or unknown recipe selection")
    selected = set(chosen)
    entries = [e for e in batch.entries if e.recipe_id in selected]
    if len(entries) != len({e.scene_id for e in batch.entries}) * len(chosen):
        raise ValueError("incomplete recipe columns")
    _check_recipe_overlap(entries)
    out = Path(output).resolve()
    if out.is_relative_to(Path(index).resolve().parent) or any(
        out.is_relative_to(e.obs.directory) for e in batch.entries
    ):
        raise ValueError("index must be outside observation publications")
    coverage = {
        "scope": "verified_matrix",
        "batch_sha256": pin,
        "truth_plan_sha256": batch.plan_sha256,
        "available_recipe_ids": available,
        "recipe_ids": [k for k in available if k in selected],
    }
    expected = {e.obs.directory: (e.obs, e.recipe_id) for e in entries}
    if len(expected) != len(entries):
        raise ValueError("duplicate observation directory")
    return _build(
        batch.plan,
        [e.obs.directory for e in entries],
        output,
        mode=mode,
        matrix=(Path(index), coverage, expected, batch),
    )


def build_index(plan: Path, observations: list[Path], output: Path, *, mode: str) -> str:
    """Return the external SHA-256 pin for the published training manifest.

    The supplied scene plan determines coverage and splits. Each O is matched
    to a T before indexing, even for an observation-only consumer.
    """
    return _build(plan, observations, output, mode=mode, matrix=None)


def _build(plan, observations, output, *, mode, matrix):
    if mode not in MODES or bool(observations) != (mode != "truth"):
        raise ValueError("invalid training mode or observation list")
    if Path(output).is_symlink():
        raise ValueError("symlinked output directory")
    output = Path(output).resolve()
    plan = Path(plan).resolve(strict=True)
    raw = plan.read_bytes()
    cohort = Plan.model_validate_json(raw)
    parents = [(plan.parent / item.truth_dir).resolve(strict=True) for item in cohort.scenes]
    obs = [Path(d).resolve(strict=True) for d in observations]
    if any(output.is_relative_to(d) for d in parents + obs):
        raise ValueError("index must be outside input publications")
    if len({i.scene_id for i in cohort.scenes}) != len(parents):
        raise ValueError("duplicate or cross-split scene")
    candidates = defaultdict(list)
    for path in obs:
        record = json.loads((path / "manifest.json").read_bytes())
        candidates[record["source"]["truth_id"]].append(path)
    meta = {
        "schema": SCHEMA,
        "mode": mode,
        "plan_sha256": digest(cohort.model_dump(mode="json")),
        "coverage": matrix[1]
        if matrix
        else {"scope": "truth_plan" if mode == "truth" else "explicit_list"},
        "blocks": [],
        "artifacts": [],
    }
    sources = SplitIdentity(cohort.scenes)
    identities = set()
    obs_ids = set()
    verified = []
    with publication(output) as tmp:
        with pq.ParquetWriter(tmp / "samples.parquet", FIELDS, compression="zstd") as writer:
            for item, directory in zip(cohort.scenes, parents, strict=True):
                parent = open_truth(directory)
                if parent.manifest_sha256 != item.manifest_sha256 or parent.truth_id in identities:
                    raise ValueError("duplicate or wrong truth manifest")
                identities.add(parent.truth_id)
                verified.append((parent, "truth.h5"))
                with open_h5_read(directory / "truth.h5") as t:
                    _check_scene(item, t, _manifest(parent)["recipe"], sources)
                    if mode == "truth":
                        _write(writer, meta, item, parent, None, t, None, output)
                        continue
                    matches = candidates.pop(parent.truth_id, [])
                    if not matches:
                        raise ValueError("missing observations for planned truth")
                    for path in matches:
                        child = open_obs(path, parent)
                        if matrix and child != matrix[2][path][0]:
                            raise ValueError("batch member changed during indexing")
                        if child.obs_id in obs_ids:
                            raise ValueError("duplicate observation")
                        obs_ids.add(child.obs_id)
                        verified.append((child, "obs.h5"))
                        with open_h5_read(path / "obs.h5") as o:
                            _write(writer, meta, item, parent, child, t, o, output)
                        if matrix:
                            meta["artifacts"][-1]["recipe_id"] = matrix[2][path][1]
        if candidates:
            raise ValueError("observation outside the pinned scene plan")
        if plan.read_bytes() != raw:
            raise ValueError("scene plan changed during indexing")
        for ref, name in verified:
            if (
                checksum(ref.directory / "manifest.json") != ref.manifest_sha256
                or checksum(ref.directory / name) != _manifest(ref)["file"]["sha256"]
            ):
                raise ValueError("publication changed during indexing")
        if matrix:
            index, coverage, expected, _ = matrix
            if (
                checksum(index) != coverage["batch_sha256"]
                or checksum(plan) != coverage["truth_plan_sha256"]
                or len(meta["artifacts"]) != len(expected)
            ):
                raise ValueError("batch or truth plan changed during indexing")
        samples = tmp / "samples.parquet"
        manifest = tmp / "manifest.json"
        _verify_table(samples, meta["blocks"])
        meta["samples_sha256"] = checksum(samples)
        pin = hashlib.sha256(canonical(meta) + b"\n").hexdigest()
        write_record(manifest, meta)
        if matrix:
            from sionna_measurement_sim.app.observation_batch import open_observation_batch

            if open_observation_batch(index, coverage["batch_sha256"]) != matrix[3]:
                raise ValueError("observation batch changed during indexing")
        if (
            manifest.is_symlink()
            or samples.is_symlink()
            or checksum(manifest) != pin
            or checksum(samples) != meta["samples_sha256"]
        ):
            raise ValueError("training index changed before publication")
    return pin
