"""Read a verified B index and publish independently replayable, pooled C metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from shutil import copyfile
from uuid import uuid4

import pyarrow as pa
import pyarrow.parquet as pq

from sionna_measurement_sim.app.evaluate import _write_verified
from sionna_measurement_sim.io import cohort_axes
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_provenance import producer
from sionna_measurement_sim.io.stage_store import (
    canonical,
    checksum,
    digest,
    publication,
    write_record,
)
from sionna_measurement_sim.postprocess import measurement_page
from sionna_measurement_sim.postprocess import measurement_summary as summary

_SCHEMA = "sionna_batch_evaluation_v1"


def _version():
    return {
        "evaluation": producer("evaluation"),
        "batch": checksum(Path(__file__)),
        "aggregation": checksum(Path(summary.__file__)),
        "report": checksum(Path(measurement_page.__file__)),
        "template": checksum(measurement_page.TEMPLATE),
        "axes": checksum(Path(cohort_axes.__file__)),
    }


def _axes(entry):
    """A shared recipe does not imply equal carriers, port maps or estimator masks."""
    manifest = json.loads((entry.obs.directory / "manifest.json").read_bytes())
    recipe = manifest["recipe"]
    prior = recipe.get("receiver_noise", {}).get("source", "legacy_unspecified")
    source = json.loads((entry.truth.directory / "manifest.json").read_bytes())["recipe"]
    with (
        open_h5_read(entry.truth.directory / "truth.h5") as t,
        open_h5_read(entry.obs.directory / "obs.h5") as h,
    ):
        properties = {
            "channel": cohort_axes.channel_axes(t, h, source),
            "receiver": recipe["receiver"],
            "source": recipe["source"],
            "power_reference": recipe["power_reference"],
            "noise_reference": recipe["noise_reference"],
            "receiver_prior": prior,
            "resources": {
                k: h["resources/" + k][:].tolist()
                for k in (*summary.REGIONS, "port_map", "fft_bin")
            },
        }
    return digest(properties), prior


def _identity(entry):
    return {
        "truth_id": entry.truth.truth_id,
        "truth_manifest_sha256": entry.truth.manifest_sha256,
        "obs_id": entry.obs.obs_id,
        "obs_manifest_sha256": entry.obs.manifest_sha256,
    }


def _files(directory, details):
    names = ["metrics.json"]
    if details:
        names += ["details.parquet", "index.html"]
    if any((directory / name).is_symlink() or not (directory / name).is_file() for name in names):
        raise ValueError("missing or symlinked comparison file")
    return {name: checksum(directory / name) for name in names}


def _lookup(bucket, key, details):
    if not bucket.is_dir() or bucket.is_symlink():
        return None
    for candidate in sorted(bucket.glob("*/record.json")):
        if candidate.is_symlink() or candidate.parent.is_symlink():
            continue
        try:
            # The directory name pins the record. A half-written attempt is invisible.
            if checksum(candidate) != candidate.parent.name.split("-")[0]:
                continue
            record = json.loads(candidate.read_bytes())
            if record["key"] == key and record["files"] == _files(candidate.parent, details):
                return candidate.parent, record["files"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def _score(entry, directory, version, cache, details, block_frames):
    identity = _identity(entry)
    key = digest({"inputs": identity, "details": details, "version": version})
    bucket = cache / key if cache is not None else None
    if bucket is not None and (bucket.is_symlink() or bucket.resolve() != bucket):
        raise ValueError("invalid checkpoint path")
    found = _lookup(bucket, key, details) if bucket is not None else None
    directory.mkdir()
    if found is not None:
        root, files = found
        for name in files:
            copyfile(root / name, directory / name)
        if files != _files(directory, details):
            raise ValueError("comparison cache changed during copy")
        result = json.loads((directory / "metrics.json").read_bytes())
    else:
        result = _write_verified(
            entry.truth, entry.obs, directory, block_frames=block_frames, details=details
        )
        files = _files(directory, details)
    if result["producer"] != version["evaluation"] or any(
        result[k] != v for k, v in identity.items()
    ):
        raise ValueError("comparison provenance mismatch")
    if bucket is not None and found is None:
        for ref, name in ((entry.truth, "truth.h5"), (entry.obs, "obs.h5")):
            manifest = ref.directory / "manifest.json"
            record = manifest.read_bytes()
            if (
                hashlib.sha256(record).hexdigest() != ref.manifest_sha256
                or checksum(ref.directory / name) != json.loads(record)["file"]["sha256"]
            ):
                raise ValueError("input changed during checkpointing")
        # Store a copy, never a writable hardlink into another publication.
        record = {"key": key, "files": files}
        fingerprint = hashlib.sha256(canonical(record) + b"\n").hexdigest()
        with publication(bucket / f"{fingerprint}-{uuid4().hex}") as stage:
            for name in files:
                copyfile(directory / name, stage / name)
            if _files(stage, details) != files:
                raise ValueError("comparison checkpoint copy failed")
            write_record(stage / "record.json", record)
    axis, prior = _axes(entry)
    spec = entry.spec
    noise = next((s for s in spec["impairments"] if s["kind"] in ("awgn", "thermal_noise")), {})
    return {
        **result,
        "scene_id": entry.scene_id,
        "split": entry.split,
        "recipe_id": entry.recipe_id,
        "protocol": spec["protocol"],
        "trial_id": spec["trial_id"],
        "receiver_prior": prior,
        "noise": noise.get("kind", "none"),
        "snr_db": noise.get("snr_db"),
        "axis_sha256": axis,
        "path": "pairs/" + directory.name,
        "files": files,
    }, found is not None


def _validate_paths(index, batch, output, cache):
    destinations = [output] if cache is None else [output, cache]
    if cache is not None and (cache.is_relative_to(output) or output.is_relative_to(cache)):
        raise ValueError("output and checkpoint directories must be disjoint")
    inputs = {index.parent}
    if batch.plan.parent.parent.name == "plans":
        inputs.add(batch.plan.parent)
    inputs.update(ref.directory for e in batch.entries for ref in (e.truth, e.obs))
    if any(dst.is_relative_to(src) for src in inputs for dst in destinations):
        raise ValueError("batch evaluation must be separate from inputs")


def evaluate_batch(
    index: Path,
    pin: str,
    output: Path,
    *,
    block_frames: int = 64,
    details: bool = False,
    work_dir: Path | None = None,
) -> dict:
    """Verify every parent and recipe, then publish a self-contained C directory."""
    from sionna_measurement_sim.app.observation_batch import open_observation_batch

    if type(block_frames) is not int or block_frames < 1:
        raise ValueError("block_frames must be a positive integer")
    if Path(output).is_symlink() or (work_dir is not None and Path(work_dir).is_symlink()):
        raise ValueError("output or work directory is a symlink")
    index = Path(index).resolve(strict=True)
    batch = open_observation_batch(index, pin)
    output = Path(output).resolve()
    cache = Path(work_dir).resolve() if work_dir is not None else None
    _validate_paths(index, batch, output, cache)
    version = _version()
    rows = []
    reused = 0
    with publication(output) as temp:
        (temp / "pairs").mkdir()
        for i, entry in enumerate(batch.entries):
            row, hit = _score(
                entry, temp / "pairs" / f"{i:08d}", version, cache, details, block_frames
            )
            rows.append(row)
            reused += int(hit)
        stats = summary.summarize(rows)
        flat = list(summary.flat_rows(rows))
        # Restored JSON records are canonicalized. Do not let insertion order
        # or a cohort with no decoder change the physical Parquet schema.
        columns = {k: [r[k] for r in flat] for k in sorted(flat[0])}
        floating = {
            "decoder_ber",
            "decoder_bler",
            "snr_db",
            "spatial_min_ratio",
            "spatial_max_ratio",
        }
        for key, values in columns.items():
            if key in floating or key.endswith("_nmse"):
                columns[key] = pa.array(values, type=pa.float64())
            elif key.startswith(("decoder_", "spatial_")):
                columns[key] = pa.array(values, type=pa.int64())
        table = pa.table(columns)
        pq.write_table(table, temp / "scenes.parquet", compression="zstd")
        report = {
            "schema": _SCHEMA,
            "producer": version,
            "observation_batch_sha256": pin,
            "truth_plan_sha256": batch.plan_sha256,
            "details": details,
            "reused": reused,
            "aggregation": "ratio_of_summed_energies_and_unweighted_mean_of_scored_scenes",
            **stats,
            "recipes": {
                e.recipe_id: {
                    "spec": e.spec,
                    **(
                        {"selected_observation_ids": list(e.selected_observation_ids)}
                        if e.selected_observation_ids is not None
                        else {}
                    ),
                }
                for e in batch.entries
            },
        }
        if any(digest(request) != key for key, request in report["recipes"].items()):
            raise ValueError("recipe identity mismatch")
        measurement_page.render(temp, report, flat)
        report["files"] = {name: checksum(temp / name) for name in ("scenes.parquet", "index.html")}
        report["pairs"] = [{"path": r["path"], "files": r["files"]} for r in rows]
        for pair in report["pairs"]:
            if pair["files"] != _files(temp / pair["path"], details):
                raise ValueError("comparison changed during evaluation")
        verified = open_observation_batch(index, pin)
        if verified.entries != batch.entries or version != _version():
            raise ValueError("batch or code changed during evaluation")
        write_record(temp / "summary.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--batch", type=Path, required=True)
    p.add_argument("--batch-pin", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--work-dir", type=Path)
    p.add_argument("--details", action="store_true")
    p.add_argument("--block-frames", type=int, default=64)
    args = p.parse_args()
    result = evaluate_batch(
        args.batch,
        args.batch_pin,
        args.output,
        block_frames=args.block_frames,
        details=args.details,
        work_dir=args.work_dir,
    )
    path = args.output.resolve() / "summary.json"
    print(json.dumps({"summary": str(path), "sha256": checksum(path), "counts": result["counts"]}))


if __name__ == "__main__":
    main()
