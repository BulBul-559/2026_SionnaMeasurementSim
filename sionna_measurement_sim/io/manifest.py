"""Manifest writer for run directories."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from xml.etree import ElementTree

import h5py


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scene_input_digests(scene_file: Path, label_file: Path) -> dict[str, str]:
    """Hash labels, scene XML and static filename references (including XML includes)."""
    inputs = {str(label_file.resolve()): file_sha256(label_file)}
    pending = [scene_file.resolve()]
    while pending:
        path = pending.pop()
        if str(path) in inputs:
            continue
        inputs[str(path)] = file_sha256(path)
        if path.suffix.lower() == ".xml":
            for node in ElementTree.parse(path).iter():
                name = node.get("filename")
                if node.get("name") == "filename":
                    name = node.get("value")
                if name:
                    pending.append((path.parent / name).resolve())
    return inputs


def json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        "w", encoding="utf-8", dir=output_path.parent, prefix=f".{output_path.name}.",
        delete=False,
    ) as tmp:
        temporary = Path(tmp.name)
        try:
            json.dump(manifest, tmp, indent=2, sort_keys=True)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
    return output_path


def _verify_bundles(results, bundles, bs_count, tx_role):
    """Verify the on-disk fragment map once per bundle, even without schema validation."""
    by_file = {}
    for item in results:
        path = Path(item["result_h5"]).resolve()
        if path != Path(item["bundle_h5"]).resolve():
            raise ValueError("Bundle paths disagree")
        by_file.setdefault(path, []).append(item)

    for bundle in bundles:
        path = Path(bundle["bundle_h5"]).resolve()
        rows = by_file.pop(path, [])
        if not rows or len(rows) != bundle["fragment_count"]:
            raise ValueError(f"Missing or duplicate bundle fragments in {path}")
        rows.sort(key=lambda item: item["append_start"])
        offsets, ue = [], []
        for row in rows:
            count = len(row["global_ue_indices"])
            if (row["append_start"], row["append_count"]) != (len(ue), count):
                raise ValueError(f"Noncontiguous fragment in {path}")
            offsets.append([len(ue), count])
            ue.extend(row["global_ue_indices"])
        if (
            bundle["global_ue_indices"] != ue or bundle["ue_count"] != len(ue)
            or set(bundle["planned_shard_indices"]) != {r["parent_shard_index"] for r in rows}
        ):
            raise ValueError(f"Bundle plan mismatch in {path}")
        role = "tx" if tx_role == "ue" else "rx"
        expected = {
            "fragment_count": len(rows),
            "ue_count": len(ue),
            "global_ue_indices": ue,
            "shard_offsets": offsets,
            **{key: [r[key] for r in rows] for key in ("shard_index", "parent_shard_index")},
        }
        for axis in ("tx", "rx"):
            key = f"global_{axis}_indices"
            expected[key] = [v for r in rows for v in r[key]]
        with h5py.File(path, "r") as h5:
            index = h5["bundle"]
            if (
                index["ue_axis_role"].asstr()[()] != role
                or index["fragment_id"].asstr()[:].tolist() != [r["shard_id"] for r in rows]
                or any(index[k][()].tolist() != v for k, v in expected.items())
                or any(
                    len(h5[f"topology/{axis}_positions_m"])
                    != (len(ue) if axis == role else bs_count)
                    for axis in ("tx", "rx")
                )
            ):
                raise ValueError(f"Bundle H5 fragment identities disagree with {path}")
    if by_file:
        raise ValueError("Unlisted bundles in aggregate")


def validate_shard_coverage(
    specs: list[Any],
    results: list[dict[str, Any]],
    *,
    bs_count: int,
    tx_role: str,
    bundles: list[dict[str, Any]] | None = None,
) -> None:
    """Verify actual leaves against their planned parents before publishing a run."""
    if not specs or not results or bs_count < 1:
        raise ValueError("Cannot publish empty shard coverage")
    remaining: dict[int, set[int]] = {}
    planned: set[int] = set()
    for spec in specs:
        indices = list(spec.ue_indices or range(spec.ue_start, spec.ue_start + spec.ue_count))
        if (
            not indices or len(set(indices)) != len(indices)
            or spec.shard_index in remaining or planned.intersection(indices)
        ):
            raise ValueError("Empty or overlapping shard plan")
        remaining[spec.shard_index] = set(indices)
        planned.update(indices)

    if bundles is not None:
        _verify_bundles(results, bundles, bs_count, tx_role)
    bs = list(range(bs_count))
    seen_ids: set[str] = set()
    for item in results:
        parent = item.get("parent_shard_index", item.get("shard_index"))
        shard_id = item.get("shard_id")
        if not shard_id or shard_id in seen_ids or parent not in remaining:
            raise ValueError(f"Duplicate or unknown shard {shard_id!r}")
        seen_ids.add(shard_id)
        path = Path(item["result_h5"])
        tx, rx = item["global_tx_indices"], item["global_rx_indices"]
        if bundles is None:
            with h5py.File(path, "r") as h5:
                if (
                    h5["shard/global_tx_indices"][()].tolist() != tx
                    or h5["shard/global_rx_indices"][()].tolist() != rx
                ):
                    raise ValueError(f"Shard TX/RX identities disagree with {path}")
        ue, stations = (tx, rx) if tx_role == "ue" else (rx, tx)
        if (
            stations != bs or not ue or len(ue) != len(set(ue))
            or not remaining[parent].issuperset(ue)
            or item.get("ue_count", len(ue)) != len(ue)
        ):
            raise ValueError(f"Duplicate or unexpected UE/BS coverage for shard {shard_id}")
        # Legacy shard summaries inferred UE=TX even for a downlink. Use the
        # verified physical axes, never an inferred local range, in the aggregate.
        if (bundles is not None or tx_role == "ue") and (
            item.get("global_ue_indices") != ue or item.get("global_bs_indices") != stations
        ):
            raise ValueError(f"Shard UE/BS identities disagree with {path}")
        item.update(global_ue_indices=ue, global_bs_indices=stations, global_ue_count=len(ue))
        remaining[parent].difference_update(ue)
    if any(remaining.values()):
        raise ValueError("Incomplete UE coverage for planned shards")
