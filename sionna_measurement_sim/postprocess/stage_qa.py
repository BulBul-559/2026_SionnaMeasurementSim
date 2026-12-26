"""Exhaustive, read-only QA for a manifest-pinned cohort of V3 truth publications."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import stat
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from sionna_measurement_sim.domain.channel_ops import sample_grid
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.split_identity import SplitIdentity
from sionna_measurement_sim.io.stage_store import (
    canonical,
    checksum,
    digest,
    open_truth,
    publication,
    write_record,
)


class Scene(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    scene_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    truth_dir: Path
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected_links: int | None = Field(default=None, ge=1)


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scenes: list[Scene] = Field(min_length=1)


_ANOMALY = pa.schema([
    ("scene_id", pa.string()), ("split", pa.string()), ("link_id", pa.int64()),
    ("snapshot_id", pa.int64()), ("reason", pa.string()),
])
_SCENE = pa.schema([
    ("scene_id", pa.string()), ("split", pa.string()), ("truth_id", pa.string()),
    ("manifest_sha256", pa.string()), ("axis_sha256", pa.string()),
    ("links", pa.int64()), ("geometric_links", pa.int64()), ("los_links", pa.int64()),
    ("snapshots", pa.int64()), ("cfr_link_snapshots", pa.int64()),
    ("zero_cfr", pa.int64()), ("mean_cfr_power_linear", pa.float64()),
    ("anomalies", pa.int64()),
])


def _axis_digest(h5: h5py.File, recipe: dict[str, Any]) -> str:
    spec = recipe["spec"]
    grid = spec["grid"]
    freq = grid.get("frequencies_hz")
    if freq is None:
        freq = sample_grid(
            grid["carrier_hz"], grid["count"], grid["spacing_hz"], grid["layout"]
        ).frequencies_hz
    times = np.arange(spec["snapshots"]) / (spec["sampling_hz"] or 1)
    if (
        not np.array_equal(h5["axes/frequencies_hz"][:], freq)
        or not np.array_equal(h5["axes/time_s"][:], times)
        or h5["axes/carrier_hz"][()] != grid["carrier_hz"]
        or h5["axes/bandwidth_hz"][()] != grid["count"] * grid["spacing_hz"]
        or h5["links/direction"].asstr()[()] != spec["direction"]
    ):
        raise ValueError("physical axes disagree with the published recipe")

    arrays = {
        role: {k: spec[role][k] for k in (
            "num_rows", "num_cols", "vertical_spacing_lambda",
            "horizontal_spacing_lambda", "pattern", "polarization",
        )}
        for role in ("ue", "bs")
    }
    tx_role = "ue" if spec["direction"] == "uplink" else "bs"
    for axis, role in (("tx", tx_role), ("rx", "bs" if tx_role == "ue" else "ue")):
        expected = arrays[role]
        shape = [expected["num_rows"], expected["num_cols"]]
        spacing = [expected["vertical_spacing_lambda"], expected["horizontal_spacing_lambda"]]
        if (
            not np.array_equal(h5[f"devices/{axis}_array_shape"][:], shape)
            or not np.array_equal(h5[f"devices/{axis}_spacing_lambda"][:], spacing)
            or h5[f"devices/{axis}_pattern"].asstr()[()] != expected["pattern"]
            or h5[f"devices/{axis}_polarization"].asstr()[()] != expected["polarization"]
        ):
            raise ValueError("antenna axes disagree with the published recipe")
    return digest({
        "carrier_hz": grid["carrier_hz"], "frequencies_hz": np.asarray(freq).tolist(),
        "time_s": times.tolist(), "direction": spec["direction"], "arrays": arrays,
        "delay_reference": h5["axes/delay_reference"].asstr()[()],
        "coefficient_reference": recipe["coefficient_reference"],
        "gain_normalization": recipe["gain_normalization"],
    })


def _scan(
    h5: h5py.File, scene: Scene, writer: pq.ParquetWriter, block_links: int
) -> dict[str, Any]:
    n = len(h5["links/link_id"])
    if scene.expected_links is not None and n != scene.expected_links:
        raise ValueError(f"expected {scene.expected_links} links, found {n}")
    snapshots = len(h5["axes/time_s"])
    has_cfr = "channel/cfr" in h5
    geometric = los = zeros = issues = 0
    power_sum = 0.0
    buffered: list[dict[str, Any]] = []
    for start in range(0, n, block_links):
        sl = slice(start, min(n, start + block_links))
        if not np.all(h5["links/scene_id"].asstr()[sl] == scene.scene_id):
            raise ValueError("unexpected scene ID in link table")
        ids = h5["links/link_id"][sl]
        tx = h5["links/tx_id"][sl].astype(np.int64)
        rx = h5["links/rx_id"][sl].astype(np.int64)
        if not np.array_equal((tx << 32) | rx, ids):
            raise ValueError("link identity disagrees with endpoints")
        path = h5["quality/geometric_exists"][sl]
        visible = h5["quality/los_exists"][sl]
        if path.dtype.kind != "b" or visible.dtype.kind != "b" or np.any(visible & ~path):
            raise ValueError("inconsistent propagation flags")
        geometric += int(path.sum())
        los += int(visible.sum())
        for t in range(snapshots if has_cfr else 1):
            if has_cfr:
                # open_truth validated every complex sample, power and nonzero flag.
                # Aggregate those verified summaries without reading the tensor again.
                db = h5["quality/mean_cfr_power_db"][t, sl].astype(np.float64)
                power_sum += float(np.power(10.0, db / 10.0).sum())
                zero = ~h5["quality/nonzero"][t, sl]
                zeros += int(zero.sum())
                reasons = (
                    ("no_geometric_path", ~path & zero),
                    ("zero_with_path", path & zero),
                    ("nonzero_without_path", ~path & ~zero),
                )
            else:
                reasons = (("no_geometric_path", ~path),)
            rows = [
                {"scene_id": scene.scene_id, "split": scene.split, "link_id": int(key),
                 "snapshot_id": t if has_cfr else None, "reason": reason}
                for reason, selected in reasons for key in ids[selected]
            ]
            buffered.extend(rows)
            issues += len(rows)
            if len(buffered) >= 4096:
                writer.write_table(pa.Table.from_pylist(buffered, schema=_ANOMALY))
                buffered.clear()
    if buffered:
        writer.write_table(pa.Table.from_pylist(buffered, schema=_ANOMALY))
    observations = n * snapshots if has_cfr else 0
    return {
        "links": n, "geometric_links": geometric, "los_links": los, "snapshots": snapshots,
        "cfr_link_snapshots": observations, "zero_cfr": zeros if has_cfr else None,
        "mean_cfr_power_linear": power_sum / observations if observations else None,
        "anomalies": issues,
    }


def _aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = sum(r["links"] for r in rows)
    geometric = sum(r["geometric_links"] for r in rows)
    samples = sum(r["cfr_link_snapshots"] for r in rows)
    zeros = sum(r["zero_cfr"] or 0 for r in rows)
    total = sum((r["mean_cfr_power_linear"] or 0) * r["cfr_link_snapshots"] for r in rows)
    return {
        "scenes": len(rows), "links": n, "geometric_links": geometric,
        "los_links": sum(r["los_links"] for r in rows),
        "geometric_link_fraction": geometric / n,
        "mean_scene_geometric_fraction": sum(r["geometric_links"]/r["links"] for r in rows)
        / len(rows),
        "cfr_link_snapshots": samples, "zero_cfr": zeros if samples else None,
        "zero_cfr_fraction": zeros / samples if samples else None,
        "mean_cfr_power_linear": total / samples if samples else None,
        "mean_cfr_power_db": float(10 * np.log10(total / samples)) if total else None,
        "anomalies": sum(r["anomalies"] for r in rows),
    }


def _page(summary: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    cells = []
    for row in rows:
        sid, split = html.escape(row["scene_id"]), html.escape(row["split"])
        coverage = row["geometric_links"] / row["links"]
        zeros = "无 CFR" if row["zero_cfr"] is None else str(row["zero_cfr"])
        cells.append(
            f'<tr><td>{sid}</td><td>{split}</td><td>{row["links"]}</td>'
            f'<td><meter value="{coverage}"></meter> {coverage:.1%}</td>'
            f'<td>{row["cfr_link_snapshots"]}</td><td>{zeros}</td><td>{row["anomalies"]}</td></tr>'
        )
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>传播真值全量检查</title>
<style>body{{margin:4% auto;max-width:1100px;padding:1rem;color:#143042;font:16px system-ui}}
table{{width:100%;border-collapse:collapse}}td,th{{padding:.6rem;border-bottom:1px solid #ccd}}
th{{background:#e6f3f2}}td{{text-align:right}}td:first-child{{text-align:left}}</style>
<h1>传播真值全量检查</h1>
<p>{summary["scenes"]} 个场景 · {summary["links"]} 条物理链路 ·
{summary["geometric_links"]} 条有传播路径 · {summary["anomalies"]} 条需关注记录</p>
<p>覆盖率以链路为分母。全零响应按链路与快照的组合统计。无 CFR 的场景仅按链路检查无路径情况。</p>
<p><a href="summary.json">全局统计</a> · <a href="scenes.parquet">场景明细</a> ·
<a href="anomalies.parquet">异常定位</a></p>
<table><thead><tr><th>场景</th><th>分组</th><th>链路</th><th>有路径</th>
<th>CFR 链路快照</th><th>全零响应</th><th>需关注</th></tr></thead>
<tbody>{"".join(cells)}</tbody></table></html>"""


def _payload_stamp(path: Path) -> tuple[int, ...]:
    """Bind the initial full checksum to a regular file without hashing the H5 twice."""
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("expected a regular truth payload")
    return st.st_dev, st.st_ino, st.st_ctime_ns, st.st_mtime_ns, st.st_size


def _table_pin(path: Path, schema: pa.Schema, count: int) -> str:
    with pq.ParquetFile(path) as table:
        if table.schema_arrow != schema or table.metadata.num_rows != count:
            raise ValueError(f"invalid truth QA table: {path.name}")
    return checksum(path)


def build_truth_qa(
    plan_path: Path,
    output_dir: Path,
    *,
    block_links: int = 64,
    plan_sha256: str | None = None,
) -> dict[str, Any]:
    """Optionally pin the exact plan bytes returned by A, then verify the entire cohort."""
    if block_links < 1:
        raise ValueError("block_links must be positive")
    frozen = plan_path.read_bytes()
    file_pin = hashlib.sha256(frozen).hexdigest()
    if plan_sha256 is not None and file_pin != plan_sha256:
        raise ValueError("truth plan file digest mismatch")
    plan = Plan.model_validate_json(frozen)
    semantic_pin = digest(plan.model_dump(mode="json"))
    seen: dict[str, str] = {}
    for item in plan.scenes:
        if output_dir.resolve().is_relative_to((plan_path.parent / item.truth_dir).resolve()):
            raise ValueError("QA output must be outside the parent truth publication")
        if item.scene_id in seen:
            kind = "cross-split" if item.split != seen[item.scene_id] else "duplicate"
            raise ValueError(f"{kind} scene {item.scene_id}")
        seen[item.scene_id] = item.split

    rows = []
    identities: set[str] = set()
    verified = []
    sources = SplitIdentity(plan.scenes)
    with publication(output_dir) as target:
        with pq.ParquetWriter(target / "anomalies.parquet", _ANOMALY) as writer:
            for item in plan.scenes:
                directory = plan_path.parent / item.truth_dir
                manifest = directory / "manifest.json"
                raw = manifest.read_bytes()
                if manifest.is_symlink() or hashlib.sha256(raw).hexdigest() != item.manifest_sha256:
                    raise ValueError(f"manifest digest mismatch: {item.scene_id}")
                stamp = _payload_stamp(directory / "truth.h5")
                ref = open_truth(directory)
                if ref.manifest_sha256 != item.manifest_sha256:
                    raise ValueError(f"manifest changed during QA: {item.scene_id}")
                verified.append((directory, ref, stamp))
                if ref.truth_id in identities:
                    raise ValueError(f"duplicate truth: {item.scene_id}")
                identities.add(ref.truth_id)
                recipe = json.loads(raw)["recipe"]
                if recipe["spec"]["input"]["scene_id"] != item.scene_id:
                    raise ValueError(f"planned scene ID mismatch: {item.scene_id}")
                sources.check_recipe(item, recipe)
                with open_h5_read(ref.directory / "truth.h5") as h5:
                    if h5["meta/truth_id"].asstr()[()] != ref.truth_id:
                        raise ValueError(f"wrong truth while scanning: {item.scene_id}")
                    axis = _axis_digest(h5, recipe)
                    if rows and axis != rows[0]["axis_sha256"]:
                        raise ValueError(f"physical axes differ for {item.scene_id}")
                    stats = _scan(h5, item, writer, block_links)
                rows.append({
                    "scene_id": item.scene_id, "split": item.split, "truth_id": ref.truth_id,
                    "manifest_sha256": item.manifest_sha256, "axis_sha256": axis, **stats,
                })
        summary = {
            "schema_version": "1.0.0", "scope": "published_truth_full_scan",
            # Preserve v1's semantic key. Only the file digest is a pin for B and C.
            "plan_sha256": semantic_pin,
            "plan_semantic_sha256": semantic_pin,
            "plan_file_sha256": file_pin,
            "plan_pin_verified": plan_sha256 is not None,
            "axis_sha256": rows[0]["axis_sha256"], **_aggregate(rows),
            "splits": {
                split: _aggregate([r for r in rows if r["split"] == split])
                for split in sorted(set(seen.values()))
            },
        }
        issues = _table_pin(target / "anomalies.parquet", _ANOMALY, summary["anomalies"])
        pq.write_table(pa.Table.from_pylist(rows, schema=_SCENE), target / "scenes.parquet")
        scenes = _table_pin(target / "scenes.parquet", _SCENE, len(rows))
        page = _page(summary, rows).encode("utf-8")
        files = {
            "anomalies.parquet": issues,
            "scenes.parquet": scenes,
            "index.html": hashlib.sha256(page).hexdigest(),
        }
        summary["files"] = files.copy()
        expected = hashlib.sha256(canonical(summary) + b"\n").hexdigest()
        write_record(target / "summary.json", summary)
        (target / "index.html").write_bytes(page)
        for name, pin in {**files, "summary.json": expected}.items():
            path = target / name
            if path.is_symlink() or checksum(path) != pin:
                raise ValueError(f"truth QA report changed: {name}")

        # Revisit every scene, even if a later scan replaced an earlier publication.
        for directory, ref, stamp in verified:
            manifest = directory / "manifest.json"
            if (
                directory.resolve() != ref.directory
                or manifest.is_symlink()
                or checksum(manifest) != ref.manifest_sha256
                or _payload_stamp(directory / "truth.h5") != stamp
            ):
                raise ValueError(f"truth publication changed during QA: {directory}")
        if plan_path.read_bytes() != frozen:
            raise ValueError("truth plan changed during QA")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", help="SHA-256 of the exact plan file returned by A")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-links", type=int, default=64)
    args = parser.parse_args()
    try:
        summary = build_truth_qa(
            args.plan, args.output_dir, block_links=args.block_links, plan_sha256=args.plan_sha256
        )
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
