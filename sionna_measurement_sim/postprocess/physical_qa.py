"""Independent physical distributions and spatial coverage of a pinned V3 A plan."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sionna_measurement_sim.domain.derived import SPEED_OF_LIGHT_MPS
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.split_identity import SplitIdentity
from sionna_measurement_sim.io.stage_store import (
    canonical,
    checksum,
    open_truth,
    publication,
    write_record,
)
from sionna_measurement_sim.postprocess.stage_qa import (
    Plan,
    _axis_digest,
    _payload_stamp,
    _table_pin,
)

_SCHEMA = "sionna_physical_qa_v1"
_PAGE = Path(__file__).with_name("physical_page.html")
_LINK = pa.schema(
    [
        *(
            (k, pa.string())
            for k in (
                "scene_id",
                "split",
                "truth_id",
                "manifest_sha256",
                "direction",
                "coordinate_system",
                "map_id",
                "path_group",
                "status",
                "delay_source",
            )
        ),
        *(
            (k, pa.int64())
            for k in (
                "link_id",
                "bs_id",
                "ue_id",
                "path_count",
                "snapshots",
                "nonzero_cfr_snapshots",
            )
        ),
        *((k, pa.bool_()) for k in ("geometric_exists", "los_exists", "nlos_exists")),
        *((f"{role}_{axis}_m", pa.float64()) for role in ("bs", "ue") for axis in "xyz"),
        *(
            (k, pa.float64())
            for k in (
                "distance_m",
                "incoherent_path_power_db",
                "mean_cfr_power_linear",
                "mean_cfr_gain_db",
                "first_delay_ns",
                "first_range_m",
                "excess_range_m",
                "rms_delay_ns",
            )
        ),
    ],
    metadata={"schema": _SCHEMA, "unit_of_analysis": "one row per (scene_id, link_id)"},
)

_EDGES = {
    "distance_m": [1, 2, 5, 10, 20, 50, 100, 200, 500],
    "path_count": [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024],
    "mean_cfr_gain_db": [-150, -130, -110, -90, -70, -50, -30, -10, 0],
    "first_delay_ns": [1, 5, 10, 20, 50, 100, 200, 500, 1000],
    "excess_range_m": [-1, -0.1, 0, 0.1, 1, 5, 10, 20, 50],
    "rms_delay_ns": [0.1, 1, 2, 5, 10, 20, 50, 100, 200],
}
_SEED = 4115


class _Totals:
    """One vote per link. Zero CFR contributes zero power but has no finite dB value."""

    def __init__(self):
        self.links = self.cfr = self.zero = self.los = self.geometric = 0
        self.power = 0.0
        self.status = Counter()
        self.hist = {k: [0] * (len(edges) + 1) for k, edges in _EDGES.items()}

    def add(self, row):
        self.links += 1
        self.status[row["status"]] += 1
        self.geometric += row["geometric_exists"]
        self.los += row["los_exists"]
        if (power := row["mean_cfr_power_linear"]) is not None:
            self.cfr += 1
            self.power += power
            self.zero += power == 0
        for name, edges in _EDGES.items():
            value = row[name]
            if value is not None:
                self.hist[name][bisect_right(edges, value)] += 1

    def report(self):
        power = self.power / self.cfr if self.cfr else None
        return dict(
            links=self.links,
            geometric_links=self.geometric,
            los_links=self.los,
            los_fraction=self.los / self.links,
            geometric_fraction=self.geometric / self.links,
            cfr_links=self.cfr,
            zero_cfr_links=self.zero if self.cfr else None,
            mean_cfr_power_linear=power,
            mean_cfr_gain_db=10 * math.log10(power) if power else None,
            status=dict(self.status),
            histograms={
                key: dict(count=sum(values), missing=self.links - sum(values), bins=values)
                for key, values in self.hist.items()
            },
        )


def _delays(mask, delays, coefficients):
    """Snapshot zero, combining every valid RX/TX/path entry (including zero gain arrivals)."""
    if not mask.any():
        return None, None
    tau = delays[mask].astype(np.float64)
    first = float(tau.min())
    magnitude = np.abs(coefficients[mask].astype(np.complex128))
    peak = magnitude.max()
    if not peak:
        return first, None
    weight = (magnitude / peak) ** 2
    weight /= weight.sum()
    delta = tau - first
    spread = math.sqrt(float(np.sum(weight * (delta - np.sum(weight * delta)) ** 2)))
    return first, spread


def _delay_block(h, source, sl):
    n = sl.stop - sl.start
    if source is None:
        return [(None, None)] * n
    if source == "labels":
        values = h["labels/first_path_delay_s"][sl]
        if values.shape != (n,) or np.isinf(values).any() or (values < 0).any():
            raise ValueError("invalid first path label")
        return [(None if np.isnan(v) else float(v), None) for v in values]
    if source == "cir":
        g = h["channel/cir"]
        arrays = [g[k][0, sl] for k in ("valid", "delays_s", "coefficients")]
    else:
        arrays = [h["paths/" + k][sl] for k in ("valid", "tau_s", "a")]
    return [_delays(*row) for row in zip(*arrays, strict=True)]


def _rows(h, identity, n, limit):
    source = identity["delay_source"]
    if source in ("cir", "paths"):
        mask = h["channel/cir/valid" if source == "cir" else "paths/valid"]
        # Bound the largest block of path arrays to ~8 MiB, or one physical link.
        limit = min(limit, max(1, (8 << 20) // max(1, 32 * math.prod(mask.shape[-3:]))))
    nt = identity["snapshots"]
    bs, ue = ("rx", "tx") if identity["direction"] == "uplink" else ("tx", "rx")
    for start in range(0, n, limit):
        sl = slice(start, min(start + limit, n))
        q = h["quality"]
        links = h["links/link_id"][sl]
        bp, up = [h[f"devices/{key}_positions_m"][sl].astype(np.float64) for key in (bs, ue)]
        bid, uid = [h[f"links/{key}_id"][sl] for key in (bs, ue)]
        distance = np.linalg.norm(bp - up, axis=1)
        counts, los, nlos, power = [
            q[k][sl]
            for k in ("path_count", "los_exists", "nlos_exists", "incoherent_path_power_db")
        ]
        nz = linear = None
        if "channel/cfr" in h:
            nz = np.zeros(len(links), np.int64)
            linear = np.zeros(len(links), np.float64)
            for t in range(nt):
                nz += q["nonzero"][t, sl]
                linear += 10.0 ** (q["mean_cfr_power_db"][t, sl].astype(np.float64) / 10)
            linear /= nt
            if not np.isfinite(linear).all() or np.any((linear > 0) != (nz > 0)):
                raise ValueError("invalid linear CFR gain")
        for j, (first, rms) in enumerate(_delay_block(h, source, sl)):
            geo = bool(counts[j])
            count = None if nz is None else int(nz[j])
            avg = None if linear is None else float(linear[j])
            group = "los" if los[j] else "nlos_only" if geo else "no_path"
            if not geo:
                status = "response_without_path" if count else "no_path"
                first = rms = None
            else:
                status = (
                    "zero_cfr" if count == 0 else "geometry_only" if count is None else "response"
                )
            length = None if first is None else first * SPEED_OF_LIGHT_MPS
            yield dict(
                **identity,
                link_id=int(links[j]),
                bs_id=int(bid[j]),
                ue_id=int(uid[j]),
                **{
                    f"{role}_{axis}_m": float(v)
                    for role, pts in (("bs", bp), ("ue", up))
                    for axis, v in zip("xyz", pts[j], strict=True)
                },
                geometric_exists=geo,
                los_exists=bool(los[j]),
                nlos_exists=bool(nlos[j]),
                path_count=int(counts[j]),
                path_group=group,
                status=status,
                distance_m=float(distance[j]),
                incoherent_path_power_db=float(power[j]) if geo else None,
                nonzero_cfr_snapshots=count,
                mean_cfr_power_linear=avg,
                mean_cfr_gain_db=10 * math.log10(avg) if avg else None,
                first_delay_ns=None if first is None else first * 1e9,
                first_range_m=length,
                excess_range_m=None if length is None else length - float(distance[j]),
                rms_delay_ns=None if rms is None else rms * 1e9,
            )


def _scene(h, item, ref, record, writer, totals, limit, cap):
    n = len(h["links/link_id"])
    if item.expected_links is not None and item.expected_links != n:
        raise ValueError("planned link count mismatch")
    if (
        h["links/scene_id"].asstr()[0] != item.scene_id
        or record["recipe"]["spec"]["input"]["scene_id"] != item.scene_id
        or h["meta/truth_id"].asstr()[()] != ref.truth_id
    ):
        raise ValueError("truth or scene identity mismatch")
    source = next((k for k in ("cir", "paths", "labels") if k in record["products"]), None)
    identity = dict(
        scene_id=item.scene_id,
        split=item.split,
        truth_id=ref.truth_id,
        manifest_sha256=ref.manifest_sha256,
        direction=h["links/direction"].asstr()[()],
        coordinate_system=h["scene/coordinate_system"].asstr()[()],
        map_id=h["scene/map_id"].asstr()[()],
        snapshots=len(h["axes/time_s"]),
        delay_source=source,
    )
    points = {"ue": {}, "bs": {}}
    reach = Counter()
    stats = _Totals()
    rng = random.Random(f"{_SEED}/{item.scene_id}")
    preview = defaultdict(list)
    seen = Counter()
    buf = []
    for row in _rows(h, identity, n, limit):
        for role, positions in points.items():
            key = row[role + "_id"]
            xyz = tuple(row[f"{role}_{k}_m"] for k in "xyz")
            if xyz != positions.setdefault(key, xyz):
                raise ValueError("inconsistent endpoint position")
        reach[row["ue_id"]] += row["geometric_exists"]
        stats.add(row)
        totals["all"].add(row)
        totals[row["path_group"]].add(row)
        # Retain a bounded deterministic preview, with rare missing paths represented.
        bucket = (row["path_group"], row["status"])
        seen[bucket] += 1
        sample = preview[bucket]
        j = len(sample) if len(sample) < cap else rng.randrange(seen[bucket])
        if j < cap:
            point = {
                k: row[k]
                for k in (
                    "bs_id",
                    "ue_id",
                    "bs_x_m",
                    "bs_y_m",
                    "ue_x_m",
                    "ue_y_m",
                    "distance_m",
                    "mean_cfr_gain_db",
                    "first_range_m",
                    "path_count",
                    "rms_delay_ns",
                    "path_group",
                    "status",
                )
            }
            point["link_id"] = str(row["link_id"])  # IDs may exceed JavaScript integer precision.
            if j == len(sample):
                sample.append(point)
            else:
                sample[j] = point
        buf.append(row)
        if len(buf) >= 2048:
            writer.write_table(pa.Table.from_pylist(buf, schema=_LINK))
            buf.clear()
    if buf:
        writer.write_table(pa.Table.from_pylist(buf, schema=_LINK))
    cells = Counter((math.floor(x), math.floor(y)) for x, y, _ in points["ue"].values())
    sample = [row for group in preview.values() for row in group]
    return dict(
        **identity,
        products=record["products"],
        truth_schema=record["schema_version"],
        stats=stats.report(),
        preview_links=len(sample),
        bs_count=len(points["bs"]),
        ue_count=len(points["ue"]),
        occupied_xy_cells=len(cells),
        max_ue_per_cell=max(cells.values()),
        ue_per_occupied_cell=len(points["ue"]) / len(cells),
        ue_by_geometric_bs_count={str(k): v for k, v in sorted(Counter(reach.values()).items())},
    ), sample


def build_physical_qa(
    plan_path: Path, output_dir: Path, *, plan_sha256: str, block_links: int = 32
) -> dict:
    """Publish link statistics and scene-local previews. Reads only pinned V3 publications."""
    if type(block_links) is not int or block_links < 1:
        raise ValueError("block_links must be positive")
    plan_path = Path(plan_path)
    output_dir = Path(output_dir)
    raw = plan_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != plan_sha256:
        raise ValueError("plan file digest mismatch")
    plan = Plan.model_validate_json(raw)
    if len({item.scene_id for item in plan.scenes}) != len(plan.scenes):
        raise ValueError("duplicate scene")
    root = output_dir.resolve()
    if any(
        root.is_relative_to((plan_path.parent / item.truth_dir).resolve()) for item in plan.scenes
    ):
        raise ValueError("report must be outside truth publications")
    if plan_path.parent.parent.name == "plans" and root.is_relative_to(plan_path.parent.resolve()):
        raise ValueError("report must be outside A plan")
    splits = SplitIdentity(plan.scenes)
    cap = max(1, min(256, 4096 // len(plan.scenes)))
    verified = []
    seen = set()
    totals = defaultdict(_Totals)
    scenes = []
    samples = []
    axis = axes = None
    with publication(output_dir) as out:
        table = out / "links.parquet"
        with pq.ParquetWriter(table, _LINK, compression="zstd") as writer:
            for item in plan.scenes:
                path = plan_path.parent / item.truth_dir
                manifest = path / "manifest.json"
                if manifest.is_symlink():
                    raise ValueError("indirect manifest")
                data = manifest.read_bytes()
                if hashlib.sha256(data).hexdigest() != item.manifest_sha256:
                    raise ValueError("truth manifest digest mismatch")
                stamp = _payload_stamp(path / "truth.h5")
                ref = open_truth(path)
                if ref.manifest_sha256 != item.manifest_sha256 or ref.truth_id in seen:
                    raise ValueError("changed or duplicate truth")
                seen.add(ref.truth_id)
                record = json.loads(data)
                splits.check_recipe(item, record["recipe"])
                with open_h5_read(ref.directory / "truth.h5") as h:
                    key = _axis_digest(h, record["recipe"])
                    if axis is not None and key != axis:
                        raise ValueError("incompatible physical axes")
                    if axes is None:
                        axes = dict(
                            carrier_hz=float(h["axes/carrier_hz"][()]),
                            bandwidth_hz=float(h["axes/bandwidth_hz"][()]),
                            frequency_count=len(h["axes/frequencies_hz"]),
                            delay_reference=h["axes/delay_reference"].asstr()[()],
                            gain_normalization=record["recipe"]["gain_normalization"],
                            coefficient_reference=record["recipe"]["coefficient_reference"],
                            direction=h["links/direction"].asstr()[()],
                            arrays={
                                k: {
                                    field: record["recipe"]["spec"][k][field]
                                    for field in (
                                        "num_rows",
                                        "num_cols",
                                        "vertical_spacing_lambda",
                                        "horizontal_spacing_lambda",
                                        "pattern",
                                        "polarization",
                                    )
                                }
                                for k in ("bs", "ue")
                            },
                        )
                    axis = key
                    scene, sample = _scene(h, item, ref, record, writer, totals, block_links, cap)
                    scenes.append(scene)
                    samples.append(sample)
                verified.append((path, ref, stamp))
        total = totals.pop("all").report()
        table_pin = _table_pin(table, _LINK, total["links"])
        report = dict(
            schema=_SCHEMA,
            plan_file_sha256=plan_sha256,
            axis_sha256=axis,
            axes=axes,
            scene_mean_los_fraction=sum(s["stats"]["los_fraction"] for s in scenes) / len(scenes),
            scope="all_physical_links",
            scene_count=len(scenes),
            totals=total,
            by_path_group={k: v.report() for k, v in totals.items()},
            scene_mean_geometric_fraction=sum(s["stats"]["geometric_fraction"] for s in scenes)
            / len(scenes),
            scenes=scenes,
            histogram_upper_edges=_EDGES,
            definitions={
                "histograms": "[lower, upper), unbounded outer bins. "
                "Missing counts include undefined dB for zero power.",
                "distance_m": "Euclidean distance between device "
                "origins. first_range_m = c * earliest valid delay.",
                "excess_range_m": "first_range_m - distance_m. Array "
                "elements may be closer than their origins.",
                "first_delay_ns": "Snapshot zero. Earliest valid entry "
                "across RX/TX. CIR then paths, then first-delay label only.",
                "rms_delay_ns": "Power-weighted standard deviation "
                "across valid port/path pairs. Null if unavailable or zero weight.",
                "mean_cfr_gain_db": "10 log10(mean linear gain over "
                "snapshots, ports and tones). Null if absent or zero. Include zeros in means.",
                "incoherent_path_power_db": "Published per-path "
                "sum averaged over port pairs for geometric links. Native A floors at 1e-30.",
                "zero_cfr_links": "All snapshots zero. Includes no-path links with zero CFR.",
                "geometry": "LoS includes mixed paths. BS counts "
                "use geometry only, without a received-power threshold.",
                "spatial": "Scene-local XY. Density counts unique "
                "UE IDs per occupied 1 m square, across heights. No interpolation.",
                "preview": f"Reservoir by scene, path group and "
                f"status. Cap {cap} per stratum. Python random seed {_SEED}/scene_id.",
            },
        )
        embedded = json.dumps(
            dict(report=report, samples=samples),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        page = (
            _PAGE.read_text(encoding="utf-8")
            .replace("__DATA__", embedded.replace("<", "\\u003c"))
            .encode()
        )
        (out / "index.html").write_bytes(page)
        report["files"] = {
            "links.parquet": table_pin,
            "index.html": hashlib.sha256(page).hexdigest(),
        }
        expected = hashlib.sha256(canonical(report) + b"\n").hexdigest()
        write_record(out / "summary.json", report)
        for name, pin in {**report["files"], "summary.json": expected}.items():
            if (out / name).is_symlink() or checksum(out / name) != pin:
                raise ValueError(f"changed physical report: {name}")
        for path, ref, stamp in verified:
            manifest = path / "manifest.json"
            if (
                path.resolve() != ref.directory
                or manifest.is_symlink()
                or checksum(manifest) != ref.manifest_sha256
                or _payload_stamp(path / "truth.h5") != stamp
            ):
                raise ValueError("truth changed during physical QA")
        if plan_path.read_bytes() != raw:
            raise ValueError("plan changed during physical QA")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--plan-sha256", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--block-links", type=int, default=32)
    args = p.parse_args()
    try:
        report = build_physical_qa(
            args.plan, args.output_dir, plan_sha256=args.plan_sha256, block_links=args.block_links
        )
    except (OSError, KeyError, TypeError, ValueError) as exc:
        p.error(str(exc))
    path = args.output_dir.resolve() / "summary.json"
    print(
        json.dumps(dict(summary=str(path), sha256=checksum(path), links=report["totals"]["links"]))
    )


if __name__ == "__main__":
    main()
