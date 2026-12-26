"""Full observation QA from verified V3 O publications, without loading any parent."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from sionna_measurement_sim.config.stages import parse_observation
from sionna_measurement_sim.domain.noise import validate_noise_levels, validate_noise_recipe
from sionna_measurement_sim.io.h5_access import open_h5_read
from sionna_measurement_sim.io.stage_alignment import check_transmitter, planned_ids
from sionna_measurement_sim.io.stage_store import (
    checksum,
    digest,
    publication,
    read_observation_manifest,
    write_record,
)

_ANOMALY = pa.schema(
    [
        ("obs_id", pa.string()),
        ("config_id", pa.string()),
        ("trial_id", pa.int64()),
        ("row", pa.int64()),
        ("observation_id", pa.int64()),
        ("snapshot_id", pa.int64()),
        ("frame_id", pa.int64()),
        ("rx_id", pa.int64()),
        ("group_id", pa.int64()),
        ("scope", pa.string()),
        ("member", pa.int32()),
        ("link_id", pa.int64()),
        ("estimation_success", pa.bool_()),
        ("reason", pa.string()),
        ("decoding", pa.string()),
        ("cp_short_cells", pa.int64()),
        ("first_rx_ant", pa.int32()),
        ("first_symbol", pa.int32()),
    ]
)


def _resource_axes(h, spec):
    """Check the recipe against the captured axes before grouping trials."""
    r = h["resources"]
    bins = 242 if spec.protocol == "wifi_he_su" else spec.num_prb * 12
    if (
        len(r["fft_bin"]) != bins
        or r["spacing_hz"][()] != spec.spacing_hz
        or bool(spec.iq) != ("sampling" in h)
        or spec.save_rx != ("signal/rx_grid" in h)
    ):
        raise ValueError("observation resources disagree with recipe")
    if spec.iq:
        iq = h["sampling"]
        cp = np.broadcast_to(spec.iq.cp_length, iq["cp_length"].shape)
        factor = spec.iq.oversampling
        if (
            iq["fft_size"][()] != spec.iq.fft_size * factor
            or iq["oversampling"][()] != factor
            or not np.array_equal(iq["cp_length"][:], cp * factor)
        ):
            raise ValueError("sampling axes disagree with recipe")
    # Hash small physical/resource axes, never estimates, bits or received samples.
    axes = {"ports": list(h["estimates/cfr"].shape[1:3])}
    for name in [
        *(f"axes/{k}" for k in h["axes"]),
        *(f"resources/{k}" for k in r if k != "protocol"),
    ]:
        data = np.asarray(h[name][()])
        axes[name] = [data.dtype.str, list(data.shape), hashlib.sha256(data.tobytes()).hexdigest()]
    return digest(axes)


def _check_index(h, spec, recipe):
    idx = h["index"]
    if not (idx["trial_id"][:] == spec.trial_id).all():
        raise ValueError("wrong trial ID")
    slot = getattr(getattr(spec, "srs", None), "slot_number", 0)
    if not (idx["frame_id"][:] == slot).all():
        raise ValueError("wrong frame ID")
    n = len(idx["observation_id"])
    plan = planned_ids(recipe, n)
    selected = "selected_observation_ids" in recipe
    for start in range(0, n, 4096):
        section = slice(start, min(n, start + 4096))
        actual = idx["observation_id"][section].astype(np.int64, copy=False)
        if not np.array_equal(actual, plan[section]):
            raise ValueError("observation_id differs from plan or selected_observation_ids")
    nt = len(h["axes/time_s"])
    rx = idx["rx_id"][:]
    if (rx >= 2**32).any():
        raise ValueError("invalid receiver ID")
    if "members" in h:
        group = idx["group_id"][:]
        expected = np.asarray(sorted(sorted(g) for g in spec.groups))
        if (
            (group >= len(expected)).any()
            or (expected < 0).any()
            or np.unique(expected).size != expected.size
            or (not selected and n != nt * len(expected) * len(np.unique(rx)))
            or not np.array_equal(h["members/tx_id"][:], expected[group])
        ):
            raise ValueError("joint plan and membership disagree")
        links = h["members/link_id"][:]
    else:
        links = idx["link_id"][:]
        if not np.array_equal(links & 0xFFFFFFFF, rx) or (
            not selected and n != nt * len(np.unique(links))
        ):
            raise ValueError("missing frames or inconsistent link and receiver")
    # Compare physical references across all O for a parent, but compare coverage
    # only across equivalent selections. The same ID can denote a different joint group.
    if selected:
        scope = digest(
            {
                "selection": plan,
                "groups": sorted(sorted(g) for g in getattr(spec, "groups", ())),
            }
        )
        rows = hashlib.sha256()
        for start in range(0, n, 4096):
            section = slice(start, min(n, start + 4096))
            keys = np.column_stack(
                (
                    idx["snapshot_id"][section].astype("<i8", copy=False),
                    links[section].astype("<i8", copy=False),
                )
            )
            rows.update(keys.tobytes())
        coverage = rows.hexdigest()
    else:
        scope = "full_plan"
        coverage = digest(np.unique(links).tolist())
    clock = digest(
        {
            "clock": h["axes/time_s"][:].tolist(),
            "carrier": float(h["axes/carrier_hz"][()]),
            "rx_ports": h["estimates/cfr"].shape[1],
        }
    )
    return clock, scope, coverage


def _scan(h, identity, writer, block_frames, noise):
    counts = Counter()
    reasons = Counter()
    joint = "members" in h
    pusch = "estimates/decoded_bits" in h
    n = len(h["index/observation_id"])
    status = h["status"]
    for start in range(0, n, block_frames):
        rows = slice(start, min(start + block_frames, n))
        size = rows.stop - start
        ok = status["estimation_success"][rows].reshape(size, -1)
        why = status["failure_reason"].asstr()[rows].reshape(size, -1)
        decode = status["decoding"].asstr()[rows].reshape(size, -1)
        counts["frames"] += size
        counts["members"] += ok.size
        counts["all_estimated"] += int(ok.all(axis=1).sum())
        counts["no_estimate"] += int((~ok.any(axis=1)).sum())
        counts["successful"] += int(ok.sum())
        levels = status["noise_variance"][rows]
        prior = status.get("receiver_noise_variance")
        validate_noise_levels(noise, levels, None if prior is None else prior[rows])
        counts["noise_sum"] += float(levels.sum(dtype=np.float64))
        reasons.update(why[~ok].tolist())
        bad = ~ok
        if pusch:
            counts["pusch"] += ok.size
            counts.update(decode.ravel().tolist())
            bad = bad | (decode != "crc_pass")
        events = []
        indices = {name: d[rows] for name, d in h["index"].items()}
        links = h["members/link_id"][rows] if joint else indices["link_id"][:, None]

        def event(i, *, start=start, indices=indices):
            return {
                **identity,
                "row": start + int(i),
                **{
                    k: int(indices[k][i])
                    for k in ("observation_id", "snapshot_id", "frame_id", "rx_id")
                },
                "group_id": int(indices["group_id"][i]) if joint else None,
            }

        for i, u in np.argwhere(bad):
            events.append(
                {
                    **event(i),
                    "scope": "member",
                    "member": int(u),
                    "link_id": int(links[i, u]),
                    "estimation_success": bool(ok[i, u]),
                    "reason": why[i, u] or decode[i, u],
                    "decoding": decode[i, u],
                }
            )
        if "sampling" in h:
            short = ~h["sampling/cp_sufficient"][rows]
            affected = np.flatnonzero(short.any(axis=(1, 2)))
            counts["iq_frames"] += size
            counts["cp_cells"] += short.size
            counts["short_frames"] += len(affected)
            counts["short_cells"] += int(short.sum())
            for i in affected:
                ant, sym = np.argwhere(short[i])[0]
                events.append(
                    {
                        **event(i),
                        "scope": "frame",
                        "reason": "cp_insufficient",
                        "link_id": None if joint else int(links[i, 0]),
                        "cp_short_cells": int(short[i].sum()),
                        "first_rx_ant": int(ant),
                        "first_symbol": int(sym),
                    }
                )
        if events:
            counts["anomaly_rows"] += len(events)
            writer.write_table(pa.Table.from_pylist(events, schema=_ANOMALY))
    return counts, reasons


def _statistics(counts, reasons):
    c = counts
    done = c["crc_pass"] + c["crc_fail"]
    selected = c["selected_frames"]
    mode = "full_plan"
    if selected:
        mode = "selected" if selected == c["frames"] else "mixed"
    return {
        "coverage_mode": mode,
        "selected_frames": selected,
        "frames": c["frames"],
        "members": c["members"],
        "frames_all_estimated": c["all_estimated"],
        "frames_no_estimate": c["no_estimate"],
        "frames_partial": c["frames"] - c["all_estimated"] - c["no_estimate"],
        "estimation_success": c["successful"],
        "estimation_failed": c["members"] - c["successful"],
        "estimation_rate": c["successful"] / c["members"],
        "failure_reasons": dict(reasons),
        "mean_noise_variance": c["noise_sum"] / c["frames"],
        "decoder": {
            "members": c["pusch"],
            "completed": done,
            "crc_pass": c["crc_pass"],
            "crc_fail": c["crc_fail"],
            "error": c["error"],
            "not_run": c["not_run"],
            "crc_failure_rate": c["crc_fail"] / done if done else None,
        }
        if c["pusch"]
        else None,
        "cp": {
            "frames": c["iq_frames"],
            "insufficient_frames": c["short_frames"],
            "antenna_symbols": c["cp_cells"],
            "insufficient_antenna_symbols": c["short_cells"],
        }
        if c["iq_frames"]
        else None,
        "anomaly_rows": c["anomaly_rows"],
    }


def _html(summary):
    rows = []
    for g in summary["groups"]:
        d, c = g["decoder"], g["cp"]
        short = f"{c['insufficient_frames']}/{c['frames']}" if c else "—"
        crc = f"{d['crc_fail']}/{d['completed']}" if d and d["completed"] else "—"
        interrupted = f"{d['error']}/{d['not_run']}" if d else "—"
        effects = g["configuration"]["spec"]["impairments"]
        noise = "无 AWGN"
        for effect in effects:
            if effect["kind"] == "awgn":
                noise = f"{effect['snr_db']} dB"
            elif effect["kind"] == "thermal_noise":
                noise = f"热噪声 {effect['temperature_k']} K，NF {effect['noise_figure_db']} dB"
        prior = g["configuration"].get("receiver_noise")
        if prior and prior["source"] != "unused":
            noise += f" · {prior['source']}"
        failure = "、".join(f"{key} × {count}" for key, count in g["failure_reasons"].items())
        cells = [
            g["protocol"],
            g["config_id"][:10],
            noise,
            g["trial_id"],
            "显式裁剪" if g["coverage_mode"] == "selected" else "完整计划",
            g["frames"],
            g["frames_partial"],
            g["frames_no_estimate"],
            g["members"],
            f"{g['estimation_success']}/{g['members']}",
            failure or "—",
            crc,
            interrupted,
            short,
        ]
        rows.append("<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in cells) + "</tr>")
    t = summary["totals"]
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>观测质量</title><style>
body{{font:16px/1.65 system-ui;color:#172832;margin:3vw;background:#f6f9fb}}
table{{border-collapse:collapse;background:white;font-size:14px}}
td,th{{text-align:right;padding:.7em;border-bottom:1px solid #dce4ea}}
td:first-child,th:first-child{{text-align:left}}th{{background:#18495b;color:white}}
strong{{color:#18506a}}a{{color:#15616d}}section{{overflow-x:auto}}
</style><h1>观测质量</h1>
<p>已独立核验 {len(summary["inputs"])} 份 O。未读取或验证父真值，未评价信道误差。</p>
<p>按各自声明的计划核验。其中 {t["selected_frames"]:,} 帧来自显式裁剪，未推断父真值覆盖率。</p>
<p><strong>{t["frames"]:,} 个接收帧 · {t["members"]:,} 个成员</strong>
估计成功 {t["estimation_success"]:,} 个，失败 {t["estimation_failed"]:,} 个。</p>
<section><table><thead><tr><th>协议</th><th>配置</th><th>噪声</th><th>试验</th>
<th>覆盖范围</th><th>帧数</th><th>部分成功帧</th><th>全失败帧</th><th>成员</th><th>估计成功/成员</th>
<th>估计失败原因</th><th>CRC 失败/完成</th><th>译码异常/未运行</th><th>CP 不足/IQ 帧</th>
</tr></thead><tbody>{"".join(rows)}</tbody></table></section>
<p>联合接收每行计一帧，估计和译码按成员计数。CP 按接收帧计数。横线表示不适用、未记录或无分母。</p>
<a href="summary.json">配置、来源和统计</a> ·
<a href="anomalies.parquet">{t["anomaly_rows"]:,} 条异常定位记录</a></html>"""


def build_observation_qa(observations, output_dir: Path, *, block_frames: int = 64) -> dict:
    paths = [Path(item).resolve() for item in observations]
    if not paths or type(block_frames) is not int or block_frames < 1:
        raise ValueError("provide observations and a positive block_frames")
    if any(Path(output_dir).resolve().is_relative_to(path) for path in paths):
        raise ValueError("QA output must be outside the observation publications")
    groups = {}
    axes = {}
    parents = {}
    coverages = {}
    seen = set()
    ids = set()
    inputs = []
    totals, failures = Counter(), Counter()
    with publication(Path(output_dir)) as target:
        with pq.ParquetWriter(target / "anomalies.parquet", _ANOMALY) as writer:
            for directory in paths:
                record, sha = read_observation_manifest(directory)
                source = record["source"]
                tid = source["truth_id"]
                if not all(
                    re.fullmatch("[0-9a-f]{64}", source[k]) for k in ("truth_id", "manifest_sha256")
                ):
                    raise ValueError("invalid parent declaration")
                recipe = record["recipe"]
                spec = parse_observation(recipe["spec"])
                noise = validate_noise_recipe(spec, recipe)
                options = spec.model_dump(mode="json", exclude={"trial_id", "save_rx"})
                if noise is None:
                    # A modern parser default is not evidence about the historical prior.
                    options.pop("receiver_noise", None)
                if "groups" in options:
                    options["groups"] = sorted(sorted(g) for g in options["groups"])
                config = {k: v for k, v in recipe.items() if k not in ("replay", "spec")}
                config["spec"] = options
                key = digest(config)
                trial = spec.trial_id
                obs_id = record["obs_id"]
                if obs_id in ids or (tid, key, trial) in seen:
                    raise ValueError("duplicate observation or configuration trial on one parent")
                ids.add(obs_id)
                seen.add((tid, key, trial))
                identity = {"obs_id": obs_id, "config_id": key, "trial_id": trial}
                with open_h5_read(directory / "obs.h5") as h:
                    check_transmitter(h, recipe, spec)
                    axis = _resource_axes(h, spec)
                    if axes.setdefault(key, axis) != axis:
                        raise ValueError("physical or resource axes differ within configuration")
                    clock, scope, coverage = _check_index(h, spec, recipe)
                    parent = (source["manifest_sha256"], clock)
                    if (
                        parents.setdefault(tid, parent) != parent
                        or coverages.setdefault((tid, scope), coverage) != coverage
                    ):
                        raise ValueError("inconsistent parent digest, clock or observed coverage")
                    c, reasons = _scan(h, identity, writer, block_frames, noise)
                    if "selected_observation_ids" in recipe:
                        c["selected_frames"] = c["frames"]
                payload = record["file"]["sha256"]
                if (
                    checksum(directory / "obs.h5") != payload
                    or checksum(directory / "manifest.json") != sha
                ):
                    raise ValueError("observation changed during scan")
                inputs.append(
                    {
                        **identity,
                        "directory": str(directory),
                        "source": source,
                        "manifest_sha256": sha,
                        "file_sha256": payload,
                        "axis_sha256": axis,
                        **_statistics(c, reasons),
                    }
                )
                gc, gr, _ = groups.setdefault((key, trial), (Counter(), Counter(), config))
                gc.update(c)
                gr.update(reasons)
                totals.update(c)
                failures.update(reasons)
        result = {
            "schema_version": "1.0.0",
            "scope": (
                "observation_only_declared_coverage"
                if totals["selected_frames"]
                else "observation_only_full_scan"
            ),
            "parent_verified": False,
            "inputs": inputs,
            "totals": _statistics(totals, failures),
            "groups": [
                {
                    "config_id": key,
                    "trial_id": trial,
                    "configuration": config,
                    "protocol": config["spec"]["protocol"],
                    **_statistics(c, r),
                }
                for (key, trial), (c, r, config) in sorted(groups.items())
            ],
        }
        write_record(target / "summary.json", result)
        (target / "index.html").write_text(_html(result), encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--block-frames", type=int, default=64)
    args = parser.parse_args(argv)
    try:
        summary = build_observation_qa(args.obs, args.output_dir, block_frames=args.block_frames)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary["totals"], allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
