"""Optional Parquet and HTML outputs for paired evaluation. Only imported on request."""

from __future__ import annotations

from contextlib import contextmanager
from html import escape
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from sionna_measurement_sim.io.stage_store import checksum


def _schema(regions, channel_reference=None) -> pa.Schema:
    fields = [
        ("truth_id", pa.string()),
        ("truth_manifest_sha256", pa.string()),
        ("obs_id", pa.string()),
        ("obs_manifest_sha256", pa.string()),
        ("protocol", pa.string()),
        ("reference", pa.string()),
        ("scene_id", pa.string()),
        ("observation_id", pa.int64()),
        ("frame_id", pa.int64()),
        ("member", pa.int32()),
        ("group_id", pa.int64()),
        ("link_id", pa.int64()),
        ("tx_id", pa.int64()),
        ("rx_id", pa.int64()),
        ("snapshot_id", pa.int64()),
        ("trial_id", pa.int64()),
        ("estimation_success", pa.bool_()),
        ("failure_reason", pa.string()),
        ("detection", pa.string()),
        ("noise_variance", pa.float64()),
        ("decoding", pa.string()),
        ("receiver_code", pa.int32()),
        ("decode_completed", pa.bool_()),
        ("crc_failed", pa.bool_()),
        ("bit_errors", pa.int64()),
        ("scored_bits", pa.int64()),
        ("crc_pass_with_wrong_bits", pa.bool_()),
    ]
    if channel_reference is not None:
        fields.append(("channel_reference", pa.string()))
    for region in regions:
        fields.extend(
            [
                (region + "_resource_count", pa.int64()),
                (region + "_state", pa.string()),
                (region + "_error_energy", pa.float64()),
                (region + "_reference_energy", pa.float64()),
                (region + "_nmse", pa.float64()),
            ]
        )
    return pa.schema(
        fields,
        metadata={
            "schema": "sionna_paired_details_v1",
            "index_order": "observation,member",
            "report_source_sha256": checksum(Path(__file__)),
        },
    )


class DetailWriter:
    def __init__(self, writer, schema, parent, child, channel_reference=None):
        self.writer = writer
        self.schema = schema
        self.parents = {
            "truth_id": parent.truth_id,
            "truth_manifest_sha256": parent.manifest_sha256,
            "obs_id": child.obs_id,
            "obs_manifest_sha256": child.manifest_sha256,
        }
        if channel_reference is not None:
            self.parents["channel_reference"] = channel_reference

    def block(self, frames, obs, section, valid, protocol, reference):
        """Make one bounded batch in the exact order used by the energy reducer."""
        index = frames.index
        n = len(valid)
        ok = valid.reshape(n, -1)
        links = frames.links.reshape(ok.shape)
        reason = obs["status/failure_reason"].asstr()[section].reshape(ok.shape)
        detection = obs["status/detection"].asstr()[section]
        noise = obs["status/noise_variance"][section]
        codes = (
            obs["status/receiver_code"][section].reshape(ok.shape)
            if "status/receiver_code" in obs
            else None
        )
        rows = []
        for i in range(n):
            frame = {
                **self.parents,
                "protocol": protocol,
                "reference": reference,
                "scene_id": str(frames.scenes[i]),
                **{
                    k: int(index["index/" + k][i])
                    for k in ("observation_id", "snapshot_id", "trial_id", "frame_id", "rx_id")
                },
                "group_id": int(index["index/group_id"][i]) if frames.joint else None,
                "noise_variance": float(noise[i]),
                "detection": detection[i],
            }
            for u, link in enumerate(links[i]):
                rows.append(
                    {
                        **frame,
                        "member": u,
                        "link_id": int(link),
                        "tx_id": int(link) >> 32,
                        "estimation_success": bool(ok[i, u]),
                        "failure_reason": reason[i, u],
                        "decoding": "not_run",
                        "receiver_code": int(codes[i, u]) if codes is not None else None,
                    }
                )
        return rows

    def append(self, rows):
        self.writer.write_table(pa.Table.from_pylist(rows, schema=self.schema))


@contextmanager
def stream(output: Path, regions, parent, child, *, channel_reference=None):
    schema = _schema(regions, channel_reference)
    with pq.ParquetWriter(output / "details.parquet", schema) as writer:
        yield DetailWriter(writer, schema, parent, child, channel_reference)


def _ratio(value):
    return "—" if value is None else f"{value:.6g}"


def finish(output: Path, metrics: dict) -> None:
    """Inspect the footer only, after the last batch has been flushed."""
    if pq.read_metadata(output / "details.parquet").num_rows != metrics["total"]:
        raise ValueError("incomplete paired evaluation details")
    cells = []
    for name, label in (
        ("measured", "实测"),
        ("interpolated", "内部插值"),
        ("extrapolated", "边缘外推"),
    ):
        item = metrics["metrics"][name]
        cells.append(f"""<tr><th>{label}</th><td>{item["resource_count"]}</td>
<td>{item["scored"]}</td><td>{item["zero_reference"]}</td>
<td>{_ratio(item["nmse"])}</td></tr>""")
    decoder = ""
    if "decoder" in metrics:
        d = metrics["decoder"]
        decoder = f"""<h2>译码</h2><p>已完成 {d["completed"]} 块，未完成 {d["not_completed"]} 块。
CRC 失败 {d["crc_failed"]} 块，BLER 为 {_ratio(d["bler"])}。</p>
<p>共评 {d["scored_bits"]} 位，错误 {d["bit_errors"]} 位，BER 为 {_ratio(d["ber"])}。
CRC 通过但仍有误码的块数为 {d["crc_pass_with_wrong_bits"]}。</p>"""
    scope = "显式裁剪" if metrics["coverage_mode"] == "selected" else "完整计划"
    reference = escape(metrics["reference"])
    if "channel_reference" in metrics:
        reference += " · " + escape(metrics["channel_reference"])
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>配对评价</title><style>body{{font:16px/1.65 system-ui;margin:4vw auto;
max-width:900px;padding:0 15px;color:#18314c}}table{{width:100%;border-collapse:collapse}}
td,th{{padding:.6em;text-align:right;border-bottom:1px solid #cae0ea}}
th:first-child{{text-align:left}}thead{{background:#e4f3f8}}a{{color:#006070}}
code{{overflow-wrap:anywhere}}</style>
<h1>配对评价</h1><p>{scope} · {metrics["received_frames"]} 个接收帧 · {metrics["total"]} 个成员 ·
{metrics["failed"]} 个成员估计失败</p>
<h2>信道估计</h2><p>参考信道为 <code>{reference}</code>。</p>
<table><thead><tr><th>资源</th><th>每帧资源数</th><th>已评成员</th><th>零参考成员</th>
<th>线性 NMSE</th></tr></thead><tbody>{"".join(cells)}</tbody></table>
<p>每个资源区分别汇总有效成员的误差和参考能量，再相除。失败、无资源和零参考成员保留在明细中。
横线表示没有有效分母。</p>{decoder}
<h2>输入与明细</h2><p>T <code>{escape(metrics["truth_id"])}</code><br>
O <code>{escape(metrics["obs_id"])}</code></p>
<a href="metrics.json">汇总与来源摘要</a> ·
<a href="details.parquet">逐帧成员明细</a></html>"""
    (output / "index.html").write_text(body, encoding="utf-8")
