# C 配对评价与逐帧成员明细

[总索引](README.md) · [父子映射](stage-alignment.md) · [独立仿真与观测](stages.md) · [独立 O 质量报告](observation-qa.md) · [字段契约](14-hdf5-contract.md)

[评价入口](../../sionna_measurement_sim/app/evaluate.py) 读取已发布的 T 与 O。默认只生成 `metrics.json`。增加 `--details` 时，在同一目录发布逐帧成员表 `details.parquet` 和汇总页面 `index.html`，沿用原有评分口径。

```bash
.venv/bin/sionna-measurement-sim evaluate \
  --truth "$root/T" --obs "$root/O-10" \
  --details --block-frames 64 --output-dir "$root/C-10-details"
```

`--block-frames` 按接收帧切分，默认 64。联合接收的成员始终一起评分。评分前核验 T、O 的身份与文件摘要、父引用、时刻、载频、链路和成员计划。按 O 的实际频点提取精确 CFR，或由同载频的完整 CIR 重采样。时域 IQ 链路的参考为 `ideal_continuous_delay`，有限长离散滤波器及取窗带来的差异会体现在误差里。

[分块评分](../../sionna_measurement_sim/app/evaluate.py#L142)按 O 的原计划帧号定位 T 中的物理行。完整计划显示 `coverage_mode=full_plan`，`selected_frames=0`。显式裁剪显示 `coverage_mode=selected`，`selected_frames` 等于本次 `received_frames`。页面同步标明范围。仅对保留帧及其全部成员评分，未选帧不进入分母，也不计为失败。详见[选择列表与帧号规则](stage-alignment.md)。

[明细写入器](../../sionna_measurement_sim/postprocess/paired_report.py) 仅在指定选项时加载。按块输出，不缓存所有帧的明细。写完后核对 Parquet 行数并复验两份输入。写入中断、输入变化或校验失败都会丢弃这次临时结果。输出目录须全新且位于两个输入目录之外。

## 2026-12-26 独立重算

本次结果在 SERVER-39 的 `outputs/validation/srs-r11-20261226/`。沿用独立阶段示例，改为 16 个快照。两条链路使用真值文件中的 ID 0 和 4294967296。B 每 5 帧一个检查点，C 每 7 帧评分。三份 O 共 96 帧，独立观测检查中 96 帧估计成功，无异常行。SRS 未执行检测或译码。

按快照与链路 ID 关联原始 T，逐项核对 C 明细的 T、O 引用。由三个区域各自的误差能量和参考能量重新求比，三种条件共 9 个汇总均一致。实测梳齿无噪声、10 dB、20 dB 的 NMSE 分别为 6.28851e−15、0.04866575、0.00486658。此结果来自仓库小场景，仅作为流程回归。

## 如何定位一行

- 每个 `(obs_id, observation_id, member)` 一行。单用户的 `member=0`，联合接收按 O 成员表中的列编号。在一份 O 内按 `observation_id` 去重得到接收帧数。裁剪和重排均保留原帧号，明细行号不能替代它。多天线的单用户接收只有一个成员。
- T、O 的 ID 和清单摘要保存在每行。另有 `scene_id`、`frame_id`、`trial_id`、`snapshot_id`、`group_id`、`link_id`、`tx_id`、`rx_id`。单用户的组号为空。时隙号 `frame_id` 可跨快照复用。
- `protocol` 和 `reference` 标明协议与参考面。`estimation_success`、`failure_reason`、`receiver_code`、`decoding` 对应成员状态。`detection` 和 `noise_variance` 是帧级结果，联合成员行共享，汇总时只计一次。

## 复算汇总

三类资源区分别使用 `measured_`、`interpolated_`、`extrapolated_` 前缀。数值用复数双精度计算，能量覆盖该成员所有接收天线和区内频点。

| `state` | 能量和 NMSE | 是否参与该区总 NMSE |
|---|---|---|
| `scored` | 同时有 `error_energy`、`reference_energy` 和线性 `nmse` | 是 |
| `zero_reference` | 分母为零，保留实际误差能量，`nmse` 为空 | 否 |
| `estimation_failed` | 估计失败，能量和 `nmse` 为空 | 否 |
| `no_resources` | 当前区域无资源，能量和 `nmse` 为空 | 否 |

无资源时优先标记 `no_resources`，估计失败仍由独立状态列给出。汇总的 `failed` 直接统计失败成员。每个资源区仅选 `scored` 行，将误差能量之和除以参考能量之和。资源总数取任一完整帧内全部成员的 `resource_count` 之和，避免跨帧重复累计。以下示例按原行序流式复算实测 NMSE。

```python
import pyarrow.parquet as pq

error = energy = 0.0
columns = ["measured_state", "measured_error_energy", "measured_reference_energy"]
for batch in pq.ParquetFile("details.parquet").iter_batches(columns=columns):
    for row in batch.to_pylist():
        if row["measured_state"] == "scored":
            error += row["measured_error_energy"]
            energy += row["measured_reference_energy"]
print(error / energy if energy else None)
```

PUSCH 仅对 `decode_completed=true` 的成员计算误码。BER 为总 `bit_errors` 除以总 `scored_bits`，BLER 为 `crc_failed=true` 的块数除以完成块数。另计 `crc_pass_with_wrong_bits`。未完成块的已评位数为 0，错误位数和 CRC 结论为空。无译码任务时这些统计列为空，`decoding` 为 `not_run`。所有比率无有效分母时均为空。

[CPU 回归](../../tests/integration/test_paired_report.py) 核验单用户与联合接收、分块不变性、零参考、缺资源、部分与全部失败、CRC 和比特误差分项、明细重建及中途失败不发布。[裁剪回归](../../tests/unit/test_stage_alignment.py#L169)检查重排后评分所取的物理行、保留帧号、成员计数与页面标识。
