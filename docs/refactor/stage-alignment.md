# V3 观测与父真值的映射校验

[总索引](README.md) · [字段契约](14-hdf5-contract.md) · [独立 O 质量报告](observation-qa.md) · [C 配对评价](paired-report.md)

用 `open_truth` 和 `open_obs` 检查 O 能否与指定 T 配对。两份文件各自完好，仍可能把一次接收关联到错误的链路、试验或成员。发布端和评价端共用[映射校验器](../../sionna_measurement_sim/io/stage_alignment.py#L121)。

## 入口和失败边界

```python
from pathlib import Path
from sionna_measurement_sim.io.stage_store import open_obs, open_truth

parent = open_truth(Path("T"))
child = open_obs(Path("O"), parent)
```

- [普通发布](../../sionna_measurement_sim/io/stage_store.py#L240) `publish_obs(directory, data)` 和[流式发布](../../sionna_measurement_sim/io/observation_stream.py#L26) `publish_blocks(directory, first, remaining, count)` 接收 `ObservationData`。各块须使用同一父引用、配方、字段与共享资源。`count` 是本次要发布的接收帧数。联合帧始终保留全部成员。
- [发布流程](../../sionna_measurement_sim/io/stage_store.py#L110) 在临时目录完成[单文件校验](../../sionna_measurement_sim/io/stage_contract.py#L561)和父子校验，再写清单并原子发布。发现缺帧、重号、错键、错轴或父版本变化时拒绝发布。已有输出受保护，父文件不变。
- [读取流程](../../sionna_measurement_sim/io/stage_store.py#L215) 先用 `open_truth` 核验 T 的清单、文件摘要和内容。`open_obs` 核验 O，并根据已验证的 `TruthRef` 复查父清单摘要、T 身份和映射。它不重复扫描全部真值信道。若文件可能变动，应重新取得 `TruthRef`。[独立 QA](observation-qa.md) 仅使用 `read_observation_manifest` 和 O 自身的记录。

## 完整计划与显式裁剪

[原始计划](../../sionna_measurement_sim/domain/observation_index.py#L84)按单份 T 和一次观测配方生成。单用户按快照、链路排列，[联合接收](../../sionna_measurement_sim/domain/joint.py#L140)按组、快照、接收机排列，成员由全局 UE 编号确定。每帧均核对 `observation_id`、快照、时隙、试验和接收机。单用户还核对链路，联合帧还核对组号和每个成员的 UE、链路及列顺序。

| 发布配方 | 覆盖要求 | 报告字段 |
|---|---|---|
| 不含 `selected_observation_ids` | 覆盖原计划所有帧，编号从 0 起连续有序 | `coverage_mode=full_plan`，`selected_frames=0` |
| `recipe.selected_observation_ids` 为非空整数列表 | 保留原计划编号，允许不连续及重排。长度、顺序与实际记录完全一致，禁止重复或越界 | `coverage_mode=selected`，`selected_frames` 为列表长度 |

例如原计划有 8 帧，给 `ObservationData.recipe["selected_observation_ids"]` 赋值 `[7, 2, 0]`，所有逐帧字段都须依次取原帧 7、2、0。保留完整时间轴和共享资源，首行的 `index/observation_id` 仍为 7。选择列表进入配方摘要和 `obs_id`。此字段属于发布配方，放在 `spec` 外。当前 `observe` 命令和干净重放入口仍生成完整计划。重放可换试验号，产物中的试验号须匹配本次配方。

## 物理参考和核验成本

- 要求上行真值、相同载频和快照时间轴，核对协议、端口、PRB、子载波间隔、带宽及信号产品。SRS 允许按声明选择部分发射天线。联合帧按成员列对齐。
- `exact_cfr` 可取 T 的部分频点，逐点匹配容差为 1e−5 Hz。`sampled_cir` 可在声明带宽内由 CIR 重采样。`cir_fir` 用于 IQ，还检查过采样、FFT、CP、时钟版本和取窗位置。当前 PUSCH 要求 CIR。
- `aligned_frames` 在单文件校验后读取一份快照所需的链路表，再按块重建帧与物理行的映射，默认每块 4096 帧。C 使用自己的 `--block-frames`。单文件校验仍需要全局索引做唯一性检查，显式选择列表也会占用内存。映射校验不复算接收结果，数值误差由 C 评估。

[合成回归](../../tests/unit/test_stage_alignment.py)覆盖普通和流式错误发布、重写摘要后的错配、非连续全局 ID、两快照联合组、非连续裁剪、重放换试验、部分端口及 IQ 取窗。[分块集成测试](../../tests/integration/test_frame_blocks.py)核对 SRS、PUSCH 和 HE 的整批、分块、重放与评分一致性。
