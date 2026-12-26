# 观测 O 的独立质量报告

[总索引](README.md) · [父子映射](stage-alignment.md) · [数据集评估](10-dataset-qa.md) · [仿真与观测](stages.md) · [观测字段](14-hdf5-contract.md)

[报告命令](../../sionna_measurement_sim/postprocess/observation_qa.py) 接受一份或多份已发布的 V3 观测目录。只需每个 O 自身的 `manifest.json` 和 `obs.h5`。报告不打开任何父 T，不读发送比特或真值标签，不启动 RT 和接收机。配对误差由 [C](paired-report.md) 独立计算。

## 使用

在[阶段示例](stages.md)生成干净与两档 SNR 的 O 后执行。输出使用全新目录，不能放在任一输入 O 内。

```bash
.venv/bin/python -m sionna_measurement_sim.postprocess.observation_qa \
  --obs "$root/O-clean" "$root/O-10" "$root/O-20" \
  --block-frames 64 --output-dir "$root/qa-obs"
```

- `summary.json` 保留逐文件来源、摘要、按配置和试验分组的完整计数及整体分子分母。每个输入保存 `obs_id`、父声明、H5 摘要、清单摘要和物理轴摘要。
- `index.html` 按配置与试验列出帧、成员、估计失败、译码和 CP 不足。横线表示不适用或分母为空。
- `anomalies.parquet` 保存定位记录。一个异常成员占一行，包含物理行号、观测 ID、接收端、快照、试验、组、成员列、链路 ID、估计状态和译码状态。一个 CP 不足帧另占一行，列出受影响天线符号数量和首个接收天线、符号下标。联合帧的 CP 行不归给某个成员。各下标从 0 开始。按 `obs_id` 回查输入目录。

质量诊断异常会随结果一起发布，命令正常退出。若来源损坏、重复、错轴或不满足契约，拒绝整份报告。通过临时目录写完全部文件后原子发布，保留已有输出。

## 覆盖范围

`summary.json` 的 `inputs`、`groups` 和 `totals` 均报告 `coverage_mode` 和 `selected_frames`。网页列出各组覆盖范围。

| `coverage_mode` | 核验范围 | `selected_frames` |
|---|---|---|
| `full_plan` | 声明完整计划，检查连续帧号和可见链路或联合组的快照覆盖 | 0 |
| `selected` | 显式裁剪，按清单中 `recipe.selected_observation_ids` 的原始帧号和顺序检查 | 本组全部帧数 |
| `mixed` | 汇总包含两种输入 | 仅显式裁剪的帧数 |

全部输入均为完整计划时，顶层 `scope` 为 `observation_only_full_scan`。只要有一份显式裁剪，就使用 `observation_only_declared_coverage`。报告扫描每个输入的全部记录。裁剪后 `anomalies.parquet` 中的 `row` 是当前文件内的行号，`observation_id` 保留原计划编号。

## 分母和分组

| 指标 | 统计单位 |
|---|---|
| 接收帧 | 每个 `observation_id` 在一份 O 内计一次。时隙号 `frame_id` 可复用，联合两成员只计一帧。按全部估计成功、部分成功、全部失败三类互斥统计 |
| 估计 | 按帧内成员计数。单链路每帧一个成员，联合接收每帧两个。失败原因使用原始 `status/failure_reason` |
| PUSCH 译码 | 逐成员分为 CRC 通过、CRC 失败、异常和未运行。CRC 失败比例只除以已完成的块数。CRC 失败仍可保留有效估计。没有 PUSCH 的分组显示 `decoder=null` |
| CP | 每帧任意接收天线或符号 CP 不足即计一个不足帧。同时统计不足的天线与符号组合数。仅 IQ 帧进入分母。没有 IQ 时 `cp=null` |
| 噪声方差 | 按接收帧对 `status/noise_variance` 线性平均，每帧只计一次。各配置的接收功率参考以清单为准 |

配置摘要包含协议、资源、功率、损伤及顺序、种子、接收机、数值约定和显式选取的帧号列表。试验号单独分组。保存接收网格的开关及重放输入路径不单列为新实验。组内按累计分子和分母计算，跨 SNR、协议和试验的总数表示处理量。诊断行数包含帧事件与成员事件，不能用作失败率分子。

## 校验边界

[读取入口](../../sionna_measurement_sim/io/stage_store.py) 重算 O 身份与文件摘要，校验字段、索引、资源映射、信号形状和有限性、状态与译码结果的一致性，核对文件内的父声明和清单，报告扫描后再次校验摘要。统计按 `--block-frames` 扫描状态和 CP 标志。全局索引用于覆盖与唯一性核验。

[索引检查](../../sionna_measurement_sim/postprocess/observation_qa.py#L84)要求相同父 ID 的输入具有相同的父清单摘要、接收端口数、时钟和载频。完整计划间比较链路集合。显式裁剪可使用不同帧集，同一选取列表且分组相同时，逐行快照与成员链路必须一致。相同配置的物理轴及参考资源须一致。重复 O 或同一父真值上的同配置同试验会被拒绝。

报告设置 `parent_verified=false`。仅凭 O 无法发现全部输入都漏掉的同一条链路，也无法验证选取编号在原计划中的上界和真实物理映射。需要核实这些条件时，使用[父子校验](stage-alignment.md)取得已验证的 T 与 O。

[CPU 回归](../../tests/unit/test_observation_qa.py) 使用临时观测并在运行报告前移走父真值，覆盖联合接收、单独成员失败、全部估计失败、无时域记录、跨试验分组、错误索引、损坏摘要及失败时的原子性。[裁剪回归](../../tests/unit/test_stage_alignment.py#L217)另查单用户与联合帧的混合覆盖、错误选择顺序及同选取列表的跨试验键冲突。
