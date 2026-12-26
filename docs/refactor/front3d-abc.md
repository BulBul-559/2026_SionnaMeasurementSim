# 第 34 轮 · Front3D 从独立真值到配对训练

[索引](README.md) · [A](truth-batch.md) · [B](observation-batch.md) · [C](evaluation-batch.md) · [训练视图](training-view.md) · [物理 QA](10-dataset-qa.md)

**核验范围**　SERVER-39，低优先级 CPU，3 个独立房间。训练取 0001、0003，验证取 0022，沿用[冻结名单](envmimo-reference.md)。每景 UE 0 和 1 为同一求解组，BS 0 使用两根接收天线。3.5 GHz、48 个频点、30 kHz 间隔、2 快照、每源一百万采样。每次重试固定原组。新输出不写回 Factory、旧分割、数据集或训练项目。

## 先看各阶段分母

| 阶段 | 结果 | 解释 |
|---|---|---|
| A 与真值 QA | 3 景、6 链路、12 个链路快照，几何有效 6，零响应 0，异常 0 | 全部为 LOS，不能代表非视距表现 |
| B | 11 配方 × 3 景 = 33 份独立观测，共 102 个接收帧、126 个成员 | 6 帧显式裁剪，联合帧每帧 2 个成员。126 份估计均成功 |
| 接收质量 | 24 个 IQ 帧共 672 个接收端口符号，按滤波支持范围核验，CP 不足 0 | 仅表示选窗。时变、频偏和非线性仍能破坏正交性 |
| C | 2 个分割 × 11 配方 = 22 组。改变处理块大小后 33/33 复用 | 组内统计逐项相同。详细结果保留每个成员与对应传输块 |
| 配对训练 | 68 训练帧、34 验证帧，每份配方单独建索引。22 次额外重复读取 | 按分割打乱，最多一个 H5 句柄。重复位置的输入、目标与掩码逐值相同 |
| 评价交叉验证 | 66 个区域中 58 个有分母，8 个无可评分资源 | 读者独立复算的 NMSE 最大绝对差 1.12e−16 以内。训练目标与直接保存 CFR 的最大相对 L2 为 2.73e−7 |

### 每种配方的实测 NMSE

以下只看已测区域。每列在自己的 split 内以误差能量总和除参考能量总和，未把不同接收条件合并为平均性能。双用户的发射损伤为可见效果而选定，未据此标定真实硬件。

| 配方 | 训练两景 | 验证一景 |
|---|---:|---:|
| SRS，无噪声 | 6.70e−15 | 7.11e−15 |
| SRS，10 dB | 0.05040 | 0.04974 |
| SRS，20 dB | 0.005040 | 0.004974 |
| SRS，热噪声 | 1.72e−8 | 3.89e−8 |
| SRS，IQ、200 Hz 接收频偏与热噪声，选帧 | 0.44792 | 0.44791 |
| 双 UE SRS，20 dB | 0.004831 | 0.005066 |
| 双 UE PUSCH，10 dB | 0.05142 | 0.04496 |
| 双 UE PUSCH，热噪声 | 9.17e−9 | 1.71e−8 |
| [短序列 SRS](nr-pilots.md)，无噪声 | 8.06e−15 | 8.29e−15 |
| [双 UE 发射损伤](tx-effects.md) | 0.94416 | 0.85803 |
| [逐径多普勒 IQ](doppler-iq.md)，帧首参考 | 7.63e−5 | 7.95e−4 |

**估计成功与译码成功分开。** 每种联合 PUSCH 条件有 6 帧、12 个独立传输块。10 dB 时 12 个 CRC 均失败，热噪声下 12 个均通过、比特零错。接收机先验也不同。没有将两种条件间的差距全部归因于单个因素。旧的[同几何合成反例](evaluation-batch.md)另行保留。

## 真值是否受导出产品影响

相同三景先生产 CIR 与 CFR，再增加路径表。两次独立运行比较只用于诊断，所用生产者摘要有变化。第一景 168 个有效路径样点中有 62 个槽位变化。按快照、物理链路、端口对独立排列，再按时延和复系数排序，两次的时延集合完全一致。第二景存在 4 个同延时重复项，不能由时延单独推断路径身份。所有场景有效掩码与链路号一致。

- 对齐后，逐端口向量最大相对 L2 为 6.09e−8，整景 CFR 最大相对 L2 为 4.45e−8。没有改写原文件顺序，也没有把小浮点差归因于某个确定的求解实现。
- 对新 T，基带 CIR 按频偏重建的最大逐链路相对 L2 为 2.66e−7 以内。原始路径按绝对频率独立计算为 1.48e−5 以内。两个值仅报告差异，未把本批最大值倒用作验收阈值。
- [隔离测试](../../tests/integration/test_protocol_boundary.py)在新进程中禁止导入 Sionna PHY、项目 PHY、损伤和 B 的配置与接收模块。T 仍能独立生成。另取同一微型 T 仅移除评分标签并重新发布，SRS IQ 与 PUSCH 的接收信号、掩码、状态、估计和译码比特均逐值一致。

## 复核入口与身份

工作根目录为 `/data/sunmeiyuan/projects/sionna/outputs/validation/v3-front-abc-bp36d90j`。下列文件在 `final/` 中。首次验证位于上一级和 `verified/`，只有十份配方。所有表格使用最终十一份。输入可用 `jobs.json` 和 `recipes.json` 复跑，输出请另选目录。

```bash
base=/data/sunmeiyuan/projects/sionna/outputs/validation/v3-front-abc-bp36d90j/final
PLAN=$base/A/plans/ca18c8df5421950ed96d5e1a7f793c7962410b1c425a6e6f91fbd5c342b25e2f-c874ba39b9a748b18be5fd670c33413f/plan.json
BATCH=$base/B/indexes/85bd162569c272bff187986a48ba3e969eda3ec76faeb779d989fd1c44d365bb-9c046d5c584a4c0c994467c585965f8b/index.json
PLAN_SHA256=080c0612ec6a2a2c89bd5308a0f56617485d54d60e9dfbff25effc825bf0da7e
BATCH_PIN=85bd162569c272bff187986a48ba3e969eda3ec76faeb779d989fd1c44d365bb
printf '%s  %s\n' "$PLAN_SHA256" "$PLAN" "$BATCH_PIN" "$BATCH" | sha256sum -c -
```

| 相对路径 | SHA-256 |
|---|---|
| `qa-T/summary.json` | `53d8d6bbe54293832c1473b50970703354512fc7ea6d27859985d4a6f347e40f` |
| `qa-physical/summary.json` | `d93842420d7ae4d5c533874ac1a2e187737e4cee86677ce2c301f1a95f21cf10` |
| `evidence.json` | `42f0cb8e1b45abee3f8c547f20e5dab2183a5c2d527fa0578000850fb12039b3` |
| `qa-O/summary.json` | `7554ba45173495b9aeb02c333d1fa4b7d3c774887a0f19ec9e3cbb9f7dde92d0` |
| `C/summary.json` | `b77ae11bb5804b515e152d4ea776714aad848d4ae3c5e2b1a78f54336add19d6` |
| `C-reuse/summary.json` | `da429f597796278ea4f49637e870a1d3ea668633a7a6782a16d60455baaffe3f` |
| `paired-audit.json` | `875bea29a21ab099369fe4d0c74ef8b999cc713cfc0632abec9da5f1712a4b18` |
| `path-compare.json` | `694d177be0beab817b7028c8991e9db34713bbb6887a92aad0e058f9e7a99c2f` |
| `nr.json` | `dd314aebd7f6c0e8e647cebe7be1bc2141eab0f7e5bc66da1113b7ef194ed786` |

`evidence.json` 记录 Git 基线、未提交状态、181 份源码与模板的摘要和各阶段依赖版本。A、B、C 记录中的生产者指纹与冻结时的工作区一致。`qa-physical/index.html` 可切换场景查看室内位置、几何距离、时延与功率，底层 `links.parquet` 保留全部 6 条链路。各景只取一个 BS，未推断楼层，不能据此推断建筑覆盖。

## 既有消费者复测

低优先级、单线程重读 [4115sim 的 42 组](4115-replay.md)。频轴、有效 CIR、时延和重建误差的 JSON 解析后与旧记录完全一致。HE 无噪声结果一致，20 dB 的 1,512 项逐链路 NMSE 最大绝对差 1.91e−17，汇总 NMSE 仍为 0.0100276622。复测另存 `verified/replay_4115-42.json` 与 `verified/he_4115-42.json`。

[VisionRadioLoc 六景](vision-native.md)按现行版本复验 110 条训练输入和 51 条验证输入。输入摘要仍为 `8c9299759ae9ac9a8a240e6c03f9335e2c18ed86e4733ff959c1321062b7f633`。两路各跑两个 CPU 训练批次，验证一致。该结果与本页三景配对检查独立，未新增 GPU 训练、未扩至整库。
