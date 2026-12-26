# SionnaSim 质量重构指南

2026-12-26 · SERVER-39 · `main@35e483e` · **重构设计与基线审查，实施状态见逐轮进度**

**仿真只生成传播真值，发布成功即完成。** 如需观测，独立任务只读引用已发布的真值，按需接入协议、损伤与接收机，另写 obs 文件与清单。误差评价单独关联两边。独立入口已开始试点，字段与进度以可运行样例和验证记录为准。

先修正影响训练与实验判断的主线问题，再完善 5G。第一条 Wi-Fi 链路选用 4115sim 的 Wi-Fi 6 单用户 20 MHz 训练字段与 CSI。固定频点的深度学习任务继续以 CFR 为优先输入。多径较少或需要更换频点时，再评估把 CIR 作为主要档案。

[提交前复核](00-review.md) · [查看逐轮进度](progress.md) · [运行独立入口](stages.md) · [训练读取小试](training-io-pilot.md) · [4115sim 全量核验](4115-replay.md) · [时域参考](time-channel.md)

[整场景恢复](truth-batch.md) · [整场景并行](truth-pool.md) · [按 UE 分片恢复](truth-shards.md) · [双极化](polarization.md) · [紧凑 CIR](compact-cir.md) · [训练缓存和历史清单异常](training-cache.md)

[按帧观测与评价](frame-blocks.md) · [CPU 与 GPU 比对](device-witness.md) · [训练每轮重排](training-epochs.md)

[观测质量](observation-qa.md) · [配对明细](paired-report.md) · [2,987 景数据版本](envmimo-reference.md) · [VisionRadioLoc 对照](visionradioloc.md)

[SRS 端口与窗口](srs-ports.md) · [IQ 连续流恢复](iq-checkpoint.md) · [B 按帧块恢复](observation-checkpoint.md) · [VRL 训练单步](vision-step.md) · [单卡实训吞吐](vision-throughput.md)

[分层混洗与恢复](scene-plan.md) · [128 景读取](scene-io.md) · [生产指纹](stage-fingerprint.md) · [父子对齐](stage-alignment.md) · [V3 训练视图](training-view.md)

[新旧真值对照](legacy-parity.md) · [热噪声与接收机先验](noise-reference.md) · [多场景观测](observation-batch.md) · [整批评价与训练复核](evaluation-batch.md) · [IQ 时钟插值](iq-resampling.md) · [物理限幅](iq-power.md)

[场景分割核验](split-identity.md) · [故障与进程核对](pool-probe.md) · [Front3D 多阵元成本](mimo-cost.md) · [固定求解分组](ue-groups.md) · [六景 V3 实训](vision-native.md)

[双卡暂停与恢复](scheduler-pause.md) · [256 景读取与容量预检](scene-window.md) · [求解预算和版本迁移](ue-groups.md)

[发射机损伤](tx-effects.md) · [SRS 外部对照](nr-pilots.md) · [单用户多天线 PUSCH](pusch-mimo.md) · [逐径多普勒 IQ](doppler-iq.md) · [三景全流程实测](front3d-abc.md)

## 按问题选读

| 想先决定什么 | 阅读顺序 |
|---|---|
| 新仿真在哪里结束，怎样生成 obs | [01 运行图](01-architecture.md) → [14 两份 H5 的字段契约](14-hdf5-contract.md) → [03 发布与恢复](03-integrity.md) |
| 下一轮要修什么，为什么 | [00 审查清单](00-review.md) → [11 分阶段实施](11-roadmap.md) |
| 核心需要保存哪些真值 | [01 架构](01-architecture.md) → [02 物理](02-physics.md) → [09 存储](09-storage.md) |
| 怎样缓解 Front3D 训练 I/O | [13 实测](13-storage-evidence.md) → [12 训练读取](12-training-io.md) |
| 怎样安全恢复长任务 | [03 实验完整性](03-integrity.md) → [04 GPU](04-gpu.md) |
| 如何从 5G 扩展到 Wi-Fi | [05 NR](05-nr.md) → [06 Wi-Fi](06-wifi.md) → [07 损伤](07-impairments.md) → [08 IQ](08-iq.md) |
| 怎样判断整批数据是否可用 | [10 数据集评估](10-dataset-qa.md) → [03 完整性](03-integrity.md) |

## 模块目录

| 模块 | 本页解决的问题 |
|---|---|
| [00 主线审查](00-review.md) | 8 项 P0、后续风险、已停止研究中的可复用证据和已做验证 |
| [01 架构与边界](01-architecture.md) | 真值发布与观测流水线的边界，Paths、CIR、CFR 与 IQ 的依赖 |
| [02 传播真值](02-physics.md) | 时延、相位、频率、天线端口、功率标签与独立对照 |
| [03 实验完整性](03-integrity.md) | 假完成、分片覆盖、恢复、只读锁重试与原子发布 |
| [04 GPU 资源](04-gpu.md) | Scheduler 租约、进程可见设备、显存与故障回收 |
| [05 NR 上行](05-nr.md) | SRS 与 PUSCH 的有效性、接收机和功率口径 |
| [06 Wi-Fi 6](06-wifi.md) | 从 4115sim 的理想频点到 HE-LTF 信道估计 |
| [07 可插拔损伤](07-impairments.md) | 真值发布后如何插入损伤，怎样从缓存重放 |
| [08 IQ 与 Sionna PHY](08-iq.md) | 快速频域模型与连续采样波形的适用范围 |
| [09 真值归档](09-storage.md) | CIR、CFR、路径表的保存选择与 H5 合并校验 |
| [10 数据集评估](10-dataset-qa.md) | 全量统计、异常定位和可视化报告 |
| [11 分阶段实施](11-roadmap.md) | 首轮改动、并行试点、验收和回退 |
| [12 训练读取](12-training-io.md) | 场景文件、Parquet 索引、混洗缓存与训练批次 |
| [13 存储证据](13-storage-evidence.md) | 56 对真实文件容量、合成读取对照和 CIR 重建成本 |
| [14 独立 H5 契约](14-hdf5-contract.md) | 真值与观测字段归属、父子引用、旧档迁移与校验 |

源码短路径默认相对 `sionna_measurement_sim/`，`config/`、`docs/`、`tests/` 从仓库根目录起算。行号对应本页基线，历史提交与外部项目另标版本。实际接口仍以[项目文档](../README.md)和[系统说明](../sys/README.md)为准。正文中的审查和旧行号保留历史语境，试点行为、已修项与待验边界以[进度](progress.md)及[独立入口](stages.md)为准。
