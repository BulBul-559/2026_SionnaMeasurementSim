# 用新真值验证 VisionRadioLoc 的读取与训练

[进度](progress.md) · [V3 训练视图](training-view.md) · [旧库训练对照](vision-throughput.md) · [2,987 景版本](envmimo-reference.md) · [固定求解分组](ue-groups.md) · [多阵元成本](mimo-cost.md)

**已通过六景短程训练对照。** 优化后的原生读者在同一次单卡实验中比投影读者的中位吞吐高 6.5%。输入、逐步损失、验证损失和模型状态一致。暂不改变默认归档或旧数据生产流程。

## 对照设计

旧库没有独立的非相干路径功率。保留历史 H5 的原始定义，直接从 SceneGen 当前资产重新求解纯真值 T。数据流为 T → 训练索引 → 读取与特征 → 模型，不经过观测或损伤。两路训练都使用同一批新 CFR，不以历史信道作为训练对照的一端。

- [选样](../../sionna_measurement_sim/benchmark/vision_cohort.py)先复核固定的 2,987 景版本和参与试验的 6 景归属。取训练名单前四景 `0001、0003、0007、0008`，验证名单前两景 `0022、0064`。在历史前 4 个 BS 中至少有一条合格链路的 UE 里，按场景名和固定种子选 8 台不同 UE。校验旧侧每个 UE × BS 恰好一条、旧配置、标签字节、图像和解析到的资产。冻结本次 XML、标签和依赖文件摘要。这不能追溯证明旧 GPU 任务读取的 XML 与当前 XML 完全相同。
- A 每景保留所选 8 台 UE 和前 4 个 BS 的 32 条链路，共 192 条，真实逐阵元上行。载频 3.5 GHz、间隔 30 kHz、768 个半格对称频点、单快照、UE 1×2、BS 4×4。深度 4，直达、镜反、透射和绕射开启，漫反射关闭，种子 42。CPU，单进程，两个核。没有把旧频轴冒充新的标准资源栅格。
- [对齐](../../sionna_measurement_sim/benchmark/vision_native.py)按房间、全局 UE、全局 BS 找旧局部行，核对两边位置和标签。V3 编号为 `(UE << 32) | BS`。原消费者全局号使用已核验版本的 `global_start + local_link_index`，不使用过时的全局起点。[分割隔离](split-identity.md)核对几何及依赖摘要。Parquet 索引包含全部真值行，训练只取两边筛选交集，不会回写 T。
- [投影读者](../../sionna_measurement_sim/benchmark/vision_projection.py)将同一新 T 的选中行投影到独立临时 H5，复用原 `CfrLinkDataset` 与 collate。投影只用旧侧身份、标签和资产，信道和特征功率来自新 T。[原生读者](../../sionna_measurement_sim/benchmark/vision_native_reader.py)复用 `TrainingView`，按完整索引定位 T，再由原消费者函数生成特征。投影在计时前创建，临时目录随后回收。此对照不能直接代替对整库原始散读的测量。
- [输入与训练](../../sionna_measurement_sim/benchmark/vision_pair.py)对所有选中样本打乱并额外重复首尾，逐值验证 CSI、功率、图像、像素掩码、米/像素、BS 位置和目标标签。每次验证均使用推理模式，验证后复核模型状态未改变。训练用原项目 H1v2 脚本与采用 32 维特征的缩小模型（CSI 主干宽度 8），固定初始化、种子、样本顺序和 SGD。没有保存训练权重。短程对照用于验证输入语义和吞吐，无法证明长期收敛或定位精度。

## 独立真值检查

[真值检查器](../../sionna_measurement_sim/postprocess/stage_qa.py)重新打开所有父目录，验证 6 份清单、实际文件摘要、完整端点与共用轴。192 条中有 173 条存在几何路径，其中 47 条有直达路径。19 条全零均列在 `qa/anomalies.parquet`，原因全部是 `no_geometric_path`，训练景 11 条，验证景 8 条。没有漏行，也没有出现“有几何路径但全零”或“无几何路径却非零”的矛盾。`qa/summary.json` 的 SHA-256 为 `fb8f8b35a4e336bdf39f920a0a826de88e000c2fc5475a9c5e56f9ad67b7811f`。其中 `plan_sha256` 对规范化计划内容计算，下面复核表的计划摘要按文件字节计算，包含末尾换行。

## 样本筛选与历史差异

旧侧要求原有效掩码为真且原 CSI 功率至少 −117 dB。新侧要求有限、非零且频域平均功率至少 −117 dB。直接从旧 CFR 复算功率和新旧求解差异仅用于诊断。旧输出是 CUDA 分片求解，新的小样本改变了后端、UE 分组、组内局部编号和基站集合。以下数字不可视为版本精度提升或退化。

| 分割 | 房间 | 共同通过 | 仅历史 | 仅新求解 | 都未通过 |
|---|---|---:|---:|---:|---:|
| 训练 | 0001 | 23 | 0 | 2 | 7 |
| 训练 | 0003 | 28 | 0 | 1 | 3 |
| 训练 | 0007 | 30 | 0 | 0 | 2 |
| 训练 | 0008 | 29 | 0 | 0 | 3 |
| 验证 | 0022 | 30 | 0 | 0 | 2 |
| 验证 | 0064 | 21 | 0 | 2 | 9 |
| 合计 | 6 景 | 161 | 0 | 5 | 26 |

[旧 CFR 差异报告](../../sionna_measurement_sim/benchmark/vision_drift.py)显示，非零旧信道重算功率与旧字段最大差约 0.0000162 dB。161 条共同通过链路的功率绝对差中位数 1.19 dB，49 条超过 3 dB。5 条仅新版通过的链路里，2 条旧响应全零，另 3 条原低于门限。全零响应无法单独证明没有几何传播路径。当前资料不足以给出历史逐径误差结论。

## 两次单卡实训

Scheduler 两次均分配物理卡 0，RTX 4090。每次 4 轮，每轮每路遍历全部 110 条训练样本，批 8，尾批 6，计 14 步。每轮使用不同固定排列，两路共用该排列并交替先后顺序。每路结束后用 7 批遍历 51 条验证样本。两次合计 224 个计时训练步，预热和验证不计。每次运行前还以单核 CPU 验证全部输入并各训练两步。首次和复测逐轮比对初始化、输入摘要、批次次序、逐步训练损失、验证损失、末态模型摘要，全部相同。相等只在同一计算设备的成对试验中核对，未要求 CPU 与 GPU 的损失逐位相等。

| 对照 | 读取 | 样本/s | 步/s | 取批累计 ms | 取批 P50 / P95 ms | H2D ms | 训练事件 ms |
|---|---|---:|---:|---:|---:|---:|---:|
| 首次 | 投影 | 85.20 | 10.84 | 363.1 | 26.64 / 29.72 | 11.2 | 909.8 |
| 首次 | 原生 | 78.20 | 9.95 | 471.2 | 34.46 / 37.54 | 10.4 | 916.8 |
| 优化后 | 投影 | 82.46 | 10.50 | 372.8 | 27.46 / 31.13 | 11.5 | 936.9 |
| 优化后 | 原生 | 87.81 | 11.18 | 276.9 | 20.33 / 22.53 | 13.7 | 955.6 |

样本/秒与步/秒按每轮墙钟单独计算，再取四轮中位数。取批累计、传输与训练事件也分别取中位数。批时延分位数基于每路 56 批。显存峰值取 Torch 已分配空间，最大 518.4 MiB。两个工作进程的最大 RSS 分别为 2,059 和 2,061 MiB。投影各需约 31.14 MiB 临时空间，首次与复测创建耗时 451 和 463 ms。

首次原生吞吐低 8.2%。复测每轮原生相对投影均领先，四轮分别是 87.93、84.85、87.68、88.04 样本/秒，对应投影 73.65、84.33、83.97、80.96。中位数相对提高 6.5%。两次投影基线自身也有波动。对照为单进程同步取数、热缓存、短程缩小模型，未测冷盘、大模型、DDP 或整库随机训练。

### 全频带读取

对首次实训全部 56 个训练批次，用同一份 4 景索引、同样的位置与次序、最多 4 个打开文件，在单核 CPU 上复用已校验句柄。预热后重复读取 4 次，计时只覆盖 `TrainingView.read`。另开一次函数分析，不计入中位数。首次分析有 415 次 H5 选区构造，占约 432 ms。逐批重复传入 768 个整数频点也是完整频带的负担。

[全带读者](../../sionna_measurement_sim/io/channel_source.py)在文件首次使用时按 Hz 校验带宽、序列、频点匹配及载荷长度。严格递增且长度相同的完整匹配可以直接按连续链路切片。仅在[训练视图](../../sionna_measurement_sim/training/stage_view.py)的纯 T、直接 CFR 路径复用，句柄淘汰或关闭时清除绑定。文件摘要和读前读后变化检查保留。裁剪频点、CIR 重采样、O 与配对视图仍用原逻辑。[专用回归](../../tests/unit/test_full_band.py)覆盖频轴、顺序、重复、非连续子集和句柄淘汰。

| 测量 | 4 遍各自总耗时 ms | 中位数 ms |
|---|---|---:|
| 原实现 | 873.95、876.72、877.11、879.13 | 876.92 |
| 全频带读取 | 253.70、253.93、257.24、256.17 | 255.05 |

纯读加速约 3.44 倍。按批依次拼接 `cfr.tobytes()` 和 `valid.tobytes()` 的 SHA-256 为 `929d65adf737e3ca84c9d2aaedfd767b694a43201feb8289632cf589f3ba1417`，前后八遍一致。这部分不含图像、特征、主机到设备传输和模型计算。

## 实验记录

VRL 工作区基线 `f1e607a`，使用当时工作区实际代码。两次记录保存已加载文件与摘要、训练脚本和编码器摘要，未修改 VRL。任务目录位于 `/data/sunmeiyuan/scheduler_home/standalone_runs/`，各自含 `task/training.json` 和 `run/queue_status.json`。两任务均 completed，完成数 1、失败数 0。PID 1048257 和 1062287 均已退出。按各自 owner 查询的共享租约及等待数均为 0。

| Scheduler 记录 | 训练报告 SHA-256 |
|---|---|
| `sionnasim_v3_r24_aq_jhsl6` | `fb8b472bda434e1327cdd9b308f188d4a90846831cee1e10a7a85588f90a3b3c` |
| `sionnasim_v3_r26_4enrvrmy` | `a6d2c69076a043e22a48f1c064387e9f7d1ffb93ec625491c92229c39fc5bce0` |

## 复核路径

服务器上的物理目录为 `/data/sunmeiyuan/projects/sionna/outputs/validation/v3-front-r22`。试验号以[进度](progress.md)为准，目录沿用首轮准备时的名称。旧场景和外部仓库保持只读。H5 真值由固定分组保护接入前的 A 生成，后续比较不需要重新求解。重放时，项目虚拟环境核对资产与索引，VRL 虚拟环境负责模型。若 VRL 缺少 PyArrow，只加载现有 Factory 同 Python 版本环境里的 PyArrow，不改动虚拟环境。

| 记录 | SHA-256 |
|---|---|
| `selection/proof.json` | `9ea85bb65599f6b19074add82ac717f6b7a9fd9d2b7b6515173f52609cf09e8e` |
| `A/plans/.../plan.json` | `cccee5cbb648044b920db0dbd2ed9c9abccf1b042a37cf5ff4f69bb563f73a1b` |
| `cohort/cohort.json` | `e2ccb25addd8a67db78739de072b44e9c288e6ba055a8fb396502fe0c86b7df7` |
| `cohort/index/manifest.json` | `508356287ea43625cd4cd7f26a5bfd396e66650f55234f412fc8cb25333dd62c` |
| `drift/report.json` | `00412d155ef06318adf872fb01375de556b95e33b6edbf930ec133a85089b624` |
| 两次 CPU 与 GPU 输入摘要 | `8c9299759ae9ac9a8a240e6c03f9335e2c18ed86e4733ff959c1321062b7f633` |

下例复用冻结的样本索引，输出必须是新路径。前四个参数也用于 `python -m sionna_measurement_sim.benchmark.vision_cohort` 生成独立选择计划，`vision_native` 按 `--selection --proof-pin --plan --plan-pin` 四项发布索引。重新生成真值会改变具体清单与样本摘要。

```bash
base=/data/sunmeiyuan/projects/sionna/outputs/validation/v3-front-r22
args=(
  --root /data/sunmeiyuan/projects/sionna/outputs/datasets/Front3d_2988_CFR_Only
  --factory /data/sunmeiyuan/projects/EnvMIMO3kFactory
  --reference outputs/validation/envmimo3k-2987-20261226
  --pin 8d1babde75835681a83a696fbb441269ce9420ca8ecfb422d5a070ef48c7074d
  --cohort "$base/cohort"
  --cohort-pin e2ccb25addd8a67db78739de072b44e9c288e6ba055a8fb396502fe0c86b7df7
)
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ionice -c 3 nice -n 19 .venv/bin/python -B scripts/benchmark_v3_training.py "${args[@]}" \
  --vrl /home/sunmeiyuan/projects/VisionRadioLoc \
  --check-inputs --output "$base/repeat-cpu.json"
```

[实训脚本](../../scripts/benchmark_v3_training.py)需在新的 Scheduler 独占单卡任务内执行，并使用共享租约库。传入相同的绝对路径和摘要。去掉 CPU 掩码与 `--check-inputs`，改用 `--expected-inputs` 传预检的 `inputs_sha256`，另选新的报告位置。脚本会在更新参数前复核输入，绑定异常、输入不一致或任一轮训练或验证偏离时不发布报告。用日志中的 PID、物理 UUID 和 Scheduler 记录另核对退出。
