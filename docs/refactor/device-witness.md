# 小场景 CPU 与 GPU 真值比对

[总索引](README.md) · [物理验收](02-physics.md) · [设备租约](04-gpu.md) · [独立仿真](stages.md)

[device_witness](../../sionna_measurement_sim/postprocess/device_witness.py) 只读两份独立的 V3 真值 T，全量载入小场景。两份均由 `simulate` 直接生成，包含 CFR、CIR、完整路径和标签。工具不导入 RT、不启动 GPU。单份 T 内的物理复算另见 [channel_witness](../../sionna_measurement_sim/postprocess/channel_witness.py)。

## Scheduler 单卡实测 · 2026-12-26

[短任务探针](../../scripts/check_stage_devices.py)通过 Scheduler 申请一张独占 GPU，使用同一工作树、输入和依赖各执行一次 CUDA 和 CPU 求解。两条链路、两个快照、48 点，三组均通过预设告警线。表中的路径数按天线端口对统计。

| 物理配置 | 有效槽 / 重排 | CFR 最大相对 L2 | CIR 系数最大相对 L2 | 最大时延差 s |
|---|---:|---:|---:|---:|
| 深度 0，单极化 | 4 / 0 | 1.0019e−5 | 1.0018e−5 | 4.441e−16 |
| 深度 1，单极化 | 28 / 6 | 8.9693e−6 | 1.0194e−5 | 7.105e−15 |
| 深度 0，显式双极化 | 16 / 0 | 1.0018e−5 | 1.0018e−5 | 4.441e−16 |

离散不符和超限字段均为 0。反射组顶点最大差约 1.43e−6 m。求解器分别是 `llvm_ad_mono_polarized` 与 `cuda_ad_mono_polarized`。任务拿到物理卡 3，子进程内为逻辑 0。通过进程 PID 和实际 CUDA UUID 核对设备，任务结束后共享租约及等待者计数归零。进程显存单次采样为 832 MiB，不能当作峰值。本次未覆盖漫反射、多 GPU 型号矩阵或大场景。

SERVER-39 记录在 `/data/sunmeiyuan/scheduler_home/standalone_runs/sionnasim_r07_xi5kx8jf/`。运行状态为 `run/queue_status.json` 的 `completed`。绑定核验见 `task/witness/validation.json`，逐字段数据见其下 `direct`、`reflections`、`cross` 子目录的 `comparison.json`。若已保存对应的 T，可用上文 CPU 只读命令重算对照。

## 复现与退出码

项目根目录执行以下命令，禁用 GPU，先验证 CPU 重复性。物理配置沿用 [truth.yaml](../../config/stages/truth.yaml)，只改产品列表。

```bash
root=$(mktemp -d)
py=.venv/bin/python
sim=.venv/bin/sionna-measurement-sim
sed 's/^products:.*/products: [cfr, cir, paths, labels]/' \
    config/stages/truth.yaml > "$root/full.yaml"
for name in cpu repeat; do
  CUDA_VISIBLE_DEVICES="" "$sim" simulate --config "$root/full.yaml" \
    --output-dir "$root/$name"
done
"$py" -m sionna_measurement_sim.postprocess.device_witness \
    "$root/cpu" "$root/repeat" --cpu-repeat > "$root/cpu-repeat.json"
```

GPU 证据由独立的 Scheduler 任务产生。冻结代码、依赖和相同的配置及输入路径。获准的 GPU 作业用相同的 `full.yaml` 和显式 CUDA 设备选项生成 `$root/cuda` 后，在 CPU 进程中比对。

```bash
"$py" -m sionna_measurement_sim.postprocess.device_witness \
    "$root/cpu" "$root/cuda" > "$root/device.json"
```

默认要求两份清单的 `recipe.solver_backend` 依次为 `cpu`、`cuda`。`--cpu-repeat` 要求两份都为 `cpu`。使用 `open_truth` 核验发布，自身文件和清单摘要分别入报告，拒绝同一文件。除求解后端外，配方、资产摘要、运行库版本及生产者代码摘要必须相同。硬件身份需另核对 Scheduler 租约、掩码、实际 RT 变体、进程和 UUID，报告保留 `hardware_identity_verified=false`。两个相同的 `truth_id` 只证明发布条件相同，不能替代逐项数值比较。

| 退出码 | 状态 | 含义 |
|---|---|---|
| 0 | `passed` | 满足本次比较条件 |
| 1 | `failed` | `discrete` 有差异或 `numerical_failures` 非空 |
| 2 | `invalid` | 输入、摘要、同源条件、后端或阈值不合格 |

## 比较顺序

1. 精确核对链路 ID、设备元数据、场景、绝对频率、采样时刻、参考系、类型和形状。物理轴不一致时停止数值评分。质量标志、LOS/NLOS、有效性、路径计数、选择策略及布尔标签要求完全一致。缺失标签只有在双方都无相应路径且均为 NaN 时才允许。两侧零响应的功率允许同为负无穷。
2. 路径和 CIR 的有效掩码必须逐槽一致。对每个链路及收发端口组合，以路径类型、深度、有效交互序列、对象和面片编号唯一对应。仅在身份唯一时对齐候选槽位并对所有快照 CIR 使用相同排列。报告 `reordered_slots`。不同或重复的身份记为离散失败，剔除该端口对的逐径评分，保留可比的 CFR 和标签。路径轴或掩码不符时整组逐径比较跳过，记录 `skipped`。不按增益、相位、时延或误差大小匹配。
3. CFR、CIR 和原始路径系数转为复数双精度，按快照和链路聚合天线对及频点或有效路径，用 CPU 参考值求相对 L2。原始系数没有快照轴。近零参考改用峰值绝对误差。所有有效位置同时报告逐元素绝对误差。几何顶点只看活动交互。方位角取模 2π 后的最短角差，天顶角直接相减。
4. `numeric` 各项有样本数、P50、P95、P99、最大值、最大值索引、阈值和超限数。索引沿用第一份 T 的零基轴序，聚合后为 `[snapshot,link]` 或 `[link]`，由 `link_ids` 查实际链路。空集合的统计量为 `null`。

## 验收预算和证据边界

以下为 3.5 GHz、小型室内单反射场景预先指定的工程告警线。按不同物理量分别限制，便于先定位几何差异再分析载频相位。1 ps 对应约 0.30 mm 传播距离和 0.022 rad 载频相位差，故时延过线与复数过线独立判定。这些阈值没有经过 GPU 设备矩阵标定。更换场景、精度或频段前，用 `--limits limits.json` 指定全部八项非负有限值，随试验记录冻结，不根据结果临时放宽。

```json
{
  "relative_l2": 0.001, "zero_floor": 1e-12, "zero_atol": 1e-10,
  "delay_s": 1e-12, "distance_m": 1e-4, "angle_rad": 2e-4,
  "doppler_hz": 0.001, "power_db": 0.01
}
```

SERVER-39 一次 CPU 对照使用两条上行链路、两根接收天线、两个快照、48 个频点和种子 1。28 个有效端口路径槽全部匹配，5 个发生重排。最大相对 L2 分别为 CFR 9.15×10⁻⁸、CIR 9.49×10⁻⁸、原始系数 9.83×10⁻⁸。最大时延差 3.55×10⁻¹⁵ s，顶点坐标最大差 4.77×10⁻⁷ m。两次求解的真值 ID 一致，文件摘要不同。重排数量随求解执行次序变化。这组观测只覆盖 CPU 重复性。

[独立测试](../../tests/unit/test_device_witness.py) 覆盖重排、无效填充、缺失标签、方位角绕回、零响应、幅相错误、路径身份冲突、有效性和轴错配、配方漂移及文件损坏。
