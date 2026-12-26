# 第 30 轮 · 按 UE 施加的发射机损伤

[索引](README.md) · [损伤插入点](07-impairments.md) · [接收噪声](noise-reference.md) · [独立 IQ 流](iq-checkpoint.md) · [逐径多普勒](doppler-iq.md)

## 从已有真值开始

A 只生成信道。B 的 `tx_effects` 选择发射设备，`impairments` 仍作用于接收端。两者都只出现在观测配方。缺少适用的 CIR 时直接拒绝，不会重新运行 RT。

```text
各 UE 网格 → IFFT → 加 CP → 各自的 TX 算子 → 逐径卷积
                                           ↓
      估计和译码 ← 去 CP 与 FFT ← RX 算子 ← 同一接收机的各 UE 叠加
```

用 [双用户样例](../../config/stages/srs-joint-tx.yaml) 单独观察发射损伤。在项目根目录运行，后两行输出目录需尚不存在。

```bash
export CUDA_VISIBLE_DEVICES=""
sim=.venv/bin/sionna-measurement-sim
r=$(mktemp -d)
"$sim" simulate --config config/stages/truth.yaml --output-dir "$r/T"
"$sim" observe --config config/stages/srs-joint-tx.yaml --truth "$r/T" --output-dir "$r/O"
"$sim" evaluate --truth "$r/T" --obs "$r/O" --output-dir "$r/C"
```

样例中 UE 0 有 1300 Hz 频偏与 0.2 rad 初相，UE 1 先做 IQ 增益和相位失配，再做幅度限幅。按 `tx_id` 绑定全局设备，同一 UE 每个物理端口使用相同设备参数，幅度处理仍逐端口进行。设备链排序不改变身份，链内算子顺序决定结果。未点名设备原样通过。重复、负数或计划中不存在的设备号、空链、非 IQ 请求均会失败。

| 算子 | 插入点和量纲 |
|---|---|
| `cfo` | 在 TX 首个 CP 样点设相位原点，按 `phase_rad + 2π × hz × n / Fs` 旋转。Fs 含过采样倍数 |
| `iq_imbalance` | 增益差用 dB，相位差用 rad，与独立 IQ 模块共用实现 |
| `clip` | `amplitude` 为进入卷积前的波形模值上限，使用该网格的采样幅度单位。不可直接当作 dBm |

## 缓存与重放

- `recipe.transmitter` 记录版本、`after_cp_before_fir`、时钟原点和设备链。旧配方没有这项，空 TX 链不改变旧配置的序列化。接收算子仍独立记录在 `recipe.operators`。
- 已含 TX 损伤、接收端尚未加损伤的观测可作为接收端重放源。改变 UE 身份、发端损伤、预编码、信道演化或采样条件时，须从同一 T 重新运行 B。可重用 T，不能在已混合的 RX 上补单个 UE 的损伤。
- PUSCH 的双符号 DMRS 差分要求静态、无失真的导频。含 TX 链或显式多普勒时拒绝该先验。可用 `receiver_noise: none`、符合条件的热噪声定标，或显式选择仅供仿真对照的 `injected`。
- 独立 [TX 算子](../../sionna_measurement_sim/phy/tx_effects.py)的形状为 `samples[record,tx,time]` 和 `tx_ids[record,tx]`。`IQStream` 在提供设备映射时保存 v2 状态，绑定有序端口、设备配方和下一样点相位。无映射的 v1 状态仍可恢复。滤波器的负时间起点仅属于接收端，发送端时钟不附加这个偏移。

[接入测试](../../tests/integration/test_tx_observations.py)覆盖两名用户、两台接收机、单用户旋转和重放。只旋转一名 UE 时，另一名的正交导频保持不变。独立[算子与恢复测试](../../tests/unit/test_tx_effects.py)核对短块、尾部和设备变更拒绝。没有提供 TX 采样时钟重采样、随机相噪或功放记忆模型。
