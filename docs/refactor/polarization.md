# V3 双极化与阵列响应轴

[总索引](README.md) · [传播真值与物理一致性](02-physics.md) · [阶段契约](stages.md)

## 配置与端口顺序

在 V3 `simulate` 的 `bs` 或 `ue` 设置 `polarization: cross`，允许单端或双端开启。默认仍为 `V`，`single` 映射到 `V`，`H` 为水平极化。V3 未开放 `VH`。下面的片段可替换 [truth.yaml](../../config/stages/truth.yaml) 的阵列与传播选项。

```yaml
direction: uplink
ue: {num_rows: 1, num_cols: 2, polarization: cross}
bs: {num_rows: 2, num_cols: 1, polarization: cross}
rt: {synthetic_array: false, max_depth: 1, specular_reflection: false}
products: [cfr, cir, paths]
```

`devices/{tx,rx}_array_shape` 始终存空间行列数。令 `N = rows × cols`，每个单极化阵列有 N 个响应端口，`cross` 有 2N 个。Sionna RT 2.0.1 在阵列局部 y–z 平面从左上角开始逐列编号，先排所有 −45°，再排所有 +45°。索引从 0 开始。

```text
port = polarization_index × N + col × rows + row
```

以片段中的 UE 为例，端口 0、1 分别为左、右阵元的 −45°，2、3 分别为左、右阵元的 +45°。上下行切换时 BS 与 UE 的收发角色互换，响应轴始终先收后发。H5 由阵列形状和极化字段共同确定端口数，沿用 V3 现有字段。真值校验、紧凑 CIR 和观测重放共用 [response_port_count](../../sionna_measurement_sim/io/stage_contract.py)。

| 字段 | 维度 |
|---|---|
| `channel/cfr` | 快照、链路、接收响应、发送响应、频点 |
| `channel/cir/{coefficients,delays_s,valid}` | 快照、链路、接收响应、发送响应、路径槽 |
| `paths/{a,tau_s,valid}` | 链路、接收响应、发送响应、路径槽 |
| `paths/vertices_m` | 以上路径轴、交互深度、xyz |

物理响应端口与协议导频端口分别建模。SRS 通过 `resources/port_map` 映射，原有单用户 SISO PUSCH、Wi-Fi 和联合接收仍按各自的天线约束运行。旧版 `run-full` 的阵列计数和空间谱仍按单极化设计，双极化请走 V3。

## 时延与零路径

合成阵列沿设备中心求路径，几何量在端口间共享，复系数已含阵列相位。显式阵列按每对空间位置求解，同一位置的两个极化分量共用几何。两种模式都保留实际响应轴。绝对时延、有效掩码与 CIR 各快照逐链路核验。`quality/path_count` 统计任一天线对有效的路径槽数，未对跨阵元路径做几何去重。

在 Sionna RT 2.0.1 中，全部链路都无路径时，显式阵列的复系数仍按响应端口定形，但时延、有效掩码和交互字段只保留空间位置数。[适配器](../../sionna_measurement_sim/adapters/sionna_rt/shape_contracts.py) 仅对路径轴长度为零且对应端口数与位置数相等或为其两倍的情况调整空数组形状。CIR 路径轴保持零宽，CFR 为零，无效标签保留缺失值。非空路径的异常维度直接报错。

## CPU 复核

[回归测试](../../tests/integration/test_cross_polarization.py) 取仓库小场景，在临时目录设置一个偏离阵列轴线的 UE。3.5 GHz、48 个频点、半波长阵元间距，单径下按阵元坐标或中心坐标独立计算传播时间，绝对容差 4 fs。分别求解 V/V、V/H、H/V、H/H，再用两端的基底旋转矩阵合成中心频点响应。这样能检出极化顺序颠倒或按阵元交错的错误。

```text
R = [[1, -1], [1, 1]] / sqrt(2)
H_cross = (R ⊗ I_rx) H_VH (R ⊗ I_tx)ᵀ
```

另测显式零路径、仅保存路径、非对称阵列、紧凑 CIR、SRS 重放及故意破坏端口数、路径轴、掩码和时延的反例。验证限于 CPU 小场景，未据此推断任意材料、频段或 GPU 上的误差上界。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q tests/integration/test_cross_polarization.py
```
