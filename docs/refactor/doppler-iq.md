# 第 33 轮 · 用逐径多普勒合成时变 IQ

[索引](README.md) · [固定时延卷积](time-channel.md) · [发射损伤](tx-effects.md) · [时间和相位](02-physics.md) · [三景验收](front3d-abc.md)

静态模型把一个快照用于整帧。显式设置 `channel_evolution: path_doppler` 后，每条路径的相位随接收采样时刻演化。**接收机只看波形，监督目标仍为帧首的理想频率响应。** 这使频移、载波间干扰和估计偏差都能反映在 C 中。

## 所需输入

| T 已保存的产品 | 可做的观测 |
|---|---|
| 仅 CFR | 在匹配频点运行允许使用 CFR 的网格协议 |
| CIR | 静态快照的线性卷积，含分数延时、CP 和跨块尾部 |
| CIR 与 paths | 另可按每条路径显式的 `doppler_hz` 合成帧内时变 IQ |

不要求在 B 安装 RT 或传入活动的 Sionna Paths 对象。产品 `paths` 指已发布的路径表。两个离散的 CIR 快照无法唯一确定连续频移。快照采样率的任意整数倍频移都会在这些时刻给出同样的相位。

在仓库根目录运行下例。当前验证的来源为 Sionna RT 2.0.1、绝对时延、未归一化的固定几何多普勒模型。新增时变用法只需另选 [B 配方](../../config/stages/srs-doppler.yaml)。

```bash
export CUDA_VISIBLE_DEVICES=""
sim=.venv/bin/sionna-measurement-sim
r=$(mktemp -d)
.venv/bin/python - "$r/t.yaml" <<'PY'
from pathlib import Path
import sys, yaml
spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
spec["products"] = ["cir", "paths"]
spec["ue_velocity_mps"] = [12, 4, 0]
Path(sys.argv[1]).write_text(yaml.safe_dump(spec))
PY
"$sim" simulate --config "$r/t.yaml" --output-dir "$r/T"
"$sim" observe --config config/stages/srs-doppler.yaml --truth "$r/T" --output-dir "$r/O"
"$sim" evaluate --truth "$r/T" --obs "$r/O" --output-dir "$r/C"
```

## 采样时刻与相位

设 T 快照 k 的时刻为 tₖ，B 将首个 CP 样点置于该时刻。`aₚ[k]` 是已经包含载波相位和 tₖ 之前多普勒演化的基带系数。Fs 包含过采样倍数，n 是有符号接收样点下标，gₚ 是离散时延核。每一收发端口对按下式求和。

```text
t(n) = tₖ + n/Fs
y[n] = Σₚ aₚ[k] exp(+j 2π νₚ n/Fs) Σₗ gₚ[l] x[n−l]
```

- [路径读取](../../sionna_measurement_sim/io/channel_source.py)按原成员和帧号恢复路径轴。校验真值配方、时钟、路径形状和有效槽。非零快照还以首快照及显式频移复核复系数。超出数值容差即拒绝，不重复施加载波相位。
- [卷积内核](../../sionna_measurement_sim/phy/doppler_channel.py)对每条有效径独立计算延时与接收时刻的相位。相同时延、不同频移的两条路径即便在 n=0 相消，也保留各自的支持区间。CP 足够只表示选窗覆盖时延，不保证频移为零。
- `DopplerChannel.process(x, state, first_sample=m)` 返回等长块和下一状态。块首接收时刻是 `m + first_lag`。继续时传入 `state.next_sample`，最后只拼接一次 `state.tail`。连续块校验时钟、路径参数和尾部。它与静态 `IQStream` 的存档类型分开。
- O 的 `recipe.propagation=rx_time_doppler_v1`、`scope=samplewise_frozen_geometry`、`time_reference=tx_cp_start` 明确时变边界。C 及配对训练将参考标为 `ideal_at_tx_cp_start`。静态和时变的监督口径分组。只改变接收端时可重放干净接收采样。静态接收与时变接收不得相互冒用。
- 双符号 DMRS 差分在该模式下禁用。接收机可以使用有独立标定依据的热噪声先验，也可显式设为 `none`。

[解析回归](../../tests/unit/test_doppler_channel.py)核对静态退化、正负频移、整数与分数 bin、负起点、短块、延迟脉冲和同延迟反向频移。[端到端回归](../../tests/integration/test_doppler_stage.py)从独立 T 验证联合成员、CP、乱序和重放。模型保留固定几何及固定时延，不处理物体遮挡变化、路径生灭和连续轨迹重求解。
