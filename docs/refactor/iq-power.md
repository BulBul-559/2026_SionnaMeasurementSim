# 用物理峰值功率限制接收 IQ

[时域信道](time-channel.md) · [热噪声参考](noise-reference.md) · [换算函数](../../sionna_measurement_sim/domain/iq_power.py) · [解析验收](../../tests/unit/test_iq_power.py)

## 选择阈值

`clip_power` 以 dBm 给出每根接收天线、每个复样点允许的瞬时峰值功率。先将联合用户信号按复数相干叠加，再逐支路径向限幅。样点未达阈值时保持原样，超过时只改变模长。原有 `clip.amplitude` 继续直接使用内部 IQ 幅度单位。

以下是单用户 SRS 的观测配置。按给出的顺序先加热噪声再限幅。若把噪声放在限幅之后，最终样点仍可能超过阈值。PUSCH 如在加噪后限幅，原噪声标定无法直接作为后级白噪声方差，应显式设置 `receiver_noise: none` 或声明使用仿真注入先验。

```yaml
protocol: nr_srs
num_prb: 4
spacing_hz: 30000
iq: {fft_size: 64, cp_length: 16, oversampling: 2}
impairments:
  - {kind: thermal_noise, temperature_k: 290, noise_figure_db: 5}
  - {kind: clip_power, peak_power_dbm: -40}
```

独立连续流可直接使用同一换算。给定 `N = 64`，过采样倍率 `L = 2`，传入的采样率为实际采样率，FFT 长度为基准点数。

```python
from sionna_measurement_sim.domain.iq_power import clip_amplitude
from sionna_measurement_sim.phy.iq_effects import IQEffectStream

a = clip_amplitude("nr_srs", fft_size=64, peak_power_dbm=-40)
stream = IQEffectStream(
    first_sample=0, sample_rate_hz=64 * 2 * 30_000, kind="clip", amplitude=a
)
# 对同一记录按连续顺序逐块调用 stream.apply(block)
```

峰值范围为 [−200, 200] dBm。基准 FFT 长度与 `iq.fft_size` 一致，范围为 1 至 65536 的整数，协议配置另外约束资源占用。HE SU 20 MHz 固定为 256。读取已发布 IQ 时，若元数据记录的是过采样后的实际点数，须先除以对应过采样倍率。

## 功率换算的依据

令 `P = 10^(peak_power_dbm/10)`，单位为 mW。使用复包络约定，I 和 Q 的平方和对应复功率，计算时无需额外的二分之一或阻抗因子。设 `x` 为接收端内部 IQ 样点。

| 协议 | 瞬时物理功率（mW） | 内部限幅幅度 |
| --- | --- | --- |
| `nr_srs`、`nr_srs_joint`、`nr_pusch`、`nr_pusch_joint` | N × abs(x)² | √(P/N) |
| `wifi_he_su` | abs(x)² | √P |

[波形合成](../../sionna_measurement_sim/phy/receive_chain.py)在长度 LN 的酉 IFFT 前将有效网格乘以 √L。单个频点在时域的系数因而是 √L/√(LN) = 1/√N。NR 把功率标在频点上，单位增益链路中，单个 1 mW 频点产生的内部包络模长为 1/√N。恢复物理功率时须乘 N。不同 UE、端口和 DMRS 的增益已体现在叠加结果中，阈值无需按人数、活动频点数或 CP 长度额外缩放。

[HE-LTF](../../sionna_measurement_sim/phy/he_ltf.py)以去掉 GI 后的平均时域功率标定，0 dBm 时 242 个训练频点各乘 √(256/242)。酉变换以后有用段的平均模平方为 1，已直接对应 1 mW。

例如 N = 64、0 dBm 阈值对应 NR 幅度 0.125。两个各 1 mW 的相干频点在相位相同时叠加为 4 mW，经过限幅变为 1 mW。相消为零的样点仍为零。过采样不改变阈值，但可在原有采样时刻之间观察到新的峰值。

## 热噪声与验证边界

时域白噪声覆盖实际采样带宽 Fs = LNΔf。设每个 FFT 频点的物理热噪声功率为 `P_bin = 1000 k Tsys Δf` mW。NR 的时域内部复方差为 `L P_bin`，按上述换算得到物理功率 `LN P_bin`。HE 时域内部复方差直接为 `L × 256 P_bin`。两者均等于 `1000 k Tsys Fs` mW。若提高过采样率且仍在全采样带宽内加白噪声，增加的噪声功率可能改变饱和比例。噪声均方功率也无法约束每个随机样点的峰值。

CPU 测试覆盖单径双频点解析波形、联合用户叠加、跨块限幅、HE 完整训练场、1/2/4 倍过采样、带宽及非法参数。此工具只实现当前 V3 复包络单位换算。它不包含射频滤波器、ADC 量化、自动增益控制或连续时间峰值检测。
