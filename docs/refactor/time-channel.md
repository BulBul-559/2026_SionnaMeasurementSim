# 时域 IQ 参考算子

[重构索引](README.md) · [IQ 与 Sionna PHY](08-iq.md) · [参考实现](../../sionna_measurement_sim/phy/time_channel.py) · [解析测试](../../tests/unit/test_time_channel.py)

该模块供观测阶段 B 做离线对照。它用 NumPy `complex128` 对完整采样序列做线性卷积，已接入[独立观测与接收信号重放](stages.md)，默认无 IQ 配置时仍走频域链路。每条记录对应独立的静态信道，记录内所有符号连续。需要研究上一符号的拖尾时，把相邻符号放在同一记录中。

时域接收损伤的插值误差见[采样时钟](iq-resampling.md)。内部复幅度与物理功率、热噪声带宽的换算见[IQ 功率](iq-power.md)。

## 从 CIR 到接收网格

`b`、`tau`、`valid` 来自同一真值的 `channel/cir`，分别为含载频相位的基带系数、绝对时延（秒）和有效掩码。示例假定 `tx` 已在实际 FFT 网格上排好导频、DC 和保护带。`tx` 的形状为 `[tx_ant,symbol,N]`。使用者需确认发端天线顺序、载频、通带和采样率一致。

```python
import numpy as np
from sionna_measurement_sim.phy.time_channel import apply_time_channel, cir_to_impulse_response

# 合并 snapshot、link 两个前导轴，保留快照优先顺序。
a, delays, mask = (x.reshape(-1, *x.shape[2:]) for x in (b, tau, valid))
n = tx.shape[-1]
channel = cir_to_impulse_response(a, delays, mask, n * spacing_hz, half_width=16)
tx_grid = np.broadcast_to(tx, (len(a), *tx.shape))
frame = apply_time_channel(tx_grid, channel, cp_length)
rx_grid = frame.rx_grid  # [record,rx_ant,symbol,N]
```

这个例子在记录之间重置状态。快照并列回放不会生成符号内多普勒，多个用户也不会在不同记录之间自动叠加。同一记录内各发射端口的贡献按复数线性相加。当前算子没有噪声、同步搜索、采样时钟漂移和射频非线性。

## 时钟、能量和卷积

- `ofdm_modulate` 使用 `k = arange(N) − floor(N/2)` 的中心化顺序，先 `ifftshift`，再做单位能量 IFFT。频率间隔为 `Fs/N`。每个符号复制末尾 `C` 点到前端，`C` 可为整数或逐符号整数序列，要求 `0 ≤ C ≤ N`。有用段能量等于原网格能量，CP 的能量另外计入。长度 8 的单位 DC 符号在有用段恒为 `1/√8`。
- `convolve_block(x, channel, state)` 接受 `[record,tx_ant,sample]`，返回同样长的接收块与长为 `L−1` 的未输出尾部。首块传 `None`，随后把尾部传到下一块。最后一次拼接尾部，得到长为 `len(x)+L−1` 的完整接收流。分块可以短于尾部。跨块须维持同一组抽头及记录、天线顺序。
- `frame.tx_samples` 始于发送时钟 0。`frame.rx_samples[...,i]` 对应物理时刻 `(i + frame.first_sample)/Fs`。发射帧外按零延拓。`first_sample` 可能为负，保留分数延迟插值产生的前沿。该偏移不改变真值中的传播时延。

## 选窗与 CP 不足

对每条接收支路，跨发射端口取非零抽头的最小和最大有符号滞后 `l_min`、`l_max`。FFT 窗口相对名义有用段起点偏移 `w` 个采样。当前符号全部采样均来自自身循环延拓的充分条件为

```text
l_max − C ≤ w ≤ l_min
```

默认 `w` 按记录选取，取该记录各接收支路最早非零滞后与 0 的较小值。`frame.cp_sufficient[record,rx_ant,symbol]` 标记该条件，静默支路按满足处理。条件不满足时仍返回真实窗口结果，可能混入相邻符号。窗口超出记录则报错。`ofdm_demodulate` 默认先把已提取窗口循环移动 `w` 点以对齐原网格，再做单位能量 FFT 和 `fftshift`。`align_to_grid=False` 保留偏移相位 `exp(+j2πkw/N)`。移位不会消除已经混入的符号间干扰。

例如 `N=8`，纯延迟 2 点，首符号最后一点为单位脉冲，次符号静默。`w=0`、`C=1` 时次符号每个频点都出现 `1/√8` 泄漏。将 CP 增至 2 或按已知延迟令 `w=2`，该例泄漏消失。实际同步误差研究应显式指定窗口，禁止把已知时延当作接收机估计值。

## 分数时延的边界

设 `d=τ Fs`。与最近整数相差不超过 `10⁻¹²` 个采样时，系数直接累加到该整数抽头。其余路径用 `sinc(l−d)·[1+cos(π(l−d)/W)]/2`，仅保留 `floor(d)−W+1 … floor(d)+W`，逐径归一化使权重和为 1，保持直流复增益。`W` 为 `half_width`。滤波器保留零滞后，避免自动抹去绝对时延。总跨度超过 `max_taps`（默认 65536）会报错。

固定 `N=128`、`Fs=128 MHz`、`d=2.375`、`b=0.5−0.25j`，发三个全 1 网格符号，`C=2W−1`，使用默认对齐。把第二符号的实际输出与 `b·exp(−j2πkd/N)` 比较，误差除以 `|b|`。

| W | 首滞后 | 中部最大相对误差（`abs(k) ≤ 32`） | 奈奎斯特点相对误差 |
|---:|---:|---:|---:|
| 8 | −5 | 1.18×10⁻³ | 0.924 |
| 16 | −13 | 1.72×10⁻⁴ | 0.924 |
| 32 | −29 | 2.45×10⁻⁵ | 0.924 |

同一波形与有限抽头的独立离散傅里叶求和相比，三组全频点最大绝对差均低于 `8×10⁻¹⁶`。表中边缘误差体现分数时延滤波近似。需要更宽的可信频带时，应增加采样率、明确空置边带并重新检查滤波跨度和 CP。这个例子不构成通用容差。

运行 `python -m pytest -q tests/unit/test_time_channel.py`，覆盖奇偶 FFT、变长 CP、能量、整点多径、多阵元相干叠加、短块连续性、无路径及窗口越界。

## 稀疏或带保护带的频点映射

[B 的 IQ 适配器](../../sionna_measurement_sim/phy/iq_grid.py) 接受 `[record,tx_ant,symbol,K]` 的发送网格。`K` 个频点各有一个相对载频的有符号整数编号 `k`，实际频率为 `fc+k·Δf`。完整 FFT 长为 `N`，要求 `−floor(N/2) ≤ k < N−floor(N/2)`。适配器检查重复、越界及端口错配，将输入逐列放到完整网格的 `k+floor(N/2)` 位置，其余填零。卷积和解调后按原顺序取回 `K` 列。

```python
from sionna_measurement_sim.phy.iq_grid import synthesize_iq

# NR 连续 48 点，使用更多 FFT 点给分数延迟滤波器留出保护频带。
rx, meta = synthesize_iq(
    tx_grid, a, delays, mask,
    fft_size=256, bin_indices=np.arange(-24, 24),
    spacing_hz=30_000, cp_length=32, half_width=16,
)
```

- `rx` 为 `complex128[record,rx_ant,symbol,K]`。`meta["rx_samples"]` 为 `complex128[record,rx_ant,S·N+sum(CP)+L−1]`，含尾部。`S` 为符号数，`L` 为整批统一的 FIR 长度。
- 元数据中的 `first_sample` 和 `window_offset` 以采样点为单位，`sample_rate_hz=N·Δf`，`cp_length` 为长度 `S` 的整数向量，`cp_sufficient` 为 `[record,rx_ant,symbol]` 的布尔掩码。保存时间轴时保留带符号的起点。接收样本尚未注入噪声或前端损伤，另见[损伤链](07-impairments.md)。
- [Wi-Fi 测量网格](06-wifi.md) 使用 `N=256`、`Δf=78_125 Hz`、`bin_indices=np.r_[-122:-1, 2:123]`，共 242 点，直流和相邻两点保持空置。这样得到的是指定网格上的干净参考波形。
- [映射测试](../../tests/unit/test_iq_grid.py) 验证过上例 48 点、两符号、归一化延迟 `d=2.375`、单位增益和全 1 网格。复数最大绝对误差约 `9.33×10⁻⁵`。另测稀疏频点时，前一符号的样本会在 CP 不足时泄漏到后一静默符号。调整接收窗可以改变估计值，原始接收流保持逐样本不变。

增加 FFT 点数同时改变采样率。物理延时按秒换算为新的采样点数，CP 也需按目标时长重新选择。这里没有从 CIR 推断协议、载频或接收机同步结果。

## 分记录时钟与噪声版本

新合成的 IQ 观测在配方写入 `iq_clock=record_v2`。H5 仍共用一个带符号的 `sampling/first_sample` 作为矩形数组的存储起点。新增的 `sampling/record_bounds[observation,2]` 保存每条记录的实际采样区间 `[start, stop)`，坐标相对该记录发射时钟的零点。起点为该记录各端口最早的非零抽头滞后与 0 的较小值，终点为发送帧长度加该记录最晚非零滞后与 0 的较大值。全静默记录只占发送帧时长。读取时用两个端点分别减去 `first_sample` 即得数组切片。区间外的对齐填充保持为零。

- **选窗。** 默认窗口偏移取各记录的 `start`。所有记录相同时 `sampling/window_offset` 仍为标量，混合记录允许长度为观测数的有符号整数向量。显式窗口必须落在每条记录的有效采样区间内。CP 标记只描述卷积与选窗，不保证后续时钟漂移或延迟不会引入符号间干扰。
- **接收噪声。** `rx_iq_awgn_v2` 用场景、链路或联合接收组、快照、试验号、种子和接收端口构成随机流标识。非负时刻按 `0,1,…` 取样，负时刻按 `−1,−2,…` 从另一条流取样。改变同批其他记录的插值前沿、尾长、批次顺序时，本记录相同时刻的噪声不变。配对 SNR 共享标准正态样本，改变试验号会重新抽样。时钟重采样按各自有效区间单独零延拓。
- **重放。** 旧版干净观测缺少时钟版本和记录边界，按 `batch_v1` 解释，保留原先的整批标量窗口和 `rx_iq_awgn_v1` 缓冲区顺序。新旧观测可以分别重放。若版本与边界字段、过采样率或窗口与配方不符，拒绝重放。对旧数据重新执行新版合成时，不承诺复制旧噪声序列。

[跨批回归](../../tests/integration/test_iq_record_clock.py) 将 4 PRB、双接收天线的 SRS 记录逐条运行，再按不同顺序合批。延迟覆盖 0、0.5、5 和 2.375 个样点。测试核对有效区间内的复样本、接收网格、噪声方差、CP 条件及窗口，包含 AWGN 与采样时钟先后交换的组合。另有两代固定随机样本和 Wi-Fi 干净观测的重放测试。
