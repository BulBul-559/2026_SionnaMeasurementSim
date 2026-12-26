# 接收采样时钟的带限插值

[接收损伤](07-impairments.md) · [时域参考](time-channel.md) · [连续流检查点](iq-checkpoint.md) · [解析验收](../../tests/unit/test_iq_sinc_clock.py)

在 [IQ 接收算子](../../sionna_measurement_sim/phy/iq_effects.py) 中，`clock` 保留线性插值。研究占用至带边的波形时可显式选择 `clock_sinc`。例如 HE 的 20 MHz、256 点 FFT，半点延迟、无漂移时，线性插值在第 ±122 个子载波的幅度比为 `cos(122π/256) ≈ 0.0736`。该衰减来自插值器，与传播衰落无关。

```python
import numpy as np
from sionna_measurement_sim.phy.iq_effects import apply_iq_effect

n = np.arange(-512, 512)
x = np.exp(2j * np.pi * 122 * n / 256)[None, None]
y = apply_iq_effect(x, first_sample=-512, sample_rate_hz=20e6,
                    kind="clock_sinc", ppm=20, delay_samples=0.5)
```

## 采样、支撑和边界

`ppm`、`delay_samples` 均为有限实数，缺省均为零，前者限制在闭区间 [−1000, 1000]。单位为当前采样率上的样点，启用过采样时按实际采样率换算时延。对有符号输出时刻 n，源时刻为 `t = n / (1 + ppm × 10⁻⁶) − delay_samples`。正延迟将脉冲向后移，正 ppm 在正时刻读取更早的输入。输出长度不变。

- 整数 t 精确取样。分数 t 使用从 `floor(t)−127` 到 `floor(t)+128` 共 256 个整数 j，权重为 `sinc(j−t) × I₀(12 √(1−((j−t)/128)²))`，采用归一化 sinc，I₀ 为零阶第一类修正贝塞尔函数。权重除以其总和，内部直流增益为 1。半宽 128 与 Kaiser β=12 由版本固定。
- 整段记录以外的样点为零，边界仍按全部权重归一化。短记录和首末符号可能有瞬态。单个 HE 训练字段仅 320 点，64 点 GI 无法覆盖双侧 128 点支撑。带边单音的内部精度不能直接作为整个字段的 CSI 误差上限。需要相邻符号上下文时应提供连续记录，不能自行周期复制。该核用于小幅时钟偏差，不提供任意降采样抗混叠保证。输入应留足频带裕量。
- 以 256 个输出为一批构造插值权重和索引，逐记录、逐接收端口取样。单个临时权重表至多 256 × 256 项，避免构造整批波形乘以 256 抽头的复数张量。

## 跨块与恢复

连续记录使用 [IQStream](../../sionna_measurement_sim/phy/iq_checkpoint.py)。在检查点示例中将时钟项替换为 `dict(kind="clock_sinc", ppm=20, delay_samples=0.5)` 即可。每条流限一个时钟，不能混用两种插值器。不能把相邻块独立传给整帧接口。

分数延迟模式等到右侧支撑到齐再输出，保留下一输出所需的左侧历史。首块可能无输出。固定整点延迟无需额外插值等待。最后调用一次 `finish()`，合并滤波尾和待输出样本。相对整段持续累积的时钟漂移与固定延迟仍可能增加历史长度或待输出量。检查点绑定插值类型、窗口版本、参数、时钟及设备身份，恢复会重新核对历史区间。旧 `clock` 的配置格式保持不变。

## CPU 判据

固定 20 MS/s，取 n=−1400…1400，第 ±122 号单音，半点延迟，漂移分别为 −1000、0、+1000 ppm。比较解析复指数，排除两端各 132 点，预定最大相对幅度误差与绝对相位误差分别为 2×10⁻⁵ 和 2×10⁻⁵ rad。CPU 实测最大值分别为 7.52×10⁻⁷ 以内和 3.45×10⁻⁷ rad 以内。另测单样点零外延、整点精确取样、双发双收滤波、时钟前后 CFO、负起点、短块、多次恢复和历史损坏。分块结果与整帧的绝对及相对容差均为 2×10⁻¹³。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q tests/unit/test_iq_sinc_clock.py
```

## 4115sim 整字段对照

[核验脚本](../../scripts/check_he_clock.py)分别导入 2.412 GHz 的空房与遮挡档案，每组 36 条 UE → BS 链路。每个采样率都用自己的干净 IQ 重放。保持时钟频率误差为零，设置 12.5 ns 和 25 ns 延迟，比较两个算子。单线程 CPU 下在仓库根目录运行，原始文件只读，临时 T、O 在每份样本核验后释放。

```bash
run=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  ionice -c 3 nice -n 19 .venv/bin/python -B scripts/check_he_clock.py \
    --config config/tasks/4115sim/02_empty_ch01.yaml \
    --config config/tasks/4115sim/06_obs_ch01.yaml --output "$run/clock"
```

用无延迟的接收估计乘以 `exp(−j 2π k Δf τ)` 作为理想延迟参考。对 242 个训练频点汇总误差能量和参考能量。直接与无延迟信道比较会把物理时移误算成插值误差。带边比值对 ±122 号频点和所有链路分别求能量和，再将两者之比开平方。表中数值按空房、遮挡顺序排列。

| 采样率与延迟 | 线性带边比 | 加窗 sinc 带边比 | 线性残差 NMSE | 加窗 sinc 残差 NMSE |
|---|---:|---:|---:|---:|
| 20 MS/s、12.5 ns | 0.5040 / 0.5040 | 1.0016 / 1.0015 | 0.102 / 0.0988 | 7.71e-7 / 5.90e-7 |
| 20 MS/s、25 ns | 0.0736 / 0.0736 | 1.0040 / 1.0035 | 0.185 / 0.180 | 1.50e-6 / 1.15e-6 |
| 40 MS/s、12.5 ns | 0.7327 / 0.7327 | 1.0000 / 1.0000 | 0.0145 / 0.0141 | 1.03e-8 / 9.02e-9 |
| 40 MS/s、25 ns | 1 / 1 | 1 / 1 | <1e-30 / <1e-30 | <1e-30 / <1e-30 |

在 40 MS/s 下，25 ns 恰为一个样点，两个实现均可直接取样。分数点场景的剩余偏差包含有限训练字段首尾的影响。逐频点核对了线性插值的理论幅度 `|1−d + d exp(−j 2π k / N)|`，d 为样点延迟，N 为实际 FFT 长度，各点绝对差均小于 1e-6。此处用已知时间偏移做离线评价，未向正式接收机提供同步信息。没有测试盲同步、完整包或非零漂移下的真实接收性能。

本次报告 `outputs/validation/he-clock-r21/report.json` 的 SHA-256 为 `8c4100a52fca1ad4cf742d29e365e28538261c652d753d0916664427edb10f4e`。两份数据的源文件与静态结果见 [4115sim 参考](4115-replay.md)。
