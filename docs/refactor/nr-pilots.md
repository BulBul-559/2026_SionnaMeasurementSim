# 第 31 轮 · SRS 短序列与外部对照

[索引](README.md) · [5G 上行](05-nr.md) · [端口与移位](srs-ports.md) · [配方](../../config/stages/srs-short.yaml)

**需要与独立 NR 导频比对时，显式选择 `srs.sequence_type: nr_short`。** 历史两种序列保留原行为。频率索引、相对循环移位和发射功率都对得上，仍可能发出不同的复数导频。本轮用未经相位拟合的绝对复数误差额外验收。

## 复核方法

[MATLAB 脚本](../../scripts/export_srs_reference.m)用 R2025a 5G Toolbox 的 `nrSRS` 独立导出[冻结向量](../../tests/fixtures/nr_srs_matlab.json)。Python 实现按 [TS 38.211 V18.5.0 第 5.2.2.2 和 6.4.1.4.2 节](https://www.etsi.org/deliver/etsi_ts/138200_138299/138211/18.05.00_60/ts_138211v180500p.pdf)构造短序列，生产时不读取基准向量。复跑不需要 MATLAB、GPU 或 RT。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m sionna_measurement_sim.benchmark.srs_reference --require-sequence nr_short
```

| 检查 | 结果 |
|---|---|
| 双端口、两符号、固定与显式频移的 5 个配置 | 共 192 个端口资源单元，资源索引逐项一致 |
| `nr_short` 与外部复导频 | 5/5 通过，最大绝对差 1.72e−8 以内，最大 NMSE 小于 3e−16 |
| `zc_like` 和 `nr_zc` | 两种旧模式各 5 组复序列均不匹配，NMSE 约 1.68 至 2.16 |
| 外部导频经过已知平坦复信道，再交给接收机 | 5 组均在 1e−6 误差内恢复。独立复核保留的时延窗 |

## 模式边界

[短序列实现](../../sionna_measurement_sim/phy/nr_srs_short.py)覆盖每符号 4 PRB。comb 2 使用长度 24、8 个循环移位，comb 4 使用长度 12、12 个循环移位。单端口或双端口固定映射，双端口相差半个周期。旧模式继续按历史约定解释参数。不要直接复制旧移位编号。

支持显式的频率偏移表。举例来说，两个符号的 comb 2 首子载波可以从 1 跳到 49。使用者仍需提供偏移，未实现任意带宽的自动跳频规划、组跳或序列跳。实现包含 30 组短序列，外部向量仅覆盖组 0 和 7。其余组没有独立通过声明。`nr_srs_joint` 保留原来互补梳齿的固定配方。

[资源与功率对照](../../tests/unit/test_srs_reference.py)和[短序列及拒绝用例](../../tests/unit/test_srs_reference_short.py)覆盖资源索引、逐端口功率、双端口分离与错误配置。无噪声自发自收的低 NMSE 不能代替外部导频对照。
