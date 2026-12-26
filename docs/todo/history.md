# TODO History

已完成 TODO 的简洁归档。每个分类按完成顺序往后追加，只保留完成日期和一句话描述。

## Feature

| 完成时间 | 描述 |
|---|---|
| 2026-05-19 | 实现 waveform-level ranging v1，从 `/observation/cfr_est` 输出 PDP peak 和 phase-slope ToA/range observation。 |
| 2026-05-21 | 完成 NR SRS standards-shaped v2 subset：comb/BWP、hopping、sequence hopping、cyclic-shift multiplexing、port map、power scaling 和 resource receiver。 |
| 2026-06-03 | 实现统一 uplink power/RSSI 模型，`phy.tx_power_dbm` 生效到 SRS/PUSCH 发射 grid，并支持 relative-SNR 与 absolute-thermal 噪声口径。 |
| 2026-10-26 | 完成FEAT-ANT-001：逐BS/UE朝向覆盖公共默认值，准备339测试场景中心yaw label/index，并通过真实上行、重排子shard和下行RT/HDF5验收。 |
| 2026-12-26 | BS 和 UE 天线均支持 `hw_dipole`。4115sim 的成对 CIR/CFR 配置已纳入版本管理。 |

## Structure

| 完成时间 | 描述 |
|---|---|
| 2026-05-18 | PUSCH/SRS 接入通用 clean channel → impairment/AWGN → receiver 链路，统一 waveform 字段和 impairment metadata。 |
| 2026-05-22 | 清理 array label/source 兼容别名，新 schema 只写 `aoa_heatmap_label` 与 `spatial_spectrum_cfr_est`。 |

## Performance

| 完成时间 | 描述 |
|---|---|
| 2026-05-14 | 修复 CLI `--max-bs` / `--max-ue` override 并补测试。 |
| 2026-05-14 | 增加配置驱动 debug profiling，输出阶段耗时和硬件采样。 |
| 2026-05-14 | 生产化 `run-full` UE shard 输出，使用多 `result_xxx.h5` 与 manifest 汇总。 |
| 2026-05-14 | 完成 4 GPU UE shard 运行和 `6x8884` 全输出验收。 |
| 2026-05-14 | 增加 NR PUSCH SU-MIMO batch 配置并完成 batch64 验证。 |
| 2026-05-14 | 增加空间谱 link chunk 生成，降低大规模空间谱内存压力。 |
| 2026-05-14 | 打通 HDF5 compression 配置传递。 |
| 2026-05-21 | `path_samples` 可视化默认限制为当前采样选择中的一条 UE-BS link，消除多链路路径长尾和混叠。 |
| 2026-05-22 | 增加 `benchmark write` 第一版，从 synthetic result 隔离测 HDF5 writer、compression 和 schema validate 成本。 |

## Bug

| 完成时间 | 描述 |
|---|---|
| 2026-05-21 | 修正 visualization 空间谱和 AoA 绘图的 uplink/downlink role-aware 索引。 |
| 2026-05-21 | 修正 Bartlett steering 与 Sionna PlanarArray 元素顺序/方向不一致的问题，并统一到 scene/global angle frame。 |
| 2026-12-26 | 修复 CIR 未传入 `rt.normalize_delays` 导致的时延基准不一致，见[回归与影响范围](../check/2026-12-26_cir_reference.md)。 |
