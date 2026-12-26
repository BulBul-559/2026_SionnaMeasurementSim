# Performance Docs Index

`docs/performance/` 保存历史性能实验、规模 sweep、生产化验收和性能设计记录。这里的数字、
参数和命令反映当时实验事实，不代表当前默认配置。当前系统事实以
`docs/agent_handoff.md`、`docs/sys/` 和 `config/README.md` 为准；active 性能 TODO
以 `docs/todo/performance.md` 为准。

## 当前参考入口

| 目标 | 当前入口 |
|---|---|
| 当前 SRS 100 MHz baseline 与推荐 shard | `docs/sys/indoor_fr1_100mhz_validation.md` |
| 当前配置字段和模板说明 | `config/README.md` |
| 当前 HDF5/schema 契约 | `docs/sys/07_config_and_h5_format.md` |
| 当前 benchmark harness | `docs/performance/benchmark_harness.md` |
| Front3D 0p5 CFR truth-only 调度/fallback/写盘优化 | `docs/performance/front3d_cfr_truth_pipeline_perfopt_2026-06-18.md` |
| Front3D 0p5 CFR truth-only fallback inner worker 卡住复盘记录 | `docs/performance/front3d_cfr_truth_fallback_stalls_2026-06-20.md` |
| Front3D fallback stall 复现诊断与 R1 压力回归 | `docs/performance/front3d_stall_diagnostics_2026-06-21.md` |
| CFR truth-only scene-level 离线后处理与 worker 压力探测 | `docs/performance/cfr_scene_postprocess_2026-06-29.md` |
| DICHASUS-like CFR v1 大中小三场景测试数据与验收 | [试跑记录](dichasus_like_cfr_v1_three_scene_pilot_20261026.md) |
| DICHASUS DC4x 空大厅0.2m label与平面图预览 | [预览记录](dichasus_dc4x_empty_lobby_label_preview_20261026.md) |
| DICHASUS DC4x 空大厅实际方向CFR及天线CAD自遮挡处理 | [仿真记录](dichasus_dc4x_empty_lobby_actual_orientation_cfr_20261026.md) |
| DICHASUS dc41/dc42 官方采样位置匹配CFR数据集 | [仿真记录](dichasus_dc41_dc42_position_matching_cfr_20261027.md) |
| DICHASUS dcxx 官方位置理想CFR全集（10 runs） | [全集记录](dichasus_dcxx_official_positions_full_cfr_20261027.md) |
| DICHASUS dc40/dc41 随机五位置CSI偏差分析 | [分析记录](dichasus_dc40_dc41_five_position_csi_comparison_20261027.md) |
| DICHASUS-like CFR v1 339场景全量运行 | [运行记录](dichasus_like_cfr_v1_full_339_run_20261028.md) |
| CFR Truth 后处理 ToA/RTT-like range 与 first-path GT pilot | `docs/performance/cfr_truth_toa_rtt_gt_pilot_2026-07-02.md` |
| HDF5 bundle append write-only 对照 | `docs/performance/hdf5_bundle_append_benchmark_2026-06-17.md` |
| HDF5 bundle append 真实 sharding 对照 | `docs/performance/hdf5_bundle_real_sharding_benchmark_2026-06-17.md` |
| HDF5 bundle append Front3D full CFR truth 对照 | `docs/performance/hdf5_bundle_front3d_full_cfr_truth_2026-06-17.md` |
| 输出模式/配置归并性能 smoke | `docs/performance/mode_config_perf_optimization_2026-06-16.md` |
| 单场景 full 仿真写盘/空间谱优化 | `docs/performance/single_scene_full_perf_2026-06-16.md` |
| Front3D 队列卡住排查记录 | `docs/performance/2026-05-30_front3d_queue_stall.md` |
| active 性能优化事项 | `docs/todo/performance.md` |
| active 结构优化事项 | `docs/todo/structure.md` |

## 历史基准

- PUSCH 性能剖析 [中文](nr_pusch_5x5000_profile_zh.md) · [English](nr_pusch_5x5000_profile.md) · [优化迭代](nr_pusch_optimization_iteration_1.md) · [分片验收](nr_pusch_sharded_productionization.md)
- SRS [早期 7×500 分片](nr_srs_7x500_sharded_confirmation.md) · [RT 参数对比](nr_srs_rt_variant_sweep_6x5.md)
- 上行规模测试 [第一轮](nr_srs_direct_uplink_scale_sweep_round1.md) · [BS 数量](nr_srs_direct_uplink_scale_sweep_round2_bs_results.md) · [UE 分块](nr_srs_direct_uplink_scale_sweep_round3_ue_block_results.md)
- [性能优化设计回顾](performance_optimization_design_guide.md)

## 阅读规则

- 不要从 performance 文档反推出当前默认配置；先读当前参考入口。
- `shard_size=25`、`array.spectrum.sources: ["srs_cfr_est"]`、
  `/array/spatial_spectrum_label`、`/array/spatial_spectrum_srs` 等口径只表示历史实验事实。
- SRS 和阵列字段以[当前 HDF5 契约](../sys/07_config_and_h5_format.md)为准。
- 计划被验收结果取代后，在索引中直接指向结果报告。
