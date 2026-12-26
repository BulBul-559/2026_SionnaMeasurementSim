# 06. I/O 层与测试体系

## I/O 层

`io/` 目录负责 HDF5 读写、schema 校验、manifest 输出和标签解析。

### `hdf5_writer.py` — HDF5 写入

```python
def write_measurement_result(path: str | Path, result: MeasurementSimulationResult) -> Path
```

将 `MeasurementSimulationResult` 中的所有 domain 对象序列化为 HDF5。内部按 group 分拆为 `_write_meta()`、`_write_topology()`、`_write_truth()`、`_write_observation()` 等独立函数。

**关键约束：**
- Writer 不导入、不检查 Sionna 对象
- 只接受 domain 层的纯 Python/numpy 数据
- 所有 dataset 标注 `unit` 和 `index_order` attribute
- 大数组按 `output.compression` 使用 gzip/lzf/none/mixed；`mixed` 对
  `/waveform/rx_grid`、`/observation/cfr_est` 等高熵复数观测网格跳过压缩，
  对路径表和稀疏数组保留 gzip + shuffle；gzip dataset 的压缩等级由
  `output.gzip_level` 控制

**写入的顶层 group：**
```
/meta /input /topology /devices /antenna /scene /frequency
/channel/truth /paths/samples /paths/full /link
/waveform /observation /ranging /impairments /receiver /evaluation
/derived /array /iq /calibration /motion /runtime
```

`output.profile="rt_labels_only"` 使用独立 writer，顶层 group 是：

```text
/meta /input /topology /devices /antenna /scene /frequency
/derived /labels/link /link /runtime
```

该 compact contract 不写 `/channel`、`/paths`、`/waveform`、`/observation`、
`/array` 或 `/ranging`。

`output.profile="iq_link_library"` 使用 `write_iq_link_library_result()`，顶层 group 是：

```text
/meta /input /topology /devices /antenna /scene /frequency
/iq/link /link /runtime
```

该 compact contract 只保存 clean per-link IQ 和必要元数据，不写 `/channel`、`/paths`、
`/derived`、`/waveform`、`/observation`、`/array`、`/ranging`、`/multiuser` 或损伤/评估组。

### `hdf5_bundle_writer.py` — 实验 Append Bundle 写入

`HDF5ResultBundleWriter` 是 opt-in 实验 writer，用于
`output.sharding.bundle.enabled=true`。它不会改变默认 `write_measurement_result()`
或一个 shard 一个 `results/result_xxx.h5` 的路径。bundle writer 会复用现有 writer
把每个 domain result 记录到轻量 in-memory fragment recorder，再把携带 resolved UE 轴的
dataset append 到 `bundles/bundle_workerxxx_yyy.h5`。例如 uplink 下：

```text
/channel/truth/cfr       [bundle_ue, bs, bs_ant, ue_ant, subcarrier]
/topology/tx_positions_m [bundle_ue, 3]
/bundle/shard_offsets    [fragment, 2]
/bundle/global_ue_indices [bundle_ue]
```

固定 metadata 只复制一次；无法安全 append 的 dataset 会保留到
`/bundle/fragments/<fragment_id>/...` sidecar，避免丢失 fragment 原始数据。shared dataset
比对使用 writer 内部 cache，避免每个 fragment 反复读取 bundle HDF5 中的小 metadata。
PerfTracer 会把 bundle dataset append 也记录为 `hdf5.dataset_write` event。

### `schema_validator.py` — HDF5 契约校验

```python
def validate_hdf5_contract(path: str | Path) -> None
```

在 HDF5 写入后自动调用（也在测试中独立使用）。validator 会先读取
`/meta/contract_name` 分流：`sionna_measurement_sim_hdf5` 走 full/product-aware full contract，
`sionna_measurement_rt_labels` 走 compact RT labels-only contract，
`sionna_measurement_iq_link_library` 走 compact clean IQ contract，
`sionna_measurement_sim_bundle_hdf5` 走实验 bundle contract。`output_profile="full"` 且
`/meta/output_products` 不是完整产品列表时，validator 只要求所选产品对应的 group/dataset；
默认 `full` 仍按完整 full contract 检查。full contract 检查：

1. **必填 group**：`meta`、`channel/truth`、`paths/samples`、`runtime`、`link` 等
2. **必填 dataset**（truth）：
   - `meta/schema_version`、`meta/index_order`、`meta/unit_convention`
   - `/channel/truth/cfr`、`/topology/tx_positions_m`、`/frequency/frequencies_hz`
   - `/paths/samples/vertices_m`、`doppler_hz`、`tau_s`
3. **必填 dataset**（observation）：
   - `/observation/cfr_est`、`/evaluation/nmse_db`、`/evaluation/ber`、`/evaluation/bler`
   - `/evaluation/num_bit_errors`、`/evaluation/num_block_errors`、`/evaluation/num_blocks`
4. **Shape 关系**：
   - `truth_cfr.ndim == 5`，`cfr_est.ndim == 6`
   - `cfr_est.shape[1:] == truth_cfr.shape`
   - `frequencies_hz.shape[-1] == truth_cfr.shape[-1]`
5. **数值有效性**：CFR 至少一个有限值、频率严格递增
6. **禁止路径**：`/channel/cfr`、`/derived/rtt_like_m`、`/derived/rtt_like_s` 必须不存在
7. **NR PUSCH 专有字段**（当 `waveform/standard == "nr_pusch"`）：
   - `num_prb`、`num_layers`、`num_antenna_ports`、`mimo_detector` 等
   - `num_layers >= 1`、`num_antenna_ports >= num_layers`
8. **NR SRS 专有字段**（当 `waveform/standard == "nr_srs"`）：
   - 统一 waveform 字段 `tx_grid`、`rx_grid`、`noise_variance` 和 schema `1.6.0`
     通用 power 字段 `tx_power_dbm_per_port`、`tx_power_scale_linear`、
     `serving_rx_index`、`path_loss_db`、`power_clipped_flag`
   - SRS 专属 `srs_resource_mask`、`srs_pilot_symbols`、`srs_re_symbol_indices`、
     `srs_re_subcarrier_indices`、`srs_port_tx_ant_map`、PRB/cyclic-shift/power metadata
   - schema `1.5.0` 后不再写 `/waveform/pilot_code`、`/waveform/srs_port_index`、`/observation/srs_cfr_est`、`/array/spatial_spectrum_label` 或 `/array/spatial_spectrum_srs`
9. **Multi-UE SRS 契约**（当 `/multiuser` 存在）：
   - 必须是 `standard="nr_srs"`，并写 shared `rx_grid_shared`、active TX index/mask、
     RE/allocated subcarrier mask、resource occupancy/collision mask 和 per-UE CFR
   - `resource_collision_mask` 必须等于 `resource_occupancy_count > 1`
   - active/padding TX index、RX 维度、天线维度和 subcarrier 维度必须与 topology/frequency 一致
10. **IQ 契约**（当 `/iq` 存在）：
    - root 必须写 `sample_rate_hz`、`fft_size`、`cp_length`、`num_ofdm_symbols` 和
      `time_domain_convention`
    - `/iq/link` 的 frequency dataset 维度为 `[snapshot,tx,rx,rx_ant,ofdm_symbol,subcarrier]`，
      time dataset 维度为 `[snapshot,tx,rx,rx_ant,sample]`
    - `/iq/noncooperative` 的 time IQ 维度为 `[snapshot,frame,rx,rx_ant,sample]`，
      并校验 active TX 标签、RSS/noise/SNR 标量和 `resource_collision_mask == occupancy > 1`
11. **BLER 契约**（NR PUSCH）：
   - `num_blocks > 0`
   - `0 <= num_block_errors <= num_blocks`
   - `bler == num_block_errors / num_blocks`
12. **Ranging 契约**（当 `/ranging` 存在）：
    - 必须已有 `/observation/cfr_est`
    - `pdp_peak` / `phase_slope` 输出 shape 为 `[snapshot, tx, rx]`
    - 成功位置为 finite，失败位置为 NaN，`selected_delay_bin` 失败为 -1

RT labels-only contract 额外检查 `/labels/link/*` 的 flattened link shape、单位、
本地/全局 TX/RX index、valid link 上的 finite delay/range，以及禁止 full-only group。
bundle contract 检查 `/bundle/shard_offsets` 的连续性、`global_ue_indices` 长度、
append 轴与 `/channel/truth/cfr`、`/observation/cfr_est` 或 topology dataset 的一致性，并禁止
root `/shard`。sidecar fragment dataset 当前只做保留，不作为主 contract 的训练读取入口。

### `hdf5_reader.py`

提供便捷的 HDF5 读回函数，自动调用 `validate_hdf5_contract`。`read_truth_cfr()`
用于 full contract；`read_link_labels()` 和 `iter_link_labels()` 用于 compact
RT labels-only 单文件或 sharded run 目录。训练/分析侧优先使用
`iter_manifest_dataset(run_or_manifest, dataset_path)`：它会按 aggregate manifest 的
`results` 顺序逐 entry 读取 dataset，并同时支持默认 `results/result_xxx.h5`、fallback
子 shard 和实验 bundle fragment。返回的 `ManifestDatasetFragment` 包含 `data`、
`source_path`、`global_ue_indices`、`global_tx_indices`、`global_rx_indices`、
`shard_id`、`fragment_id`、`append_start`、`append_count`、`append_axis` 和 `bundled`，
让下游不需要手写普通 shard 与 bundle 分支。训练式读取可用
`iter_manifest_dataset_batches(..., max_fragments=...)`，它返回 `ManifestDatasetBatch`，
会沿 resolved UE append 轴拼接 fragment，并在连续 bundle fragment 上复用打开句柄和
schema 校验结果。

`read_bundle_index()` 读取实验 bundle 的 `fragment_count`、`ue_count`、`shard_offsets`
和 `global_ue_indices`，用于按 append 区间定位样本；`read_truth_cfr()` 可直接读取
bundle root 上的 `/channel/truth/cfr`。`read_bundle_fragment_dataset()` 可按
`fragment_index` 或 `fragment_id` 读取单个 fragment 的 dataset：root append dataset 会按
`/bundle/shard_offsets` 自动切片，shared dataset 返回整块，若存在
`/bundle/fragments/<fragment_id>/...` sidecar 则优先读取 sidecar 覆盖值。

### `postprocess/cfr_scene_dataset.py` — 离线 scene-level CFR 数据集

`postprocess-cfr-scenes` 是专门面向训练数据整理的离线后处理入口。它从已完成的
CFR truth-only shard run 只读读取 `manifest/manifest.json` 和 `results/result_xxx.h5`，
输出一个新的数据集目录，不修改原始 run：

```text
<output_root>/
  scenes/<scene_id>.h5
  assets/<scene_id>/
  manifest.json
  link_index.pt
  link_index.parquet
  room_index.pt
  room_index.parquet
```

单 scene H5 使用独立 contract `sionna_cfr_scene_dataset` / schema `0.2.0`，不走
`write_measurement_result()`，也不属于 `validate_hdf5_contract()` 的 full/bundle/compact
profile。`validate_cfr_scene_h5()` 只校验这个离线 contract。核心 dataset 是：

```text
/cfr                  [link, rx_ant, tx_ant, subcarrier]
/link_id              [link]
/bs_id / ue_id        [link]
/tx_id / rx_id        [link]
/tx_pos / rx_pos      [link, 3]
/target_xy            [link, 2]
/valid_mask           [link]
/source_shard_id      [link]
/source_local_index   [link]
/csi_power_db         [link]
/cfr_power_linear     [link]
/is_finite / nan_count [link]
/rooms/room_id        [room]
/rooms/room_type      [room]
/rooms/floor_area_m2  [room]
/rooms/bounds_xy      [room, 4]
/rooms/ue_count       [room]
/rooms/bs_count       [room]
/link/ue_room_index   [link]
/link/bs_room_index   [link]
/link/target_room_index [link]
/link/target_room_area_m2 [link]
/link/target_room_type_id [link]
/floorplan/*
/assets/*
```

`/cfr` 默认不压缩，避免后续训练读取被 CPU 解压限制；轻量 metadata 可 gzip。全局
`manifest.json` 汇总 scene 路径、link 数、shape、dtype、source shard、valid 数、
power min/max/quantile、生成命令和 schema version。`link_index.pt` 保存 flattened
global link 表、scene row/local link index、BS/UE id、位置、power、valid mask 和 target
room tensor，供训练侧快速加载；`link_index.parquet` 展开 scene/path、坐标、target room
id/type/area，供筛选、统计和 split 生成。`room_index.pt`/`room_index.parquet` 汇总
scene-level room 表，可直接统计 room 面积分布并按 room/scene 粒度均衡切分。并行粒度是
scene，一个 worker 写一个 scene H5；不要把它和仿真阶段
`output.sharding.bundle.enabled` 混用。

### `postprocess/rt_label_scene_dataset.py` — 离线 scene-level RT labels 数据集

`postprocess-rt-label-scenes` 是 `rt_labels_only` shard run 的离线合并入口。它同样只读
`manifest/manifest.json` 和 `results/result_xxx.h5`，输出一个新的 scene-level 数据集目录，
不修改原始 run。目录结构与 CFR scene dataset 一致：

```text
<output_root>/
  scenes/<scene_id>.h5
  assets/<scene_id>/
  manifest.json
  link_index.pt
  link_index.parquet
  room_index.pt
  room_index.parquet
```

单 scene H5 使用独立 contract `sionna_rt_label_scene_dataset` / schema `0.1.0`。它不写
`/cfr`，核心保留 source shard 中的 `/labels/link/*` flattened link 标签表，并额外物化：

```text
/link_id                         [link]
/bs_id / ue_id                   [link]
/tx_id / rx_id                   [link]
/target_xy                       [link, 2]
/valid_mask                      [link]
/source_shard_id                 [link]
/source_shard_index              [link]
/source_local_index              [link]
/source_local_tx_index           [link]
/source_local_rx_index           [link]
/labels/link/first_path_delay_s  [link]
/labels/link/first_path_propagation_range_m [link]
/labels/link/geometric_distance_m [link]
/labels/link/path_power_db       [link]
/labels/link/los_flag            [link]
/labels/link/nlos_flag           [link]
/rooms/*
/link/target_room_*
/floorplan/*
/assets/*
```

全局 `link_index.pt/parquet` 面向筛选和 split 生成，包含 scene/H5 path、local/global link id、
BS/UE id、target XY、valid mask、first-path delay/range、geometric distance、path power、
LoS/NLoS、path count 和 target room metadata。该 contract 由
`validate_rt_label_scene_h5()` 校验，不走 full HDF5 `validate_hdf5_contract()`。

### `manifest.py`

```python
def write_manifest(path: str | Path, data: dict) -> Path
```

输出 JSON manifest，记录运行参数、CFR shape、路径数、耗时、诊断摘要。启用
`output.sharding.enabled=true` 时，`manifest/manifest.json` 是 aggregate 入口，记录每个
`results/result_xxx.h5` 的全局 BS/UE 索引、resolved TX/RX 索引、schema/debug 信息和性能摘要。
当 `output.sharding.bundle.enabled=true` 时，manifest 的 result 条目改为指向
`bundle_h5`、`bundle_fragment_id`、`append_start` 和 `append_count`；`bundles` 列表汇总每个
bundle 文件的 planned shard、fragment 数、UE 覆盖范围和 schema 校验状态。
`manifest/` 同目录还会保存 `config_snapshot.json`；CLI 运行时，输出根目录会保存最终 YAML
`run_config.yaml`；若发生自动 shard fallback，会额外写 `shard_attempts.jsonl`。
队列、验收、可视化后处理等 wrapper 产生的运行级 artifact 必须继续写在同一个 run
目录内：`logs/run.log`、`logs/heatmap.log` 和 `summary.json` 是推荐位置。不要把
`<run_name>.run.log`、`<run_name>.heatmap.log` 或 `<run_name>_summary.json` 写到
`outputs/` 根目录。

### `perf.py` 与 benchmark artifact

`PerfTracer` 是 opt-in 性能追踪工具。开启 debug 或 benchmark 时，它会写：

- `logs/perf_events*.jsonl`
- `logs/hardware_samples*.csv`（可关闭）
- `logs/perf_summary*.json`

summary 在成功和失败运行中都会尽量写出，包含 `status`、`exception`、
`stage_totals_s`、`hardware_summary` 和 `dataset_write_summary`。HDF5 writer 会对每个
dataset 写入发出 `hdf5.dataset_write` event，因此 `benchmark write` 可以直接复用这套
统计来比较 raw bytes、storage bytes、compression ratio 和最慢/最大 dataset。

`benchmark rt/write/sharding/readback/spectrum` 输出 `benchmark_summary.json`、
`benchmark_rows.csv` 和 `config_snapshot.json`；其中 `benchmark sharding` 会跑真实轻量
`cfr_truth` shard pipeline，对比默认 `results/result_xxx.h5` 与实验 append bundle，
`benchmark readback` 会对已有 run/manifest/HDF5 单独测 manifest-aware batch 读取吞吐。
这些是性能 artifact，不属于正式 HDF5 schema。

### `label_parser.py`

```python
def load_role_topology_from_label(label_file: Path, max_bs: int, max_ue: int) -> RoleTopology
```

解析标准 label `0.1.0` JSON，提取顶层 `bs_points`/`ue_points` 作为全场景
BS/UE 位置；`groups` 仅作为子集元数据，不参与默认 topology 选择。pipeline 随后根据
`link.phy_link_direction` 解析为 TX/RX link-view topology。

## 测试体系

测试位于 `tests/`，按本文件的质量门和各测试目录职责组织。

### 测试分类

| 目录 | 内容 | 示例 |
|------|------|------|
| `tests/unit/` | 单元测试 | domain 模型、config 加载、impairments、MIMO channel bridge、MIMO config/detector builder、PerfTracer |
| `tests/schema/` | HDF5 schema 测试 | truth schema、CIR schema、NR PUSCH/SRS schema |
| `tests/adapter/` | Sionna adapter 测试 | RT shape contracts、CIR adapter、truth adapter |
| `tests/integration/` | 集成测试 | RT truth pipeline、4x4 SU-MIMO、MU-MIMO、batch、calibration、benchmark CLI |
| `tests/statistical/` | 统计测试 | AWGN observation、impairments、motion、NR PUSCH link metrics、MIMO metrics |

### 关键测试文件

```
tests/
├── unit/
│   ├── test_cfr_scene_postprocess.py     # 离线 scene-level CFR dataset contract
│   ├── test_nr_mimo_channel_bridge.py    # CIR→CFR shape + backend comparison (21 tests)
│   ├── test_nr_pusch_mimo_config.py      # multi-user configs + detector builder (13 tests)
│   ├── test_nr_pusch_config.py           # PUSCHConfig + run_nr_pusch_observation (14 tests)
│   ├── test_common_link.py               # 通用 impairment/AWGN 链路
│   ├── test_observation_pipeline.py      # AWGN + LS 估计
│   ├── test_nr_srs_observation.py        # SRS resource/receiver + multi-UE shared observation
│   ├── test_impairments.py               # CFO/SFO/相偏/定时偏/削波
│   ├── test_reciprocity.py               # TDD 互易性 transpose
│   ├── test_domain_models.py             # domain dataclass 校验
│   └── test_config_loader.py             # YAML → pydantic 加载
├── schema/
│   ├── test_hdf5_schema.py               # 基础 HDF5 契约
│   ├── test_rt_cir_schema.py             # CIR shape/dtype 校验
│   ├── test_nr_pusch_schema.py           # NR PUSCH 字段 + BLER 契约
│   └── test_nr_srs_schema.py             # NR SRS resource 字段 + schema 契约
├── integration/
│   ├── test_rt_truth_pipeline.py         # RT 最小闭环
│   ├── test_rt_mimo_4x4_pipeline.py      # RT 4x4 MIMO CFR shape
│   ├── test_nr_pusch_observation.py      # NR PUSCH 自生成 HDF5
│   ├── test_nr_pusch_mimo_observation.py # 4x4 SU-MIMO (8 tests)
│   ├── test_nr_pusch_mu_mimo_observation.py  # MU-MIMO (5 tests)
│   └── test_batch.py                     # 批量实验
└── statistical/
    ├── test_awgn_observation.py          # SNR-NMSE 单调性
    ├── test_impairments_statistical.py   # CFO/削波 统计
    ├── test_nr_pusch_link_metrics.py     # NR PUSCH BER/BLER 随 Eb/N0
    └── test_nr_pusch_mimo_metrics.py     # 4x4 MIMO perfect vs estimated CSI (7 tests)
```

### 质量门

逐设备朝向回归位于 `tests/unit/test_device_orientation.py`：覆盖旧label、公共回退、
显式零角度、非法输入、上下行映射、重排/分片/fallback以及中心yaw输入准备。
2026-10-26的真实 `front3d_0015` 上行、重排子shard和下行均验证了既有
`/devices/*_orientation_rad`、CFR shape、finite与schema；记录见
[DICHASUS-like v1](../proposals/dichasus_like_cfr_v1.md)。无新增HDF5字段或schema版本。

```bash
uv run ruff check sionna_measurement_sim scripts tests  # 主项目
uv run ruff check .      # 全仓库，含独立子项目
uv run pytest            # 全量测试，以当前输出为准
```

涉及 adapter 变更还需：
```bash
uv run pytest tests/adapter tests/integration
```

涉及 schema 变更还需：
```bash
uv run pytest tests/schema
```

## 禁止事项

- 不允许 skip 失败测试后声称通过
- 不允许 schema 改了但文档不改
- 不允许大输出文件入 git
- 不允许业务层绕过 adapter 直接读取 Sionna Paths
- 不允许测试只检查"文件存在"而不检查关键 dataset/shape/dtype
