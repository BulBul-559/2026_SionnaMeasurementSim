# 配置说明

[独立真值与观测试点](../docs/refactor/stages.md) · [逐轮进度](../docs/refactor/progress.md)

SionnaMeasurementSim 使用 YAML 配置文件控制仿真参数。配置加载时自动进行 pydantic schema 校验，不合规会在 RT/PHY 启动前报错退出。

## 使用方式

```bash
# 使用默认配置运行
uv run python -m sionna_measurement_sim.app.cli \
    --config config/defaults/measurement_mvp.yaml \
    run-full \
    --output-dir outputs/my_run

# 使用 NR PUSCH MIMO 配置
uv run python -m sionna_measurement_sim.app.cli \
    --config config/defaults/nr_pusch_mvp.yaml \
    run-full \
    --phy-standard nr_pusch \
    --output-dir outputs/my_nr_pusch_run

# 使用 NR SRS standards-shaped v2 subset 配置
uv run python -m sionna_measurement_sim.app.cli \
    --config config/defaults/nr_srs_indoor_positioning_fr1_100mhz.yaml \
    run-full \
    --phy-standard nr_srs \
    --output-dir outputs/my_nr_srs_run

# 使用 compact RT labels-only 配置
uv run python -m sionna_measurement_sim.app.cli \
    --config config/defaults/rt_labels_only.yaml \
    run-full \
    --output-dir outputs/my_rt_labels

# 使用 clean IQ link-library 配置，生成可在线混合的 per-link IQ
uv run python -m sionna_measurement_sim.app.cli \
    --config config/defaults/iq_link_library_nr_srs.yaml \
    run-full \
    --output-dir outputs/my_iq_link_library

# 使用 full + products 配置，只保存 CFR truth
uv run python -m sionna_measurement_sim.app.cli \
    --config config/defaults/cfr_truth_only.yaml \
    run-full \
    --output-dir outputs/my_cfr_truth_only

# 使用正式 64 PRB SRS 口径，只保存 CFR truth
uv run python -m sionna_measurement_sim.app.cli \
    --config config/tasks/nr_srs_64prb_cfr_truth_only.yaml \
    run-full \
    --output-dir outputs/front3d_0002_panel0p5_cfr_truth_only_srs64prb

# 离线后处理：从已完成 CFR truth-only shard run 构建 scene-level 训练数据集
# 该命令不读取 YAML、不改原始 run 目录，只在 output-root 下写新数据集。
uv run python -m sionna_measurement_sim.app.cli postprocess-cfr-scenes \
    --input-root outputs/front3d_small_normal_3000_panel0p5_cfr_truth_only \
    --output-root outputs/front3d_small_normal_3000_panel0p5_cfr_scene_dataset \
    --workers 16 \
    --cfr-compression none

# 离线后处理：从已完成 rt_labels_only shard run 构建 scene-level RT/RTT 标签数据集
uv run python -m sionna_measurement_sim.app.cli postprocess-rt-label-scenes \
    --input-root outputs/front3d_400_panel0p5_rtt_truth_only \
    --output-root outputs/front3d_400_panel0p5_rt_label_scene_dataset \
    --workers 16 \
    --label-compression gzip
```

## 配置模板

YAML 校验只检查配置结构和约束。场景、标签与输出目录在运行环境中单独提供。
`defaults/` 下的 Bistro、IQ，`tasks/` 下的 formal 以及大部分 `perf/` 模板引用外部输入。
可直接使用测试场景的模板、检查输入的命令和 64 PRB 任务对比见[任务索引](tasks/README.md)。


| 模板 | 用途 |
|------|------|
| `config/defaults/measurement_mvp.yaml` | 通用 custom OFDM + impairment + motion |
| `config/defaults/cfr_truth_only.yaml` | `full` + `products` 最小 CFR truth 输出；只写 `/channel/truth/cfr` 与必要元数据，跳过 CIR/path samples/PHY/ranging/array/IQ/figures |
| `config/defaults/rt_labels_only.yaml` | 紧凑 RT link-level 标签；写 `/labels/link/*`，不写 CFR/CIR/path samples/PHY |
| `config/defaults/iq_link_library_nr_srs.yaml` | 紧凑 NR SRS clean IQ link library；默认写 `/iq/link/time_clean`，可用 `phy.iq.clean_output` 选择 time/frequency/both，不写 CFR estimate/损伤/空间谱/full contract 重型组 |
| `config/defaults/nr_pusch_mvp.yaml` | NR PUSCH 4x4 SU-MIMO TDD uplink |
| `config/defaults/nr_pusch_indoor_positioning_fr1_100mhz.yaml` | 室内 FR1 100 MHz NR uplink 定位主实验模板 |
| `config/defaults/nr_srs_indoor_positioning_fr1_100mhz.yaml` | 室内 FR1 100 MHz NR SRS subset uplink sounding 模板 |
| `config/tasks/nr_srs_64prb_formal.yaml` | 正式 NR SRS 64 PRB direct-array 仿真任务模板；默认 panel 0p2、`shard_size=5`、23 dBm + absolute thermal noise、基础硬件损伤开启；100 MHz FR1 背景下只仿真 64 PRB occupied bandwidth（768 subcarrier） |
| `config/tasks/nr_srs_64prb_cfr_truth_only.yaml` | 正式 64 PRB CFR truth-only 任务模板；沿用 formal carrier/RT 口径，保留 SRS 配置作参考但关闭 PHY/motion/impairments/calibration，只写 `/channel/truth/cfr` 与必要元数据，默认 panel 0p5、`shard_size=20`，启用动态 GPU 调度 |
| `config/tasks/nr_srs_64prb_dichasus_like_cfr_v1.yaml` | DICHASUS-like阵列对照冻结模板：3.438GHz、4×8 BS/单天线UE，保留768点/30kHz/23.04MHz，只写理想CFR；[339 个场景已全量验收](../docs/performance/dichasus_like_cfr_v1_full_339_run_20261028.md) |
| `config/tasks/nr_srs_64prb_cfr_truth_rtt_gt_pilot.yaml` | 首径真值及测距分析，输出 derived、link_labels 和 cfr_truth |
| [4115sim](tasks/4115sim/README.md) | 7 组共 56 份双端半波偶极子配置，保留绝对传播时延 |
| `config/perf/nr_pusch_3x3000_sharded.yaml` | 3×3000 NR PUSCH shard 性能回归 |
| `config/perf/nr_pusch_6x8884_sharded.yaml` | 6×8884 NR PUSCH 4 GPU shard 验收 |
| `config/perf/hdf5_bundle_append_smoke.yaml` | 实验性 bundle append 写盘 smoke；测试多个计算 shard 写入较大 bundle HDF5 |
| `config/perf/nr_srs_7x500_sharded.yaml` | 7×500 NR SRS direct uplink shard 历史确认测试 |
| `config/perf/nr_srs_6x5_rt_refraction_*.yaml` | NR SRS 100 MHz RT 参数 sweep 模板，用于对比 refraction/diffuse/max_depth |

> Bistro FR1 100 MHz 模板使用 3276 个 active subcarrier。正式 64 PRB 生产仿真当前以
> `config/tasks/nr_srs_64prb_formal.yaml` 为准：direct uplink、`rt.synthetic_array=false`、
> `shard_size: 5`、`compression: "mixed"`、`gzip_level: 1`。旧 `config/defaults/`
> 与 `config/perf/` 中出现的 `shard_size: 20/25` 是历史或通用模板口径，不能替代当前正式任务模板。
> 若只需要 CFR truth，使用 `config/tasks/nr_srs_64prb_cfr_truth_only.yaml`；该模板开启
> `output.products: ["cfr_truth"]` 并关闭 PHY、motion、impairments、calibration、
> path samples、ranging、array spectrum 与 visualization，适合 Front3D 0p5 CFR-only 队列。
> 该模板还开启 `output.sharding.gpu_scheduler.enabled=true`，会在 `gpu_ids: [0..7]`
> 中按 `scan_interval_s=0.2` 秒扫描显存空闲比例；单卡空闲显存比例不低于 `0.6`
> 时才提交新的 shard。
> 该模板还设置 `gpu_scheduler.cross_scene_pipeline=true`，因此 `run-scene-index` 实际
> 运行时会用一个中心调度器统一调度多个场景的默认 HDF5 shard，避免当前场景尾部
> shard 太少时 GPU 空闲。`--pipeline-shards` 可临时给其他模板强制开启同一行为。
> 当前 CFR-only 模板还设置 `fallback.isolation_mode="on_failure"` 与
> `recycle_workers=true`：成功路径少一层隔离子进程，但每个 worker 完成 shard 后会回收，
> 释放 Sionna RT / Dr.Jit 显存，避免动态调度误判 GPU 仍忙。retryable fallback 会先清理
> 失败 exception traceback 引用，再运行拆分后的子 shard，减少 OOM 后外层 worker 保留
> 大 GPU allocation 的风险。实验性
> `postprocess.async_write` 已实现，但该模板默认关闭；2026-06-18 smoke 中它比直接写
> per-shard HDF5 略慢。

`nr_srs_64prb_dichasus_like_cfr_v1.yaml` 的完整冻结方案和176项审查见
[DICHASUS-like CFR v1](../docs/proposals/dichasus_like_cfr_v1.md)。该模板关闭PHY，NR SRS
只作参考；原频率网格与DICHASUS的差异已明确接受。模板的 `fixed/[0,0,0]` 是公共回退值，
label顶层点的 `orientation_rad` 会覆盖它，随设备筛选、上下行角色映射和分片传到RT。
已确认输入为 `Front3d_2988_CFR_Only/splits/m117_seed2026_scene_level/test_scenes.txt`
中的339场景，模板示例为 `front3d_0015`。准备命令为：

```bash
uv run python scripts/prepare_dichasus_like_test.py \
  --dataset-root /data/sunmeiyuan/projects/sionna/outputs/datasets/Front3d_2988_CFR_Only \
  --output-root outputs/front3d_339_dichasus_like_cfr_v1/prepared
```

该命令要求新的output-root，以归档label/floorplan为输入，输出派生label、
`test_scene_index.jsonl` 和带校验和的summary；源文件不修改。此339场景输入已经准备完成。
运行时使用新index，避免把派生label路径覆盖回原label；GPU列表按实际分配覆盖。

仓库里的 `data/` 与 `outputs/` 一样是 gitignore 的本地运行路径。生产场景、floor-plan、label 和 HDF5 不进入 git；可以把 `data` 本身做成本地 symlink 指向共享场景目录，也可以在 YAML 中直接使用共享存储的绝对路径。测试用的小场景固定放在 `tests/fixtures/scenes/test/`。

`postprocess-cfr-scenes` 和 `postprocess-rt-label-scenes` 是独立离线后处理入口，
不属于 YAML 仿真配置。它们从 `run-scene-index` 的输出根目录或显式 `--run-dir`
读取已完成 shard 结果，输出新的 scene-level 数据集：`scenes/<scene_id>.h5`、
`assets/<scene_id>/`、`manifest.json`、`link_index.pt`、`link_index.parquet`、
`room_index.pt` 和 `room_index.parquet`。CFR 路径读取 CFR truth-only shard，默认
`/cfr` 不压缩，可用 `--cfr-compression gzip|lzf|none` 做空间/吞吐对照。RT labels
路径读取 `rt_labels_only` shard，保留 scene H5 中的 `/labels/link/*`，并在索引中物化
`first_path_delay_s`、`first_path_propagation_range_m`、`geometric_distance_m`、
`path_power_db` 和 LoS/NLoS 标签。PT 索引用于训练快速加载；parquet 索引用于按 room
面积/类型、功率、valid mask 或 ranging truth 字段做筛选、统计和 split 生成。

## 有效配置项

以下仅列出当前 pipeline 中实际生效的字段。

### `runtime` — 运行环境

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `seed` | int (>=0) | 42 | 全局随机种子 |
| `device` | str | "cpu" | PyTorch 设备；NR PUSCH 支持 `"cpu"`、`"cuda"`、`"cuda:0"` 等 PyTorch 设备字符串 |
| `require_gpu` | bool | false | 是否要求 GPU；当前主要作为显式配置契约保留 |
| `precision` | str | `"single"` | 浮点精度配置；当前主要作为显式配置契约保留 |
| `torch_deterministic` | bool | false | PyTorch deterministic 口径；当前未完整覆盖所有后端 |

项目依赖锁定 PyTorch `2.10.0+cu128`，`uv sync` 会从官方 PyTorch CUDA 12.8 wheel 源安装。若配置为 `runtime.device: "cuda"` 但当前 PyTorch 无法初始化 CUDA，NR PUSCH 会直接报错，避免误以为使用了 GPU。

大规模 NR PUSCH 支持 SU-MIMO link batching 和 UE shard。生产运行建议使用 `config/perf/nr_pusch_6x8884_sharded.yaml` 这类模板，让多个进程分别绑定 GPU、分别写 `results/result_xxx.h5`，再由 `manifest/manifest.json` 汇总。

NR SRS 100 MHz 在 `rt.synthetic_array=false` 下会显著增加 Sionna RT 的底层显存需求。
当前 pipeline 使用 `link.phy_link_direction` 直接解析 BS/UE 到 TX/RX：uplink 为
`UE -> BS`，downlink 为 `BS -> UE`。在 `bistro_0000` 当前 RT 配置下，已验证
`7 BS x 30 UE` 单 shard 可运行、`7 BS x 35 UE` 会在 `PathSolver` 阶段 OOM。
在 `median_0000` 的 `label0p2` 全量 baseline 中，`shard_size: 25` 会在
`paths.cfr()` 阶段触发 Dr.Jit 单数组 entry 数超过 `2^32` 的限制；`shard_size: 20`
已完成 `7 BS x 2583 UE` 全量 SRS direct uplink。Front3D 64 PRB 正式任务因 BS 数、
空间谱、可视化和 full path 组合更重，当前生产模板使用 `shard_size: 5`，并依赖
fallback 在少数超大 shard 上继续二分。多个 shard 会分别写 `results/result_xxx.h5`，
`manifest/manifest.json` 汇总全局 UE/BS 索引。

## Role View vs Link View

配置和 label 层使用物理角色：`BS`、`UE`。仿真和 HDF5 层使用当前链路方向下的
`TX`、`RX`。映射只由 `link.phy_link_direction` 决定：

| `phy_link_direction` | TX role | RX role |
|----------------------|---------|---------|
| `uplink` | UE | BS |
| `downlink` | BS | UE |

因此配置里写 `input.max_bs/max_ue`、`antenna.bs_array/ue_array`、
`motion.bs_velocity_mps/ue_velocity_mps`；HDF5 仍输出
`/channel/truth/cfr [tx, rx, rx_ant, tx_ant, subcarrier]`，并在 `/link/tx_role`、
`/link/rx_role` 记录 resolved role。旧的 `max_tx/max_rx`、`tx_array/rx_array`、
`rt_trace_direction`、`reciprocity_*` YAML 字段是 breaking change 后的废弃字段，
配置加载会拒绝它们。

### `debug` — 性能日志

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否启用性能 profiling 日志 |
| `hardware_interval_s` | float | 1.0 | GPU/CPU/RSS 采样间隔 |
| `link_log_interval` | int | 250 | 预留的 link chunk 汇总间隔 |
| `torch_synchronize` | bool | true | 阶段计时前后是否同步 CUDA，避免异步 kernel 扭曲耗时 |
| `write_hardware_samples` | bool | true | 是否写 `logs/hardware_samples*.csv` |

开启后会在输出目录 `logs/` 下写入 `perf_events*.jsonl`、`hardware_samples*.csv`、`perf_summary*.json`。shard 模式下文件名带 `shard_000` 后缀，避免多进程互相覆盖。

`perf_summary*.json` 会汇总 completed stage、失败状态、exception type/message、
硬件采样峰值，以及 HDF5 `hdf5.dataset_write` 事件的 raw bytes、storage bytes、
压缩比和最慢/最大的 dataset。普通 pipeline 目前不伪造 link chunk；
`link_log_interval` 主要留给 chunk-aware benchmark 和未来 PHY link batching。

独立性能工程入口不读取 YAML `debug` 段，而是使用 CLI 参数控制 tracing：

```bash
uv run python -m sionna_measurement_sim.app.cli benchmark rt \
  --output-dir outputs/benchmark_rt_smoke \
  --label-file tests/fixtures/scenes/test/test5.json \
  --scene-file tests/fixtures/scenes/test/scene.xml \
  --max-bs 1 --max-ue 2 --num-subcarriers 8

uv run python -m sionna_measurement_sim.app.cli benchmark write \
  --output-dir outputs/benchmark_write_smoke \
  --tx-count 1 --rx-count 2 --rx-ant 2 --subcarriers 16

uv run python -m sionna_measurement_sim.app.cli benchmark sharding \
  --output-dir outputs/benchmark_sharding_smoke \
  --max-bs 1 --max-ue 3 --shard-size 1 --bundle-max-planned-shards 2 \
  --readback-dataset channel/truth/cfr --readback-batch-fragments 16

uv run python -m sionna_measurement_sim.app.cli benchmark readback \
  --output-dir outputs/benchmark_readback_smoke \
  --input-path outputs/benchmark_sharding_smoke/sharding_iter_000_bundle_append \
  --dataset channel/truth/cfr --batch-fragments 16

uv run python -m sionna_measurement_sim.app.cli benchmark spectrum \
  --output-dir outputs/benchmark_spectrum_smoke \
  --links 4 --rx-ant 4 --subcarriers 32 --zenith-bins 9 --azimuth-bins 13
```

每个 benchmark 都写 `benchmark_summary.json`、`benchmark_rows.csv`、
`config_snapshot.json` 和可选 `logs/perf_*`，默认输出到 ignored `outputs/` 下。其中
`benchmark sharding` 会跑真实轻量 `cfr_truth` shard pipeline，用于比较默认
`results/result_xxx.h5` 与实验 append bundle 的写盘成本，并通过 manifest-aware batch
reader 记录指定 dataset 的训练式读回成本；`benchmark readback` 则可对已有
run/manifest/HDF5 单独复测 `iter_manifest_dataset_batches()` 吞吐。

### `input` — 输入数据

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `label_file` | str | tests/fixtures/scenes/test/test5.json | BS/UE 位置标签 JSON |
| `scene_file` | str | tests/fixtures/scenes/test/scene.xml | Mitsuba 场景 XML |
| `scene_id` | str | scene 文件名 stem | 与平面图/地图系统对齐的稳定场景 ID |
| `map_id` | str | "" | 可选地图版本 ID |
| `label_schema` | str | `"simplesionna_v1"` | label schema 信息字段；当前标准 label 文件自身可声明 `label_schema: "0.1.0"` |
| `coordinate_system` | str | `"scene_local_xyz_m"` | 输入坐标系统信息字段 |
| `max_bs` | int (>=1) | 6 | BS 数量上限 |
| `max_ue` | int (>=1) | 100 | UE 数量上限 |

`label_file` 指向标准 label `0.1.0` JSON。解析器只使用顶层 `bs_points` 和
`ue_points` 作为全场景默认点集，`groups` 保留为房间/区域等子集元数据；当前不需要也
不支持通过配置选择某个 group。点坐标支持 `position: [x, y, z]` 和显式 `x/y/z` 两种
写法。标准 floorplan 文件名形如 `floorplan_1p60.png`，其中 `1p60` 表示 `z=1.60 m`
截断高度。

### `output` — 输出控制

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `profile` | str | `"full"` | 输出 profile：`full` 写 full HDF5 contract；`rt_labels_only` 写 compact `/labels/link/*` contract；`iq_link_library` 写 compact clean `/iq/link` contract |
| `products` | list[str]\|null | null | 仅 `profile: "full"` 使用。可选 `derived`、`link_labels`、`cfr_truth`、`cir_truth`、`path_samples`、`nlos_path_truth`、`path_full`、`cfr_obs`、`array`、`ranging`、`iq`、`multiuser`、`calibration`、`motion`、`visualization`、`all`；别名 `rtt` 会映射到 `ranging` |
| `root_dir` | str | "outputs" | 输出根目录 |
| `run_id_format` | str | `"{label_stem}_{timestamp}"` | 输出子目录命名模板 |
| `hdf5_filename` | str | "results.h5" | HDF5 文件名 |
| `compression` | str | "gzip" | HDF5 大数组压缩；可选 `gzip`、`lzf`、`none`、`mixed` |
| `gzip_level` | int | 4 | gzip 压缩等级，范围 1..9；`gzip` 和 `mixed` 中被压缩的 dataset 使用该等级 |
| `save_full_paths` | bool | false | 是否保存全量路径表 `/paths/full` |

`compression: "mixed"` 面向正式 full 仿真：路径表、稀疏发射网格等高可压缩
dataset 继续使用 gzip + shuffle；`/waveform/rx_grid`、`/observation/cfr_est`
等高熵复数观测数组不压缩，以减少 gzip CPU 开销。数组数值和 HDF5 schema 不变，
文件体积通常会略增。正式 64 PRB full 任务当前推荐 `gzip_level: 1`：路径表和 CFR truth
仍有明显压缩收益，但比默认 level 4 少消耗大量 CPU。

`output.profile: "iq_link_library"` 当前要求 `phy.enabled=true` 且
`phy.standard: "nr_srs"`。CLI/pipeline 会把该 profile 归一化为 clean link IQ
library：保留 RT CFR 与 SRS clean channel apply，自动关闭 ranging、array spectrum、
visualization、calibration、noncooperative mixed IQ、observed IQ 和 full paths。推荐用
`phy.iq.clean_output` 选择 clean payload：`"time"` 只写 `/iq/link/time_clean`，
`"frequency"` 只写 `/iq/link/frequency_clean`，`"both"` 同时写两者。`phy.iq` 下旧的
`save_frequency_clean/save_time_clean` 已移除；`iq_link_library` profile 在未显式提供
IQ 配置时默认使用 `clean_output: "time"`。该模式的文件用于后续在线组合多 UE clean IQ，噪声、CFO/timing、
AGC/clipping 等应在在线混合后统一添加。

`output.profile: "full"` 下可选 `products` 作为主开关：选择 `array` 会自动开启
`array.spectrum`，选择 `ranging`/`rtt` 会自动开启 ranging estimator。`array`
产品的 PHY 依赖由 `array.spectrum.sources` 决定：只包含 `truth_cfr` 时不需要 PHY；
包含 `cfr_est` 或 `rx_grid` 时必须 `phy.enabled=true`，pipeline 会内部运行 PHY，
但若未同时选择 `cfr_obs`，HDF5 仍可只写 `/array`。选择 `iq` 会自动开启
`phy.iq`，未显式设置时默认写 `/iq/link/time_clean`；该产品要求
`phy.standard: "nr_srs"` 或 `"nr_pusch"`，因为 legacy `custom_ofdm` 不导出 IQ
所需的 waveform extras。选择 `multiuser` 会自动开启 `phy.srs.multiuser`，当前仅支持
`phy.standard: "nr_srs"`；如果未同时选择 `cfr_obs` 或 `iq`，最终 HDF5 仍只写
`/multiuser` 与必要元数据。选择 `path_full` 会自动写 `/paths/full`，不需要再额外打开
`output.save_full_paths`。选择 `calibration` 会内部运行 PHY 以生成校准结果，但可只写
`/calibration`；选择 `motion` 可只写 `/motion`，不需要 PHY。选择 `visualization`
会主动启用 `visualization.enabled` 并按当前 `visualization.plots` 出图。

schema `2.3.0` 起历史 `rt_lite` 和 `custom` profile 已移除。原 `custom` 用法迁移为
`profile: "full"` + `products: [...]`；原 `rt_lite` 用法应改为明确列出需要的
full-contract products，或在只需要 link-level 标签时改用 `rt_labels_only`。

#### `output.sharding`

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否启用 shard 输出 |
| `axis` | str | "ue" | shard 维度；当前仅支持 `"ue"` |
| `shard_size` | int | 1000 | 每个 shard 的 UE 数量 |
| `filename_pattern` | str | `result_{shard_index:03d}.h5` | shard HDF5 文件名模板 |
| `results_dir` | str | `results` | shard HDF5 文件子目录 |
| `manifest_dir` | str | `manifest` | aggregate/per-shard manifest 与 config snapshot 子目录 |
| `parallel_workers` | int | 1 | 并行 worker 数 |
| `recycle_workers` | bool | false | 是否让进程池 worker 每个 shard 后回收；适合 `fallback.isolation_mode="on_failure"` 下释放 Sionna RT / Dr.Jit GPU 显存 |
| `gpu_ids` | list[int] | [] | shard worker 轮询绑定的 GPU ID |
| `visualization_mode` | str | "first_shard" | `none`、`first_shard`、`all_shards` |
| `gpu_scheduler.enabled` | bool | false | 是否启用动态 GPU 调度；默认关闭，关闭时沿用固定轮询绑定 |
| `gpu_scheduler.free_memory_threshold` | float | 0.6 | 动态调度下，GPU 空闲显存比例达到该阈值才会提交新 shard |
| `gpu_scheduler.scan_interval_s` | float | 1.0 | 动态调度下，无可用 GPU 或等待任务完成时的扫描/等待间隔 |
| `gpu_scheduler.cross_scene_pipeline` | bool | false | 仅 `run-scene-index` 使用；开启后把多个场景的默认 HDF5 shard 统一交给中心动态调度器 |
| `fallback.enabled` | bool | true | 单个 shard 失败时是否自动拆小重试 |
| `fallback.min_shard_size` | int | 1 | fallback 最小 UE shard 大小 |
| `fallback.split_factor` | int | 2 | 每次失败拆成几个子 shard |
| `fallback.retry_errors` | list[str] | `["cuda_oom", "drjit_array_limit"]` | 允许自动回退的错误类型 |
| `fallback.failure_policy` | str | `fail_run` | 到最小 shard 仍失败时终止运行 |
| `fallback.isolation_mode` | str | `"always"` | fallback attempt 的隔离策略：`always` 保持历史每次尝试都用子进程隔离；`on_failure` 首次直接运行、失败拆分重试时隔离；`never` 从不额外隔离。retryable fallback 会先清理失败 exception traceback 引用再运行子 shard |
| `postprocess.async_write` | bool | false | 实验性默认 shard HDF5 写盘解耦；worker 返回 prepared payload，由父进程 writer pool 落盘 |
| `postprocess.max_pending_writes` | int | 16 | async write 打开时，父进程允许排队/运行的最大写盘任务数；跨场景调度器也用它限制 pending writes |
| `bundle.enabled` | bool | false | 实验性 append bundle 写盘；默认关闭 |
| `bundle.max_planned_shards_per_bundle` | int | 10 | 每个 bundle 文件最多包含多少个计划 shard |
| `bundle.bundles_dir` | str | `bundles` | bundle HDF5 文件子目录，必须是相对路径 |
| `bundle.filename_pattern` | str | `bundle_worker{worker_index:03d}_{bundle_index:03d}.h5` | bundle 文件名模板；必须包含 worker 和 bundle index |
| `bundle.validate_schema` | bool | true | bundle 写完后是否立即跑 schema validator |

shard 模式下，`run-full` 返回输出目录，`results/` 保存所有 `result_xxx.h5`，
`manifest/manifest.json` 汇总所有 result 文件。每个 HDF5 内有 `/shard` group，
记录局部 TX/RX 索引对应的全局 BS/UE 索引。默认生产路径保持“一个计算 shard 一个
HDF5”，不会物理合并。开启 `bundle.enabled=true` 时，pipeline 改为把多个计算 shard
作为 fragment append 到较大的 `bundles/bundle_workerxxx_yyy.h5`，并在 `/bundle`
记录 `shard_offsets`、`global_ue_indices`、`fragment_id` 和源 shard 信息；manifest
中的每个 result 条目会指向对应 bundle 和 append 区间。该模式仍属实验性，主要用于
减少重复 metadata、探索训练读取效率和写盘开销。CLI 会把最终 YAML 写到输出根目录的
`run_config.yaml`；
`manifest/config_snapshot.json` 还会保存 resolved 运行配置，保证数据目录自包含。
本地队列和验收包装脚本的附加产物也应保持 output-local：运行日志写
`logs/run.log`，heatmap 日志写 `logs/heatmap.log`，任务级汇总写
`summary.json`，不要在 `outputs/` 根目录旁路生成 `<run_name>.run.log` 或
`<run_name>_summary.json`。

### `carrier` — 载波与频率

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `center_frequency_hz` | float (>0) | 3.5e9 | 中心频率 Hz |
| `bandwidth_hz` | float (>0) | 20e6 | 带宽 Hz |
| `num_subcarriers` | int (>=2) | 64 | 子载波数 |

子载波间隔自动推导 = `bandwidth_hz / num_subcarriers`。

> **NR PUSCH 注意**：NR PUSCH 链路的实际子载波数 = `num_prb * 12`，必须与 `num_subcarriers` 一致。使用 `nr_pusch_mvp.yaml` 模板时两者已对齐（`num_prb=4, num_subcarriers=48`）。

> 室内定位模板使用名义 100 MHz NR channel bandwidth、30 kHz SCS、273 PRB。当前代码的 `carrier.bandwidth_hz` 用于生成 active subcarrier 频率栅格，因此模板写为 active occupied bandwidth `273*12*30 kHz = 98.28 MHz`，以保证频率间隔严格等于 30 kHz。

### `antenna` — 天线阵列

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `bs_array.num_rows` | int (>=1) | 1 | BS 阵列行数 |
| `bs_array.num_cols` | int (>=1) | 1 | BS 阵列列数 |
| `bs_array.vertical_spacing_lambda` | float (>0) | 0.5 | BS 垂直间距（波长） |
| `bs_array.horizontal_spacing_lambda` | float (>0) | 0.5 | BS 水平间距（波长） |
| `bs_array.polarization` | str | "V" | BS 极化 (V/H) |
| `bs_array.pattern` | str | "iso" | BS 天线方向图，可选 `iso`、`tr38901`、`hw_dipole` |
| `bs_array.orientation_mode` | str | "fixed" | BS 朝向模式 |
| `ue_array.num_rows` | int (>=1) | 1 | UE 阵列行数 |
| `ue_array.num_cols` | int (>=1) | 1 | UE 阵列列数 |
| `ue_array.polarization` | str | "V" | UE 极化 |
| `ue_array.pattern` | str | "iso" | UE 天线方向图，同 BS |

> 4x4 MIMO：设置 `bs_array.num_rows=2, bs_array.num_cols=2, ue_array.num_rows=2, ue_array.num_cols=2`，在 uplink 下得到 4 UE TX 天线 × 4 BS RX 天线。

公共朝向由 `bs_array.orientation_rad` / `ue_array.orientation_rad` 设置，默认 `[0,0,0]`。
label顶层的每个BS/UE点可选 `orientation_rad: [yaw,pitch,roll]`，单位为rad；显式值优先于
公共值，缺省或null使用原配置（TX的look-at模式也保留）。显式 `[0,0,0]` 是有效覆盖，
不是“缺省”。逐点值必须是3个有限数，原label没有此字段时行为不变。RX公共模式仍为fixed。

### `array.spectrum` — 空间谱输出

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否生成 Bartlett 空间谱；默认关闭以控制 HDF5 体积 |
| `sources` | list[str] | ["truth_cfr", "cfr_est", "rx_grid"] | `truth_cfr` 生成真值信道谱；`cfr_est` 生成估计信道谱；`rx_grid` 生成 NR PUSCH/SRS 接收信号谱；schema 1.5.0 后不再接受历史 `srs_cfr_est` source |
| `method` | str | "bartlett" | 第一版仅支持 Bartlett |
| `zenith_bins` | int | 91 | zenith 分辨率 |
| `azimuth_bins` | int | 181 | azimuth 分辨率 |
| `zenith_min_rad/max_rad` | float | [0, pi] | zenith 默认全空间扫描 |
| `azimuth_min_rad/max_rad` | float | [-pi, pi] | azimuth 默认全向扫描 |
| `normalize` | str | "per_link_max" | 每条 link 最大值归一化 |
| `aggregate_subcarriers` | str | "mean" | 子载波聚合方式 |
| `aggregate_symbols` | str | "mean" | OFDM symbol 聚合方式 |
| `link_chunk_size` | int | 512 | Bartlett 空间谱按 link chunk 向量化时的 chunk 大小 |

`/paths/nlos_truth` 默认始终保存所有 NLoS path 的 AoA/AoD、功率、延迟和类型；
`/paths/full` 仍只由 `output.save_full_paths` 控制。

### `visualization` — 采样可视化

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | true（模板） | run-full 后自动生成少量采样 PNG；schema 默认 false |
| `output_dir` | str | "figures" | 相对 run 输出目录的图像目录 |
| `sample_policy` | str | "valid_links_first" | UE 采样策略；可选 `valid_links_first`、`spatially_spread_valid_links`、`random`、`first` |
| `random_seed` | int | 42 | 采样随机种子 |
| `max_bs` | int | 5 | 自动图中最多绘制的 BS 数 |
| `sample_ue_count` | int | 3 | 自动图中随机采样的 UE 数 |
| `max_ue` | int | 5 | 自动图中最多绘制的 UE 数 |
| `dpi` | int | 140 | PNG 分辨率 |
| `format` | str | "png" | 第一版仅支持 PNG |
| `plots` | list[str] | 核心诊断集 | topology/link/CFR/waveform/AoA/NLoS/spectrum/NMSE/path 图；NR SRS multi-UE 数据可加 `multiuser_srs`，IQ 输出可加 `iq` |
| `radio_map_mode` | str | "interpolated" | `plots` 含 `radio_map` 时的 RSS radio map 输出；可选 `interpolated`、`samples`、`both` |
| `radio_map_grid_resolution_m` | float\|null | null | radio map 插值网格间隔；null 时从 UE 采样间距推断 |
| `radio_map_show_samples` | bool | false | 是否在插值 radio map 上叠加 UE 样本点 |

`sample_policy` 含义：

- `valid_links_first`：先从任一选中 BS 有效的 UE 中随机采样，不足时从全体 UE 补齐。
- `spatially_spread_valid_links`：先过滤有效 UE，再按 UE 的 XY 坐标做远点采样，适合让示意图中的 UE 跨度更明显。
- `random`：从全体 UE 中随机采样。
- `first`：取前 N 个 UE，便于复现和调试。

绘图约定：

- `figures/index.json` 是可视化入口索引；普通采样诊断图写到 `figures/standard/`，
  multi-UE SRS 图写到 `figures/multiuser/`，RSS radio map 写到 `figures/heatmaps/`。
- 所有涉及子载波的热力图统一把 subcarrier 放在纵轴；CFR 折线图例外，使用 subcarrier 横轴，便于直接看频域曲线。
- Matplotlib 热力图显式使用 `interpolation="none"`，不做显示层插值或平滑。
- `path_samples` 只绘制当前采样选择中的第一个 UE-BS 链路，避免多个链路路径叠加后难以判断几何关系；如需对比多条链路，应分别指定 BS/UE 后多次可视化。
- `cfr_lines`、`cfr_heatmap`、`cfr_error` 都会输出幅度和相位两张图，文件名分别带
  `_magnitude` / `_phase` 后缀；其中 CFR error 的幅度图是估计幅度相对真值幅度的 dB 误差，相位图是 wrap 到 `[-pi, pi]` 的相位误差。
- `spatial_spectrum` 会按数据来源分开输出：
  `spatial_spectrum_aoa_heatmap_label.png`、`spatial_spectrum_truth.png`、
  `spatial_spectrum_cfr_est.png`、`spatial_spectrum_observation.png`。
  同时会额外输出对应的
  `*_polar.png`，每个 link 的 polar 图左右并排：左侧上半球半径为 zenith，
  右侧下半球半径为 `pi - zenith`，外圈都表示水平面。缺失的数据源会跳过，不会用其他谱混画。
- 空间谱矩形图和 polar 图都按“同一个 UE 内的选中 BS”做局部颜色尺度归一；
  polar 图不额外放 colorbar，避免多 link 图中互相遮挡。
- `radio_map` 从 `/observation/rssi_dbm` 读取每条 UE-BS 链路 RSS，把 UE 位置视作
  radio-map 采样点，每个 BS 输出一张图到 `figures/heatmaps/`，并用红色星标标记
  当前图对应的 BS 位置；shard 模式下会在 aggregate manifest 写完后按全量 shard
  聚合生成。默认只写插值图，`radio_map_mode: "both"` 会额外写不插值的采样点图。
  对于覆盖区域内某个 UE-BS 链路无有效 RSS 的位置，绘图层会按本次 radio map 的
  全局最小 RSS 渲染为最弱信号，避免 IDW 插值把无链路区域补成看似有覆盖；CSV 与
  统计仍保留原始 NaN/valid-mask 语义。
- `multiuser_srs` 只在 HDF5 存在 `/multiuser` group 时出图，面向 NR SRS shared
  observation：P0 图展示 resource ownership、shared RX grid 和 resource CFR；P1 图对比
  resource/allocated CFR 折线与幅度/相位热力图，并输出 per-frame error summary；P2 图用少量 BS 观测画 UE
  发射示意和 shared/separated Bartlett 空间谱。该图集用于检查多 UE 正交资源拆分和
  BS 侧混合观测，不会把插值得到的 allocated/full-band CFR 当作真实全频观测。
- `iq` 只在 HDF5 存在 `/iq` group 时出图。合作式 per-link IQ 输出
  `figures/iq/iq_link_frequency.png` 和 `iq_link_time.png`；非合作 shared time-domain
  IQ 输出 `iq_noncooperative_time.png` 和 active UE/BS 示意图
  `iq_noncooperative_targets.png`。

嵌入 pipeline 的可视化只做示意采样，不做逐链路全量出图。独立入口支持：

```bash
uv run python -m sionna_measurement_sim.app.cli visualize \
  --hdf5 outputs/run/results.h5 \
  --output-dir outputs/run/figures_manual \
  --mode selected \
  --bs-indices 0,1 \
  --ue-indices 10,20 \
  --plots cfr_lines,spatial_spectrum
```

需要在独立可视化入口使用空间分散采样时：

```bash
uv run python -m sionna_measurement_sim.app.cli visualize \
  --hdf5 outputs/run/results.h5 \
  --output-dir outputs/run/figures_spread \
  --mode sample \
  --sample-policy spatially_spread_valid_links \
  --sample-ue-count 3 \
  --max-bs 5
```

### `rt` — 射线追踪

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `max_depth` | int (>=0) | 1 | 最大交互深度 |
| `los` | bool | true | 直射路径 |
| `specular_reflection` | bool | true | 镜面反射 |
| `diffuse_reflection` | bool | false | 漫反射 |
| `refraction` | bool | false | 折射 |
| `diffraction` | bool | false | 绕射 |
| `synthetic_array` | bool | false | 合成阵列 |
| `normalize_cfr` | bool | false | 归一化 CFR |
| `normalize_delays` | bool | false | CIR 与 CFR 共用。默认保留绝对传播时延，true 以首径为零点 |

### `link` — 链路配置

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `duplex_mode` | str | "tdd" | 双工模式 |
| `phy_link_direction` | str | "uplink" | PHY 链路方向；`uplink` 为 UE→BS，`downlink` 为 BS→UE |

### `phy` — 物理层观测

#### 通用字段（custom OFDM、NR PUSCH 和 NR SRS 共享）

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | true | 是否启用 PHY 观测 |
| `standard` | str | "custom_ofdm" | `"custom_ofdm"` \| `"nr_pusch"` \| `"nr_srs"` |
| `snr_db` | float | 30.0 | 信噪比 dB |
| `tx_power_dbm` | float | 0.0 | UE 发射功率 dBm；在 SRS/PUSCH 中会按 `phy.power.reference_tx_power_dbm` 换算为 TX grid 幅度缩放 |

NR PUSCH 与 NR SRS 共享 `common_link.py` 的 clean channel → impairment/AWGN
链路。`phy.power.noise_mode="relative_snr"` 是默认口径：AWGN 方差按 clean
`rx_grid` 每条 link 的平均功率和 `snr_db` 反推，因此修改 `tx_power_dbm` 会让
`rssi_dbm` 与 `noise_power_dbm` 同步平移，SNR 基本不变。`"absolute_thermal"` 口径下
噪声由 kTB + noise figure 固定，`tx_power_dbm` 会改变 SNR。仅当 `phy.ebno_db`
非空时，PUSCH 使用 Sionna `ebnodb2no` 结果作为 receiver/noise override。
`/observation/cfo_hz`、`sfo_ppm`、`timing_offset_samples`、`phase_offset_rad`、
`agc_gain_db`、`clipping_flag` 均来自 common impairment chain。

#### `phy.power` — 通用 uplink power/RSSI 口径

`phy.power` 是协议无关层，SRS/PUSCH 都复用它。默认单位幅度 TX grid 对应
`reference_tx_power_dbm=0 dBm`，因此 `tx_power_dbm=23` 会把发射 grid 幅度乘以
约 `sqrt(200)=14.125`，RSSI 理论上上移约 23 dB。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `power.reference_tx_power_dbm` | float | 0.0 | 单位幅度 TX grid 对应的参考发射功率 |
| `power.apply_tx_power_to_grid` | bool | true | 是否把功率换算为 TX grid 幅度缩放；false 时只写 metadata |
| `power.noise_mode` | str | `"relative_snr"` | `"relative_snr"` 或 `"absolute_thermal"` |
| `power.thermal_noise.temperature_k` | float | 290.0 | absolute thermal 模式的温度 |
| `power.thermal_noise.noise_figure_db` | float | 7.0 | 接收机 noise figure |
| `power.thermal_noise.bandwidth_hz` | float\|null | null | null 时使用 active occupied bandwidth |
| `power.uplink_control.enabled` | bool | false | 是否启用通用 uplink control |
| `power.uplink_control.serving_rx_policy` | str | `"strongest_path"` | `"strongest_path"` 或 `"first_rx"` |
| `power.uplink_control.open_loop_enabled` | bool | true | 是否使用 `p0_dbm + alpha * path_loss` |
| `power.uplink_control.p0_dbm` | float | 0.0 | open-loop 基准功率 |
| `power.uplink_control.alpha` | float | 0.8 | pathloss compensation 系数 |
| `power.uplink_control.closed_loop_enabled` | bool | false | 是否叠加静态 closed-loop/TPC offset |
| `power.uplink_control.tpc_offset_db` | float | 0.0 | 静态 TPC offset |
| `power.uplink_control.accumulation_db` | float | 0.0 | 静态累积 offset |
| `power.uplink_control.min_tx_power_dbm/max_tx_power_dbm` | float | -40.0 / 23.0 | 发射功率裁剪范围 |

#### `phy.iq` — 合作式 per-link IQ 落盘

`phy.iq` 是协议无关的可选 IQ observation 层，读取已有 SRS/PUSCH waveform
产物后单独写 `/iq/link`，不参与 receiver、CFR 估计或 BER/NMSE 计算。它适合在正常
PHY 仿真里额外保存干净或受损后的频域/时域复数基带观测，用于后续信号模型训练。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `iq.enabled` | bool | false | 是否写 `/iq/link` |
| `iq.clean_output` | str\|null | null | clean IQ 选择器：`"time"`、`"frequency"`、`"both"` |
| `iq.save_frequency_observed` | bool | false | 写损伤/AWGN 后频域 IQ `/iq/link/frequency_observed` |
| `iq.save_time_observed` | bool | false | 从 observed 频域 grid 做 OFDM IFFT 后写 `/iq/link/time_observed` |
| `iq.cp_length` | int\|null | null | null 时使用 `phy.cp_length`；非 null 时在每个 OFDM symbol 前拼接 CP |

启用 `phy.iq.enabled=true` 时至少要设置 `iq.clean_output` 或打开一个 observed save flag。
`iq.clean_output` 只控制 clean payload；observed IQ 仍通过 `iq.save_*_observed`
显式开启。时域 IQ 的约定是
`ofdm_ifft_per_symbol_cp_appended_contiguous_symbols`：每个 OFDM symbol 逐个 IFFT，
可选拼接 CP，再按 symbol 顺序展平成 sample 轴。当前它是由频域 grid 合成的基带 IQ，
不是包含模拟前端连续采样、异步采样时钟或 RF passband 的原始 ADC 波形。

#### custom OFDM 字段

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `fft_size` | int (>=2) | 64 | FFT 大小 |
| `cp_length` | int | 0 | 循环前缀长度 |
| `num_ofdm_symbols` | int | 1 | OFDM 符号数 |

#### NR PUSCH 字段

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `mimo_mode` | str | "su_mimo" | MIMO 模式：`"su_mimo"` \| `"mu_mimo"` |
| `channel_backend` | str | "apply_ofdm" | 信道后端：`"apply_ofdm"` \| `"cir_dataset_ofdm"` |
| `perfect_csi` | bool | false | 完美 CSI（true=接收机使用 clean channel 返回的 oracle CSI；false=PUSCHReceiver 内部 DMRS LS 估计） |
| `ebno_db` | float\|null | null | Eb/N0 dB；非 null 时优先于 snr_db |
| `num_prb` | int | 16 | PRB 数量 |
| `num_layers` | int | 1 | 每 UE 空间流数 |
| `num_antenna_ports` | int | 4 | 每 UE 天线端口数 (1/2/4) |
| `mcs_index` | int | 14 | MCS 索引 (0-28) |
| `mcs_table` | int | 1 | MCS 表 (0=256QAM, 1=64QAM) |
| `subcarrier_spacing_khz` | int | 30 | 子载波间隔 kHz (15/30/60) |
| `num_ofdm_symbols` | int | 14 | 每时隙 OFDM 符号数 |
| `pusch_dmrs_config_type` | int | 1 | DMRS 配置类型 (1/2) |
| `pusch_dmrs_length` | int | 1 | DMRS 长度 (1/2) |
| `pusch_dmrs_additional_position` | int | 1 | 附加 DMRS 位置 (0-3) |
| `pusch_num_cdm_groups_without_data` | int | 2 | CDM 组数 (1/2/3) |
| `mimo_detector` | str | "lmmse" | MIMO 检测器：`"lmmse"` \| `"kbest"` |
| `channel_estimator` | str | "pusch_ls" | 信道估计：`"pusch_ls"` \| `"perfect"` |
| `receiver_failure_policy` | str | "fail_fast" | 失败策略：`"fail_fast"` \| `"mark_invalid"` |
| `su_mimo_link_batch_size` | int | 1 | SU-MIMO 独立 link batching 大小；NR PUSCH 模板和性能模板设为 64 |

#### NR SRS subset 字段

`standard: "nr_srs"` 复用 `subcarrier_spacing_khz`、`num_prb`、`tx_power_dbm`、
`receiver_failure_policy` 等通用/NR-family 字段，并通过 `phy.srs` 控制 SRS resource。
当前实现是 standards-shaped v2 subset：完整 14-symbol slot 中只在 SRS symbols
填充 comb/BWP/hopping resource，支持 deterministic `nr_zc`、group/sequence
hopping、cyclic-shift port multiplexing、antenna switching 口径和简化 uplink power
scaling。receiver 从 flattened SRS RE 做 despread/LS，再插值到 full-band
`/observation/cfr_est`。它不产生 BER/BLER，只输出 NMSE、幅度/相位误差、
correlation、estimation success 和 SRS resource quality 指标。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `srs.slot_length_symbols` | int | 14 | 当前单 slot 的 OFDM symbol 数 |
| `srs.start_symbol` | int | 12 | SRS 起始 symbol |
| `srs.num_srs_symbols` | int | 2 | SRS 占用 symbol 数；`cyclic_shift_multiplexing="time"` 时需不小于 SRS port 数 |
| `srs.comb_size` | int | 2 | SRS comb size，支持 1/2/4 |
| `srs.comb_offset` | int | 0 | comb offset，需小于 comb size |
| `srs.bwp_start_prb` | int | 0 | SRS BWP 起始 PRB |
| `srs.bwp_num_prb` | int\|null | null | null 时使用 `phy.num_prb`，并按 carrier 子载波数裁剪 |
| `srs.trigger_mode` | str | "aperiodic" | `"aperiodic"` \| `"periodic"` \| `"semipersistent"` |
| `srs.periodicity_slots` | int | 1 | periodic/semipersistent 调度周期 |
| `srs.slot_offset` | int | 0 | 调度 slot offset |
| `srs.slot_number` | int | 0 | 当前单 slot 编号；若未被调度则 fail-fast |
| `srs.sequence_type` | str | "zc_like" | `"zc_like"` \| `"nr_zc"`；`nr_zc` 用于 v2 low-PAPR/ZC-like sounding |
| `srs.sequence_id` | int | 0 | sequence seed/id |
| `srs.group_hopping` | str | "disabled" | `"disabled"` \| `"enabled"` |
| `srs.sequence_hopping` | str | "disabled" | `"disabled"` \| `"enabled"` |
| `srs.cyclic_shift_multiplexing` | str | "cyclic_shift" | `"cyclic_shift"` 同 symbol port 复用；`"time"` 为 time-symbol orthogonality fallback |
| `srs.cyclic_shift_indices` | list[int]\|null | null | null 时按 port 均匀分配 0..11；`cyclic_shift` 模式要求唯一 |
| `srs.hopping.enabled` | bool | false | 是否启用每 SRS symbol 的 frequency/bandwidth hopping |
| `srs.hopping.frequency_offsets_prb` | list[int] | [] | 空或长度等于 `num_srs_symbols`；每 symbol PRB offset |
| `srs.hopping.bandwidth_num_prb` | list[int] | [] | 空或长度等于 `num_srs_symbols`；每 symbol SRS PRB 数 |
| `srs.ports.num_srs_ports` | int\|null | null | null 时使用 UE TX 天线数 |
| `srs.ports.mapping` | str | "one_to_one" | `"one_to_one"` \| `"antenna_switching"` |
| `srs.ports.port_tx_ant_map` | list[list[int]]\|null | null | `antenna_switching` 时为 `[srs_port,srs_symbol]`，`-1` 表示该 symbol 不发 |
| `srs.ports.usage` | str | "non_codebook" | `"codebook"` \| `"non_codebook"` metadata |
| `srs.power_control.*` | legacy adapter | disabled | 兼容旧 SRS YAML；实现上会映射到通用 `phy.power.uplink_control`，新配置优先使用 `phy.power` |
| `srs.multiuser.enabled` | bool | false | 是否额外生成 multi-UE SRS shared observation |
| `srs.multiuser.active_ue_count` | int | 2 | 每个 sequential frame 同时激活的 UE 数；最后一帧不足时 padding |
| `srs.multiuser.resource_strategy` | str | `"comb_offset"` | `"comb_offset"` 或 `"prb_split"`；当前只支持完全正交资源 |
| `srs.multiuser.frame_policy` | str | `"sequential"` | 当前仅支持按 UE 顺序分 frame |

当前仍不能称为完整 3GPP NR SRS；v2 是 standards-shaped subset，尚未做 38.211/38.213
reference 对齐、真实闭环功控或认证级一致性测试。

`srs.multiuser` 当前是研究型观测模式，不替代普通 `/observation/cfr_est`。它假设静态
channel snapshot、理想 OFDM 正交性和无额外 UE 间非正交干扰；不新增 per-UE CFO/timing
差异，也暂不与 SRS hopping 组合。`comb_offset` 要求 `active_ue_count <= comb_size`，
每个 UE 占用同一 BWP 的不同 comb；`prb_split` 会把当前 SRS BWP 按 UE 数切成不重叠
PRB 段。输出写 `/multiuser/rx_grid_shared`、resource/allocated CFR 和资源 mask；
实际 SRS RE 上的 `cfr_est_resource` 是最权威观测，`comb_offset` 场景的未观测子载波
若被补全，只能视作插值派生。

### `noncooperative` — 非合作 shared time-domain IQ

`noncooperative` 是独立于 SRS/PUSCH receiver 的非合作观测模式。第一版只支持
`signal_standard: "nr_srs"`，会强制生成或复用 NR SRS multi-UE shared source，然后只把
BS 侧 shared time-domain IQ 和 active UE 标签写入 `/iq/noncooperative`。它不导出每个
UE 的独立 CFR，也不假设接收端已经知道每个目标的身份；适合做“有限 BS 观测下的多目标
检测/定位”数据入口。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否写 `/iq/noncooperative` |
| `signal_standard` | str | `"nr_srs"` | 当前仅支持 NR SRS shared waveform |
| `active_tx_count` | int | 2 | 每个 frame 同时激活的 UE 数 |
| `frame_policy` | str | `"sequential"` | 当前仅支持按 UE 顺序分 frame |
| `resource_strategy` | str | `"comb_offset"` | `"comb_offset"` 或 `"prb_split"`，与 `phy.srs.multiuser` 一致 |
| `save_time_clean` | bool | true | 写损伤/AWGN 前 shared time IQ |
| `save_time_observed` | bool | true | 写损伤/AWGN 后 shared time IQ |
| `cp_length` | int\|null | null | null 时使用 `phy.cp_length` |

`noncooperative.enabled=true` 要求 `phy.enabled=true` 且 `phy.standard="nr_srs"`。当前
非合作 v1 仍是 OFDM 正交资源上的 shared observation：多个 UE 会在 BS 侧先线性叠加，
再统一经过 common impairment/AWGN；尚未建模 per-UE 独立 CFO/timing/asynchrony、
随机接入碰撞恢复、连续时间 ADC 流或协议级身份发现。这些应作为后续非合作增强 TODO。

> **MIMO 配置提示：**
> - 4x4 SU-MIMO: `mimo_mode="su_mimo"`, `num_layers=4`, `num_antenna_ports=4`
> - 4x4 SU-MIMO perfect CSI: 加 `perfect_csi=true`, `channel_estimator="perfect"`
> - 4x4 estimated CSI: `perfect_csi=false`, `num_layers=4`, `num_antenna_ports=4` (必须等秩)
> - MU-MIMO: `mimo_mode="mu_mimo"`, 且 `max_ue > 1` (多 UE)
> - uplink 下天线数需匹配：`num_antenna_ports` 应等于 `ue_array.num_rows * ue_array.num_cols`

### `impairments` — 损伤模型

每个子项均有 `enabled` 开关。`enabled: false` 时不施加该损伤。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `awgn.enabled` | bool | true | AWGN 噪声 |
| `cfo.enabled` | bool | true | CFO 开关 |
| `cfo.cfo_hz` | float\|null | 100.0 | 载波频偏 Hz |
| `sfo.enabled` | bool | true | SFO 开关 |
| `sfo.sfo_ppm` | float\|null | 5.0 | 采样频偏 ppm |
| `phase_noise.enabled` | bool | true | 相位偏移开关 |
| `phase_noise.phase_offset_rad` | float\|null | 0.5 | 相位偏移 rad |
| `timing_offset.enabled` | bool | true | 定时偏移开关 |
| `timing_offset.timing_offset_samples` | float\|null | 2.0 | 定时偏移（采样点） |
| `agc_adc.enabled` | bool | true | AGC/ADC 开关 |
| `agc_adc.agc_gain_db` | float | 0.0 | AGC 增益 dB |
| `agc_adc.clipping_threshold` | float\|null | 3.0 | ADC 削波阈值 |
| `impairment_seed` | int | 142 | 损伤随机种子 |

### `ranging` — 波形级 ToA/range 观测

`ranging` 是独立于 SRS/PUSCH 的 observation 后处理模块。开启后必须同时启用
`phy.enabled=true`，并从 `/observation/cfr_est` 估计 ToA/one-way range；它不会改写
`/derived` truth 字段。YAML 侧配置由 `config/schema.py` 校验，运行时算法配置通过
`config/mappers.py::to_domain_ranging_config()` 转成 `ranging/config.py` dataclass，
保持算法包不依赖 Pydantic。

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | false | 是否写 `/ranging` group |
| `source` | str | `"cfr_est"` | v1 仅支持从 `/observation/cfr_est` 估计 |
| `estimators` | list[str] | `["pdp_peak", "phase_slope"]` | 启用的 estimator |
| `default_estimator` | str | `"pdp_peak"` | 下游默认读取的 estimator 名称 |
| `write_rtt_equivalent` | bool | true | 是否写 `rtt_equiv_s = 2 * toa_est_s`；它不是协议 RTT |
| `pdp_peak.oversampling_factor` | int | 8 | IFFT PDP zero-padding 倍数 |
| `pdp_peak.window` | str | `"hann"` | PDP 窗函数；可选 `hann`、`rect` |
| `pdp_peak.peak_policy` | str | `"earliest_above_relative_threshold"` | 选择最早可检测峰 |
| `pdp_peak.relative_threshold_db` | float | -12.0 | 相对最强峰的首径检测阈值 |
| `pdp_peak.min_peak_snr_db` | float | 6.0 | 峰值相对噪底的最小检测 SNR |
| `pdp_peak.interpolation` | str | `"parabolic_log_power"` | 峰值亚 bin 插值 |
| `pdp_peak.max_delay_s` | float\|null | null | 可选最大搜索 delay |
| `phase_slope.unwrap` | bool | true | phase vs frequency 是否 unwrap |
| `phase_slope.aggregate` | str | `"power_weighted_median"` | 多天线 pair 聚合方式 |
| `phase_slope.min_mean_power` | float | 1.0e-12 | pair 级最小平均功率 |

### `receiver` — 接收机

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `estimator_type` | str | "ls" | HDF5 `/receiver/estimator_type` |
| `channel_estimator` | str | "pusch_ls" | 信道估计器类型 |
| `mimo_detector` | str | "lmmse" | MIMO 检测器 |
| `sync_method` | str | "ideal" | 同步方法 |
| `interpolation_method` | str | "none" | 插值方法 |
| `failure_policy` | str | "mark_invalid" | 失败策略 |
| `calibration_profile_id` | str | "synthetic_default" | 校准 profile ID |

### `motion` — 运动与多普勒

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | true | 是否启用运动 |
| `mobility_mode` | str | "static" | `"static"` \| `"doppler_synthetic"` |
| `num_time_steps` | int (>=1) | 3 | 时间快照数 |
| `sampling_frequency_hz` | float | 100.0 | 多普勒采样频率 Hz |
| `bs_velocity_mps` | [float×3] | [0,0,0] | BS 速度 m/s |
| `ue_velocity_mps` | [float×3] | [0,0,0] | UE 速度 m/s |

### `calibration` — 校准

| 字段 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `enabled` | bool | true | 是否写 `/calibration` group |
| `profile_id` | str | "synthetic_default" | 校准 profile ID |

## MIMO Backend 支持矩阵

| mimo_mode | channel_backend | 状态 |
|-----------|----------------|------|
| `su_mimo` | `apply_ofdm` | 稳定支持 |
| `su_mimo` | `cir_dataset_ofdm` | 支持（per-link，shared delay median） |
| `mu_mimo` | `apply_ofdm` | 支持 |
| `mu_mimo` | `cir_dataset_ofdm` | 不支持（入口拒绝，提示改用 apply_ofdm） |

## MIMO 场景配置速查

### 4x4 SU-MIMO NR PUSCH (perfect CSI)

```yaml
input:
  max_bs: 1
  max_ue: 1
antenna:
  bs_array: { num_rows: 2, num_cols: 2, polarization: "V" }
  ue_array: { num_rows: 2, num_cols: 2, polarization: "V" }
phy:
  standard: "nr_pusch"
  mimo_mode: "su_mimo"
  channel_backend: "apply_ofdm"
  perfect_csi: true
  num_prb: 4
  num_layers: 4
  num_antenna_ports: 4
  channel_estimator: "perfect"
  receiver_failure_policy: "fail_fast"
link:
  phy_link_direction: "uplink"
```

### 4x4 SU-MIMO NR PUSCH (estimated CSI)

```yaml
phy:
  standard: "nr_pusch"
  perfect_csi: false
  num_layers: 4            # must equal num_antenna_ports for estimated CSI
  num_antenna_ports: 4
  channel_estimator: "pusch_ls"
```

### 2-UE MU-MIMO NR PUSCH

```yaml
input:
  max_bs: 1          # 1 BS
  max_ue: 2          # 2 UEs
phy:
  standard: "nr_pusch"
  mimo_mode: "mu_mimo"
  num_layers: 1
  num_antenna_ports: 2    # 2 antennas per UE
```

### 1x2 UE NR SRS subset sounding

```yaml
array:
  spectrum:
    enabled: true
    sources: ["truth_cfr", "cfr_est"]
antenna:
  bs_array: { num_rows: 4, num_cols: 4 }  # BS receiver array in uplink
  ue_array: { num_rows: 1, num_cols: 2 }  # UE sounding antennas
phy:
  standard: "nr_srs"
  subcarrier_spacing_khz: 30
  num_ofdm_symbols: 2
  channel_estimator: "srs_ls"
```
