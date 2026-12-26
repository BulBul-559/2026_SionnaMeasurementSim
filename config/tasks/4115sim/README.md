# 4115sim 成对 CIR 与 CFR 仿真

7 个配置目录，每个目录包含两种场景和四个载频的 8 种组合。`01–04` 为 `room02`（empty），
`05–08` 为 `room03`（obs）。每份配置设置 1 个 BS、36 个 UE、上行 SISO，双端使用垂直极化 `hw_dipole`。
场景、点位和历史结果独立存放，不随仓库分发。

| 相对目录 | BS / UE 高度（m） | 最大交互深度 | 漫反射 |
|---|---|---:|---|
| 本目录 | 1.20 / 0.20 | 4 | 关 |
| `swap_z/` | 0.20 / 1.20 | 4 | 关 |
| `z045/bs045_ue120/` | 0.45 / 1.20 | 4 | 关 |
| `z045/bs120_ue045/` | 1.20 / 0.45 | 4 | 关 |
| `bs130_ue055/01_base_d4/` | 1.30 / 0.55 | 4 | 关 |
| `bs130_ue055/02_diff_d4/` | 1.30 / 0.55 | 4 | 开 |
| `bs130_ue055/03_diff_d6/` | 1.30 / 0.55 | 6 | 开 |

高度由各自的 `stations.json` 指定。`obs` 是场景名，所有配方均关闭 PHY。
`output.profile=full` 只选择 `cfr_truth` 和 `cir_truth`。`rt.normalize_delays=false` 保留绝对传播时延，
`rt.normalize_cfr=false` 保留原始幅度。时延一致性修复见 `584a1cc`，方向图支持见 `85a0973`。

## 频率和文件布局

| 文件后缀 | 载频 | 间隔 | 仿真频点 | 历史整理后频点 |
|---|---:|---:|---:|---:|
| `35g` | 3.500 GHz | 30 kHz | 768 | 768 |
| `ch01` / `ch06` / `ch11` | 2.412 / 2.437 / 2.462 GHz | 78.125 kHz | 245 | 242 |

- `run-full` 将标准 `results.h5` 写到指定的输出目录。用 `/channel/truth/cir_valid` 排除填充路径。
- 历史实验在每个任务目录中另存了 `plan.json`、`raw/results.h5` 与整理后的 `channel.h5`。
  后者将有效 CIR 打包为 `cir/coefficients`、`cir/delays_s`、`cir/offsets`。三个 2.4 GHz 配置还移除 −1、0、+1 三个频点。
  以文件中的 `frequency/frequencies_hz` 对齐频轴。`run-full` 本身不生成这种整理文件。旧注释提到的 `pack_4115.py` 属于实验外部步骤，主仓库没有提供此脚本。
- 这些载频与子载波配置用于理想信道测量，不包含 Wi-Fi 编解码或接收机估计。

## 复核与重跑

配置测试不依赖外部数据。真实仿真需准备 `data/4115sim/` 中对应的 XML、场景资源和标签，确认运行设备后执行。
示例仅选一个 UE，用独立输出目录保护原始结果。

```bash
uv run pytest -q tests/unit/test_4115sim_configs.py tests/adapter/test_rt_cir_adapter.py
out=$(mktemp -d outputs/4115sim-check-XXXXXXXX) || exit 1
uv run python -m sionna_measurement_sim.app.cli \
  --config config/tasks/4115sim/01_empty_35g.yaml \
  run-full --max-ue 1 --output-dir "$out"
```

参见[时延复核记录](../../../docs/check/2026-12-26_cir_reference.md)和[输出契约](../../../docs/sys/07_config_and_h5_format.md)。
