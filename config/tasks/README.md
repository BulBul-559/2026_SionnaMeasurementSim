# 仿真任务模板

从仓库根目录运行。这里的配置保留特定实验的场景、输出位置和设备选择，复用前先核对这些字段。
基本安装验证可从 [defaults](../defaults/) 下的 `measurement_mvp.yaml`、`nr_pusch_mvp.yaml`、
`cfr_truth_only.yaml` 或 `rt_labels_only.yaml` 开始，四者均引用仓库的 `tests/fixtures/scenes/test/`。

| 目标 | 配置 | 仿真范围 | 模板分片 |
|---|---|---|---|
| 测量型 SRS | [formal](nr_srs_64prb_formal.yaml) | 64 PRB 上行，含 PHY 和噪声 | 5 UE |
| 理想信道 | [CFR only](nr_srs_64prb_cfr_truth_only.yaml) | 关闭 PHY，仅 CFR 真值和必要元数据 | 20 UE |
| 测距真值试验 | [RTT GT pilot](nr_srs_64prb_cfr_truth_rtt_gt_pilot.yaml) | CFR、derived 和 link_labels，供离线分析 | 20 UE |
| 阵列对照 | [DICHASUS-like](nr_srs_64prb_dichasus_like_cfr_v1.yaml) | 3.438 GHz，32 阵元 BS，单天线 UE，逐设备朝向 | 20 UE |
| 成对 CIR/CFR | [4115sim](4115sim/README.md) | 7 组、每组 8 个场景与频率组合，半波偶极子 | 关闭 |

前四项在 100 MHz FR1 背景下使用 64 PRB，实际计算 768 个子载波，间隔 30 kHz，带宽 23.04 MHz。
DICHASUS-like 需要先准备派生 label，详见[配置审查](../../docs/proposals/dichasus_like_cfr_v1.md)和[全量验收](../../docs/performance/dichasus_like_cfr_v1_full_339_run_20261028.md)。

## 启动前

1. 核对 `input.scene_file`、`input.label_file`、`input.scene_id`。`formal` 中的 `front3d_tail20_succ17` 是历史示例，部署时按实际数据改写。修改 label 时确认设备位置与场景使用相同坐标系。
2. 检查 `runtime`、`output.sharding.gpu_ids` 和可用租约。硬件条件决定可用并发度，先运行小规模样例再扩大规模。
3. 确认 `output.profile`、`output.products`、`motion.num_time_steps` 和 `rt.normalize_delays`。静态任务通常使用一个快照。
4. 指定全新的输出目录，保留 `run_config.yaml`、manifest 和日志。不要覆盖历史结果。

可用下面的命令检查单份模板和输入路径，不会启动射线追踪。

```bash
uv run python - config/tasks/nr_srs_64prb_cfr_truth_only.yaml <<'PY'
import sys
from pathlib import Path
from sionna_measurement_sim.config.loader import load_config

cfg = load_config(sys.argv[1])
paths = [Path(cfg.input.scene_file), Path(cfg.input.label_file)]
for p in paths:
    print("OK" if p.is_file() else "MISSING", p)
sys.exit(int(any(not p.is_file() for p in paths)))
PY
```
