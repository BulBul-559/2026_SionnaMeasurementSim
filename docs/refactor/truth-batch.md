# 整场景真值批处理与恢复

[总索引](README.md) · [03 完整性](03-integrity.md) · [10 数据集 QA](10-dataset-qa.md) · [协调器](../../sionna_measurement_sim/app/truth_batch.py) · [CPU 测试](../../tests/unit/test_truth_batch.py)

`truth_batch` 默认顺序运行 A 阶段。传入 `--workers N` 可启用[整场景并行](truth-pool.md)，并行 CUDA 需要 Scheduler 租约。一个场景对应一份独立的 `TruthSpec` 和一个不可覆盖的真值目录 T。计划中包含多个场景时，先完成的 T 可独立保留。只有所有场景都通过复核，才会出现本次 QA 计划。一个场景内部失败时，下次从该场景开头重算。单场景需要分片恢复时，使用[按 UE 恢复](truth-shards.md)。A 批处理到真值发布为止，观测和评价各自独立运行。

## 输入与操作

从仓库根目录运行。输入为 JSON 对象，`scenes` 数组中每一项有 `scene_id`、`split` 和内嵌的 `spec`。`scene_id` 在整个批次内唯一，与 `spec.input.scene_id` 完全相同。不同场景可选择不同产品和设备数量。QA 要求同一批次的物理频轴、时间轴、方向和收发阵列规格一致。

以下 CPU 示例从仓库测试配方构造两项。两项共享测试素材，均放在 train。生产计划中的场景应填写各自的 XML、标签和真实划分。相对文件路径从执行命令的工作目录解析。

```bash
run=$(mktemp -d)
.venv/bin/python - "$run/jobs.json" <<'PY'
import json, sys, yaml
from pathlib import Path

scenes = []
for sid, count in (("room-a", 1), ("room-b", 2)):
    spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
    spec["input"].update(scene_id=sid, max_ue=count)
    scenes.append({"scene_id": sid, "split": "train", "spec": spec})
Path(sys.argv[1]).write_text(json.dumps({"scenes": scenes}))
PY
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m sionna_measurement_sim.app.truth_batch \
  --plan "$run/jobs.json" --work-dir "$run/A" --device cpu
```

最后一行 JSON 中的 `plan` 为本次完成清单的绝对路径，`sha256` 为文件摘要。将该路径交给 `python -m sionna_measurement_sim.postprocess.stage_qa --plan ... --output-dir ...`，QA 报告需使用新的输出目录。Python 入口为 `run_truth_batch(plan_path, work_dir, *, device="cpu", gpu_ids=(), workers=1) -> Path`。GPU 任务沿用 [04 资源管理](04-gpu.md)，通过 `--device cuda` 和可选的 `--gpu-ids 0 1` 限制候选卡。

## 恢复语义

1. 整个工作目录使用 Linux 非阻塞 `flock`。同目录已有协调者时立即报错。进程退出会释放锁，残留的锁文件可以保留。文件系统需支持该锁和同盘原子改名。
2. 在求解前冻结计划、标签、XML 及其静态引用、规范化配方和真值生产代码与依赖指纹。解析实际选出的 TX/RX 全局 ID。拒绝空计划、重复场景、场景身份冲突，以及相同源资产摘要跨 split 出现。
3. 每项的物理身份决定 `scenes/<身份>/`。已有版本的目录名固定清单 SHA。逐个用 `open_truth` 验证清单、H5 摘要及契约，再比对输入、生产者、计算后端、真实轴和全部有序端点及位置。存在不同的有效清单摘要时报错，唯一有效版本可复用。损坏或缺失时在同盘独立尝试目录求解，验证后改名为 `t-<清单摘要>-<唯一后缀>`。中断的隐藏目录不参与选择。权限错误和持续文件锁冲突向调用者报错。
4. 首次失败即停止。重跑原命令并保持同一 `--work-dir`，已验证的 T 无需重新求解。未完成批次保留 `pending-scenes.json`，允许重排整景，拒绝改变任一求解组、种子、输入、分割和后端，详见[固定分组](ue-groups.md)。成功发布后清除该临时标记。此后启动新版本时，改种子或场景资源只影响对应条目，改生产代码或依赖会改变全部相关条目的身份。改 split 可复用物理真值，仍需重新检查跨组复制。旧版和损坏文件均保留。
5. 批次结束时再次检查每个 T、跨场景轴、所有输入和生产指纹。按输入顺序固定相对路径、场景、split、清单摘要和预期链路数，在 `plans/<版本>/plan.json` 原子发布。内容完全相同且未损坏的计划可以复用。任务失败不生成新的计划，旧计划仍在原处，因此消费端应使用本次成功命令返回的路径。整个工作目录一起移动可保留 QA 的相对引用。

校验会重复读取输入和真值文件。这里选择完整性优先，尚未基于生产规模测量恢复 I/O 成本。共享文件系统的跨主机锁语义与掉电持久性应由部署环境另行验证。
