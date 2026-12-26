# B 多场景观测批处理、恢复和索引

[总索引](README.md) · [A 真值批次](truth-batch.md) · [帧块恢复](observation-checkpoint.md) · [父子映射](stage-alignment.md) · [独立 O 报告](observation-qa.md) · [训练索引](training-view.md)

[协调器](../../sionna_measurement_sim/app/observation_batch.py)以 A 的完成计划为输入，在 CPU 上串行执行每个场景的每份观测配方。按 A 的场景顺序和配方列表顺序生成条目。两景各跑 10 dB 和 20 dB，应得到四项。漏掉任意一项就不能发布批次索引。单项 O 已有的估计失败或译码失败记录照常保留，统计时与任务缺失分开。

## 运行

先保存 A 成功命令返回的 `plan` 和 `sha256` 为环境变量 `PLAN`、`PLAN_SHA256`。在仓库根目录执行。示例适用于 [A 的双场景示例](truth-batch.md)，各景都有覆盖 4 PRB 的上行信道。

```bash
run=$(mktemp -d)
cat > "$run/recipes.json" <<'JSON'
{
  "recipes": [
    {"spec": {"protocol": "nr_srs", "spacing_hz": 30000, "num_prb": 4,
              "trial_id": 0, "impairments": [{"kind": "awgn", "snr_db": 10}]}},
    {"spec": {"protocol": "nr_srs", "spacing_hz": 30000, "num_prb": 4,
              "trial_id": 0, "impairments": [{"kind": "awgn", "snr_db": 20}]}}
  ]
}
JSON
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m sionna_measurement_sim.app.observation_batch \
  --plan "$PLAN" --plan-sha256 "$PLAN_SHA256" --recipes "$run/recipes.json" \
  --work-dir "$run/B" --block-frames 64
```

命令返回 `index` 绝对路径和索引文件的 `sha256`。两者须一起保存在下游任务配置中。恢复时沿用原 `run`、计划摘要和工作目录，重新执行最后一条命令。Python 入口为 `run_observation_batch(plan, recipes, work_dir, *, plan_sha256, block_frames=64)`，返回 `(Path, str)`。

### 配方和选取范围

- 一项 `spec` 对应一次直接观测，使用[观测配置](../../sionna_measurement_sim/config/stages.py)并在其中指定 `trial_id`。多次试验分别列出。当前批处理不接收干净重放输入。联合接收按全局 UE 编号规范化组和成员顺序。
- `recipe_id` 对完整生效配置和可选的 `selected_observation_ids` 求摘要。重复配方会被拒绝。同一条件改试验号、选取内容或顺序会产生独立身份。同一列表应用到每一景，每景按各自的原始计划编号解释。
- 需要[显式裁剪](stage-alignment.md)时，在配方条目中与 `spec` 并列添加 `"selected_observation_ids": [1, 0]`。先生成或复用该条件的完整 O，再按帧分块导出所选记录。联合成员、IQ、状态和估计同时重排。完整结果和块缓存占用额外磁盘，裁剪不节省首遍仿真成本。未请求的完整 O 不列入批次索引。

## 失败与恢复

1. 使用独立工作目录，避免嵌套在 T 中或包含 T。同目录仅允许一个协调者，Linux 非阻塞文件锁在进程退出后释放。需要同一文件系统内的原子改名。
2. 按外部 SHA-256 核对 A 计划，逐景复验 T 的清单、文件、场景和预期链路数。拒绝重复场景和重复 T。跨 split 时要求有源资产摘要，禁止相同源资产集合跨 split 复用。检查范围限本次计划。
3. `observations/` 按父清单摘要、配方、观测生产版本和协调器源码摘要隔离工作。已有 O 必须通过目录中冻结的清单摘要、配方、版本及父子映射复验。缺失或损坏的版本保留原状，另起尝试。相互冲突的有效版本会阻止续跑。完整 O 生成中断可复用已验证帧块，改变块大小会另建块缓存，仍可复用已完成的 O。
4. 首个错误停止本次运行。已通过的单项留在工作目录，失败不回滚 A 或其他 O。所有项通过后，在临时目录写入 `index.json`，再次核验完整矩阵和输入版本，再发布到 `indexes/<摘要>-<唯一后缀>/`。已有索引损坏时另发新版。下游只使用成功命令返回的路径和摘要。

## 下游读取

```python
from pathlib import Path
from sionna_measurement_sim.app.observation_batch import open_observation_batch

batch = open_observation_batch(Path(index), pin)
for item in batch.entries:
    print(item.scene_id, item.split, item.recipe_id, item.trial_id, item.obs.directory)
```

`index` 和 `pin` 对应命令返回的两个值。[只读入口](../../sionna_measurement_sim/app/observation_batch.py)从冻结的配方和 A 计划重新展开预期矩阵，校验全部 T、O、行序和关联，不依赖原配方文件、当前生产版本或 RT。迁移时需保持 A 计划、T、O 和索引间的相对位置。索引格式为 `sionna_observation_batch_v1`。返回值含 `plan`、`plan_sha256` 和 `entries`。每项另含 `spec`、`selected_observation_ids`、`truth` 与 `obs` 两个已验证引用。

[批量评价示例](evaluation-batch.md)中的[评价入口](../../sionna_measurement_sim/app/evaluation_batch.py)和[训练索引](../../sionna_measurement_sim/app/training_index.py)均可传入 `--batch` 和 `--batch-pin`。训练时用 `--recipe-id` 选取完整配方列。单独的 O 质量报告只验证给出的观测，不能替代跨场景批次校验。

[合成测试](../../tests/unit/test_observation_batch.py)覆盖中断、错误缓存、重试、并发冲突、跨 split、重排裁剪、搬移、索引篡改和写入失败。[下游对照](../../tests/unit/test_evaluation_batch.py)检查配对汇总与按整列建立训练索引。
