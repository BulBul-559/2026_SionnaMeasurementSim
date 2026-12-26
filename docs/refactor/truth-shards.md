# 单场景按 UE 恢复真值

[总索引](README.md) · [整场景恢复](truth-batch.md) · [独立入口](stages.md) · [协调器](../../sionna_measurement_sim/app/truth_shards.py) · [流式拼接](../../sionna_measurement_sim/io/stage_shards.py) · [CPU 回归](../../tests/integration/test_truth_shards.py)

## 一份配置，多个检查点，一份 T

适用于单场景 UE 多、每次求解成本高的真值任务。A 按固定的 UE 组合顺序求解，每片保留所有 BS。B 和 C 只需要最终 T。以下是仓库内两用户的 CPU 示例。

```bash
export CUDA_VISIBLE_DEVICES=""
root=$(mktemp -d)
.venv/bin/python -m sionna_measurement_sim.app.truth_shards \
  --config config/stages/truth.yaml --ue-per-shard 1 \
  --work-dir "$root/checkpoints" --output-dir "$root/T"
.venv/bin/sionna-measurement-sim observe --config config/stages/srs-joint.yaml \
  --truth "$root/T" --output-dir "$root/O"
```

- 运行中断后，保留同一工作目录并重新执行第一条 Python 命令。已有分组计划时可省略 `--ue-per-shard`，程序会恢复原组。首次运行必须指定宽度。已发布的 T 拒绝覆盖，工作目录与 T 不可相互嵌套。检查点损坏时只重算受影响的片，旧副本保留。存在多个摘要不同且均有效的候选时停止，避免任意选择。
- 省略 `ue_indices` 时选标签文件中前 `input.max_ue` 个可用 UE。可传入严格递增的全局零基索引，例如 `ue_indices: [0, 2]` 要求 `max_ue` 至少为 3，且标签文件有对应两行。分片不裁剪标签文件，不重新编号。
- 数据按 TX 为外层、RX 为内层还原。上行可以顺次拼接，下行需要将每片的各 BS 分开写入相应区间。下行只允许固定 BS 指向，防止分片改变自动指向目标。
- 同盘临时目录完成全部写入与校验后才改名发布。检查点与整场景入口共用本机工作锁。分片身份包含规范化物理配置、全局索引、输入摘要、代码、依赖和 CPU/CUDA 后端。拼接前逐片复核全部端点、位置、轴与文件摘要。复制结束再核对配方、输入、生产代码和每个检查点的清单与 H5 摘要。

## 数值边界

`recipe.sharding` 固定分组顺序、每次求解使用的种子、分片真值 ID 与清单摘要。改变求解分组会改变上行发射源数目和随机采样次序。**即使使用相同种子，也不假定漫反射等随机求解与整场等价。** 若因显存不足改分组，需要认作新的求解方案。[固定组控制试验](ue-groups.md)显示，即使关闭漫反射，换组也可能改变频域复数响应。首次求解前发布 `solve-plan/plan-<摘要>.json`，重试校验名单、顺序和输入摘要，合并清单回写 `solve_plan_sha256`。改组要另建工作目录和输出版本。旧工作区已有检查点但缺少登记时，保留旧目录，不能从部分检查点推断其余分组。

合并同时支持 CFR、CIR、标签和路径表，逐字段分块复制。路径数和交互层数分别补齐，以有效掩码区分缺失径，零径信道可完整保留。文件不包含指向检查点的外部链接，发布后可独立复制。完整校验需要额外读取，工作目录与最终 T 都占用空间。上线前还需在生产数据上评估空间峰值、跨主机锁、吞吐和跨设备误差。

参考用例包括两 BS、三 UE、两个快照、两种方向和不等大片，最大深度零的直达场景逐字段与整场求解对照。另有非连续索引、一片完全无径、途中中断、损坏补算、多个有效清单冲突、拼接中更改输入和写入失败。`flock` 与同盘改名提供进程级恢复能力，未测试掉电持久性。
