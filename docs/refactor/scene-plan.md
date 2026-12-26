# EnvMIMO 按场景分层的冻结训练计划

[训练读取设计](12-training-io.md) · [版本引用](envmimo-reference.md) · [128 景读取](scene-io.md) · [单卡对照](vision-throughput.md) · [每轮重排](training-epochs.md) · [计划实现](../../sionna_measurement_sim/benchmark/scene_plan.py) · [合成测试](../../tests/unit/test_scene_plan.py)

用于控制不同读法看到的场景、样本、顺序及批次边界。计划只含可序列化的身份和选择记录。冻结时不读取 CFR 负载、图像或历史 PT，不生成缓存。此处定义的四 BS 组合服务于读取对照，不能替代多 BS 定位任务的监督与评估合同。

## 冻结和独立复算

调用方先通过 `io.envmimo_reference.verify_reference` 独立核验外部固定摘要。传入完整的 `inventory`，其中包含 train、val、test 三个分割。示例按 16 景、每景 32 条、每批 8 条生成计划。

```python
from sionna_measurement_sim.benchmark.scene_plan import freeze_plan, rank_batches, verify_plan

plan = freeze_plan(root, inventory, scene_count=16, rows_per_scene=32,
                   batch_size=8, seed=4115, grouped=True)
assert plan["inventory_sha256"] == summary["inventory_sha256"]
```

将版本摘要、计划 JSON 和 `plan_sha256` 一并记录在实验输出中。消费端用独立核验后的清单和事先保存的计划摘要执行 `verify_plan(root, inventory, plan, expected_sha256=pin)`。它重新选景、打开入选及尝试过的文件并复算全部字段。仅检查计划自身摘要无法防止有人同时替换内容和摘要。另按实际返回顺序核验复合键、UE/BS 和训练载荷，计划校验不覆盖张量内容。

- `inventory_sha256` 按场景名排序，复用版本页的规范 JSONL 摘要。顺序相异的完整清单产生相同结果。
- `batches[b][i]` 是场景名和 H5 局部行号。`global_ids`、`legacy_global_ids`、`ue_ids`、`bs_ids` 以同一位置索引。现行编号取 `global_start + local_link_index`，历史编号使用 `legacy_global_start`。禁止把过滤后的连续序号当作物理行号。
- `order_sha256` 用 `io.stage_store.digest` 对完整 `batches` 含批界求摘要。`plan_sha256` 同法覆盖除自己外全部字段。旧四景先导的取样和摘要算法保持不变。

## 选景与抽样

1. 按现行全局起点排序。要求编号从零连续，历史偏移只发生一次从 0 至 1920 的变化。预选训练景中 `m117_count` 达标者。`prefiltered` 按偏移区记录已知行数不足的景数。每次只打开一景，对照文件路径、大小、时间、场景名、设备角色、频率、CFR 形状与全部登记侧列的摘要。发生漂移立即终止。
2. 分界两侧各取最近的合格训练景。其余按场景中原始链路数的排名分三层，同数按场景名排。优先覆盖尚未出现的大小层，再平衡两侧和各层入选数。层内使用固定种子的 PCG64 打乱。大小层表示链路量，不能据此推断户型或面积。取样按景等额，不能代表全库按链路均匀取样。
3. 资格严格使用归档的 `valid_mask` 和 `csi_power_db >= -117`。单链路模式无放回。分组时每个场景内同一 UE 最多选一次，每次取四个不同 BS。一个 UE–BS 有多条候选时以首个有效物理行为代表。每景行数和批大小均须为四的倍数，按整组混洗，末批可短。不同场景独立派生随机流。
4. 四 BS 候选不足时，边界景沿同侧向外继续查找，普通景在原偏移区和大小层继续尝试。`skipped` 保留原场景、所在层、原因和数量。层内无可用候选时记录 `exhausted_strata` 后重新分配。选不满或任一侧没有合格边界景均终止，不重复采样填数。分组对照可能打开多于 `scene_count` 个训练景。

## 分发、填充与恢复

`rank_batches(plan, rank=r, world_size=w, cursor=last)` 每次返回一个完整的逻辑批，`last=None` 从头开始。每批大小是单个 rank 的请求量。分发槽位 `slot = step * w + r`，按槽位排序并排除填充即可复原原始顺序。大于等于原批数的槽位循环复用完整批，`padding=True`、`loss_mask` 全假。出现身份由计划摘要、槽位和批内位置唯一确定。`batch_index` 表示来源批号，允许在填充槽重复。

只有在训练已提交该步后，才把 `next_cursor` 与模型、优化器及随机状态一同持久化。预取完成不能推进恢复位置。恢复时计划、rank、总 rank 数、下一步位置和游标摘要必须一致。此接口只恢复样本顺序。真实多卡训练仍须确保各 rank 参与相同数量的同步，用有效行总数归一化并屏蔽填充损失。未支持掩码的训练器不可将填充直接计入训练。合成测试覆盖分发和恢复，未进行多卡实训。
