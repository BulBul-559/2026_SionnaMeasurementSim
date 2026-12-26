# B 观测任务的帧块恢复

[运行示例](stages.md) · [分批读取](frame-blocks.md) · [连续 IQ 状态](iq-checkpoint.md) · [发布规则](03-integrity.md)

`observe` 可以额外指定 `--work-dir`，将已经算完的独立接收帧保存在单机工作目录。适用于从已发布 T 直接计算，或从干净 O 重放。默认不创建检查点。输入、工作目录与最终输出使用互不嵌套的独立路径。

```bash
.venv/bin/sionna-measurement-sim observe \
    --config config/stages/srs-20.yaml --truth "$root/T" \
    --block-frames 64 --work-dir "$root/work-srs-20" --output-dir "$root/O-20"
```

中断后用原命令继续。正式 O 尚未发布时，已校验成功的帧块直接读回。损坏的尝试保留在原处，只补算受影响的完整块。如果 O 已存在，拒绝覆盖。此前发布的 T、O 与其他试验相互独立。

## 复用条件

1. [检查点](../../sionna_measurement_sim/io/observation_checkpoint.py)按父 T 清单摘要、可选重放 O 清单摘要、完整观测配方、生产代码与依赖、总帧数、块大小计算目录名。改变分批大小使用新工作计划，最终 O 的物理身份不包含工作路径或批大小。
2. 每块将公开测量字段保存为普通数值或字符串 NPZ，禁止对象数组与 pickle。块内的帧、成员、时刻、链路和试验索引须与当前计划一致。收据绑定范围、计划摘要、配方和负载 SHA-256。临时目录改名发布，半写目录不参与恢复。两个已验证的候选结果不一致时拒绝选择。
3. [写入器](../../sionna_measurement_sim/io/observation_stream.py)按原顺序组装完整 O，复验计划、代码、父 T 和重放 O。缺帧、乱序、重复或上游变化都会阻止最终发布。工作目录使用单机非阻塞文件锁，不能同时启动两个写入者。

## 使用边界

- 只有彼此独立的完整接收帧可以这样复用。联合接收成员属于同一帧。若同一波形在连续样点间中断，另见[流状态检查点](iq-checkpoint.md)，两种机制不互换。
- 私有检查点包含复数观测和可选 IQ，需同时为工作目录和正式结果预留空间。重试仍需检查父文件和索引，IQ 还可能预扫时延范围。没有验证跨主机共享锁或掉电持久性。
- [测试](../../tests/integration/test_observation_checkpoint.py)覆盖 SRS、联合 SRS、Wi-Fi IQ、隔离进程中的单用户与联合 PUSCH、干净重放、模拟中断和损坏补算、试验或分块变更、锁冲突与末次复核失败。恢复与连续计算逐数据集比较，含状态、资源、估计和保存的信号。
