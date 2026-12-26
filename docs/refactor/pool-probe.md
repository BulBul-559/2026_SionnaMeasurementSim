# A 阶段双进程恢复探针

[并行机制](truth-pool.md) · [设备约定](04-gpu.md) · [探针](../../scripts/check_truth_pool.py) · [采样与退出校验](../../scripts/pool_probe.py) · [单元测试](../../tests/unit/test_pool_probe.py)

## 运行条件

在仓库根目录使用 Linux 主机、可读的 `/proc` 和全新的输出目录。探针使用随仓库提供的 1 个 BS、2 个 UE、48 个频点、2 个快照的小场景。输出目录中有正式的测试用 T 与恢复计划，勿指向已有实验。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B scripts/check_truth_pool.py --device cpu --output "$run/check-cpu"
```

以下命令仅供 Scheduler 已授予两张物理卡的 step 使用，保留继承的环境与掩码。脚本自身不申请或释放租约。

```bash
.venv/bin/python -B scripts/check_truth_pool.py --device cuda --output "$run/check-cuda"
```

必须由 Scheduler 显式传入 `BASELINE_ASSIGNED_GPU_COUNT=2` 和有序的 `BASELINE_ASSIGNED_GPU_INDICES`。复用设备层对别名、首卡和数量的校验。即使父掩码只露出两卡，原租约有三卡也会拒绝。物理编号可以不连续，建议在具备相应授权时覆盖非零逆序编号。

## 判据与读法

探针在第二个已求解场景进入提交前抛出异常。首轮须留下一个检查点且无完整计划，恢复只重算未提交的场景，第三轮复用相同计划路径和摘要。按提交调用实测 `submissions` 应为 `[2, 1, 0]`。首个完成场景不固定。末尾逐项打开 T 检查场景顺序、清单摘要及保留版本。

成功后才写 `verified.json`。首轮 `first` 要有两个不同的子进程，恢复轮 `resumed` 要有一个。两轮均按派发顺序核验物理卡、单 UUID 掩码、逻辑 0、Torch 设备及 Mitsuba 后端。恢复时只使用租约第一张卡。CPU 路径要求隐藏 CUDA，并使用 LLVM 后端。

- `probe.start_ticks` 为 Linux 进程启动时钟，配合 PID 降低进程号复用引起的误判。`rss_peak_kib` 为本进程截至返回时的 RSS 高水位，包含进程初始化。`solve_window_ns` 是单机单调时钟下含监测开销的窗口，不能证明 CUDA 内核同时执行。
- CUDA 进程每次查询后约等 0.5 秒再次查询，在返回前追加一次末次采样。按自身 PID 过滤计算进程表，只允许授权 UUID。初始化时尚未出现的行计入 `missing_samples`，末次仍无行、出现多卡、显存不可读或查询异常均失败。`process_memory_sample_peak_mib` 是 `positive_samples` 次正值采样中的最大值，单位为 MiB。它是观测下界，瞬时分配可能漏采。
- 单次查询超时 4 秒，求解退出时通知监测线程停止，最多等待 5 秒。两轮进程池关闭后均核对原进程身份已消失，CUDA 再查最多 3 次计算进程表。结果记录在 `first_exit` 和 `resume_exit`。探针不清理别人的进程。监测时间限制不覆盖求解本身，仍需配置任务超时。

## 该探针的取证边界

`scheduler_cancel_verified` 与 `scheduler_release_verified` 固定为假。进程内读到的环境不证明租约登记仍有效，提交时抛错也不能代表运行中强制取消。实际双卡验收还应在外部按任务、step、主机和起止时间核对租约登记与释放。另用隔离工作区在已有一景提交、另一景仍求解时由 Scheduler 取消，核实进程树、显存占用、锁与租约均退出，且没有发布完整计划。随后由新获授权的任务复用原 A 工作区，独立核对保留版本及补算范围。此探针要求新输出目录，重复运行探针不会完成这项外部恢复验收。

第 27 轮已在两张 RTX 4090 上运行本探针。由[独立调度脚本](scheduler-pause.md)另行验证现场中断、进程消失、工作锁和租约释放，避免探针自行证明其外部状态。
