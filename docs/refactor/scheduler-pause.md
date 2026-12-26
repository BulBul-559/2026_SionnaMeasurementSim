# 真值任务在 Scheduler 中断后的恢复

[进度](progress.md) · [资源管理](04-gpu.md) · [原组规则](ue-groups.md) · [提交前故障](pool-probe.md) · [外部调度](../../scripts/check_scheduler_pool.py) · [场景进程](../../scripts/pool_interrupt.py) · [退出核验](../../scripts/pool_witness.py)

**第 27 轮通过。** 两个场景同时派发。直达景先提交，反射景进入求解调用时由 Scheduler 定向暂停。新任务复用同一工作目录，原直达景的目录与文件摘要不变，仅补算反射景。完整计划再运行一次，未派发求解。CPU 和双卡均为 2 → 1 → 0。

## 现场记录

2026-12-26，SERVER-39，1 BS、2 UE、48 个频点、2 个快照。两景共用小型测试几何，深度分别为 0 与 1。均为验证集。首个任务与恢复任务各自申请独占的两张空闲 RTX 4090，使用共享租约库。

| 阶段 | 任务进程 | 物理卡与进程内编号 | 显存采样 MiB | 现场核对 |
|---|---|---|---:|---|
| 暂停前，直达 | 1092815 | 0 → 0 | 830 | 已发布单景 T |
| 暂停前，反射 | 1092818 | 1 → 0 | 734 | 已绑定，在进入求解前取一个样本 |
| 新任务，反射 | 1093419 | 0 → 0 | 830 | 复用直达景，重算反射景 |
| 同一租约另测提交前失败 | 1093506、1093509 | 0 → 0、1 → 0 | 各 830 | 双进程均返回，拒绝第二次提交 |
| 提交失败后补算 | 1093621 | 0 → 0 | 830 | 第二套独立工作目录也按 2 → 1 → 0 派发 |

- 物理 0、1 的 UUID 分别为 `GPU-fb8cf56f-7221-dc29-4e0e-b8098e6c5db4` 和 `GPU-fe5f8768-9540-25dc-230d-8424235d10d3`。每个子进程的可见掩码仅含一个 UUID，Torch 为 `cuda:0`，Mitsuba 为 `cuda_ad_mono_polarized`。采样峰值为观测下界，不能用作生产显存上限。
- 租约 7855 与 7856 在运行期均为独占。两个 step 分别耗时约 5.57 秒和 16.09 秒。核对进程组时先后记录 7 和 18 个进程身份，包含启动器和辅助进程。任务结束后同组成员、原 PID 与启动时钟、已知 PID 的显存行、本任务租约和等待项都清零，工作锁可重新获取。
- 暂停事件为 `task_pause`，请求返回 0，本次生成的检查点凭据通过验证。真实进程退出码为 −15，step 为 `interrupted_resumable`，队列状态为 `paused_tasks`。此时无整批计划，保留 `pending-scenes.json` 和一份已提交 T。恢复后正好一个计划，登记文件消失。首次任务的运行器也返回 0，单看该值会误判。
- 反射工作进程在 `PathSolver` 调用边界登记进入和返回。只接受有进入标记且尚无返回标记的中断。能确认调用窗口与进程组被中断，无法判定 SIGTERM 到达时具体在执行哪条 GPU 指令。没有测试宿主机断电、驱动故障或多机锁。
- 强制终止跳过了 Python 临时目录回收。两个初次测试各留一个空的 `scenes/.attempt-*`。恢复只识别已核验的 `t-*`，不选择临时目录。不要按通配符删除正在写入或内容不明的尝试。

## 复核和重跑

证据目录在 `/data/sunmeiyuan/scheduler_home/standalone_runs/`。核对 `verified.json` 的 SHA-256 后，可在 `first/` 和 `resume/` 下对照 `active.json`、`released.json`、`drained.json`、`run/queue_status.json` 以及 step 记录。

| 任务目录 | 汇总文件 SHA-256 |
|---|---|
| `sionnasim_pool_f42fw3ka`，CPU | `e8cc00cda35e4d11321f684a61e1353ff276b11ce610577d6f692e729594d7f0` |
| `sionnasim_pool_bndrobdd`，双卡 | `867dad0bf6d2d27fe7828a75a64d83fa7280cbc0258a9be512a2bf18eb299597` |
| `sionnasim_pool_w41q6gdf`，第 29 轮显式预算后的 CPU 复核 | `e1d9ee32ded2651d1e881fa3f40d4ef771f8374618614131fb834cb5939e4fcd` |

第 29 轮加入显式预算和路径校验后再次运行双卡测试。任务目录为 `sionnasim_pool_qw7b9c42`，`verified.json` 摘要为 `ad05422bf73ecf364346d131a6ea6726d2249272efcab06dbcd4e2efc43a1733`。租约 7857、7858 分别执行约 5.37 秒和 16.14 秒。初始 PID 1128533、1128536 分别绑定物理 0、1，采样分别为 830 和 734 MiB。再次确认派发 2 → 1 → 0、单景摘要不变、完整计划唯一、进程和显存行消失、工作锁可获取，且租约和等待项均为零。新旧双卡物理数据对照见[采样预算](ue-groups.md)。

下方命令在仓库根目录启动独立 CPU 测试。需要双卡时改为 `--device cuda`，由脚本通过 Scheduler 申请，不能手工给子进程伪造租约。运行器对每个 step 设 260 秒上限，最多再等 5 秒。GPU 空闲检查要求至少 24,000 MiB 可用、利用率为零并保持 5 秒，最多等待 30 秒。只向脚本自己新建的首个任务发出暂停请求。

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 DRJIT_THREAD_COUNT=2
ionice -c 3 nice -n 15 .venv/bin/python -B -m scripts.check_scheduler_pool \
  --scheduler /home/sunmeiyuan/projects/BaselineAnalysis/BaselineArchives/BaselineScheduler \
  --home /data/sunmeiyuan/scheduler_home --device cpu
```

使用新的任务编号和队列目录恢复。恢复复用的是 A 的工作区和同一份场景请求。原队列中的可恢复 step 可能已经按成功返回，清除暂停标记本身不能证明执行过补算。[中断用例](../../tests/unit/test_scheduler_pool.py)和[租约用例](../../tests/unit/test_pool_witness.py)可离线运行。
