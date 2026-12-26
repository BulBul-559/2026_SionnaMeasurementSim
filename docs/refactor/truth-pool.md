# A 阶段单机多场景并行

[整场景计划与恢复](truth-batch.md) · [完整性](03-integrity.md) · [设备管理](04-gpu.md) · [按 UE 分片](truth-shards.md) · [入口](../../sionna_measurement_sim/app/truth_batch.py) · [验收](../../tests/unit/test_truth_pool.py)

`truth_batch` 以整个场景为最小派发单元。默认 `--workers 1` 沿用原串行路径，`--workers N` 可并行处理多个场景。全批仍只返回一份可交给 QA 的计划。单场景内部的 UE 分片另走 `truth_shards`。

## 使用

先按[批处理示例](truth-batch.md)生成 `$run/jobs.json`。以下命令在仓库根目录执行，场景和标签路径继续相对当前工作目录解析。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m sionna_measurement_sim.app.truth_batch \
  --plan "$run/jobs.json" --work-dir "$run/A" --device cpu --workers 2
```

申请两张卡的 Scheduler 任务可将下列命令放入已获授权的 step。保留 Scheduler 传下来的掩码。无租约时不启动并行 CUDA 求解。

```bash
.venv/bin/python -B -m sionna_measurement_sim.app.truth_batch \
  --plan "$run/jobs.json" --work-dir "$run/A-cuda" --device cuda --workers 2
```

Python 入口为 `run_truth_batch(plan_path, work_dir, *, device="cpu", gpu_ids=(), workers=1) -> Path`。多进程使用 `spawn`，在可导入脚本的 `if __name__ == "__main__":` 下调用。CLI 的标准输出最后一行为含计划绝对路径及 SHA256 的 JSON。并行执行时，标准错误的 INFO 日志记录各新完成场景、进程 PID、物理卡号、UUID、CUDA 掩码、逻辑号和实际 Mitsuba 后端。日志独立于物理身份。

## 并发与故障边界

- `workers` 必须是正整数。CPU 并行在子进程隐藏 GPU，最多同时启动 `min(workers, 待算场景数)` 个进程。每个进程还可使用多个求解线程，按主机内存和 CPU 预算设置并发。
- 对并行 CUDA，设备计划一次性取 Scheduler 物理租约、父掩码和可选物理编号 `--gpu-ids` 的交集，保留租约顺序。要求交集至少有 N 张卡，即使部分场景命中缓存也先验证授权。例中若仅租到卡 5 和 2，而父掩码只允许 2，双进程请求会失败。`--device cuda:0` 只选父掩码中的一个逻辑设备，双卡应使用 `--device cuda`。
- 每张选中的卡使用一个固定进程，按 UUID 绑定，进程内只有逻辑 0。CPU 要求 Mitsuba 的 LLVM 后端，CUDA 要求 CUDA 后端。协调者校验回报的物理编号和 UUID。每个槽位最多一项在途，完成并复核后才补下一项。设备池退出后再清理暂存目录并释放工作区锁。租约的申请、等待期限、释放及作业时间上限由 Scheduler 控制。
- 单一协调者持有原工作区的非阻塞锁，先冻结计划、拒绝场景或划分冲突并检查所有可复用版本。worker 只向独占的隐藏尝试路径写入。每个成果通过清单、文件、轴和端点校验后，由协调者原子移动到原检查点位置。发现任务异常后停止派发并回收在途进程。已提交的场景可保留，未提交的尝试下次重算。强杀留下的隐藏路径不参与选择。
- 只在全部条目完成、按输入顺序重新校验且计划、资产和生产指纹仍一致时发布 QA 计划。原计划和损坏版本不会被覆盖。同版本切换并发度可双向复用串并行检查点。CPU 与 CUDA 分开计算身份。生产指纹包含 `app/truth_*.py`，升级协调器代码也会触发重新计算。

## 已验证范围

第 21 轮在拆分配置后重新执行[中断探针](../../scripts/check_truth_pool.py)。两个 CPU 进程首次分别运行直达和反射场景，保留已提交的直达结果，在提交反射结果前抛出异常。下一次只派发反射场景，第三次不派发，三次实际派发数为 `2 → 1 → 0`。首次和恢复进程均使用 `llvm_ad_mono_polarized`。此处注入的是提交异常，未在 GPU 求解中强制终止进程。

SERVER-39 上，三个测试场景的 CPU CLI 运行观察到两个子进程，两者均报告空掩码和 `llvm_ad_mono_polarized`。第三项复用首个进程。随后以串行模式重跑，返回相同计划路径和摘要。

独立 CPU 求解的 CFR 逐元素比较沿用[分片测试](../../tests/integration/test_truth_shards.py)的 `rtol=2e-5, atol=1e-10`。一轮同场景求解中最大绝对差约 `1.42e-8`，最大相对差约 `2.29e-6`，超过最初试用的 `rtol=1e-6`。离散链路号和 LoS 标志要求精确相同。文件摘要用于校验已发布的指定版本，独立求解不承诺逐字节相同。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -B -m pytest -q tests/unit/test_truth_pool.py \
  tests/unit/test_truth_batch.py tests/unit/test_device_runtime.py \
  tests/integration/test_truth_shards.py
```

上述 59 项定向测试通过，覆盖真实 CPU 子进程失败和回收、并发锁、计划与源文件变化、冲突版本、乱序完成、模拟非连续租约和错误 UUID。多卡实机并发、显存峰值和强杀后的外部租约回收仍需 Scheduler 独立验收。

## 故障注入与复用核验

[双场景恢复脚本](../../scripts/check_truth_pool.py)只在独立进程中临时替换协调者的提交函数。使用仓库自带的两条链路、两次快照、48 个频点，分别启用直达和一次反射。第一次在第二个场景即将提交时抛出异常。第二次按原计划恢复。第三次核对整批复用。成功时仅在输出目录末尾写入 `verified.json`。

```bash
run=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 DRJIT_THREAD_COUNT=2 \
  .venv/bin/python -B scripts/check_truth_pool.py --device cpu --output "$run/witness"
```

SERVER-39 的 `outputs/validation/truth-pool-cpu-r16/verified.json` 记录了三次派发数 **2、1、0**。首轮两个不同 PID 都使用 LLVM，CUDA 掩码为空。首个已提交场景保留，未生成整批完成计划。恢复时只派发反射场景，第三次返回相同计划与摘要。按场景完成先后注入，其他运行里被重试的可能是直达场景。第 22 轮[恢复探针](pool-probe.md)增加进程身份、资源水位和退出核对。该实验覆盖协调者提交前故障。第 27、29 轮另行验证了[双卡实际暂停、退出及恢复](scheduler-pause.md)，未测试整机故障。

接入[原组续跑](ue-groups.md)后再次执行。`outputs/validation/truth-pool-cpu-fixed-r24/verified.json` 的 SHA-256 为 `85958e22a84136260a304553e5c87f26887f704f9d376f3ee7967ad7293e6116`。三轮派发仍为 2、1、0，首轮两进程与恢复轮单进程均已退出。
