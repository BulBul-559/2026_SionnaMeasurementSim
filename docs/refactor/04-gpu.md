# 04 · GPU 租约、设备映射与工作进程

[总索引](README.md) · [多场景并行实施](truth-pool.md) · [架构](01-architecture.md) · [实验完整性](03-integrity.md) · [实施路线](11-roadmap.md)

[第 27 轮实机记录](scheduler-pause.md)给出 V3 运行时暂停、显存与外部租约释放证据。[提交故障探针](pool-probe.md)只覆盖派发、提交与进程退出。

审查基线为 `35e483e`。建议明确分工。BaselineScheduler 决定哪些设备可用、是否允许共享。SionnaSim 只在已获准的集合内安排计算、控制并发及恢复失败任务。独立执行应保留 CPU 和指定 GPU 两种入口。

当前[设备解析](../../sionna_measurement_sim/runtime/devices.py)统一约束候选集。[工作进程](../../sionna_measurement_sim/runtime/workers.py)绑定设备并核实后端。[单场景](../../sionna_measurement_sim/rt/truth_pipeline.py)和[跨场景](../../sionna_measurement_sim/app/scene_index.py)都从设备计划取得卡号。下方 P0、P1 保留旧基线风险与原始行号，修复证据见 [R04](00-review.md)。

## 基线 P0 · 内部调度可能越出租约

Scheduler 的 `baseline_scheduler/gpu.py:1043–1057` 将分配的物理编号写入 `BASELINE_ASSIGNED_GPU_INDICES`、`BASELINE_SCHEDULER_GPU_INDICES`。默认还收窄 `CUDA_VISIBLE_DEVICES`。例如只租到物理 3 号卡，子进程可见设备编号通常为 0。

1. [真值流水线](../../sionna_measurement_sim/rt/truth_pipeline.py) 477–534、596–616 行按配置列表轮询。2178–2185 行及[跨场景调度](../../sionna_measurement_sim/app/scene_index.py) 537–548 行优先用配置，否则从 `nvidia-smi` 发现设备，未与外部租约求交。[CFR 模板](../../config/tasks/nr_srs_64prb_cfr_truth_only.yaml) 69 行列出 0–7，直接复用存在风险。
2. 计算、异步写前准备和 bundle 三个 worker 入口分别在 `truth_pipeline.py:1835, 1849, 2577` 重写可见设备。内存探针把外部租约与掩码都设成 3，令 `_run_shard_worker` 接收 0。用读取环境的替身代替真实计算，调用中和返回后的同进程掩码均变为 0。探针未使用 GPU。历史 DS1、DS2 的 `c266e99` 和 `a897d4d` 分别修过同类硬编码，单取第一张租用卡的方案不覆盖多卡。
3. [配置](../../sionna_measurement_sim/config/schema.py) 24–26 行提供 `require_gpu` 和 `torch_deterministic`，该基线未执行两个开关。现已接入设备计划与进程初始化。PUSCH 有独立的 CUDA 检查，但 RT 的 [场景构建](../../sionna_measurement_sim/adapters/sionna_rt/rt_solver.py) 172 行起没有显式接收运行设备。配置值不能单独证明 RT 与 PHY 的实际后端。

## 基线 P1 · 轮询和进程生命周期

固定分片路径按任务分卡，进程池不保证同一进程只处理同一卡的任务。`_new_shard_process_pool`（1975–1986）在不支持回收参数时退回普通池。已初始化的 CUDA 上下文未必随环境变量更新。动态路径的两个轮询循环（2226–2278、`scene_index.py:609–687`）没有总等待期限，设备编号不存在或显存长期不达标时可能一直等待。

## 建议的统一流程

设备映射以单个任务为界。[真值任务](01-architecture.md)在完成发布后释放 RT 进程和租约。独立观测按自身所需重新向 Scheduler 申请资源，也可以纯 CPU 运行。禁止从真值清单继承 RT 的物理卡号、进程或可见设备掩码。纯真值流程不预约下游计算卡。测试时让两阶段分别只看见不同的卡，再取消一个观测任务，核对真值和其他观测状态均不变。

| 时机 | 决策与失败处理 |
|---|---|
| 入口 | 在任何加速库初始化前读取租约、父进程掩码和运行配置，生成不可变设备映射。显式区分受管任务与独立运行，受管 GPU 请求缺少租约时拒绝执行。 |
| 映射 | 保留现有 `gpu_ids` 物理编号语义。按设备身份对齐后与租约及上游可见集合求交，记录被排除的卡。空掩码与未设置分开处理。多个环境字段冲突、数量不符或 UUID 无法解析时停止并给出原因。 |
| 派发 | 固定、动态、跨场景、bundle 和 OOM 子任务共用设备映射。启动前为每个独立进程固定一个可见设备，进程内使用逻辑 0。多卡按租约顺序建立设备池，同一进程不跨设备复用。 |
| 执行 | 子进程回报 PID、设备 UUID、逻辑编号、RT 实际后端、Torch 设备及确定性设置。首片前核对授权，违约即停止。CPU 模式验证 RT 没有启用 GPU。确定性承诺限定到已验证后端。 |
| 等待与回收 | 显存比例只用于许可集合内排序。设备缺失立即报错，暂时繁忙记录等待原因、截止时间和心跳。超时或停止时不再派新片，回收子进程并依据[完整性规则](03-integrity.md)登记未完任务。 |

例如，租约按 `5,2` 排列，外层掩码只允许 `2`，任务模板列出 `0–7`。允许使用的物理卡只剩 `2`，子进程内仍使用逻辑 `0`。若任务明确要求两张卡，启动前报告数量不足并退出。若只需一张卡，按该映射执行，监控记录同时保存物理卡号和进程内编号。禁止将逻辑 `0` 传回宿主机作为下一次派发的物理编号。

## 迁移与验收

先让两条调度循环共享候选集计算，将越界配置从警告升级为拒绝派发。再以设备固定的进程池替换按片改环境的做法。旧实现回退时仍保留租约检查。

- CPU 模拟租约 `3`、`5,2`、空掩码、无租约、重复编号、失效编号和轮询超时。覆盖串行、异步写、跨场景、bundle、拆分重试。断言父进程环境不变且候选集从不扩大。
- 实机通过 Scheduler 分别租用非零单卡和非连续双卡，按 PID 与设备 UUID 对照实际运行。强制一次失败和取消，确认未授权卡上无该任务计算、没有残留 worker 或重复发布。现有 `tests/unit/test_sharding.py` 和 `test_scene_index.py` 的显存模拟可复用。
