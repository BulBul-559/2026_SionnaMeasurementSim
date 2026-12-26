# 01 真值仿真与观测流水线的边界

[总索引](README.md) · [已实现的独立入口](stages.md) · [生产指纹](stage-fingerprint.md) · [配对边界](stage-alignment.md) · [审查](00-review.md) · [传播](02-physics.md) · [发布](03-integrity.md) · [H5 字段](14-hdf5-contract.md) · [实施](11-roadmap.md)

**独立入口已实现，旧生产入口保留。仿真只生产传播真值。真值通过校验并独立发布后，仿真任务即完成。** 只要真值时，运行图中只有求解、真值导出和校验。需要 obs 时，另建观测任务，只读引用已发布的真值。两者有独立配置、结果类型、H5、清单、状态和重试边界。

配置已按运行阶段拆分。[真值请求](../../sionna_measurement_sim/config/truth_spec.py)只依赖求解与产品定义，[公共配方](../../sionna_measurement_sim/config/stage_recipe.py)统一禁止额外字段、非有限数值与模型属性重赋值。旧导入路径 [config/stages.py](../../sionna_measurement_sim/config/stages.py)继续提供观测请求与兼容导出。直接运行 A 不加载观测配置或噪声模块。场景计划可直接交给[批量观测](observation-batch.md)，下游凭索引和摘要运行[评价](evaluation-batch.md)或[训练](training-view.md)。

## 1. 运行图与停止点

```text
场景、设备、载频、物理采样请求
          │
          ▼
  A 传播求解 → 选取真值产品 → 校验 → 发布 T（truth.h5 + 真值清单）  ■ 默认终点
                                       │
                    ┌──────────────────┴─────────────────┐
                    │ 只读引用 T                          │ 只读引用 T
                    ▼                                    ▼
           B₁ NR SRS，10 dB                      B₂ NR SRS，20 dB
              发布 O₁                                发布 O₂
           obs.h5 + 自己的清单                    obs.h5 + 自己的清单
                    │
                    └─ C 可选评价，按键对齐 T 与 O₁ → 单独的指标报告
```

- **只仿真。** A 不加载协议收发机、损伤、IQ 或评价插件，不要求设置 SNR，不为下游申请设备，不创建空 obs 文件。没有 B、C 的安装依赖或任务记录也能完成。
- **只生成观测。** B 可以隔天或换机器运行。输入是可验证的真值引用，不接收场景 XML、原生 `Paths` 或未关闭的 H5 句柄。可独立配置协议、功控、帧表、损伤链、噪声种子、接收机和输出。
- **一次提交多个阶段。** 外层编排器可以先提交 A，在 A 的发布清单可读后派发多条 B。阶段之间只传引用，禁止以内存结果直传绕过发布。B 失败只能重试 B。C 失败不撤销 O 或 T。具体的事务边界见 [03](03-integrity.md)。
- **已有输入不够。** 比如只有不匹配的 CFR，且缺少 CIR。B 在预检时列出缺失字段和可用范围。若需要新的物理求解，显式创建另一份 A，禁止 B 自动调用 RT、扩写 T 或修改 T 的状态。

## 2. 真值与观测的分界

以传播算子 `H` 为界。A 回答给定场景、时间、阵列和频率下的信道是什么。B 指定发送信号 `X`，计算信道对它的作用并产生接收信号和估计。频域简化模型中，即使 `Y_clean = H X` 完全没有噪声，它也依赖协议、发射功率和资源映射，属于 B。关闭所有损伤得到的 LS 估计仍然属于 obs。

| 数据 | 所属阶段 | 保存规则 |
|---|---|---|
| 路径几何、绝对或相对时延、逐径基带 CIR、采样 CFR、物理轴、几何标签 | A | 按真值请求选取。仅有标签或仅有 CFR 也可以独立完成 |
| 训练序列、发送网格、逐用户信号、干净接收 IQ、损伤与接收状态 | B | 按需计算，默认中间量可释放。需要重放时保存为 B 的信号产品或独立缓存 |
| 接收 IQ、CSI 估计、测距估计、检测与解码状态 | B | 只保存观测及其元数据，引用 T，不复制理想信道、路径或真值标签 |
| NMSE、角度误差、距离误差、与原始发送比特比对的 BER | C | 需要哪些参考就显式关联哪些参考。缺参考时仅相应指标不可评估 |

## 3. 模块接口与依赖方向

以下是逻辑接口。实际调用与配置见[运行示例](stages.md)。[隔离测试](../../tests/integration/test_protocol_boundary.py)在进程启动时禁止导入 PHY，A 仍能独立生成真值。只移除同一 T 的评分标签后，SRS 与 PUSCH 接收结果不变。

```text
simulate(TruthSpec)                          → TruthRef
observe(TruthRef, ObservationSpec)           → ObsRef
evaluate(TruthRef, ObsRef, EvaluationSpec)   → ReportRef
```

| 边界 | 负责的输入和输出 | 不应依赖 |
|---|---|---|
| 场景与设备 | SceneGen 等资产 → 已核验的坐标系、场景版本、全局设备 ID、姿态、阵列与速度 | 协议、接收机、输出文件 |
| A 真值计划与 RT 适配器 | `TruthSpec` 给出场景、物理采样、传播参数、求解种子及要发布的真值。求解一次，按需提取摘要、逐径几何、CIR 或 CFR | MCS、SNR、导频、观测产品、损伤插件 |
| 共享信道运算 | 基带 CIR、掩码与实际频点 → 同一传播条件下的 CFR 或指定采样率的时域抽头 | 后端原生对象、H5 布局、协议名 |
| 只读真值源 | `TruthRef` 定位清单、版本和摘要。`capabilities()` 说明轴与可用字段，按链路或帧批读 | 在读取时重新求解、自动写回、合成缺失标签 |
| B 协议与信号链 | `ObservationSpec` 冻结全局帧表、资源、发射功率、损伤及种子。算子消费匹配信道并输出接收网格或 IQ | 修改真值、按计算分片重新组合用户 |
| B 接收机 | 只读接收信号、已知训练资源和允许的接收先验 → 估计、有效位及失败原因 | `TruthRef`、理想信道、首径或目标位置。完美 CSI 对照单独标记为基准 |
| C 评价与数据消费 | 按父版本、链路、帧、时刻、端口和频率对齐估计与参考，形成独立报告 | 改写估计、回填真值或重新定义任务是否完成 |

保留 `PHY_REGISTRY`，将其限定在 B。外部工具可把 NR 或 Wi-Fi 配方翻译成物理频点与时间请求交给 A，仅传数值轴。A 可独立接受自定义轴。`app/pipeline.py` 负责编排，`rt/truth_pipeline.py` 逐步收敛为 A 的执行器。运行时按各阶段需求单独分配[计算资源](04-gpu.md)。

## 4. 两份计算计划

A 内部区分计算和持久化，`Paths` 留在求解进程。V3 的[真值入口](../../sionna_measurement_sim/app/simulate.py)按产品向[适配器](../../sionna_measurement_sim/adapters/sionna_rt/rt_solver.py)传递计算需求。仅需 CFR 或 CIR 时，从系数、有效掩码和交互标记提取摘要，不转换全部顶点和图元。请求 `paths` 或 `labels` 时才提取完整路径表。保存路径表时，[独立物理量校验](02-physics.md)不依赖另存 CIR。每次恢复按[已冻结的分组、种子和每源预算](ue-groups.md)核验请求。

B 只能依赖 A **已发布**的能力。A 在内存算过但没保存的 CIR 对 B 不可用。B 从 `obs` 目标反推接收机、损伤、发送资源、功率及信道需求，允许从已存 CIR 求值，临时结果无需再写到 obs 中。观测配方不能反向改变同一份 A 的发布内容。

| 任务 | 最小可信输入 | 处理边界 |
|---|---|---|
| 真实路径类型、交互面、角度 | 原生 Paths 与场景，或已保存对应字段及关联 ID 的路径表 | CIR 和 CFR 无法唯一反推。已发布路径表可供独立标签分析 |
| 首径、最强径、时延扩展 | 逐径 CIR、掩码与参考约定 | 相对时延缺原点不能给出绝对距离。带限 IFFT 无法替代几何路径 |
| 固定频点 SRS 或 HE-LTF | 匹配 CFR 或同一载频有效带内的 CIR，以及发送资源、功率和接收配置 | 对不连续频点保留实际 FFT 位置。当前 PUSCH 另需逐径 CIR 和功率参考，见 [05](05-nr.md) |
| [静态 IQ](time-channel.md)、[逐径时变 IQ](doppler-iq.md) | 静态需要 CIR，时变还要路径表中的显式频移和已知相位约定 | 信道真值在 A 发布。B 中的[发射链](tx-effects.md)按物理 UE 选择，接收链在信号叠加后运行 |
| [单用户多层 PUSCH](pusch-mimo.md) | CIR、端口映射、协议中声明的预编码 | 估计与监督按 HW 比较。W 存入 O，物理真值仍为 H |
| 频域或时域损伤重放 | 对应作用点前的信号、采样时钟、随机与连续状态 | 重放仍属于 B。详见 [07](07-impairments.md) 和 [08](08-iq.md) |

B 内部可按物理位置插入发送端损伤、信道作用、多用户叠加、接收端损伤以及估计。即使发送端损伤在信号传播之前生效，整个 B 仍在 T 发布之后执行。

## 5. 原基线问题与迁移结果

以下行号和失败样例对应 `35e483e`，原始问题对应的测试见[修复记录](00-review.md)。该版本已有 `domain`、`adapters`、`phy`、`io` 和 `postprocess` 等边界，适合逐步迁移。主要的耦合集中在它们之间的调用处。

- [主流水线](../../sionna_measurement_sim/rt/truth_pipeline.py#L814) 同时导入适配器、PHY、调度、清单、H5 和绘图。单次运行 814–1388 行还决定观测、派生、持久化与返回值。当时 `app/pipeline.py` 仅占位。当前[入口](../../sionna_measurement_sim/app/pipeline.py)已分别注册 `simulate`、`observe` 与 `evaluate`。`domain/results.py:480–513` 的大结果对象容纳多个可选产品，消费者容易假定可选字段存在。
- **P0，合法的产品组合可在求解后崩溃。** 用 [MVP 配方](../../config/defaults/nr_pusch_mvp.yaml) 的临时副本，设置 `input.max_ue=1`、`input.max_bs=1`、`output.profile=full`、`output.products=[cfr_obs]`，CPU 执行 `run-full`。配置通过，[计划器](../../sionna_measurement_sim/domain/output_plan.py#L229) 给出 `compute_cfr=True, compute_cir=False`，流水线 891–904 行只查 CFR。[PUSCH](../../sionna_measurement_sim/phy/modules.py#L119) 读取 `cir_truth.coefficients` 报 `AttributeError`。当时的 PUSCH 还使用真值功率。新观测任务应从已发布的真值读取依赖，若缺失就提前报错。旧版回归用例不再定义新仿真入口的行为。
- **P1，实际配置不透明。** [RTConfig](../../sionna_measurement_sim/config/schema.py#L275) 与部分严格子配置策略不同。CPU 验证时额外传 `rt.normalise_delays=true`，拼错的键被忽略，实际 `normalize_delays=false`。`app/cli.py:679–808` 和 `app/scene_index.py:1065` 还会对同一 Eb/N0 产生不同结果，见 [05](05-nr.md)。`rt/truth_pipeline.py:1055` 写入固定命令名，不能单靠该字段还原入口。

- **测量与参考拆分。** 旧版测距在首径真值缺失时跳过估计。CPU 合成 100 ns 单径，保持 245 点接收信号不变，只把首径标签改成 NaN，PDP 与相位斜率都从成功变成失败。[当前测距](../../sionna_measurement_sim/ranging/estimators.py)已把首径真值限定在 `score_range_error` 的误差计算中。估计只依赖测量信道、频率轴和有效位，见[回归测试](../../tests/unit/test_ranging_estimators.py)。

验收时以同一 T 独立生成两组 SNR，比较发布前后真值文件与清单摘要。禁用 RT 后仍能运行 B。禁用全部观测插件后仍能运行 A。跨文件字段约束和历史迁移见 [14](14-hdf5-contract.md)，拆分顺序见 [11](11-roadmap.md)。
