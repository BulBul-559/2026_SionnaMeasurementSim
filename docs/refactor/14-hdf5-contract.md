# 14 真值与观测分开的 HDF5 契约

[总索引](README.md) · [运行图与接口](01-architecture.md) · [发布与恢复](03-integrity.md) · [归档选择](09-storage.md) · [迁移顺序](11-roadmap.md)

**架构决策**　新仿真只发布真值。每次观测有自己的文件和清单，通过稳定标识只读引用真值。禁止在一个 H5 内同时保存两类数据，也禁止向已完成的真值文件追加观测组。

[第 29 轮更新](02-physics.md)使仅含路径表的 T 也能校验有效时延和交互顶点。新求解的每源采样预算写入清单 `recipe.spec.rt`。导入 2.3.0 归档时保留原本记录的字段，不补写未知预算。[兼容性说明](legacy-parity.md)

**版本边界**　历史入口保留 `2.3.0`。独立入口已使用 `3.0.0`，分别以 `sionna_truth`、`sionna_obs` 作为 `/meta/contract_name`。读者按契约名与 `/meta/schema_version` 联合分派。下文为目标契约。已落地的字段见[试点校验器](../../sionna_measurement_sim/io/stage_contract.py)及[运行示例](stages.md)。历史链路[常量](../../sionna_measurement_sim/domain/constants.py#L3)仍为 2.3.0。软件包的 3.0.0、场景归并和训练索引各自独立版本化。

**新观测能力**　[多天线 PUSCH](pusch-mimo.md)仅在 `nr_pusch_mimo` 下增加 `resources/precoder` 与 `resources/dmrs_ports`。估计量第三轴为层，训练索引单独升级至 v2。旧读者不识别此协议时必须拒绝。`recipe.transmitter` 记录[发端损伤](tx-effects.md)。有[逐径多普勒](doppler-iq.md)时，`recipe.time_reference` 记录首个 CP 样点。以上字段均属于 O。

**当前试点的版本边界**　A 的 `recipe.solver_backend` 区分 CPU 与 CUDA，[分片真值](truth-shards.md)另记录 `recipe.sharding`。使用[双极化](polarization.md)时要从阵元布局和极化数共同确定端口轴。B 如包含时域接收数据，新文件以 `recipe.iq_clock=record_v2` 标识逐记录时钟，`sampling/record_bounds` 给出有效区间。重放旧数据的兼容条件见[时域参考](time-channel.md)。[紧凑 CIR](compact-cir.md)为独立的派生归档。

新 PUSCH 观测按[先验说明](noise-reference.md)增加 `status/receiver_noise_variance`，与注入点的 `status/noise_variance` 及求解器的 `status/decoder_n0` 区分。以清单中的 `recipe.receiver_noise` 判断版本能力，旧文件不据此补写先验。对照字段时可先运行[历史与新真值比较工具](legacy-parity.md)。

## 同一真值生成多组实验

```text
truth/T42/manifest.json           仅列真值文件、内容摘要、轴、产品和覆盖范围
truth/T42/truth.h5                固定场景与物理采样条件下的真值
obs/O10/manifest.json             父版本 T42 和父清单摘要，NR SRS，10 dB
obs/O10/obs.h5                    第一组观测
obs/O20/manifest.json             同一父版本，NR SRS，20 dB
obs/O20/obs.h5                    第二组观测
evaluation/E10/metrics.json       可选，独立引用 T42 与 O10
```

上例是单文件布局。大任务可在各自目录内按不同粒度分片。T42 在任何 O 发布前就完整有效，清单永远不反向登记子任务。找出 T42 对应的全部观测可查询独立索引。删除或重建观测缓存无需改写 T42。

## A · truth.h5

| 建议路径 | 内容与约束 |
|---|---|
| `/meta/{contract_name,schema_version,truth_id,products}` | 必填。记录物理输入、依赖版本、代码、求解种子和参数摘要。只接收真值配置，排除 PHY、SNR、接收机和损伤种子 |
| `/links/{link_id,scene_id,tx_id,rx_id}` | 稳定逻辑键，含方向。设备位置、阵列几何、极化、姿态和坐标系保存在 `/devices` 与 `/scene` |
| `/axes/{carrier_hz,time_s,frequencies_hz}` | 按产品声明。CFR 必须有实际频点。记录端口顺序、时延参考、相位与幅度归一化，适用时保存参考偏移与缩放 |
| `/channel/cfr` | 可选，建议统一为 `[snapshot,link,rx_ant,tx_ant,k]`，静态时 snapshot 长度为 1。显式保存 `index_order` |
| `/channel/cir/{coefficients,delays_s,valid}` | 可选，逐径基带复系数、秒和掩码。稠密布局末轴为 path。紧凑布局需单独标记并带 offsets，见 [09](09-storage.md) |
| `/paths/*`、`/labels/*` | 按所选产品提供路径表、角度与交互信息、几何或时延标签。标签任务可以没有 CIR/CFR |
| `/quality/*` | 几何存在、数值有限、响应非零分别标记。记录逐径功率与频域平均功率的不同定义，不含接收成败或训练筛选 |

至少发布一种声明的真值产品，不要求同时写 CIR 和 CFR。禁止出现波形、IQ、收发机、损伤、观测、评估或下游占位组。只需要 CFR 时，不因某个未来观测任务可能需要 CIR 而自动增加存储。

## B · obs.h5

| 建议路径 | 内容与约束 |
|---|---|
| `/meta/{contract_name,schema_version,obs_id,products}` | 独立观测版本、产品与插件版本。完整观测配方在本任务清单中记录 |
| `/source/{truth_id,manifest_sha256}` | 必填。绑定唯一已发布的父版本。存储位置由目录索引解析，禁止只依赖绝对路径或 HDF5 外部链接 |
| `/index/{observation_id,frame_id,trial_id,snapshot_id,rx_id}` | 每条记录有唯一身份。单链路带 `link_id`，联合接收通过成员表关联多条父链路。同一链路允许多个帧和试验 |
| `/axes/*`、`/resources/*` | 观测实际频点、符号时刻、FFT bin、端口、导频、已测及插值掩码。和父网格不同则记录重采样来源与规则 |
| `/signal/*` | 可选接收网格或接收 IQ，注明单位、采样率、时钟、混合方式及作用点。发送记录与干净 IQ 如需持久化，优先放在 B 的独立重放缓存 |
| `/estimates/*`、`/status/*` | CSI、ToA、测距、空间谱等按请求保存。检测、估计、解码分别记录成功、失败、未执行和原因。失败不得回填理想信道 |

B 的信号合成器可读取所需信道。接收机和训练输入只读允许的信号、已知资源及接收先验。观测中禁止复制 T 的 CIR/CFR、路径、角度真值、目标位置或真值掩码。注入的 CFO、噪声方差、随机状态、发送比特和非合作活跃名单按需写到 B 的受限重放记录，由相应模块读取，不能当作接收机测量值。联合帧成员关联表仅供编排与对齐，盲接收器不可见。

## 旧字段如何迁移

[只读投影](../../sionna_measurement_sim/io/legacy_view.py)中，旧版 full 的 `channel/truth/has_geometric_signal` 暴露为 `quality/legacy_nonzero`。它描述首帧复响应，路径相消时可以为假。`quality/geometric_exists` 由非负整数 `geometric_path_count` 是否大于零给出，缺少路径计数时不推断。显式 `detection_available=false` 时不提供 `status/detection`。历史文件没有可用性标记时沿用原检测记录。详见[新旧真值对照](legacy-parity.md)和[历史文件测试](../../tests/unit/test_legacy_view.py)。

V3 频率和时间轴逐项比较，避免无符号数在下降时相减回绕。全局链路编号使用有符号 64 位整数，TX 取低于 2³¹ 的非负值，RX 取低于 2³² 的非负值，越界时拒绝写入。

[旧入口写入器](../../sionna_measurement_sim/io/hdf5_writer.py#L99) 将多类产品写在同一个文件。迁移时按字段语义路由，不能只重命名顶层组。

| 2.3.0 字段或产品 | 新归属 |
|---|---|
| `/channel/truth/cfr`、`cfr_snapshots`、`cir_*` | T 的 `/channel`。多帧以快照序列为准，先核验首帧与旧五维 CFR 一致，再按全局链路键展平 |
| `/paths/*`、`/derived/*`、`/labels/link/*`、`/motion/*` | T 的路径、标签和物理时间轴。旧 `path_power_db` 需要判明口径，未知时保留来源与不确定标记 |
| `/observation/cfr_est`、`cfr_est_resource`、接收与译码状态 | O 的估计和状态。完美 CSI 或失败回填的旧结果不得直接登记为有效估计 |
| `/waveform`、`/iq`、`/multiuser`、`/impairments`、`/receiver`、`/calibration` | B 的信号、资源、接收配置或受限重放记录。实际校准结果与旧恒等占位分开。`iq_link_library` 归 B |
| `/array/*`、`/ranging/*` | 真值角度归 T，真值谱可独立派生。观测谱和距离估计归 O。与参考比较的误差归 C |
| `/evaluation/*`、`range_error_m` | C 的独立评价报告。估计距离减去误差即可反推首径距离，不能把这两个字段一起交给接收机 |
| `truth_branch_enabled`、`observation_branch_enabled`、全量 `config_snapshot` | 移除混合分支开关。根据文件契约识别类型，各自导出经过筛选的实际生效配置 |

## 读写与验收

1. 分别实现真值和观测的结果类型、写入器、字段白名单和校验器。跨类请求在执行前拒绝，未知版本不可按当前版猜读。只读兼容历史 `full`、`rt_labels_only`、`iq_link_library` 和既有场景文件。历史混合文件通过独立视图隔离，缺项报告能力不足，不原地迁移。
2. 校验父清单摘要、逻辑键、帧成员映射、方向、端口与时频参考。O 可以是 T 的子集或一对多映射。缺失、重复的观测键和不匹配的父版本阻止发布。禁止按文件顺序或行号直接拼接。当前实现见[对齐检查](stage-alignment.md)及[训练索引](training-view.md)。
3. 仅运行 A，断言目录内无 obs 占位，模拟缺少全部观测插件。冻结 T 文件和清单的摘要。关闭 RT，独立运行 O10、O20。故意中断 O20 后恢复，T 和 O10 的摘要必须不变，恢复前后 O20 的逻辑记录一致。
4. 构造反例，将 `/observation` 塞进 T，向 O 写入 `/channel/cfr`、真实坐标或参考误差，均须校验失败。屏蔽评分专用标签时，接收估计不变。只有 C 记录对应指标不可用。
