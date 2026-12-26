# 独立仿真、观测与评价

[总索引](README.md) · [逐轮进度](progress.md) · [设计契约](14-hdf5-contract.md) · [样例配置](../../config/stages/) · [并行真值](truth-pool.md) · [观测校验](stage-alignment.md) · [训练视图](training-view.md)

批量运行时从 [A 场景计划](truth-batch.md)开始，交给 [B 观测矩阵](observation-batch.md)后，可分别执行 [C 整批评价](evaluation-batch.md)及[按配方列训练读取](training-view.md)。

## 在项目根目录运行

以下命令使用仓库内的两条上行链路、两根接收天线、两个快照、48 个频点。示例强制 CPU。生成训练真值时，完成第一段即可。

```bash
export CUDA_VISIBLE_DEVICES=""
sim=.venv/bin/sionna-measurement-sim
root=$(mktemp -d)
"$sim" simulate --config config/stages/truth.yaml --output-dir "$root/T"
```

`T/manifest.json` 和 `T/truth.h5` 为一次发布。`simulate` 不接受 PHY、损伤、观测或接收机配置。默认仅 CFR。示例主动增加 CIR，便于交叉核验。可将 `products` 改成 `[cir]`、`[labels]` 或 `[paths]`，也可组合。几何产品按需提取，只有标签或路径表时不能直接生成观测。

```bash
for run in clean 10 20; do
  "$sim" observe --config "config/stages/srs-$run.yaml" \
    --truth "$root/T" --output-dir "$root/O-$run"
  "$sim" evaluate --truth "$root/T" --obs "$root/O-$run" \
    --output-dir "$root/C-$run"
done
```

- `O-*/` 仅有 `obs.h5` 和 `manifest.json`。通过真值 ID 和父清单 SHA-256 绑定到 T。每次独立读取、核验、合成和估计。无 RT、无评分标签输入，观测目录也不能嵌入 T。
- `C-*/metrics.json` 按快照、链路和接收端匹配，按实测、内部插值、边缘外推分开报告 NMSE。分子和分母分别求和。失败数与零参考能量数单列，无有效分母时为 `null`。
- 已存在的目录拒绝覆盖。失败的 B 用新目录重试即可。生产任务需要为每个输出选择独立目录，示例临时目录只适合试跑。

可独立选择 [按 UE 施加 TX 损伤](tx-effects.md)和[逐径多普勒](doppler-iq.md)。第一项需要 IQ，第二项还要 A 同时发布 CIR 与路径表。下游用[三景核验](front3d-abc.md)查看三类报告的分母及配对读者的误差对照。

## 当前边界

- 单场景直连 RT，直接求解上行或下行。支持单极化与 [cross 双极化](polarization.md)，观测端另行限制端口数。阵列形状、间距、姿态、速度和位置写在 `devices`，场景元数据写在 `scene`。绝对时延，未归一化增益，多快照采用固定几何下的多普勒演化。
- 默认整数 FFT 频点。`legacy_symmetric` 显式复现历史对称轴。B 只接受匹配的 CFR 或通过同载频、带内完整 CIR 计算。基带系数已含载波相位，求值只用频偏。带外、半格错位且缺少 CIR、传播方向不符都会失败。
- 独立 SRS 可选 [NR 短序列](nr-pilots.md)。默认快照模式下，每个快照对应一幅静态信道，固定发射功率按活动资源单元、每端口标定。无损伤时直接传给接收机。网格 AWGN 的 SNR 以每条记录所有接收天线的活动资源均功率为参考，零信号时相对噪声也为零。相同场景、链路、快照、时隙、种子和试验号在不同 SNR 共用随机样本，改 `trial_id` 可独立抽样。未执行的检测和译码明确标为 `not_run`。
- 新文件采用 `sionna_truth` 或 `sionna_obs` 的 `3.0.0` 试点契约。旧 `run-full` 保留原混合配置和 `2.3.0` 输出。历史读取用 `io.legacy_view.open_legacy_truth` 或 `open_legacy_obs` 的只读投影。旧文件不直接充当已发布的 T。
- A 支持[按 UE 分片恢复](truth-shards.md)及[派生紧凑 CIR](compact-cir.md)。B 和 C 可[按帧分批](frame-blocks.md)，`--block-frames` 默认 64，联合接收组保持完整。生产规模的内存上限尚未验证。
- 独立 SRS 的[端口与移位校验](srs-ports.md)会拒绝短梳齿上不能正交分离的显式移位。[噪声流](07-impairments.md)默认按时隙区分。
- B 可选 [`--work-dir` 按帧块恢复](observation-checkpoint.md)。连续 IQ 流的滤波与时钟状态另有[跨进程保存接口](iq-checkpoint.md)。

## 单用户 PUSCH 和物理复算

在上面的 CPU 环境下运行。本节 `nr_pusch` 接收同载频带内、单天线对的已发布 CIR。对于多天线 UE，另选 [`nr_pusch_mimo`](pusch-mimo.md)，逐层估计 HW。缺少 CIR 时直接退出。每个快照在一个时隙内静止。

```bash
"$sim" simulate --config config/stages/truth-siso.yaml --output-dir "$root/T-su"
"$sim" observe --config config/stages/pusch-clean.yaml \
  --truth "$root/T-su" --output-dir "$root/O-su"
"$sim" evaluate --truth "$root/T-su" --obs "$root/O-su" --output-dir "$root/C-su"
.venv/bin/python -m sionna_measurement_sim.postprocess.channel_witness "$root/T"
```

- PUSCH 使用公开 DMRS、单层、端口 0 与已知定时，LS 和译码分别记录状态。`estimates/decoded_bits` 只存接收结果，译码未完成时填 255。[接收机先验](noise-reference.md)默认按噪声模型选择。`status/noise_variance` 是注入方差，`status/receiver_noise_variance` 记录接收先验，`status/decoder_n0` 另记数值保护。物理无噪声时不向接收信号额外注入噪声。
- C 根据场景、链路、快照和配方种子复现发送比特，单独报告 CRC 块错误率、比特错误率和 CRC 通过却有错位的块数。未完成的译码不进入分母。CRC 失败不会抹去成功的信道估计。
- `channel_witness` 要求 T 同含 CIR、CFR，可选 paths。默认只测量，不拟合校正。双快照夹具一次 CPU 测得 CIR 和原始路径分别复算 CFR 的最大逐链路相对 L2 为 1.79e-7 和 6.74e-6。跨次求解的路径次序可能变化，回归比较按时延与系数成对匹配。
- 单卡调度实机验证记录在 SERVER-39 的 `/data/sunmeiyuan/scheduler_home/standalone_runs/sionnasim_r04_sz0pg2tx/validation.json`。旧入口单链路经过 Scheduler 租约，物理 3 映射到进程逻辑 0，6 次 PID/UUID 采样一致，退出后无残留租约。

## 双用户接收

`truth.yaml` 包含两个单天线 UE 和一个双天线 BS。运行 `simulate` 一次后可分别生成正交梳状 SRS 或同时占用一块时频资源的 PUSCH。

```bash
for mode in srs-joint pusch-joint; do
  "$sim" observe --truth "$root/T" --config "config/stages/$mode.yaml" \
    --output-dir "$root/$mode"
  "$sim" evaluate --truth "$root/T" --obs "$root/$mode" \
    --output-dir "$root/$mode-score"
done
```

- `groups` 指定全局 UE ID，当前每组两人。完整覆盖、无重复，组内按 UE ID 升序。一个快照、一个组和一个接收机对应一份观测，`index/group_id` 连接 `members/tx_id` 和 `members/link_id`。`signal/rx_grid` 按共享帧存一次，`estimates/cfr` 的第三轴为用户。接收机仅获得混合信号、公开资源与接收参数。
- SRS 分别占偶数和奇数梳齿。PUSCH 单用户各一层，端口 0、2，接收端两根天线。相同 UE 在不同 BS 处对应同一个发送块。接收噪声在叠加后按共享帧注入一次。每个用户的估计、译码和 CRC 状态分别记录。
- `received_frames` 是共享接收帧数。`total` 是要估计的成员链路数。每次可评估的传输块只计一次，缺失或失败不填真值。两快照、两 BS 的小场景实际产生 4 个共享帧、8 份成员估计。无信号端对应的四个 PUSCH 块不纳入 BER 分母，另四个完成译码的块共 5,024 位，误码为零。
- `plan.shards(max_groups)` 只切完整用户组。联合入口按完整接收帧分批，每次发布一个场景。[批处理](truth-batch.md)只编排真值阶段。

## Wi-Fi 6 HE SU 20 MHz 与 IQ 重放

HE 试点支持 4115sim 的信道 1、6、11，UE 发射、BS 接收，已知定时、单流 SISO。每条记录为静态 4× HE-LTF，GI 为 3.2 µs。`wifi-he.yaml` 为频域链路，`wifi-iq-clean.yaml` 走线性卷积。两个入口都只读上游 T。历史样本用一次显式投影生成 T，目录必须全新。`--include-cir` 是后续时域卷积所需。

```bash
.venv/bin/python -m sionna_measurement_sim.io.import_4115 \
  --config config/tasks/4115sim/02_empty_ch01.yaml --include-cir --output "$root/T-he"
"$sim" observe --truth "$root/T-he" --config config/stages/wifi-he.yaml \
  --output-dir "$root/O-he"
"$sim" observe --truth "$root/T-he" --config config/stages/wifi-iq-clean.yaml \
  --output-dir "$root/O-iq"
"$sim" observe --truth "$root/T-he" --config config/stages/wifi-iq.yaml \
  --replay "$root/O-iq" --output-dir "$root/O-iq-20"
"$sim" evaluate --truth "$root/T-he" --obs "$root/O-iq-20" --output-dir "$root/C-iq-20"
```

未挂载历史数据时，第一条命令可换为 `"$sim" simulate --config config/stages/truth-wifi.yaml --output-dir "$root/T-he"`，使用仓库小场景。历史导入同时检查原始和整理版文件，包括 CIR 的有效路径配对。保留原始的 245 个频点，协议阶段按有符号 bin 选 242 个，零频偏及相邻两点不用作训练。导入脚本对 CIR 复核使用逐链路峰值相对容差 1e-4，这是本工具的保护条件，未推广至其他数据集。

[带标定的 HE 配方](../../config/stages/wifi-iq-calibrated.yaml)可直接替换上面重放命令的 `wifi-iq.yaml`，使用新的输出目录。它先加入 290 K、NF 5 dB 的热噪声，再按 20 ppm、半样点延迟重采样，最后限幅至 −35 dBm。两链路内置样例共 1,346 个接收样点，其中一个触及峰值。首次合成和按帧重放的接收信号、估计、状态与轴逐值一致。相对传播真值的实测区域 NMSE 为 0.19615，其中包括预期的时间偏移。独立的[时钟对照](iq-resampling.md)另行去掉理想延迟的相位。五种协议模式的联合回归见[接收链用例](../../tests/unit/test_iq_receiver_calibration.py)。

### 重放条件

- `--replay` 只接收使用同一个 T、同一发射配方及相同物理采样条件、接收端尚未施加损伤的观测。接收可重放源可以含发端损伤，但不能换发射链。网格模式需 `save_rx: true`，IQ 模式自动保留接收采样。重放不读旧估计作为输入，省略信道合成，输出记录干净观测 ID 和清单摘要。不会对已有损伤再次叠加噪声。
- 允许在重放时改变噪声、PUSCH 接收先验、试验号、保存选项和 SRS 插值。顺序由 `impairments` 列表给出。相对 `awgn` 或绝对 `thermal_noise` 合计最多一次，温度和噪声系数的设置见[噪声配置](noise-reference.md)。频偏 `cfo`、采样时钟 `clock` 或 `clock_sinc`、`iq_imbalance`、`clip` 或 `clip_power` 要求 IQ 模式。频偏以 Hz、相位以 rad 为单位。正 ppm 表示接收采样率偏高，正 `delay_samples` 延迟信号。`clock` 为线性插值，带边可能明显衰减。[`clock_sinc`](iq-resampling.md) 使用加窗 sinc，记录边界补零。`clip` 指内部幅度，[`clip_power`](iq-power.md) 指每根接收天线的瞬时峰值 dBm。
- `iq.fft_size` 和 `cp_length` 是基准采样率下的点数。`oversampling` 允许 1、2、4。存储的实际 FFT、CP 和采样率同比放大，有效 bin 和符号时长不变。采用酉 FFT，发送幅度乘以过采样倍率平方根，接收 FFT 反向抵消。`noise_variance` 表示所选 FFT 网格注入点的复数方差，时域白噪声方差按倍率换算。后续非线性可能改变噪声分布。`window_offset`、滤波器半宽和 `delay_samples` 按实际采样时钟计。
- IQ 产物保存卷积尾部、起始样本、逐记录有效采样范围、FFT 窗与逐接收天线、逐符号 CP 条件。C 对照连续时延理想 CFR，因此有限冲激响应近似和保护间隔不足都可能产生误差。详见[时域参考](time-channel.md)。NR 的 IQ 参数由配方显式指定，不自动推定为标准时序。

### 参考向量与实测

[参考脚本](../../scripts/export_wifi_he_su_20mhz_4x_ltf.m) 用 MATLAB R2025a WLAN Toolbox 25.1，关闭窗过渡，导出[固定向量](../../tests/fixtures/wifi_he_su_20mhz_4x_ltf.json)。训练极性由该参考提取，Python 独立完成映射、FFT、CP、信道、LS。测试逐点比较全部 320 个复样本、256 个频点及 242 个平坦和复增益信道的估计。参考接口见 [HE OFDM 参数](https://www.mathworks.com/help/wlan/ref/wlanheofdminfo.html)和 [HE-LTF 信道估计](https://www.mathworks.com/help/wlan/ref/wlanheltfchannelestimate.html)。这些检查不涵盖完整包同步、PER、网络协议或独立规范符合性认证。

[42 组全量回放](4115-replay.md)覆盖了静态传播和频域 HE 接收。全部 1,512 条链路在无噪声和 20 dB 下的总体 NMSE 分别为 5.81e-33 和 0.01003。下表为其中两份经独立 A/B/C 入口对照的 **频域和时域试验**，每份 36 条链路，时域 CP 检查均通过。表中 IQ 数据已按 `record_v2` 复测，读取两份整理版 CIR 的 10,169 条有效路径，调用同一时域信道、损伤与接收机，用直接 CFR 评分。参数为 `seed=1`、`trial_id=0`。旧版 `batch_v1` 重放仍保留旧噪声序列。各列均以所有实测资源总误差能量除以总参考能量。

| 链路和采样率 | 空房无噪声 | 遮挡无噪声 | 空房 20 dB | 遮挡 20 dB |
|---|---:|---:|---:|---:|
| 频域直接求值 | 5.77e-33 | 5.93e-33 | 0.01010 | 0.01013 |
| IQ 20 MS/s | 9.91e-4 | 1.14e-3 | 0.01063 | 0.01132 |
| IQ 40 MS/s | 3.70e-9 | 3.17e-9 | 0.00999 | 0.01009 |

两次 IQ 试验都用半宽 16 的 Hann 窗截断 sinc。40 MS/s 让有效频点远离奈奎斯特边缘，样例默认选 2 倍过采样。两个功率定义也不能混用，首对历史 CFR 均方功率与逐径非相干功率差的最大值分别约 9.59 dB、9.40 dB。

## 调度与恢复验证

[第 27 轮 V3 双卡验证](scheduler-pause.md)在独立任务中定向暂停，重获租约后只补算未完成的场景。新任务还会固定[求解分组和每源采样预算](ue-groups.md)。下文另列早期非连续卡号的测试范围。

[CPU 和 CUDA 真值对照](device-witness.md)覆盖直达、一次反射、显式双极化，三组在本次小场景工程预算内。

[整场景恢复入口](truth-batch.md)支持在单机上按已校验的物理配置、输入和代码摘要复用单个 T，异常退出后补做未完成或损坏的场景。已有版本保留。单场景可另选[固定 UE 分组](truth-shards.md)入口，验证中断、损坏和覆盖后再合并。多机共享锁与生产吞吐仍待验证。

非连续双卡 Scheduler 任务的记录位于 SERVER-39 的 `/data/sunmeiyuan/scheduler_home/standalone_runs/sionnasim_r04_pair_eisfx9xw/`。物理 2、5 各绑定一个独立进程，进程内均为逻辑 0。通过两次真实 RT 后，主动触发一个工作进程异常，另一个正在等待。进程池用时 0.276 秒退出，进程和租约无残留。没有在 GPU 内核执行中强制取消。

## 数据集检查

下方示例只读 T。观测端使用[独立 O 报告](observation-qa.md)，误差明细使用 [C 的 `--details`](paired-report.md)，三者各自发布。历史 Front3D 另见[版本核验](envmimo-reference.md)与[消费对照](visionradioloc.md)。

将下面的计划保存为 `qa.json`，填入实际的 `links/scene_id`、`sha256sum T/manifest.json` 结果与链路数。`truth_dir` 相对于计划文件。各场景使用相同的物理轴和设备布局。

```json
{"scenes":[{"scene_id":"scene","split":"train","truth_dir":"T","manifest_sha256":"替换为真实的64位摘要","expected_links":2}]}
```

```bash
.venv/bin/python -m sionna_measurement_sim.postprocess.stage_qa \
  --plan "$root/qa.json" --output-dir "$root/qa" --block-links 64
```

输出 `summary.json`、`scenes.parquet`、`anomalies.parquet`、`index.html`。重复、缺失、错轴、跨划分复用和摘要不符阻止发布。仅 CIR 的场景不报告 CFR 零率。
