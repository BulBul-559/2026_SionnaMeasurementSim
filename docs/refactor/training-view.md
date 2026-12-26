# V3 训练索引与按批读取

[设计](12-training-io.md) · [B 观测批次](observation-batch.md) · [父子对齐](stage-alignment.md) · [契约](14-hdf5-contract.md) · [CLI](../../sionna_measurement_sim/app/training_index.py) · [索引实现](../../sionna_measurement_sim/training/stage_index.py) · [训练读者](../../sionna_measurement_sim/training/stage_view.py)

**一份 Parquet 只保存索引，信道数组仍在各自的 H5。** 常规模式使用 `sionna_training_index_v1`。[`nr_pusch_mimo`](pusch-mimo.md) 的 obs 和 paired 模式单独使用 v2，同一批次必须匹配预编码和导频端口。目标按层投影一次，参考类型为批次元数据，模型输入字段保持原状。[时变 IQ](doppler-iq.md)的目标取帧首快照，另标 `ideal_at_tx_cp_start`。训练需要观测时先独立运行 B，不在训练索引里计算损伤，也不重新调用 RT。这个入口适用于分开发布的 V3 数据。Front3D 历史场景 H5 仍使用[原始训练读者](scene-io.md)。

| 模式 | 建索引所需 | 训练读取 | `batch.cfr` | `batch.target` |
|---|---|---|---|---|
| `truth` | 已带分割、清单摘要和 CFR 或 CIR 的 T 计划 | 仅 T | 传播真值 | 空 |
| `obs` | B 批次或 T 计划和 O 列表 | 仅 O | 估计信道 | 空 |
| `paired` | B 批次或 T 计划和 O 列表 | T 与 O | 估计信道 | O 频点上的理想信道 |

## 从 B 批次选列

把[观测批处理](observation-batch.md)返回的 `index` 和 `sha256` 分别保存到 `BATCH`、`BATCH_PIN`。从 `open_observation_batch` 返回的条目中选择所需配方，将它的 `recipe_id` 赋给 `RECIPE_ID`。每列包含所有计划场景中该配方的观测，保留各景的 split 和原始观测号。

```bash
run=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m sionna_measurement_sim.app.training_index \
  --batch "$BATCH" --batch-pin "$BATCH_PIN" --mode paired \
  --recipe-id "$RECIPE_ID" --output "$run/paired" > "$run/index.json"
```

[选列入口](../../sionna_measurement_sim/training/stage_index.py#L178)为 `build_batch_index(index, pin, output, mode="paired", recipe_ids=(recipe_id,))`。可重复传 `--recipe-id`，省略时选全部。写入顺序沿用 B 的场景和配方顺序。只支持 `obs` 和 `paired`，不能同时传 `--plan` 或 `--obs`。构建前和发布前均验证整个 B 批次，任一未选列损坏也会阻止发布。

同一试验的完整 O 和其裁剪版包含重复样本。选列时忽略仅控制存储的 `save_rx`，按其余配置判定同一条件。完整列与裁剪列、相交裁剪列不可同时选入。仅重排帧号也算重叠。可以选择互不相交的裁剪，或在不同试验、SNR 下保留相同物理链路。此限制适用于构建 B 训练索引，读取时仍允许在同一批中重复请求位置。

## 从 A 计划和显式列表构建

示例使用 SERVER-39 第 11 轮已发布的 SRS 验证集。从仓库根目录执行。其它批次可将 `--plan` 指向 [A 场景计划](truth-batch.md)返回的 JSON。该计划至少应有一景。`truth` 模式省略全部 `--obs`，另外两种模式要求每个 T 至少一个 O。单独发布的路径表或标签属于合法 T，但不提供训练所需的 CSI。缺少 CFR 和 CIR 时拒绝建索引。

```bash
base=outputs/validation/srs-r11-20261226
run=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" .venv/bin/python -B -m sionna_measurement_sim.app.training_index \
  --plan "$base/qa.json" --mode paired \
  --obs "$base/O-clean" --obs "$base/O-10" --obs "$base/O-20" \
  --output "$run/paired" > "$run/index.json"
```

CLI 返回 `index` 绝对目录和 `manifest_sha256`。把这两个值随训练配置保存，重启时从同一份配置加载。直接在待验目录中现算摘要只能检测读写错误，不能证明读到了预期版本。Python 调用 `build_index(plan, observations, output, mode="paired")` 返回同一摘要。输出目录必须全新且在 T、O 目录之外。输入 H5 和清单保持原样。

## 索引发布与覆盖边界

- `manifest.json` 的 `coverage.scope` 区分 B 批次 `verified_matrix`、显式 O 列表 `explicit_list` 和纯真值 `truth_plan`。批次模式还保存 A 计划和 B 索引摘要、可选和已选配方 ID。显式列表只验证给定 O 与各景的关联，不能据此确认所有试验齐全或不同发布物中的帧互斥。
- 每景的身份、划分及预期链路数来自 T 计划。禁止重复场景、重复 T、重复 O、计划外 O、错父版本和跨划分的同源资产副本。多分割必须有源资产摘要。跨分割检查只覆盖本次给定的完整计划，不能检查独立构建的其他索引。先定全局划分，再建一个索引，最后按 split 训练。
- 每个 O 在建索引时与 T 按[观测映射](stage-alignment.md)校验。单用户一行一个快照链路，联合接收一行一个共享帧，`link_ids` 和 `truth_rows` 依成员顺序排列。保留试验号、观测号、帧号、物理行及双方版本。裁剪后的原始观测号与 O 文件行号可不同。不同 SNR、trial 的同一物理链路不合并样本身份。
- 同一索引要求频率向量、载频、快照时间轴、传播方向、阵列、参考约定兼容。观测还要同协议、端口映射和估计尺寸。不同制式、不同网格或 IQ 与纯频域参考需要分开建索引。它不要求各景链路数量相同。
- `samples.parquet` 每个行组最多 4,096 行，保存逻辑键及物理位置。`manifest.json` 保存行组范围、轴、来源文件相对位置和摘要。`obs` 模式保留父身份但不保存 T 路径。建索引需要 T，后续加载 O 可脱离 T。移动索引时需要保持其与用到的 H5 之间的相对位置。

## 读取

以下示例接续 A 计划和显式列表的命令。`validation` 是该计划的实际划分名。

```bash
.venv/bin/python -B - "$run/index.json" <<'PY'
import json, sys
from pathlib import Path
from sionna_measurement_sim.training.stage_view import TrainingView

ref = json.loads(Path(sys.argv[1]).read_text())
with TrainingView(ref["index"], ref["manifest_sha256"], split="validation") as view:
    positions = [33, 1, 65, 33]
    batch = view.read(positions)
    print(len(view), batch.cfr.shape, batch.valid.shape)
    print([k["link_ids"] for k in view.identities(positions)])
    assert batch.target is not None
    mask = batch.valid[:, None, :, :]
    print("valid points", mask.sum())
PY
```

- 输入和参考形状为 `[批, 接收端口, 流, 频点]`。频点使用 `frequencies_hz` 的绝对 Hz 值。`valid` 为 `[批, 流, 频点]`，向接收端口维广播。失效估计及未探测点的输入补零，`valid=False`，计算损失或统计时显式排除。真实零信道仍是有效真值。NMSE 另需处理零参考能量。
- 观测的 `regions` 保留 measured、interpolated、extrapolated 三类资源掩码。按区域评价时再与 `valid` 取交集。联合成员独立标记成功，译码成败不代替信道估计状态。T 单独读取时 `regions=None`。
- 模型只接收任务允许的输入张量。监督目标单独取 `target`。注入方差、损伤参数、种子、真实位置、成员身份和发送比特不进入特征。`identities` 只供采样器和核验使用。物理身份与特征的分离由读者接口实现，数据文件权限仍由运行环境控制。
- 训练参考与 C 共用 `channel_at`。同一批中多个试验共享的 T 按文件和采样规则合并、排序、去重，O 独立按文件合并连续段，最后恢复请求顺序和重复位置。能直接使用的 CFR 精确取频点。其余按 CIR 采样。IQ 对应理想连续时延参考，不包含损伤或有限长滤波误差。当前仅输出信道，暂不输出解码比特、原始 IQ 或图像。
- 每个进程独立打开读者。`max_open` 默认 8，限制该进程同时持有的 H5 总数。读者缓存一个 Parquet 行组。首次使用每个 H5 及其清单时验证完整摘要，后续按文件身份、大小和时间戳检测变化。输入应是不可变发布物。首次校验可能成为生产训练的额外 I/O 成本，当前 128 景实验测的是旧格式原始场景，无法据此估算新版训练视图吞吐。

## 已核验

SERVER-39 上的 `outputs/validation/srs-training-views-r16/` 包含 `truth`、`obs`、`paired` 三份索引。`verified.json` 的 SHA-256 为 `5ea8f523047b97074fff7a74570da120efc1227875e2cafbfb820c67456e5197`。源数据为两个链路、16 个快照，三种观测分别为无噪、10 dB 和 20 dB。

- 32 条 T 与 96 条 O，固定种子打乱后分 9 批，每批额外重复首条。限制为一个 H5 句柄，三种读者的对应输入、有效位与参考逐值相同。9 个区域 NMSE 与原评价的最大绝对差约 `1.39e-17`。源文件摘要不变。
- [视图测试](../../tests/unit/test_training_view.py)与[跨试验共读测试](../../tests/unit/test_training_index_cli.py)覆盖 24 个用例。包括纯 CIR 填充、非连续裁剪、联合成员、重复批内位置、跨 split 杜绝副本、运行中换文件、离线 O 与同一 T 的跨试验复用。

[批次对照](../../tests/unit/test_evaluation_batch.py)覆盖整列选择、原始帧号与裁剪顺序、重叠拒绝、不同试验共存和未选列变化。写入结束后检查 Parquet 字段、行组数和每组行数，原子发布前再核对清单和 Parquet 的 SHA-256。注入清单改写、行数错配或尾部损坏时，目标目录不会出现。

[第 20 轮整批验证](evaluation-batch.md)另外覆盖四组训练视图、48 帧和 60 条成员记录，含联合接收、带频偏的 IQ 与显式裁剪。

[六景单卡实训](vision-native.md)进一步核对 V3 与原消费者。纯真值读取完整 CFR 时，按 H5 句柄复用已经校验的全频带绑定，淘汰句柄时同步释放。见[全带读取测试](../../tests/unit/test_full_band.py)。单核 56 批回放随此改动从 877 ms 降到 255 ms。新视图的生产工作集和多进程内存仍需实测。
