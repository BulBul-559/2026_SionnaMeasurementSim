# C 多场景评价与训练视图核验

[总索引](README.md) · [B 观测批次](observation-batch.md) · [单项明细](paired-report.md) · [训练视图](training-view.md) · [噪声与接收机](noise-reference.md) · [运行代码](../../sionna_measurement_sim/app/evaluation_batch.py)

**先按接收条件看组内误差，再下钻到具体场景、帧和用户。** C 只读引用 A 的真值和 B 的观测。接收机不会得到评价用的真信道或空间可分性。仅需 T 或 O 时不用运行 C。

## 复跑示例

从仓库根目录运行。已有 B 返回的 `index` 和 `sha256` 时可直接使用下面的 `--batch` 和 `--batch-pin`。例子使用同一房间的两种反射设置，均在 validation，不能用来评价跨房间泛化。若只需已有观测的统计，跳过 A 和 B。

```bash
set -eu
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=.venv/bin/python
run=$(mktemp -d)
"$py" - "$run/jobs.json" <<'PY'
import json, sys, yaml
from pathlib import Path
jobs = []
for sid, depth in (("direct", 0), ("reflections", 1)):
    spec = yaml.safe_load(Path("config/stages/truth.yaml").read_text())
    spec["input"]["scene_id"] = sid
    spec["rt"]["max_depth"] = depth
    jobs.append(dict(scene_id=sid, split="validation", spec=spec))
Path(sys.argv[1]).write_text(json.dumps({"scenes": jobs}))
PY
"$py" -B -m sionna_measurement_sim.app.truth_batch \
  --plan "$run/jobs.json" --work-dir "$run/A" --device cpu > "$run/a.log"
read_stage_field() {
  "$py" -c 'import sys, json; print(json.loads(open(sys.argv[1]).read().splitlines()[-1])[sys.argv[2]])' "$1" "$2"
}
"$py" -B -m sionna_measurement_sim.app.observation_batch \
  --plan "$(read_stage_field "$run/a.log" plan)" --plan-sha256 "$(read_stage_field "$run/a.log" sha256)" \
  --recipes config/stages/observation-matrix.json --work-dir "$run/B" --block-frames 2 > "$run/b.log"
batch=$(read_stage_field "$run/b.log" index)
pin=$(read_stage_field "$run/b.log" sha256)
"$py" -B -m sionna_measurement_sim.app.evaluation_batch \
  --batch "$batch" --batch-pin "$pin" --output "$run/C" --work-dir "$run/C-work" \
  --block-frames 2 --details
echo "$run/C/index.html"
```

[八份配方](../../config/stages/observation-matrix.json)要求两名 UE、一个双天线 BS、两快照、48 个频点，T 保存 CIR 与 CFR。只有一名 UE 的场景不能直接套用。`--output` 指向新目录，`--work-dir` 可省略。二者互不包含，且与输入目录分开。将输出路径和命令返回的摘要一起保存。

## 如何读结果

| 文件 | 范围与用法 |
|---|---|
| `summary.json` | 来源摘要、代码指纹、配方、总覆盖、分组、命中检查点数和子文件校验和 |
| `index.html` | 离线按配方、试验、区域切换，按场景过滤和分页。筛选影响表格，不改指标分母 |
| `scenes.parquet` | 每景每配方一行，含上游身份、能量、计数、状态、相对路径和联合 PUSCH 空间诊断 |
| `pairs/编号/metrics.json` | 一对 T 与 O 的统计。启用 `--details` 后同时保留逐成员 `details.parquet` 和单项网页 |

- 按 split、完整配方和物理轴摘要分组。摘要覆盖频轴、阵列、端口、有效资源、接收机、参考和噪声先验。相同数组形状不足以混合统计。总计数可跨组相加，试验重复使用同一真值时不代表增加了独立链路。
- 每个区域独立核算。每位成员归入无资源、估计失败、零参考或可评分四类之一。全局 NMSE 等于可评分成员误差能量之和除以参考能量之和。零参考的误差能量单列。场景均值和 P95 只使用有分母的场景。无分母时写 `null`。
- 一次联合接收只记一帧。按传输块统计 CRC，BLER 为 CRC 失败数除以完成译码块数，BER 为错误位数除以已评分位数。未完成的译码单列。估计成功、译码成功和 CSI 准确度分别报告。
- 联合 PUSCH 对每帧每频点的真信道矩阵只做一次双精度 SVD。非静默点记录最小与最大奇异值的比值范围。若比值不超过矩阵较大维数乘双精度机器精度，或列数超过行数，按列秩不足计并记为零。全零矩阵单列。该量反映空间可分性，不等价于检测 SINR，且不参与接收机判决。

## 发布与恢复

[检查点](../../sionna_measurement_sim/app/evaluation_batch.py)绑定 T、O 的身份和清单摘要、是否有明细、评价实现、聚合逻辑和页面版本。整体运行前后都核验 B 的完整矩阵及输入身份。中断后可沿用原工作目录和一个新输出目录。仅从核验通过的检查点复制文件，损坏的项重新计算。汇总通过后整体发布，旧成果保留。检查点和输出有各自副本，开启明细前需估算空间。改变帧块大小不使已验证的结果失效。

本轮由两帧一块改为一帧一块，B 返回同一索引，C 复用 16/16 项。固定 Parquet 列序与空列类型后，两次 C 的所有子文件摘要相同，汇总仅有 `reused` 数目不同。独立从明细核验了 96 项逐景、聚合与等权均值结果以及译码分母。故障注入、跨场景分组和物理矩阵边界见[批次测试](../../tests/unit/test_evaluation_batch.py)、[汇总测试](../../tests/unit/test_measurement_summary.py)、[可分性测试](../../tests/unit/test_spatial_separation.py)。

第 21 轮新增 IQ 算子后，使用同一份 A 计划与原八份配方重新生成全部 16 个 O。新的生产指纹改变了 16 个观测 ID。逐一对比 `meta/` 外的 510 个数据集，路径、数据类型和数组逐值一致。C 按一帧一块重算，八组指标和总计数不变。旧索引仍按已发布摘要读取。

## SERVER-39 小样本

`outputs/validation/cohort-r17/` 使用第 16 轮 CPU 真值计划。16 份 O 共 48 个接收帧和 60 条成员记录，其中 4 帧按原编号 `[3, 0]` 选取，无估计失败。下表为实测资源的全局 NMSE，热噪声取 290 K、NF 5 dB。

| 条件 | NMSE | CRC 失败 / 完成 |
|---|---:|---:|
| 单用户 SRS，无损伤 | 5.75e-15 | 未执行 |
| 单用户 SRS，10 / 20 dB | 0.052908 / 0.005291 | 未执行 |
| 单用户 SRS，热噪声 | 4.80e-9 | 未执行 |
| 单用户 SRS，IQ、200 Hz CFO、热噪声、选取帧 | 0.44796 | 未执行 |
| 双用户 SRS，20 dB | 0.004669 | 未执行 |
| 双用户 PUSCH，10 dB | 0.049440 | 8 / 8 |
| 双用户 PUSCH，热噪声 | 2.42e-9 | 4 / 8 |

**为什么估计很准仍然解不出数据？** 直达样例两名 UE 均在 BS 正下方，接收阵元的响应相同。96 个频点与快照组合全部秩不足。DMRS 分频可独立估计两列，发送数据时两列却不能靠线性空间滤波分开。反射组均为满秩，条件数在 21.2 到 23.5 之间。热噪声下直达组 4 块全失败，反射组 4 块全通过。

离线控制试验中，先用理想信道替换 LS，16 块 CRC 判定均不变。仅将直达组一条天线到用户的系数反相，保留幅值、原数据和噪声，条件数降到约 1.17，两种噪声下各 4 块均通过。该对照来自首轮同几何诊断，人工反相只用于定位问题。结论限当前线性 MMSE、MCS 14 和微型样例，不能推断实际网络的误块率。

训练侧分四份 `paired` 索引，单用户 SRS、联合 PUSCH、联合 SRS 与选取的 IQ 分别 32、8、4、4 帧。每次只开一个 H5，随机读并复查批内重复位置。独立复算 48 个区域，44 项数值最大绝对差 `1.11e-16`，4 项均无可评分资源。强行合并不相容的通道轴被拒绝且无半成品。这一轮验证输入一致性，未训练模型。

| 发布记录 | SHA-256 |
|---|---|
| B 的 `index.json` | `270899c0477af7976a21b5f619406fe191e05820d7c2941801255d4663e309ef` |
| `C-verified/summary.json` | `83d2912b61e0f6963bffa2c3ac5668f41ef34bd896d284ca74f88641206e3ecb` |
| `C-verified-reuse/summary.json` | `ee91f0c3ce345689fbf168f1476824dbc4d6aeb83ca316106e20a1324a040616` |
| `train-verified/verified.json` | `e5b46b10af16020fb0ec6084cc8d65860ad4ae2c04d06611faff104c9b949078` |
