# 紧凑 CIR 派生归档

[总索引](README.md) · [09 存储决策](09-storage.md) · [14 上游真值契约](14-hdf5-contract.md) · [实现](../../sionna_measurement_sim/io/compact_cir.py) · [CPU 测试](../../tests/unit/test_compact_cir.py)

适合有效多径远少于填充后路径数、需要按天线对取径或重采样的场景。保留源 T 的默认布局和所有有效径，包括系数为零的有效径。高密度多径可能因路径序号、分块和索引开销占用更多空间，[Front3D 两景实测](mimo-cost.md)已对照容量、直接读取和两种求值算法。生产规模压缩率及随机读取性能仍待核验。

## 创建与读取

从仓库根目录执行，源目录须已由 A 阶段发布并含 CIR。输出是独立的新目录，已存在或位于 T 内则拒绝写入。默认每个快照处理 16 条链路，单链路含所有天线对。

```bash
.venv/bin/python -m sionna_measurement_sim.io.compact_cir \
  --truth runs/T --output runs/compact --block-links 16
```

Python 创建入口为 `publish_compact_cir(truth_dir, output_dir, *, block_links=16) -> Path`。以下示例假设归档至少有四行。每个句柄只在打开时进行一次完整校验，循环读取时应复用句柄。

```python
from sionna_measurement_sim.io.compact_cir import open_compact_cir

with open_compact_cir("runs/compact", truth_dir="runs/T") as arc:
    rows = arc.read_rows([3, 0, 3])
    frequencies = arc.h5["axes/frequencies_hz"][:]
    cfr = rows.cfr(frequencies)
    coefficients, delays_s, valid = rows.dense()
```

`arc.shape` 为原始 `[snapshot, link, rx_ant, tx_ant, path]`。前四轴按 C 顺序展平，零基行号为 `((snapshot * Nlink + link) * Nrx + rx_ant) * Ntx + tx_ant`。此处 link 是原文件的行位置，全局 ID 另查 `links/link_id`。选择任意行时先去重、合并相邻区间读取，再恢复请求顺序及重复项。

- `rows.offsets` 针对本次请求重新起算。第 i 行仅需用 `slice(rows.offsets[i], rows.offsets[i+1])` 同时切取 `rows.path_index`、`rows.coefficients` 和 `rows.delays_s`。三者均为一维，无需还原填充轴。
- `dense()` 只还原所选行，输出三个形状为 `[len(row_ids), 原始路径宽度]` 的数组。有效项位置、值、精度和掩码与上游一致。无效填充值统一置零，使用者须按掩码判断。
- `cfr(frequencies_hz)` 接受带内绝对频率，按输入顺序返回 `[行,频点]` 的 complex64。使用复基带系数和相对载频的频偏求和，保留绝对时延。空行给出零响应，原因单独查 `rows.reason`。结果是 CIR 求值，独立求解的直接 CFR 仍保存在上游。

## 文件与验证

`manifest.json` 和 `compact_cir.h5` 使用 `sionna_compact_cir` 1.0.0。清单绑定父 truth ID、父清单与配方摘要、派生文件摘要及写入代码摘要。H5 保留原轴、链路、场景、设备和几何质量元数据。要求绝对时延、基带系数已含载频相位、未归一化增益。未知参考或仅有 CFR 时拒绝归档。

| H5 路径 | 含义 |
|---|---|
| `cir/dense_shape` | 原五维形状 |
| `cir/offsets` | int64，长度为行数加一，零起点、非递减、末值等于载荷长度 |
| `cir/path_index` | 每行内递增的原始 path 轴位置，不据此推断跨快照的物理路径身份 |
| `cir/coefficients`、`cir/delays_s` | 按同一个上游有效掩码提取，保留原数据类型，时延单位为秒 |
| `cir/reason` | 0 有有效径，1 链路无几何路径，2 链路有几何路径但该天线对无有效径。两种空行的首尾偏移相等 |

发布前按块对照原始有效值、路径位置、身份和轴，再核验源摘要后原子发布。独立打开时会读取整个文件核对摘要及结构。传入 `truth_dir` 后还会重验父 T、元数据和每个有效项。仅凭独立归档无法发现数值被改写且所有摘要同时被重新生成的情况。

## CPU 核验

用 `config/stages/truth.yaml` 创建临时 T。实测形状为 `[2,2,2,1,7]`，8 行、56 个有效项。按原 48 点频轴求值，与直接求解的 CFR 计算逐行复数相对 L2 误差，P50 为 1.712×10⁻⁷，P95 为 1.929×10⁻⁷，最大 1.933×10⁻⁷，出现在零基行 5。该样例没有空行，另用合成夹具验证全空、单天线对缺径、有效零系数、原始序号不连续以及重复读取。损坏测试覆盖偏移、路径顺序、时延、空行原因、错误父版本和修改后重新计算文件摘要的反例。
