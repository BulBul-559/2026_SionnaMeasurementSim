# 历史入口和 V3 真值的同场景验收

[物理](02-physics.md) · [存储](09-storage.md) · [迁移](11-roadmap.md) · [字段契约](14-hdf5-contract.md) · [对照工具](../../sionna_measurement_sim/postprocess/legacy_parity.py) · [双入口测试](../../tests/integration/test_legacy_truth_parity.py)

此项验收比较同一小场景独立求解后写出的两份 H5。旧版调用 `run_rt_truth_pipeline`，V3 调用 `simulate`。两者共享 Sionna RT 适配器，因此能核对参数传递、阵列映射、导出和读取，不能单独证明共同求解器的物理正确性。解析判据、独立频响复算和跨设备比较分别见 [02](02-physics.md) 与[设备见证](device-witness.md)。

## 运行

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 15 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/integration/test_legacy_truth_parity.py
```

如已有符合条件的小文件，可从仓库根目录只读比较。Python 接口为 `legacy_parity(legacy_h5, truth_dir)`。

```bash
.venv/bin/python -B -m sionna_measurement_sim.postprocess.legacy_parity \
  "$legacy_h5" "$truth_dir"
```

标准输出为 JSON。退出 0 表示对照通过，1 表示离散字段或数值超限，2 表示缺少可比条件、文件损坏或输入改变。报告包含清单及文件摘要、全局链路、匹配路径数、数值分位数、最坏索引和超限列表。按快照和链路定位信道误差。完整数组读入内存，适用于小样本。对照工具自身不启动 RT，也不修改文件。

## 可比边界

- 新 V3 会写出两个[每源预算](ue-groups.md)。旧快照没有这两项时，仅对双方已核实为 Sionna RT 2.0.1 的默认 1,000,000 接受对照。报告 `legacy_rt_inferred_defaults` 列出推断的键。自定义值、未知版本或其他配置项缺失均拒绝。

- 旧文件要求 `2.3.0 full` 的 `cfr_truth, cir_truth, path_full, derived`，V3 要求 `cfr, cir, paths, labels` 全部发布。多快照要求旧入口同时导出 `motion`。仅当两份配置均声明单快照、采样率为零且旧文件不含运动组，才允许以相对时刻零比较静态结果。
- 两边使用同版本 RT 依赖、CPU 后端、同场景及标签路径、种子、传播参数、端点、姿态和阵列。要求同名坐标系，测试将 V3 的 `input.coordinate_system` 明确设为旧入口的 `right_handed_xyz`。旧版用 `ShardSpec(0, 1, ue_indices=(0, 4))` 保留全局编号。缺全局编号的普通历史整场景文件仍可通过 [legacy_view](../../sionna_measurement_sim/io/legacy_view.py) 检查，不能在此猜测编号。
- 对照要求绝对时延、基带含载频相位、增益不归一。未知或已归一的历史记录拒绝直接比较。旧网格按 `legacy_symmetric` 生成。奇数频点与居中 FFT 一致，偶数时两者差半个频点。核对实际绝对频率及顺序，不插值或旋转相位来拟合。
- 历史 H5 缺少求解时资产摘要。报告标出 `legacy_assets_at_solve_verified=false`，不按文件中记录的路径访问外部资产。双入口测试另在求解前后核对 XML、引用的几何和标签内容摘要，并与 V3 清单比对。
- 旧入口曾将多阵元类型写作 `single`。新结果按各端独立的行列数标为 `single` 或 `planar`。旧文件不改写，类型与几何矛盾时报告不可比。该检查仅覆盖双方共同支持的单极化配置，V3 双极化单独验收。

## 判据

先核对 TX/RX 方向、完整时频轴、全局键及顺序、端口、精度与掩码。历史设备姿态、间距和速度按其 float32 表示比较，静态 CFR 必须与首快照完全相等。旧 `channel/truth/path_power_db` 校验首快照相干响应功率，保留 −300 dB 下限。旧同组 `has_geometric_signal` 校验首帧响应非零。几何有效性及非相干功率则取自新生产的旧格式 `derived`，逐项对照 V3 的质量标志及标签。历史口径不同或不能证明一致时须保留原解释。

按天线对使用路径类型、深度和有序交互对象、图元匹配路径，同一置换用于所有快照的 CIR。身份不唯一或有效掩码不一致即失败。误差按复数双精度计算。CPU 同场景测试预设每链路和快照的相对 L2 上限 `2e-5`，其余沿用 [DeviceLimits](../../sionna_measurement_sim/postprocess/device_witness.py)。参考峰值不高于 `1e-12` 时，改用绝对误差 `1e-10`。时延、距离、角度、多普勒和功率上限依次为 1 ps、0.1 mm、0.0002 rad、0.001 Hz 和 0.01 dB。

## SERVER-39 小样本

1 BS、2 UE、BS 1×2 阵列、3.5 GHz、30 kHz 间隔、两快照、1 kHz 采样、种子 12。下表为一次独立 CPU 对照，不能推断所有场景或 GPU 结果。

| 方向与场景 | 有效路径槽匹配 | CFR 最大相对 L2 | CIR 系数最大相对 L2 | 最大时延差 |
|---|---:|---:|---:|---:|
| 上行 8 频点，逐阵元直达 | 4/4 | 0 | 0 | 0 |
| 下行 7 频点，合成阵列，反射深度 1 | 28/28 | 4.66e-8 | 9.80e-9 | 3.55e-15 s |

另验收单快照无运动组输入。共同重排有效路径和各快照 CIR 仍通过。半格频偏、错误方向、缺失或错位端点、归一化或参考不明、首快照冲突、端口互换、错误 CIR 掩码及多普勒符号翻转均被检出。
