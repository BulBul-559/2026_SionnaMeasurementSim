# 03. Sionna RT 适配层

`adapters/sionna_rt/` 封装所有 Sionna RT API 调用。业务层不直接 import Sionna，而是通过 adapter 获取 domain 对象。

参考官方文档：
- [Sionna RT Introduction](https://nvlabs.github.io/sionna/rt/tutorials/Introduction.html)
- [Paths API](https://nvlabs.github.io/sionna/rt/api/paths.html)

## `rt_solver.py` — RT 真值求解器

### 配置

```python
@dataclass(frozen=True)
class SionnaRTConfig:
    scene_file: Path
    seed: int = 1
    max_depth: int = 0
    los: bool = True
    specular_reflection: bool = False
    diffuse_reflection: bool = False
    refraction: bool = False
    diffraction: bool = False
    synthetic_array: bool = False
    normalize_cfr: bool = False
    normalize_delays: bool = False
    num_time_steps: int = 1
    sampling_frequency_hz: float = 0.0
    tx_velocity: tuple = (0, 0, 0)
    rx_velocity: tuple = (0, 0, 0)
    merge_shapes: bool = False
    compute_cfr: bool = True
    compute_cir: bool = True
    compute_path_samples: bool = True
```

### 主函数

```python
def run_sionna_rt_truth(
    topology: Topology,
    antenna: AntennaSpec,
    frequency: FrequencyGrid,
    config: SionnaRTConfig,
) -> SionnaRTTruthAdapterResult
```

**内部流程：**
1. `sionna.rt.load_scene(config.scene_file)` 加载场景
2. 通过 `scene.add` 注册各个 Transmitter 与 Receiver，并设置速度和朝向
3. 设置天线阵列（`sionna.rt.PlanarArray`）和载波频率
4. 调用 `sionna.rt.PathSolver` 计算路径
5. 由 `paths_to_table` 转换原始路径、汇总链路属性，按需创建 `PathSamples`
6. 按需调用 `paths.cir()` 和 `paths.cfr()`，两者共用 `rt.normalize_delays`。默认 `false` 保留绝对传播时延，设为 `true` 时以首条到达路径为时间零点。
7. 返回 `SionnaRTTruthAdapterResult`

裸 `SionnaRTConfig` 的默认值仅适用于直接调用适配器。`run-full` 以解析后的运行配置为准。
对静态链路，`paths.cir()` 返回的基带复系数已包含载频相位。使用 `frequencies_hz - center_frequency_hz`
重构 CFR。若 `rt.normalize_cfr=true`，还需对齐幅度归一化。显式阵列使用同一设备对全部有效路径的
最小时延作为相对零点，包括所有阵元对。有效性以 `cir_valid` 为准，不能把填充值计入最小值。
[时延复核](../check/2026-12-26_cir_reference.md)记录了旧版本的风险和回归方法。

逐设备朝向来自 resolved `Topology.tx_orientation_rad` / `rx_orientation_rad`。
显式非None值优先，缺失行继续使用 `AntennaSpec` 中原有公共朝向或TX look-at模式；
RX公共模式仍为fixed。设置后从Sionna设备读回实际角度，由既有
`/devices/tx_orientation_rad`、`/devices/rx_orientation_rad` 写盘，不增加HDF5字段或版本。

**输出数据结构**

`SionnaRTTruthAdapterResult` 包含 `link_summary`、`path_table`、实际设备朝向、
原始/内部 CFR 维度以及运行时版本。`truth`、`cir_truth` 与 `path_samples` 分别由计算开关控制，
未计算时为 `None`。实际接口见 [rt_solver.py](../../sionna_measurement_sim/adapters/sionna_rt/rt_solver.py)。

## `path_adapter.py` — 路径数据转换

### `paths_to_table()`

`paths_to_table(paths)` 返回路径表、几何路径数、LoS 存在标记和 NLoS 存在标记。
后三项使用 `[tx, rx]` 维度，聚合设备对的所有阵元。路径表保留交互顶点、类型、对象与图元编号。
`path_type` 的取值包括 `los`、`reflection`、`diffuse`、`refraction`、`diffraction`、`mixed` 和 `unknown`。

### `path_table_to_samples()`

`path_table_to_samples(table, topology, *, max_paths_per_link=None)` 遍历阵元对，
为有效路径添加 TX 和 RX 端点，再生成 `/paths/samples` 所需的轻量样本。
参见 [path_adapter.py](../../sionna_measurement_sim/adapters/sionna_rt/path_adapter.py)。

## Shape 转换约定

Sionna 原生 Paths 使用 **rx-first** 维度：

```
Paths.a: [rx, rx_ant, tx, tx_ant, path]
```

Adapter 统一转为 **TX-first**（与项目 HDF5 契约一致）：

```
PathTable.a: [tx, rx, rx_ant, tx_ant, path]
```

转换在 adapter 内完成，业务层和 HDF5 writer 永远只看到 TX-first 数据。

## 版本信息

每次运行记录 Sionna/Mitsuba/Dr.Jit/Torch 版本，写入：
- `/runtime/sionna_version`
- `/runtime/sionna_rt_version`
- `/runtime/mitsuba_version`
- `/runtime/drjit_version`
- `/runtime/torch_version`
