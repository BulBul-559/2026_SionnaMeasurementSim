# IQ 连续流检查点

[总索引](README.md) · [接收损伤](07-impairments.md) · [IQ 链路](08-iq.md) · [时域参考](time-channel.md)

[IQStream](../../sionna_measurement_sim/phy/iq_checkpoint.py) 用于一条连续的静态 MIMO 波形。发送样本经过[线性卷积](../../sionna_measurement_sim/phy/time_channel.py)，所有发射端贡献在接收端相干叠加，随后依次应用[确定性接收损伤](../../sionna_measurement_sim/phy/iq_effects.py)。可在任意非空发送块后保存状态，在另一个进程用相同配置只读恢复。接口独立于应用层，无需启动 RT。

## 可运行示例

在仓库根目录用项目 Python 运行。示例使用临时目录。真实任务将 `checkpoint_id` 与下一输入样点保存在独立的进度记录中，并将同一信道和配置传给下一进程。

```python
import tempfile
from pathlib import Path
import numpy as np
from sionna_measurement_sim.phy.iq_checkpoint import IQStream
from sionna_measurement_sim.phy.time_channel import ImpulseResponse

h = ImpulseResponse(np.array([[[[0.1j, 1, 0.5, 0.2j, 0.1]]]]), 20e6, first_lag=-1)
cfg = dict(
    stream_id="scene1/slot7/link23", device_id="bs3", clock_id="session42",
    first_sample=-6,
    effects=[dict(kind="cfo", hz=1500, phase_rad=0.1), dict(kind="clock", ppm=20)],
)
tx = np.ones((1, 1, 12), dtype=np.complex128)
stream = IQStream(h, **cfg)
a = stream.push(tx[..., :2], first_sample=-6)
with tempfile.TemporaryDirectory() as tmp:
    path = Path(tmp) / "sample-minus-4"
    checkpoint_id = stream.save(path)
    resumed = IQStream.restore(
        path, h, checkpoint_id=checkpoint_id, expected_next_sample=-4, **cfg
    )
    b = resumed.push(tx[..., 2:], first_sample=-4)
    tail = resumed.finish()

rx = np.concatenate([block.samples for block in (a, b, tail)], axis=-1)
assert a.first_sample == -7 and rx.shape == (1, 1, 16)
```

## 时钟、滤波和状态

- `first_sample` 是有符号的发送样点编号。每次 `push` 核对当前块的首样点，不能重复或跳过。输入形状为 `[record, tx, sample]`，同一流内各记录共享样点时钟。输出 `IQBlock.samples` 形状为 `[record, rx, sample]`，首点 `IQBlock.first_sample` 在接收时钟上，初值为发送起点加 `first_lag`。
- `tail.npy` 保存长度为 `L−1` 的复数卷积重叠尾，尚未经过接收损伤。即使下一块短于滤波尾，也只追加已确定的样本。`finish()` 应在最后一块后调用一次，输出最终尾部和仍待插值的样本，之后禁止继续输入、保存或重复排空。
- 每条连续流最多一个时钟算子。在接收绝对样点 `n`，使用 `n/(1+ppm×10⁻⁶)−delay_samples` 求源位置。`clock` 线性插值，[`clock_sinc`](iq-resampling.md) 使用 256 点加窗 sinc。必要时等待后续块提供插值所需样点，整条记录的两端零延拓。`history.npy` 保存仍需使用的插值输入，含时钟之前已执行的损伤。分块输出可以为空。总长度仍为发送样点数加 `L−1`。持续偏移和采样率差可能增加历史长度或输出延迟。
- CFO 按其插入位置的绝对样点求相位。时钟前的 CFO 以新到达的信道输出为准，时钟后的 CFO 以真正发出的接收样本为准。若插值等待未来输入，两者的游标可不同。IQ 不平衡和径向削顶依配置顺序逐样点执行。独立流未绑定协议，需按[物理功率说明](iq-power.md)先将阈值换算为 `clip` 幅度。
- `state.json` 存储格式版本、流与设备身份、时钟、配置、首滞后、采样率、抽头摘要、输入和输出游标、历史起点、下一 CFO 相位及两份数组摘要。保存采用同文件系统的新目录原子发布，既有目录拒绝覆盖。返回的 ID 是状态文件 SHA-256。恢复校验外部 ID、预期下一输入样点、全部配置、数组形状和有限性，并从采样映射重新计算游标与相位。加载数组禁止 pickle。

## 可复现边界

`stream_id` 应唯一绑定实验、输入数据版本、试验、场景、链路或联合组，以及有序记录和端口。设备与时钟身份分别使用 `device_id`、`clock_id`。处理器不读取或归档原始输入，不能自行判断调用方是否对另一段波形复用了标识。恢复仅覆盖静态抽头和上述确定性损伤，未包含 AWGN 随机流、相位噪声、同步跟踪或整任务输出提交。已有 `IQEffectStream` 的无重采样接口保持原约定。

[CPU 测试](../../tests/unit/test_iq_checkpoint.py) 启动三个独立 Python 进程，发送 2、1、20 样点，2 发 2 收，起点 −7，9 抽头首滞后 −3。为明显暴露跨块插值，采用放大的 250000 ppm 偏移和 1 样点延迟。接收端先后施加 CFO、时钟偏移、第二次 CFO、IQ 不平衡与削顶。三段输出从 −10、−9、−8 开始，长度 1、1、29，末段包含排空。与独立逐端口整帧卷积、显式补零插值和解析相位对照，一次 CPU 复测的最大绝对差为 2.96×10⁻¹⁴，测试上限为 3×10⁻¹³。其余用例覆盖正负漂移、单抽头、过期样点、错误采样率和身份、文件损坏、相位不一致及写入故障。

```bash
CUDA_VISIBLE_DEVICES="" .venv/bin/python -m pytest -q tests/unit/test_iq_checkpoint.py
```
