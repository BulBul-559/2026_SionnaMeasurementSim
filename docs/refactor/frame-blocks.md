# 观测与评价按接收帧分批

[索引](README.md) · [独立入口](stages.md) · [IQ 采样时钟](time-channel.md) · [端到端测试](../../tests/integration/test_frame_blocks.py) · [分块校验测试](../../tests/unit/test_obs_validation_blocks.py)

## 使用

`--block-frames` 只控制运行时每批计算的接收帧上限，默认 64。B 和 C 可独立选值。已有 O 仍能读取，物理配方和观测 ID 不包含批大小。重新打包后 H5 内部布局及文件 SHA 可能变化，发布和复用仍需清单摘要。

```bash
export CUDA_VISIBLE_DEVICES=""
sim=.venv/bin/sionna-measurement-sim
root=$(mktemp -d)
"$sim" simulate --config config/stages/truth.yaml --output-dir "$root/T"
"$sim" observe --config config/stages/srs-clean.yaml \
  --truth "$root/T" --block-frames 2 --output-dir "$root/clean"
"$sim" observe --config config/stages/srs-20.yaml \
  --truth "$root/T" --replay "$root/clean" --block-frames 1 --output-dir "$root/O"
"$sim" evaluate --truth "$root/T" --obs "$root/O" \
  --block-frames 3 --output-dir "$root/C"
```

Python 接口为 `observe(..., block_frames=64)` 和 `evaluate(..., block_frames=64)`。批次可以跨快照、基站或场景内用户组。联合帧始终包含全部成员。这里的分批与[按 UE 拆分物理求解](truth-shards.md)相互独立，前者不改变已发布的物理信道。

## 数据流与完整性

1. 固定全局快照、链路、用户组、试验与帧的对应关系。读取所需信道行，按连续区间合并请求，恢复原成员顺序。按设备身份而非本批行号生成传输块与噪声。
2. 频域路径按频点取 CFR 或分块从 CIR 求值。时域直接合成在多批时先扫延迟与有效掩码，确定 H5 共用的带符号采样轴。接收处理在记录自己的时钟下完成，最后补零。重放从干净 O 切取接收帧，不从 T 重算信道。父版本的完整性检查仍会读文件。
3. [流式写入](../../sionna_measurement_sim/io/observation_stream.py)逐批检查有序连续的帧 ID、契约、导频和父引用。缺帧、乱序、重复、改源或异常退出不能发布半份 O。默认中断后重跑本次 O。需要复用已算完的整块时指定[独立工作目录](observation-checkpoint.md)，块内未完成的帧要重算。
4. C 按帧和成员顺序累加误差能量和有效参考能量，三种资源分开。未完成的传输块不进入 BER 和 BLER 分母。观测校验器默认至多检查 64 帧，每个主要数组按约 8 MiB 缩小批次，最少一帧。

帧索引、公共轴、导频和部分对齐校验仍保留在内存中。相同帧数下，天线、子载波、有效径和延迟跨度均影响内存。生成器会持有首批和当前批，PUSCH 还需译码工作区。没有承诺整个进程的固定内存上限。

## 小场景对照

2026-12-26，SERVER-39，单核 CPU、低优先级，同一份 T。`truth.yaml` 改为仅 CFR、512 个快照，2 个 UE、1 个双天线 BS、48 点。`srs-20.yaml` 保留接收网格。每个阶段各启一个独立进程，峰值为 Linux `ru_maxrss` 换算 MiB，耗时包括导入和文件核验。

| 每批接收帧 | B 峰值 MiB | B 秒 | C 峰值 MiB | C 秒 |
|---:|---:|---:|---:|---:|
| 1,024 | 566.3 | 2.99 | 70.0 | 1.51 |
| 32 | 546.9 | 3.16 | 69.1 | 1.57 |

观测文件的 34 个数据集逐值相同。实测资源均为 1,024 个有效记录，NMSE 同为 0.00497821275461985。小样本中分批降低峰值并增加了少量开销。不能外推生产吞吐。另在两基站快照、无信号端、不同 IQ 采样范围下比较单帧、非整除和全场，覆盖 SRS、PUSCH、两类联合接收和 Wi-Fi HE-LTF。
