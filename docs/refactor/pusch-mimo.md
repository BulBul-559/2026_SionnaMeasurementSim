# 第 32 轮 · 单用户多天线 PUSCH

[索引](README.md) · [5G 接收机](05-nr.md) · [噪声](noise-reference.md) · [H5 契约](14-hdf5-contract.md) · [配对训练](training-view.md)

**协议 `nr_pusch_mimo` 的估计目标是 HW。** H 为 A 的物理信道，W 为一台 UE 在该配方下的空间预编码矩阵。两根发射天线只发一层时，接收端只估计一列。即使恰好发送两层，调换端口或复数合并也会改变列的含义。接收机不尝试从估计值反演物理信道。

## 最小试验

在仓库根目录执行。A 的[阵列配置](../../config/stages/truth-mimo.yaml)只描述物理天线。[观测配方](../../config/stages/pusch-mimo.yaml)选择 2 端口、2 层和 TPMI 0。观察非方阵时只需将 B 改为 `layers: 1`。

```bash
export CUDA_VISIBLE_DEVICES=""
sim=.venv/bin/sionna-measurement-sim
r=$(mktemp -d)
"$sim" simulate --config config/stages/truth-mimo.yaml --output-dir "$r/T"
"$sim" observe --truth "$r/T" --config config/stages/pusch-mimo.yaml --output-dir "$r/O"
"$sim" evaluate --truth "$r/T" --obs "$r/O" --output-dir "$r/C"
```

| 发射端口 | 空间层 | TPMI 范围，含端点 |
|---|---|---|
| 2 | 1、2 | 0–5、0–2 |
| 4 | 1、2、3、4 | 0–27、0–21、0–6、0–4 |

接收端口数至少等于层数。已知定时、普通 CP、4 PRB 默认例、DMRS 类型 1、单符号长度、两次时域位置、MCS 表 1。B 批处理对每种编码配置实际构造一次本机编码器，拒绝后端不支持的组合。例如本机 4 PRB 双层 MCS 0 的有效码率过低，构造直接失败。旧的单天线 `nr_pusch` 与双 UE `nr_pusch_joint` 仍有各自的入口。

## 收发与记录

- [发射机](../../sionna_measurement_sim/phy/mimo_pusch.py)从 Sionna PHY 取得码本。部分矩阵只用一部分物理端口，原始矩阵功率和可能小于 1。将 W 除以 Frobenius 范数，对实际发射网格使用同一缩放。`tx_power_dbm` 表示单位平均功率数据符号下、每数据 RE 的 UE 期望总功率。DMRS 另乘 beta。`port_order[i]` 是物理发射行 i 选取的码本行。
- 一层使用端口 0，两层使用 0、2，三层使用 0、1、2，四层使用 0、1、2、3。异梳齿各自估计。同梳齿的两层用相邻两个有效导频音上的正交码解扩，共用一次估计的两点不当成独立噪声。时间上静态合并，频率上内部线性插值、边缘常值。快速频选或时变会产生模型误差。
- H5 的 `resources/precoder[tx_ant,layer]` 保存经端口映射、归一化后的复矩阵。`resources/dmrs_ports[layer]` 是导频端口，`resources/port_map` 指向层。`estimates/cfr[observation,rx_ant,layer,subcarrier]` 的资源掩码按层记录。一个接收帧对应一台 UE 的一个传输块，不能乘以层数来计算 BLER。
- C 和训练读取均以[同一投影](../../sionna_measurement_sim/domain/precoding.py)将独立 T 变换一次。保留 CFR 的来源，另标 `effective_hw`。分组校验 W 摘要和 DMRS 端口。包含该协议的观测、配对索引使用 `sionna_training_index_v2`，防止旧读者对等形状的 H 和 HW 静默配错。纯真值和原有协议继续读写 v1。
- 阵列秩与条件诊断只由 C 使用。估计成功不保证译码正确。若任一空间层完全不可见，检测器可能产生非有限软比特。实测在 4 端口、2 至 4 层中，曾出现全零输出通过 CRC、真实 BER 约 0.5。[接收保护](../../sionna_measurement_sim/phy/pusch_receiver.py)在 LDPC 之前拒绝非有限或完全无信息的软输入。仍有效的 LS 保留，译码记为 `error`、码 2、比特填 255，不纳入已译码 BER。正常的全零传输块仍允许。

## 验收

本轮枚举上表全部 71 种组合。4 PRB、MCS 14、7 dBm，端口置换，衰减为 1e−5 量级且含复数串扰的平坦通道，无噪声。71 个块全部通过 CRC，155,728 位零错，HW 最大相对 L2 为 6.53e−8 以内。该对照检验码本映射、导频解扩和整块译码，未覆盖任意频率选择性或码率。多用户结果见[三景配对](front3d-abc.md)。

[解析用例](../../tests/unit/test_mimo_pusch.py) · [遮断反例](../../tests/unit/test_pusch_soft_bits.py) · [整链发布与重放](../../tests/integration/test_mimo_stage.py) · [C 和训练一致性](../../tests/unit/test_mimo_downstream.py)
