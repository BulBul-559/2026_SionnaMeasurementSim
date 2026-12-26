# VisionRadioLoc 真实读取对照

[独立数据版本](envmimo-reference.md) · [训练读取设计](12-training-io.md) · [每轮重排](training-epochs.md) · [验证入口](../../sionna_measurement_sim/benchmark/visionradioloc.py) · [测试](../../tests/unit/test_visionradioloc.py)

2026-12-26 在 SERVER-39 先核验现行 2,987 景，再用 VisionRadioLoc 的 `CfrLinkDataset`、`TensorLinkIndex`、`DataLoader` 和 `cfr_link_collate_fn` 读取真实 H5 和户型图。共 256 条训练样本，16 批，16 个数值字段的最大绝对差均为 0，场景键与路径顺序也一致。

| 组别 | 场景编号 | 每景样本 | 逻辑顺序摘要前缀 | CFR 与基础字段摘要前缀 |
|---|---|---:|---|---|
| 冻结小样本 | 0001、0003、0007、0008 | 32 | `edaa266dbaec0d02` | `f513e9a5fe0715c2` |
| 历史编号分界 | 2757、2758、2759、2760 | 32 | `3e95ea446d1a0598` | `6ae5f4a619157045` |

第一组同时命中前期冻结的请求和负载摘要。第二组在总索引顺序中选偏移分界前后各两个训练景，使用原分割的四条记录与只读资产构建临时视图。64 条旧编号与现行一致，另 64 条旧编号大 1,920。`front3d_2759` 的局部行号 161 对应历史 3,394,170、现行 3,392,250，消费端返回 3,392,250。VRL 传递临时计划提供的编号，旧计划仍需调用方显式转换。

## 实际验证了什么

- 训练分割固定、种子 4115、每批 16、单 CPU、无后台 worker、无缓存。由 SionnaSim 按逻辑顺序批读并还原 H5 行，以 VRL 自身批量公式核对逐条特征。验证 [批次, 2, 32, 768] 的能量归一化 CSI、功率、场景及行号、收发 ID、目标和基站坐标、像素位置、分辨率、原图尺寸、补齐的图像和掩码。逐项检查形状、类型与有限性。
- VRL 的 HEAD 为 `f1e607a`，运行时的 `link_dataset.py` 和 `encoders/csi.py` 有未提交修改。报告记录实际加载的 24 个文件及其摘要，源码集合摘要为 `5d99e284883e1c35fd23507a7bfde5942f78a24d85c6a1688f7cf39f87820d87`。两轮都只读使用现有工作区。外部数据源、项目文件和训练缓存均未改写。
- 这次验证到拼批为止。报告中 `next_ms` 含图像和特征加工，`merged_gather_ms` 仅计随后的 H5 读取。工作量与缓存顺序不同，不能用两列之比声称训练提速。另见同一计划首两条样本的[单步模型验证](vision-step.md)。未执行全数据集训练或 DDP。

## 功率的两种含义

历史 m117 以存档 `csi_power_db` 和 `valid_mask` 筛选。VRL 特征用 `10 log10(mean(abs(H)^2) + 1e-12)`，两组实测较存档功率最大分别相差 1.38770、1.38706 dB。逐行与批量的 VRL 功率完全一致。

若对有效行按带常数项的功率重新筛选，等价的原功率下界约为 `10 log10(10^(-117/10) - 1e-12) = -120.0206244 dB`。用现行总索引全部存档功率列推算，落在此下界至 −117 dB 左闭右开区间内的训练、验证、测试行分别为 38,617、5,036、6,048，共 49,701 条。该数是口径变化的估计，有 1 行距新下界不到 0.0001 dB。未全量重算 CFR。**不能用特征功率重建历史选择。**

## 复核命令

沿用[版本核验](envmimo-reference.md)里的 shell 变量。`out` 是全新目录，两个程序都拒绝覆盖现有报告。

```bash
out=$(mktemp -d "$base/validation/vrl-check-XXXXXXXX")
common=(--reference "$version" --pin "$pin" --root "$dataset" --factory "$factory"
        --vrl /home/sunmeiyuan/projects/VisionRadioLoc --timing)
ionice -c 3 nice -n 19 .venv/bin/python -B -m sionna_measurement_sim.benchmark.visionradioloc \
    "${common[@]}" --output "$out/first.json"
ionice -c 3 nice -n 19 .venv/bin/python -B -m sionna_measurement_sim.benchmark.visionradioloc \
    "${common[@]}" --boundary --output "$out/boundary.json"
```

本次两份 JSON 保留在 `outputs/validation/vrl-2987-128-20261226.json` 和 `outputs/validation/vrl-2987-boundary-20261226.json`。
