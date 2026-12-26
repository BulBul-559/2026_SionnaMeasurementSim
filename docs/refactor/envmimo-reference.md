# EnvMIMO-3k 现行 2,987 景版本引用

[逐轮进度](progress.md) · [训练读取](12-training-io.md) · [历史摘要差异](training-cache.md) · [VisionRadioLoc 对照](visionradioloc.md)

2026-12-26 在 SERVER-39 单核低优先级核验。数据集仍用目录名 `Front3d_2988_CFR_Only`。独立版本位于 `/data/sunmeiyuan/projects/sionna/outputs/validation/envmimo3k-2987-20261226`。不重写数据集、旧分割或 Factory 登记。原先严格校验旧父摘要的入口仍会拒绝这份旧清单。

## 核验范围

| 分割 | 场景 | 原始链路 | valid_mask 有效 | 同时达到 −117 dB |
|---|---:|---:|---:|---:|
| train | 2,326 | 6,199,580 | 5,494,518 | 5,269,349 |
| val | 322 | 804,352 | 710,506 | 682,163 |
| test | 339 | 934,128 | 817,938 | 783,687 |
| 合计 | 2,987 | 7,938,060 | 7,022,962 | 6,735,199 |

- 父清单与 Factory 登记及 9 份分割文件均绑定 SHA-256。检查各名单互斥且并集完整。`reference.json` 逐项保留旧清单内的父摘要、训练名单、全景名单与现值的三处差异。旧父清单未恢复，无法证明两个父版本的张量相同。
- 每景检查文件尺寸、场景、上行 UE→BS、频率向量、`complex64 [N,16,2,768]` 和侧列。按场景和局部行号核对两份 Parquet 的收发 ID、位置、有效位和功率。由 H5 上的 `valid_mask & (csi_power_db >= -117)` 精确复算 m117 成员，并核对 profile 和分割内编号。未加载历史 PT 文件。
- `inventory.jsonl` 按场景 ID 排序，每景记录相对路径、计数、字节数、修改时间、侧列内容摘要与两套编号起点。共 1,562,500,064,467 字节的 H5 **未全量读取 CFR 负载**。修改时间用于发现漂移，不保证识别同尺寸同时间的负载替换。图像与实际 CFR 仅在消费小样本中另验。

## 训练关联规则

父清单与全景名单有 1,702 个位置不同。按 `(版本摘要, scene_id, local_link_index)` 关联，再核对 UE、BS。以 `inventory.jsonl` 的 `global_start + local_link_index` 为现行总索引编号，用 `legacy_global_start + local_link_index` 查历史 m117 编号。任何全局编号都须附来源。

| 原始索引顺序 | 景数 | m117 链路 | 历史编号减现行编号 |
|---|---:|---:|---:|
| 至 `front3d_2758` | 1,246 | 2,871,712 | 0 |
| 从 `front3d_2759` 开始 | 1,741 | 3,863,487 | 1,920 |

例，`front3d_2759` 在现行索引的起点为 3,392,089，在历史索引为 3,394,009。两个索引的原始行号与 m117 过滤后的连续行号也不能混用。上表是对现有文件的实测结果，其他版本须重验。

## 只读复核

在 SionnaSim 仓库执行。摘要从已审核的外部记录传入。不得从待验目录临时计算并当作信任依据。

```bash
base=/data/sunmeiyuan/projects/sionna/outputs
dataset="$base/datasets/Front3d_2988_CFR_Only"
factory=/data/sunmeiyuan/projects/EnvMIMO3kFactory
version="$base/validation/envmimo3k-2987-20261226"
pin=8d1babde75835681a83a696fbb441269ce9420ca8ecfb422d5a070ef48c7074d
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ionice -c 3 nice -n 19 .venv/bin/python -B -m sionna_measurement_sim.io.envmimo_reference \
    --root "$dataset" --factory "$factory" --reference "$version" --verify "$pin"
```

默认复核独立引用、逐景表、源清单、两份 Parquet 摘要和全体文件尺寸与修改时间。加 `--full` 重新逐景核对侧列及 Parquet 内容，仍不扫描整个 CFR。消费者再调用 `check_scene` 校验实际使用的各景。复建时用 `--build` 替代 `--verify "$pin"`，指定全新外部目录。该工具专用于此次登记的确切版本。输入变动时应审查新版本，不能放宽原校验。

[实现](../../sionna_measurement_sim/io/envmimo_reference.py) · [错位、污染和发布失败测试](../../tests/unit/test_envmimo_reference.py)
