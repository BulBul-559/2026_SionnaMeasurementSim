# VisionRadioLoc 单步训练一致性

[重构索引](README.md) · [训练读取](12-training-io.md) · [冻结请求](training-io-pilot.md) · [单卡连续训练](vision-throughput.md) · [训练入口](../../sionna_measurement_sim/benchmark/vision_step.py) · [测试](../../tests/unit/test_vision_step.py)

## 2026-12-26 真实样本复核

使用[独立版本](envmimo-reference.md)与[冻结顺序](visionradioloc.md)，选择 `front3d_0001` 局部行 2258 和 `front3d_0008` 局部行 1973。图像批为 `[2,1,288,320]`，有效候选数 234 和 323。两路总损失均为 5.744440078735352。

| 核对项 | 张量数 | 最大绝对差 |
|---|---:|---:|
| 训练输入 | 7 | 0 |
| 前向特征和输出 | 5 | 0 |
| 分项与总损失 | 4 | 0 |
| 实际生成的梯度 | 195 | 0 |
| 更新后参数 | 233 | 0 |
| 参数增量 | 233 | 0 |

每组两份张量摘要完全一致。两侧均有 160 个参数张量发生数值更新，涉及视觉 81、CSI 33、功率 2、匹配 40、重排 4。另有 38 个参数张量未生成梯度。报告保留名单。实测只验证同一输入和初始化在这一次更新中的一致性。

报告位于 `outputs/validation/vrl-2987-step-20261226.json`，SHA-256 为 `3d7a8c5c847c6949d934c1946e17852cabc79037115171830bf59b12dc629fa2`。未下载、载入或保存模型权重。

## 检查范围

此入口检查两种读取方式交给同一组真实模型组件时，输入、前向、反向和一次 SGD 更新是否一致。只运行两个样本，固定随机初始化。结果限于本次工作区、CPU 和样本。它不评估定位精度、收敛性、吞吐或完整训练的可复现性。

先核验独立版本引用和所选场景的 H5 证据。按训练名单前四景、每景 32 条、种子 4115、每批 16 条重建先导计划，必须命中原始请求摘要 `edaa266dbaec0d02f3d0e043b94696e5674020a4fbb7816652f3160afc4879c1`。资格按历史 `valid_mask` 和 H5 中原存的 `csi_power_db >= -117` 确定。引用核验涉及元数据、索引和侧列。两路各仅读原计划首两条 CFR，重新按 B=2 补边，和直接取原 B=16 批的前两张已补边图像可能有差异。输出记录两条复合键、当前全局编号、原始 CFR 字节和本次所用图像及元数据摘要，未复查其余 126 条 CFR 字节。

- 路径 A 按临时 JSON 计划调用真实 `CfrLinkDataset`、`DataLoader` 和 `cfr_link_collate_fn`，消费图像、有效像素、米每像素、UE 与 BS 坐标、CSI 和功率。
- 路径 B 用 SionnaSim 的 `read_batch(merged=True)` 读取同一对 H5 行，按输入顺序还原。独立解码灰度图、除以 255、向下及向右补零到 32 的倍数并生成掩码。用 VRL 的批量变换将复数 `[2,16,2,768]` 转成 `energy_norm_complex [2,2,32,768]`。功率同样用 `eps=1e-12` 重算，用于模型侧输入，不参与二次筛选。

## 模型与验收

固定种子 4115，真实 ResUNet 视觉编码器输出 32 维特征，token 步长为 16 像素。CSI 使用 `spectral_conv_pyramid`，宽度 8，输出 32 维全局向量。调用 VRL 的 `scripts/stage2_h1v2_integrated_reranker_train.py` 中 `encode_train_features` 构造 `vision_token` 动态候选和有效掩码，软标签标准差为 0.75 m。功率通过 `PowerScalarFusion` 融入全局向量，适配器末层按 VRL 默认值零初始化。通过 F3/H1v2 和前 10 名重排，调用 `compute_loss_and_metrics`，总损失为锚点交叉熵加 0.2 倍偏移损失再加重排交叉熵。未使用正式 CrX3 结构、PCA、预训练权重、图像缩放、数据增强、缓存训练或分布式训练。

两个分支均严格恢复同一内存初态，并各建独立 SGD 优化器，学习率 0.001。除图像和标识等精确核验外，模型比较使用绝对容差 `1e-6` 和相对容差 `1e-5`，拒绝非有限值、形状、类型或字段名差异。检查两个分支的嵌入、图像特征、目标分布、预测、分项损失、所有实际产生的参数梯度、全部更新后参数和各自相对初始值的更新量。无梯度的参数名另列于 `no_gradient`，例如仅重建分支的参数。视觉、CSI 和匹配模块均须发生实际参数更新。报告 `checks` 给出逐类比较张量数、两侧摘要、最大绝对误差和所有非零误差的字段名。若重排梯度全零，应结合随机初态下前十名覆盖的目标权重检查，不能据此证明重排有效。

## 运行

在 SionnaSim 项目根目录执行。将下列路径、外部固定摘要和可用 CPU 编号预先设为环境变量。输出须是所有输入目录及代码仓库之外的新文件。请使用可信的 VRL 工作区，入口会直接导入其本地 Python 源码。

```bash
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 19 ionice -c 3 taskset -c "$CPU" .venv/bin/python -B \
  -m sionna_measurement_sim.benchmark.vision_step \
  --reference "$REF" --pin "$PIN" --root "$DATASET" --factory "$FACTORY" \
  --vrl "$VRL" --output "$REPORT"
```

SionnaSim 环境负责 PyArrow 版本核验、H5 和取样。VRL 的 `.venv/bin/python` 负责导入依赖 TensorBoard 的训练脚本。只用本地环境，无须安装和下载。两进程按顺序计算，在输出目录的私有临时子目录交接数值 NPZ，读取禁用 pickle。工作进程禁用网络连接及 `torch.load`。单景 PNG 文件最多 4 MiB，每边最多 512 像素，批内补边图像与布尔掩码合计每路最多 2.5 MiB，模型激活另计。模型进程超时 180 秒。只有核验完成才发布 JSON，不保存权重、梯度或缓存。测试可通过下列命令在生成的临时 H5 和图像上运行，未指定 VRL 工作区时跳过外部集成测试。

```bash
VRL_TEST_CHECKOUT="$VRL" .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/unit/test_vision_step.py
```
