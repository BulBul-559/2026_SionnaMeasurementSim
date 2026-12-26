# 256 景训练随机读与大规模容量预检

[进度](progress.md) · [训练读取](12-training-io.md) · [128 景对照](scene-io.md) · [独立版本](envmimo-reference.md) · [场景分配](../../sionna_measurement_sim/benchmark/scene_capacity.py) · [读取窗口](../../sionna_measurement_sim/benchmark/scene_window.py) · [资源计数](../../sionna_measurement_sim/benchmark/read_window.py)

**第 28 轮建议**　继续按场景保存 H5。训练顺序已确定时，可把随后 16 个小批次的请求合在一起，按文件和行号读取，按原位置返回。此法使缓存命中时的取数时间缩短约 39%，代价是一次需要 96 MiB 的 CFR 缓冲，首批等待也会增加。先试异步预取，暂不更改训练默认值。

## 实读了多少

SERVER-39，低优先级、单进程、最多两个 CPU 核、单线程数值库，无 GPU。只读 train 中通过有效掩码且功率不低于 −117 dB 的数据。按每景合格行数排序，将训练景分成 256 个等份，取各份中点附近的一景。按入选景的合格行数比例分配 4,096 个名额，逐景无放回抽样，使用固定种子 4115 做全局混洗。实际每景 1 至 60 条。该抽样用于比较读法，不估计全库训练分布。

每遍 128 批，每批 32 条。单行 CFR 为 16 × 2 × 768 个 complex64，合计 192 KiB，另有 48 B 侧列。每遍 768 MiB 不重复 CFR。四遍核验同一组场景和局部行、UE、BS、新旧全局编号、功率筛选、顺序和载荷摘要。每遍重开读者，同时最多 8 个文件句柄。合并时仅在同一个景内连接相邻物理行，已按原顺序拆回 32 条的小批次。

| 执行顺序 | 每次请求批数 | 取数总秒数 | 含核验秒数 | 打开文件次数 | 进程实际读 MiB | 每次调用 P50 / P95 毫秒 |
|---|---:|---:|---:|---:|---:|---:|
| 1，首遍 | 1 | 53.562 | 55.301 | 3,786 | 655.26 | 393 / 615 |
| 2，复读 | 16 | 5.224 | 6.064 | 1,633 | 0 | 532 / 1,129 |
| 3，复读 | 16 | 5.213 | 6.051 | 1,633 | 0 | 525 / 1,132 |
| 4，复读 | 1 | 8.515 | 9.353 | 3,786 | 0 | 60 / 115 |

- 取数耗时只包含读者的 `get`。两次 16 批复读均值 5.219 秒，与最后一次逐批复读相比少 38.7%。调用次数分别为 8 和 128，延迟分位的单位是一次不同大小的请求。没有测模型吞吐、单批异步排队或训练加速。
- 打开次数减少 56.9%，读取区间从 4,096 个仅降到 4,091 个。收益主要伴随文件重开减少。16 批的 CFR 缓冲为 96 MiB，逐批为 6 MiB，不包括校验副本和 H5 缓存。PSS 仅在窗口起止采样，不能代表峰值。
- 开始前约一秒分区未读。计划和侧列核对另用 9.975 秒、42.54 MiB 进程存储读。首遍进程 `read_bytes` 与分区 `8:17` 读扇区折算均为 655.26 MiB，后三遍均为零。进程计数可含元数据和预读，分区计数也会受其他进程影响。未清缓存，首遍也有缓存命中，未做两种策略的冷盘对照。
- 读取前已绑定名单与侧列，原版本没有预存全部 CFR 的摘要。四遍逐批相同只证明本次复读一致，无法追溯更早发生的载荷变化。

## 大规模只做清单计算

本机约有 503.51 GiB 物理内存。2,326 个训练景共有 5,269,349 条合格链路，约 964.85 GiB 的 CFR。取合格行数最多的 256 景并读满，最多 1,323,313 条，约 242.31 GiB。即使解除景数限制，各景等额抽样的最优组合也只有 1,368 景 × 1,731 条，约 433.60 GiB。

因此另建按比例分配的规划入口。先取整数份额，再按小数余量分配剩余名额，平局按种子和场景身份确定次序。默认 **576 GiB 为计划容量**，对应 3,145,728 条唯一行名额。只校验 `reference.json` 和 `inventory.jsonl`，不访问 H5，不检查实际行映射，不生成训练副本。本轮不执行该规模的读取。重复读取小试四次也只有 768 MiB 的唯一工作集。

## 复核

```bash
ref=outputs/validation/envmimo3k-2987-20261226
pin=8d1babde75835681a83a696fbb441269ce9420ca8ecfb422d5a070ef48c7074d
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ionice -c 3 nice -n 19 .venv/bin/python -B scripts/check_scene_capacity.py \
  --reference "$ref" --pin "$pin"

ionice -c 3 nice -n 19 .venv/bin/python -B -m sionna_measurement_sim.benchmark.scene_window \
  --reference "$ref" --pin "$pin" --scenes 256 --rows 4096 --seed 4115 \
  --root /data/sunmeiyuan/projects/sionna/outputs/datasets/Front3d_2988_CFR_Only \
  --output "$run/scene-window"
```

小试入口在访问源文件前限制最多 256 景和 4,096 行。请用全新输出目录。SERVER-39 的 `outputs/validation/scene-window-256-r28/` 保存小试计划和结果。

| 核对对象 | SHA-256 |
|---|---|
| 小试 `plan.json` | `8fa579c918a77b621c66c370370729e401ee0a8a02413823b1192e68575d7454` |
| 小试 `report.json` | `e1dacddbea5e92603b409e48c93e886bc0ef93ebec0aa4764f446f8182872206` |
| 四遍均相同的 128 个批次摘要列表 | `efd8c450a384cafe0e42ded8d135811df2e4f89156b6c7c7ac0a87f5e9b270a9` |
| 576 GiB 预检计划的内部摘要 | `2e48667ab0f7f84456d19b7de7d29a1ceadc74493075e8b1e0c86c9b57b9c462` |
