# SionnaSim 开发交接

先看[文档导航](README.md)和[系统分层](sys/README.md)，按任务查阅对应接口。
系统版本以 `pyproject.toml` 和包内 `__version__` 为准，HDF5 契约以 `domain/constants.py` 为准。

## 开始工作

1. 从仓库根目录检查 `git status -sb -uall`、`git branch --show-current` 与 `git worktree list`。工作树目录名可能与实际分支不同。
2. 确认 `data/`、`outputs/` 的真实路径。它们可能指向共享目录。只访问任务指定的场景、清单和产物，避免递归遍历或重复生成。
3. 选取[任务模板](../config/tasks/README.md)，检查 XML、label、BS/UE 数、频率网格、分片和产品选择。使用独立输出目录，保留配置、命令和提交号。
4. 执行大规模实验前先验证小规模结果、链路形状、有限值与 schema。若使用外部调度器，逐项核对实际分配的 GPU、模板的 `gpu_ids` 和 worker 可见设备。空闲显存不等于获得租约。

## 修改时保持的语义

- [拓扑](sys/02_domain_models.md)从 label 顶层 `bs_points`、`ue_points` 读取全场点位，`groups` 只存分组信息。逐点 `orientation_rad` 可覆盖公共朝向。上行 TX=UE、RX=BS，下行相反。
- [RT](sys/03_adapters.md) 通过适配器调用 Sionna。`rt.normalize_delays=false` 保留绝对时延。旧 CIR 与 CFR 联用前请看[时延复核](check/2026-12-26_cir_reference.md)。
- [PHY](sys/05_phy_observation.md) 中 SRS 与 PUSCH 共享通用链路。SRS 为标准子集，custom OFDM 用于兼容。真值 `/channel/truth/cfr` 与估计 `/observation/cfr_est` 分开存储。首径传播距离、几何距离和接收机测距需分别解释。
- [输出](sys/07_config_and_h5_format.md) 有 `full`、`rt_labels_only`、`iq_link_library` 三种 profile。`full` 再按 `output.products` 裁剪。读分片以 `manifest/manifest.json` 为准，OOM 拆分会产生不连续编号。bundle append 仍是实验选项。
- `postprocess-cfr-scenes` 和 `postprocess-rt-label-scenes` 消费已完成的分片，分别生成场景级信道或标签数据集。训练时检查 `valid_mask`。详见 [339 场景 CFR 验收](performance/dichasus_like_cfr_v1_full_339_run_20261028.md)。

## 本地验证

在已安装依赖的仓库中执行以下检查。命令采用 Linux shell 语法。

```bash
git diff --check
uv run ruff check sionna_measurement_sim tests scripts
uv run pytest -q tests/unit/test_config_loader.py tests/unit/test_4115sim_configs.py
CUDA_VISIBLE_DEVICES="" uv run pytest -q
```

检查跳过项是否需要外部产物。CPU 回归不覆盖 CUDA、多 GPU 或生产规模的资源行为。
全仓库静态检查用 `uv run ruff check .`，单独核对独立子项目。
需要性能对比时使用 [benchmark](performance/benchmark_harness.md)，历史配置和数据见[实验索引](performance/README.md)。
