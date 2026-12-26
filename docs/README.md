# SionnaSim 文档导航

从[项目概览](../README.md)了解功能，从[开发交接](agent_handoff.md)确认入口和运行边界。
复现实验时需记录 Git 提交、运行配置和输入版本。项目版本、HDF5 schema 与离线数据集 schema 分别维护。

| 要做的事 | 首选文档 |
|---|---|
| 选择任务与输入 | [任务模板](../config/tasks/README.md) · [配置字段](../config/README.md) · [4115sim](../config/tasks/4115sim/README.md) |
| 理解代码 | [系统总览](sys/00_project_overview.md) · [分层文档](sys/README.md) · [CLI](sys/01_app_and_config.md) |
| 核对 CIR 与 CFR | [RT 适配器](sys/03_adapters.md) · [时延复核](check/2026-12-26_cir_reference.md) |
| 理解观测 | [PHY](sys/05_phy_observation.md) · [扩展 PHY](sys/phy_module_development.md) |
| 消费仿真产物 | [HDF5 与场景数据集](sys/07_config_and_h5_format.md) · [读写和测试](sys/06_io_and_testing.md) |
| 查实验依据 | [性能与生产记录](performance/README.md) · [339 场景验收](performance/dichasus_like_cfr_v1_full_339_run_20261028.md) |
| 评估质量重构 | [方案索引](refactor/README.md) · [主线风险](refactor/00-review.md) · [存储对照](refactor/13-storage-evidence.md)（提案，尚未实施） |
| 查开发任务 | [待办](todo/README.md) · [完成历史](todo/history.md) · [开发规范](development_workflow_reference.md) |
| 查历史决策 | [审查记录](check/README.md) · [早期阶段验收与旧设计](legacy/README.md) |

## 版本与复现

`v3.0.0` 对应最初的升版提交 `b1ecfc3`（2026-06-18）。此后主线增加了离线数据集、逐设备朝向与
CIR 时延修复，包版本仍为 3.0.0。复现实验时记录实际 Git 提交和工作区状态，不能单凭包版本或标签判断包含哪些修复。

## 使用范围

- `sys/` 描述主程序接口。`config/` 下的 YAML 提供可执行参数，示例里的场景路径和 GPU 编号依赖部署环境。
- `proposals/` 保存冻结设计。是否已经完成生产，以对应的验收报告为准。
- `performance/` 与 `check/` 保留测量条件、日期和局限。旧结果只适用于当时的输入与代码。
- `subprojects/` 中的 [DiffeRT](../subprojects/differt_crosscheck/README.md) 和 [PyLayers](../subprojects/pylayers_crosscheck/README.md) 独立维护。默认 pytest 只收集主项目 `tests/`。
