# A 阶段生产指纹与检查点复用

[架构](01-architecture.md) · [整场景批处理](truth-batch.md) · [单机并行](truth-pool.md) · [UE 分片](truth-shards.md) · [实现](../../sionna_measurement_sim/io/stage_provenance.py) · [回归用例](../../tests/unit/test_stage_provenance.py)

**升级时会发生一次检查点失效。** 指纹实现文件本身属于 A、B、C 的源码范围。切换后，新计算的生产者摘要会变化。既有真值和观测仍可按各自清单与文件摘要读取，旧 QA 计划不会被改写。新一轮 A 整场景或 UE 分片不会沿用旧键，B 的工作区也需要按新生产者身份重新计算。C 重新评价会记入新的生产者信息。升级前后应分批执行，保留旧发布物及其父引用，避免运行中替换代码。无需删除旧数据或重签清单。

## 两处共同使用生产者信息

- [发布器](../../sionna_measurement_sim/io/stage_store.py)将配方、产品、契约和生产者一起计算为 `truth_id`。读取时按清单记录的身份复核，再校验 H5 摘要、元数据与结构。
- [批处理协调器](../../sionna_measurement_sim/app/truth_batch.py)用规范化配方、输入资产摘要、后端及同一个 `producer("truth")` 决定检查点路径。完成有效性仍须逐个复核。仅改变工作进程数不会改变身份。

旧规则将整个 `domain/` 和 `config/` 算入 A。即使只修改观测帧索引，下一次仍会重算 T。当前规则从 `app/simulate.py`、`app/truth_*.py` 以及 `adapters/sionna_rt/` 下的所有 Python 文件出发，递归追踪仓库内导入。首次核查的范围由 47 个文件变为 42 个，排除 13 个无关模块，补入 8 个依赖，包括批处理使用的 `postprocess/stage_qa.py` 和包初始化文件。第 17 轮将真值请求迁至 `config/truth_spec.py`，公共配置校验迁至 `config/stage_recipe.py`。A 不再加载 `config/stages.py` 中的观测配置。新旧指纹在本次调整后会发生一次变化，文件数量随依赖变化。

| 变更 | 对当前 A 的影响 |
|---|---|
| `config/stages.py` 中的观测参数、观测帧索引、联合用户编排、载荷、PHY 接收机、独立观测对齐 | 不改变 T 或 A 的复用键。若日后 A 显式导入相关模块，则随依赖重新纳入 |
| RT 适配器、拓扑与标签、公共校验、设备绑定、阶段写入与组装 | 重新计算生产者身份 |
| 共享的 `config/schema.py`、`config/truth_spec.py`、`config/stage_recipe.py`、`io/stage_contract.py`、`io/stage_store.py` | 整文件按原始字节计入。仅改混合文件中的观测代码或注释仍会使 A 重算 |
| Torch 版本变化 | 保留失效。设备进程依赖 Torch 做 CUDA 绑定与 UUID 校验，[RT 配方](../../sionna_measurement_sim/adapters/sionna_rt/rt_solver.py)也记录该版本。单独移除这项会导致复用键和发布身份依据不一致 |

Python、NumPy、h5py、Pydantic、Sionna、Sionna RT、Mitsuba、Dr.Jit 等版本继续参与指纹。A 额外记录分片入口解析配置所用的 PyYAML。4115sim 历史导入器及其回放和频轴实现仍由[导入配方](../../sionna_measurement_sim/io/import_4115.py)单独记录。B 与 C 原有的源码选择规则保留。

## 增加模块时如何检查

1. 通过 Python 普通导入连接新模块。绝对、相对、函数体内延迟导入、间接导入及包初始化文件均被追踪。源码原样读取一次用于解析和摘要，语法树导入结果按内容缓存。相同大小和修改时间的内容变化也能触发更新。
2. RT 适配器目录整目录纳入，覆盖未被入口直接导入的后端文件。支持常规 `import_module` 和 `__import__` 的字面量模块名。识别到无法静态定位的动态名称时停止生成指纹。新增插件注册器、第三方求解依赖、非 Python 资源或独立入口时，先补充对应源码根、版本或输入摘要及反例测试。静态分析无法证明任意运行时反射的完整依赖。
3. 包初始化中的少数既有便捷导出、观测专用 `_validate_parent` 与 `_validate_obs` 内的延迟导入不会被动带入其下游模块。这些文件本身始终整份计入。若将相应函数改为 A 也使用，需同时复核此边界。其他位置直接引用相同模块时会自动重新纳入。
4. 保持旧清单和检查点不可变。对照合成 T、批处理键与旧清单可读性，验证仅改 B 不影响 A，修改共享依赖会改变两处身份。

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  nice -n 15 .venv/bin/python -B -m pytest -q -p no:cacheprovider \
  tests/unit/test_stage_provenance.py tests/unit/test_stage_contract.py
```

SERVER-39 定向运行通过 26 项，使用合成 H5 和临时源码副本，未启动 RT 或申请设备。
