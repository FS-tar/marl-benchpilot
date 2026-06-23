# 框架调研：LangGraph / BenchMARL / JaxMARL / EPyMARL / PettingZoo / Hydra / MLflow / Typer / Pydantic

> 文档版本：v0.1 | 日期：2026-06-23 | 阶段：Phase 0 调研

## 1. 调研目的

本调研不是泛泛的框架介绍文档。每个框架的评估包含以下维度：

- **用途**：在本项目中的具体角色
- **是否采用**：决策（✅ 采用 / ⚠️ 待定 / ❌ 不采用）
- **采用阶段**：在 MVP v1-v4 的哪个版本引入
- **风险**：可能遇到的问题
- **替代方案**：如果不采用，选什么
- **在项目中的具体位置**：在 codebase 的哪个模块/文件

---

## 2. LangGraph

### 2.1 用途

项目核心——构建科研 Agent 工作流。LangGraph 提供的 StateGraph 让我们能将「实验设计 → 配置生成 → 训练执行 → 结果诊断 → 迭代推荐」建模为一个有向状态图，每个节点可以是 LLM 推理节点或 Python 工具节点。

### 2.2 是否采用

✅ **采用**，作为项目的骨架。

### 2.3 采用阶段

MVP v1（第一天就需要）。

### 2.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| LangGraph API 不稳定（仍在 0.x） | 中 | 锁定版本，CI 中固定依赖；核心逻辑不耦合 LangGraph 内部实现 |
| State 序列化问题（含大对象如 config dict） | 中 | State 中只存路径/引用，不存大对象；用 Pydantic 严格控制 State |
| LLM 返回格式不稳定 | 高 | 使用 structured output (JSON mode / tool calling)，加 retry + fallback |
| Checkpoint 恢复机制复杂 | 低 | v1 不使用 checkpoint，简单重跑即可；v3+ 再考虑 |

### 2.5 替代方案

- **手写有限状态机（FSM）**：灵活但扩展性差，状态多了维护困难。
- **CrewAI / AutoGen**：偏多 agent 对话，不适合本项目的「流程编排」需求。
- **Prefect / Airflow**：太重，面向数据 pipeline 而非 Agent 推理。
- **直接串行脚本**：v0 验证用，但不能展示架构能力。

### 2.6 在项目中的具体位置

```
src/agent/
├── graph.py          # StateGraph 定义（节点 + 边）
├── state.py          # Pydantic State schema
├── nodes/
│   ├── planner.py    # 实验设计节点（LLM）
│   ├── executor.py   # 训练执行节点（工具调用）
│   ├── analyzer.py   # 结果分析节点（LLM）
│   └── recommend.py  # 推荐节点（LLM）
└── tools/
    ├── run_experiment.py   # 调用 MARL backend
    ├── query_mlflow.py     # 查询 MLflow
    └── read_config.py      # 读取 Hydra config
```

---

## 3. BenchMARL

### 3.1 用途

Meta 出品的标准化 MARL 实验框架，基于 TorchRL。提供统一的配置文件格式和多种环境（SMAC、MPE、Vmas、Overcooked 等）与算法（IPPO、MAPPO、QMIX、MASAC、IDDPG 等）。

### 3.2 是否采用

⚠️ **待定**（MVP v3 阶段引入）。

### 3.3 采用阶段

MVP v3。v1-v2 先使用 PettingZoo + 手写简单 baseline（或适配 EPyMARL）。

### 3.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| 安装依赖重（需 torch + torchrl + vmas 等） | 高 | 在 v3 专门创建 conda env，隔离依赖 |
| API 与项目 schema 不兼容 | 中 | 通过 adapter 模式隔离，不直接依赖 BenchMARL 内部 API |
| BenchMARL 项目存档（已不活跃维护） | 中 | 锁定 commit hash；fallback 到 EPyMARL 或 MARLlib |
| 定制化困难（BenchMARL 偏标准化流程） | 中 | LLM reward shaping 等功能放在 adapter 层，不侵入 BenchMARL |

### 3.5 替代方案

- **EPyMARL**：更轻量，环境支持少但代码简单，适合作为 fallback。
- **MARLlib**：支持更多算法，但代码量更大，依赖更复杂。
- **JaxMARL**：速度快，适合 ablation 实验，但算法覆盖面窄。

### 3.6 在项目中的具体位置

```
src/adapters/benchmarl_adapter.py
```

功能：
- 将 Hydra config 翻译为 BenchMARL 的 YAML config
- 调用 BenchMARL CLI 或 Python API 启动实验
- 将 BenchMARL 的输出（trained policy、metrics）导入 MLflow
- 提供统一的环境 wrappers

---

## 4. JaxMARL

### 4.1 用途

基于 JAX 的 MARL 环境和 baseline 实现。最大优势是**极快的训练速度**（GPU 上向量化并行），适合快速 ablation 和大量实验。

### 4.2 是否采用

⚠️ **待定**（MVP v3+，作为可选后端）。

### 4.3 采用阶段

MVP v3+。优先级低于 BenchMARL，但可能在某些场景下（如需要快速扫超参）替代。

### 4.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| JAX 安装复杂（CUDA 版本匹配） | 高 | 需要 JAX 环境时给出明确的安装指引 |
| 环境数量有限（MPE、SMAX、overcooked、hanabi） | 中 | 足够 MVP 使用；如需要更多环境走 PettingZoo path |
| JAX 调试困难 | 中 | 只做训练，不做 JAX 内部调试 |

### 4.5 替代方案

- BenchMARL 已覆盖大部分环境。
- 如果不需要极速训练，可完全不用 JaxMARL。

### 4.6 在项目中的具体位置

```
src/adapters/jaxmarl_adapter.py
```

---

## 5. EPyMARL

### 5.1 用途

基于 PyMARL 扩展的 MARL 框架，支持多种算法（QMIX、MAPPO、IA2C 等）和环境（SMAC、MPE、LBF 等）。

### 5.2 是否采用

⚠️ **待定**（作为 BenchMARL 的轻量级替代/补充）。

### 5.3 采用阶段

MVP v2（如果 BenchMARL 接入困难，先接入 EPyMARL）。

### 5.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| 代码较旧（2021-2023），维护不活跃 | 中 | 锁定可用 commit |
| 配置格式不标准（自定义 YAML） | 中 | adapter 层统一翻译 |

### 5.5 在项目中的具体位置

```
src/adapters/epymarl_adapter.py
```

---

## 6. PettingZoo

### 6.1 用途

**标准多智能体环境接口**。所有 MARL 环境（无论来自哪个后端）只要遵循 PettingZoo 的 Parallel API 或 AEC API，就能被项目统一调度。

### 6.2 是否采用

✅ **采用**，作为环境抽象层的基础。

### 6.3 采用阶段

MVP v1。第一天就需要创建环境实例做验证。

### 6.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| 部分环境性能差（Python 实现而非 JAX） | 中 | 对于性能敏感的场景切换到 JaxMARL |
| PettingZoo 环境行为在各 backend 间不一致 | 低 | 写统一的 wrapper，确保 API 一致性 |
| 环境与算法接口不匹配（PettingZoo 是 AEC/Parallel API，算法需要 vec env） | 中 | 使用 SuperSuit 或自定义 wrapper 做转换 |

### 6.5 替代方案

- Gymnasium：只支持单 agent，不适用。
- SMAC / VMAS / Overcooked 的原生 API：不统一，需要各自 adapter。

### 6.6 在项目中的具体位置

```
src/envs/
├── base.py             # 环境 wrapper 基类
├── pettingzoo_env.py   # PettingZoo 环境封装
└── env_registry.py     # 环境注册表（name -> env_fn）
```

---

## 7. Hydra

### 7.1 用途

**实验配置管理**。Hydra 提供：

- 分层配置（hierarchical config groups）：experiment / environment / algorithm / agent 各自独立文件
- 命令行覆盖（`python run.py algorithm.lr=0.001`）
- 多值 sweep（`python run.py -m algorithm.lr=0.001,0.01,0.1`）
- 自动输出目录管理（`outputs/YYYY-MM-DD/HH-MM-SS/`）

### 7.2 是否采用

✅ **采用**，作为配置管理基础设施。

### 7.3 采用阶段

MVP v1。

### 7.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| Hydra 输出目录与 outputs/runXXX 冲突 | 中 | 自定义 Hydra 的 run.dir 指向当前 run 目录 |
| 复杂的 OmegaConf interpolation 排错困难 | 中 | 保持 config 简单；复杂逻辑在 Python 而非 YAML |
| 与 MLflow 的参数同步重复 | 低 | 在 executor node 中统一将 config 写入 MLflow |

### 7.5 替代方案

- **YACS / gin-config**：功能弱于 Hydra，不推荐。
- **纯 argparse + YAML**：简单但不支持分层配置和 sweep。
- **OmegaConf 单独使用**：可以，但 Hydra 提供的 CLI 集成是重要优势。

### 7.6 在项目中的具体位置

```
configs/
├── config.yaml         # 主配置（defaults list）
├── experiment/         # 实验级配置（seed, name, description）
├── environment/        # 环境配置（env_name, num_agents, ...)
├── algorithm/          # 算法配置（lr, gamma, ...)
├── agent/              # Agent 配置（LLM params, tools）
└── backend/            # 后端选择（pettingzoo | benchmarl | jaxmarl）
```

---

## 8. MLflow

### 8.1 用途

**实验追踪与 artifact 管理**。MLflow 提供：

- Parameters logging（超参记录）
- Metrics logging（训练曲线、最终指标）
- Artifacts logging（模型、config 快照、图表、诊断报告）
- MLflow UI（本地 Web 界面对比实验）

### 8.2 是否采用

✅ **采用**，作为实验管理基础设施。

### 8.3 采用阶段

MVP v1。

### 8.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| MLflow 本地存储路径与 runXXX 归档不一致 | 中 | 设置 MLFLOW_TRACKING_URI 指向 outputs/runXXX/mlruns |
| MLflow 不支持嵌套 run（多 agent 实验） | 中 | 使用 parent run + child run 机制 |
| MLflow UI 端口冲突 | 低 | 动态选择端口 |

### 8.5 替代方案

- **Weights & Biases (wandb)**：功能更强但需要联网/注册，不适合离线个人项目。
- **TensorBoard**：只覆盖 metrics 可视化，不包含参数/artifact 管理。
- **neptune.ai / Comet**：同 wandb，需要外部服务。

### 8.6 在项目中的具体位置

MLflow 不要求专门的模块——在 executor node 和 analyzer node 中直接使用 `mlflow` Python API：

```python
# 在 run_experiment.py 工具中
mlflow.set_tracking_uri(f"outputs/{run_id}/mlruns")
mlflow.log_params(hydra_config)
mlflow.log_metrics({"episode_reward_mean": 42.0})
mlflow.log_artifact("outputs/run000/diagnosis_report.md")
```

### 8.7 Artifact 结构设计

```
outputs/runXXX/mlruns/
├── <experiment_id>/
│   └── <run_id>/
│       ├── params/
│       ├── metrics/
│       ├── artifacts/
│       │   ├── config_snapshot.yaml
│       │   ├── reward_function.py    # LLM 生成的 reward
│       │   ├── training_curve.png
│       │   ├── diagnosis_report.md   # LLM 诊断报告
│       │   └── recommendation.md     # LLM 下一轮推荐
│       └── models/
```

---

## 9. Typer

### 9.1 用途

**命令行界面框架**。提供类型注解驱动的 CLI 构建，自动生成 `--help`。

### 9.2 是否采用

✅ **采用**。

### 9.3 采用阶段

MVP v1。

### 9.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| 与 Hydra 的 CLI 有重叠（Hydra 也提供 CLI） | 中 | Typer 作为入口层，解析 subcommand 后委托给 Hydra |
| Typer 嵌套命令设计不当 | 低 | 只设计 2-3 个核心命令 |

### 9.5 替代方案

- **argparse**：标准库但代码冗长。
- **click**：Typer 的底层，功能类似但少类型注解。

### 9.6 在项目中的具体位置

```
src/cli.py    # Typer app 定义
# 用法：
# benchpilot run --config configs/experiment/mpe_simple.yaml
# benchpilot analyze --run-id run000
# benchpilot serve --port 8501
```

命令设计：

| 命令 | 功能 | 对应 LangGraph Node |
|------|------|--------------------|
| `benchpilot run` | 运行完整实验流程 | 全图 |
| `benchpilot plan` | 只做实验设计（不执行） | planner node |
| `benchpilot diagnose` | 对已有 run 做诊断 | analyzer node |
| `benchpilot sweep` | 批量运行多组实验 | 多次全图 |

---

## 10. Pydantic

### 10.1 用途

**数据校验与 schema 定义**。用于：

- LangGraph State schema
- Hydra config 的 structured config（`@dataclass` + Pydantic）
- LLM 输入输出的结构化 prompt/response
- API 边界的数据传递

### 10.2 是否采用

✅ **采用**（v2 起严格使用）。

### 10.3 采用阶段

MVP v1 基础使用，v2 起全面要求所有跨模块数据做 Pydantic 校验。

### 10.4 风险

| 风险 | 概率 | 缓解措施 |
|------|------|----------|
| Pydantic v1 vs v2 不兼容 | 低 | 只使用 v2（最新版） |
| 复杂嵌套 schema 性能问题 | 低 | 本项目数据量小，不构成问题 |
| JSON Schema 与 Pydantic 的 LLM structured output 格式不一致 | 中 | 测试确认 LLM 返回格式，必要时写 custom validator |

### 10.5 在项目中的具体位置

```python
# src/schemas/
# ├── state.py         # AgentState (LangGraph)
# ├── experiment.py    # ExperimentConfig, EnvConfig, AlgoConfig
# ├── llm_response.py  # LLMPlannerOutput, LLMDiagnosisOutput
# └── result.py        # ExperimentResult, MetricPoint, DiagnosisReport
```

---

## 11. 框架关系总图

```
┌─────────────────────────────────────────────────────────┐
│                      Typer CLI                          │
│                 (用户入口 / subcommand)                   │
└────────────────────────┬────────────────────────────────┘
                         │
                         ▼
┌─────────────────────────────────────────────────────────┐
│                    LangGraph Agent                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐ │
│  │ Planner  │─▶│ Executor │─▶│ Analyzer │─▶│Recommend│  │
│  │  (LLM)   │  │ (Tools)  │  │  (LLM)   │  │ (LLM)   │  │
│  └──────────┘  └────┬─────┘  └──────────┘  └─────────┘  │
│                     │                                    │
└─────────────────────┼────────────────────────────────────┘
                      │
         ┌────────────┼────────────┐
         ▼            ▼            ▼
    ┌─────────┐ ┌─────────┐ ┌──────────┐
    │PettingZoo│ │BenchMARL│ │ JaxMARL  │
    │ Adapter  │ │ Adapter │ │ Adapter  │
    └─────────┘ └─────────┘ └──────────┘
         │            │            │
         ▼            ▼            ▼
    ┌─────────────────────────────────────┐
    │         MARL Environments           │
    └─────────────────────────────────────┘
                      │
         ┌────────────┼────────────┐
         ▼            ▼            ▼
    ┌─────────┐ ┌─────────┐ ┌──────────┐
    │  Hydra  │ │ MLflow  │ │ Pydantic │
    │ (Config)│ │(Track)  │ │(Validate)│
    └─────────┘ └─────────┘ └──────────┘
```

---

## 12. 各 MVP 阶段的框架依赖矩阵

| 框架 | MVP v1 | v2 | v3 | v4 |
|------|--------|----|----|-----|
| LangGraph | ✅ | ✅ | ✅ | ✅ |
| Pydantic | ✅ | ✅ | ✅ | ✅ |
| Typer | ✅ | ✅ | ✅ | ✅ |
| Hydra | ✅ | ✅ | ✅ | ✅ |
| MLflow | ✅ | ✅ | ✅ | ✅ |
| PettingZoo | ✅ | ✅ | ✅ | ✅ |
| EPyMARL | ❌ | ⚠️ | ⚠️ | ⚠️ |
| BenchMARL | ❌ | ❌ | ⚠️ | ⚠️ |
| JaxMARL | ❌ | ❌ | ⚠️ | ⚠️ |

✅ = 必须 | ⚠️ = 可选 | ❌ = 不使用
