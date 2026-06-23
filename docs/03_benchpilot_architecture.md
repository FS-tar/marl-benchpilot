# MARL-BenchPilot 系统架构设计

> 文档版本：v0.1 | 日期：2026-06-23 | 阶段：Phase 0 设计

## 1. 系统总架构

```
                         User (自然语言研究目标)
                                   │
                                   ▼
┌──────────────────────────────────────────────────────────────┐
│                     MARL-BenchPilot                           │
│                                                              │
│  ┌─────────────────────────────────────────────────────────┐ │
│  │                   Typer CLI Layer                        │ │
│  │   benchpilot run | plan | diagnose | sweep              │ │
│  └──────────────────────┬──────────────────────────────────┘ │
│                         │                                    │
│  ┌──────────────────────▼──────────────────────────────────┐ │
│  │              LangGraph Agent Workflow                    │ │
│  │                                                        │ │
│  │   ┌─────────────────────────────────────────────┐      │ │
│  │   │          StateGraph (AgentState)             │      │ │
│  │   │                                             │      │ │
│  │   │  ┌──────────┐    ┌──────────┐               │      │ │
│  │   │  │ Planner  │───▶│Executor  │──┐            │      │ │
│  │   │  │  Node    │    │  Node    │  │            │      │ │
│  │   │  │ (LLM)    │    │ (Tools)  │  │            │      │ │
│  │   │  └──────────┘    └──────────┘  │            │      │ │
│  │   │       ▲                        ▼            │      │ │
│  │   │       │              ┌──────────────┐       │      │ │
│  │   │       │              │  Analyzer    │       │      │ │
│  │   │       │              │    Node      │       │      │ │
│  │   │       │              │   (LLM)      │       │      │ │
│  │   │       │              └──────┬───────┘       │      │ │
│  │   │       │                     │               │      │ │
│  │   │       │                    ▼                │      │ │
│  │   │       │           ┌──────────────┐          │      │ │
│  │   │       └───────────│  Recommend   │          │      │ │
│  │   │                   │    Node      │          │      │ │
│  │   │                   │   (LLM)      │          │      │ │
│  │   │                   └──────────────┘          │      │ │
│  │   └─────────────────────────────────────────────┘      │ │
│  └──────────────────────┬──────────────────────────────────┘ │
│                         │                                    │
│  ┌──────────────────────▼──────────────────────────────────┐ │
│  │                  Adapter Layer                           │ │
│  │   ┌───────────┐ ┌───────────┐ ┌───────────┐            │ │
│  │   │PettingZoo │ │BenchMARL  │ │ JaxMARL   │            │ │
│  │   │ Adapter   │ │ Adapter   │ │ Adapter   │            │ │
│  │   └───────────┘ └───────────┘ └───────────┘            │ │
│  └──────────────────────┬──────────────────────────────────┘ │
│                         │                                    │
│  ┌──────────────────────▼──────────────────────────────────┐ │
│  │               Infrastructure Layer                       │ │
│  │   ┌────────┐  ┌────────┐  ┌──────────┐  ┌────────┐    │ │
│  │   │ Hydra  │  │ MLflow │  │Pydantic  │  │  LLM   │    │ │
│  │   │ Config │  │ Track  │  │Validate  │  │ Client │    │ │
│  │   └────────┘  └────────┘  └──────────┘  └────────┘    │ │
│  └─────────────────────────────────────────────────────────┘ │
└──────────────────────────────────────────────────────────────┘
```

---

## 2. LangGraph 节点设计

### 2.1 节点列表

| 节点名 | 类型 | 功能 | LLM？ | 输入 | 输出 |
|--------|------|------|-------|------|------|
| **Planner** | LLM Node | 解析研究目标，生成实验计划 | ✅ | user_goal, literature_hints | ExperimentPlan |
| **Configurator** | Tool Node | 将实验计划翻译为 Hydra config | ❌ | ExperimentPlan | HydraConfig |
| **Executor** | Tool Node | 启动 MARL 训练 | ❌ | HydraConfig, BackendSelection | TrainingResults |
| **Analyzer** | LLM Node | 分析训练曲线、诊断问题 | ✅ | TrainingResults, MLflowRunID | DiagnosisReport |
| **Recommender** | LLM Node | 基于诊断给出下一轮实验建议 | ✅ | DiagnosisReport, ExperimentHistory | RecommendationList |
| **Reporter** | Tool Node | 汇总生成最终报告 | ❌ | AllStates | FinalReport.md |

### 2.2 状态转移图

```
START
  │
  ▼
Planner ──▶ Configurator ──▶ Executor ──▶ Analyzer
  ▲                                          │
  │                                          ▼
  └──────────── Recommender ◀────────────────┘
                    │
                    ▼
                  END (or loop to Configurator)
```

可选边：
- Analyzer → END（如果诊断结果"正常"，不需要迭代）
- Executor → Analyzer → Recommender → Configurator（迭代闭环）
- Planner → END（`benchpilot plan` 命令只跑到这里）

### 2.3 条件边

```python
def should_iterate(state: AgentState) -> str:
    if state.current_iteration >= state.max_iterations:
        return "end"
    if state.diagnosis and state.diagnosis.severity == "critical":
        return "recommend"  # 需要改进
    return "end"
```

---

## 3. State Schema

```python
from typing import Optional, Literal
from pydantic import BaseModel, Field
from datetime import datetime


class UserGoal(BaseModel):
    """用户的研究目标（自然语言）"""
    text: str = Field(..., description="原始自然语言描述")
    parsed_environment: Optional[str] = None  # "mpe.simple_spread_v3"
    parsed_algorithm: Optional[str] = None    # "ippo"
    parsed_metric: Optional[str] = None       # "episode_reward_mean"


class ExperimentPlan(BaseModel):
    """Planner 输出的实验计划"""
    environment: str
    num_agents: int
    algorithm: str
    num_episodes: int
    reward_shaping: Optional[str] = None      # LLM 生成的 reward 函数代码
    curriculum: Optional[list[dict]] = None   # 课程阶段列表
    success_criteria: str                     # "episode_reward_mean > 10"


class HydraConfig(BaseModel):
    """实验配置（Hydra config 的内存表示）"""
    experiment_name: str
    seed: int = 42
    environment: dict
    algorithm: dict
    backend: Literal["pettingzoo", "benchmarl", "jaxmarl"]


class TrainingMetrics(BaseModel):
    """Executor 产出的训练指标"""
    episode_rewards: list[float]
    episode_lengths: list[float]
    final_episode_reward_mean: float
    convergence_episode: Optional[int] = None
    mlflow_run_id: str


class DiagnosisReport(BaseModel):
    """Analyzer 产出的诊断报告"""
    summary: str                              # 自然语言总结
    severity: Literal["ok", "warning", "critical"]
    issues: list[str]                         # 发现的问题列表
    possible_causes: list[str]                # 可能原因
    evidence: str                             # 支持诊断的证据（引用 metrics）
    failure_attribution: Optional[str] = None # "reward_sparse" / "credit_assignment" / ...


class Recommendation(BaseModel):
    """单条实验改进建议"""
    action: str                               # "modify_reward_shaping", "adjust_curriculum"...
    rationale: str
    expected_impact: str
    config_delta: Optional[dict] = None       # 具体配置改动


class AgentState(BaseModel):
    """LangGraph 全局状态"""
    # 输入
    user_goal: UserGoal
    run_id: str = Field(default_factory=lambda: f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    max_iterations: int = 5

    # 中间状态
    experiment_plan: Optional[ExperimentPlan] = None
    hydra_config: Optional[HydraConfig] = None
    training_metrics: Optional[TrainingMetrics] = None

    # 输出
    diagnosis: Optional[DiagnosisReport] = None
    recommendations: list[Recommendation] = []
    final_report_path: Optional[str] = None

    # 控制
    current_iteration: int = 0
    history: list[dict] = []                  # 历史实验记录（用于迭代对比）
    status: Literal["planning", "training", "analyzing", "done", "error"] = "planning"
    error_message: Optional[str] = None
```

---

## 4. Hydra Config Schema

### 4.1 主配置文件 (`configs/config.yaml`)

```yaml
defaults:
  - experiment: default
  - environment: mpe_simple_spread
  - algorithm: ippo
  - backend: pettingzoo
  - agent: default
  - _self_

hydra:
  run:
    dir: ${oc.env:PROJECT_ROOT}/outputs/${now:%Y-%m-%d}/${now:%H-%M-%S}
  sweep:
    dir: ${oc.env:PROJECT_ROOT}/outputs/multirun/${now:%Y-%m-%d}/${now:%H-%M-%S}
  job:
    chdir: true
```

### 4.2 实验配置 (`configs/experiment/default.yaml`)

```yaml
# @package _global_
experiment:
  name: default
  description: "基准实验"
  seed: 42
  num_episodes: 1000
  eval_interval: 50
  num_eval_episodes: 10
  save_model: true
  log_mlflow: true
```

### 4.3 环境配置 (`configs/environment/mpe_simple_spread.yaml`)

```yaml
# @package _global_
environment:
  name: simple_spread_v3
  source: pettingzoo
  num_agents: 3
  num_landmarks: 3
  max_cycles: 25
  continuous_actions: false
  local_ratio: 0.5
```

### 4.4 算法配置 (`configs/algorithm/ippo.yaml`)

```yaml
# @package _global_
algorithm:
  name: ippo
  lr: 3.0e-4
  gamma: 0.99
  gae_lambda: 0.95
  clip_param: 0.2
  value_loss_coef: 0.5
  entropy_coef: 0.01
  max_grad_norm: 0.5
  num_envs: 8
  num_steps: 128
  num_minibatches: 4
  update_epochs: 4
```

### 4.5 后端配置 (`configs/backend/pettingzoo.yaml`)

```yaml
# @package _global_
backend:
  name: pettingzoo
  parallel: true           # 使用 Parallel API 而非 AEC API
  render_mode: null
  supersuit_wrappers:      # 使用 SuperSuit 做 vec env 封装
    - pad_observations_v0
    - normalize_obs_v0
    - dtype_v0
```

### 4.6 Agent 配置 (`configs/agent/default.yaml`)

```yaml
# @package _global_
agent:
  llm:
    model: deepseek-v4-pro
    temperature: 0.3
    max_tokens: 4096
    structured_output: true
  workflow:
    max_iterations: 5
    auto_recommend: true
    require_approval: false  # 是否需要人工确认才进入下一轮
```

---

## 5. MLflow Artifact 结构

```
outputs/run000/
├── mlruns/
│   └── <experiment_id>/
│       ├── meta.yaml
│       └── <mlflow_run_id>/
│           ├── params/
│           │   ├── environment.name
│           │   ├── algorithm.lr
│           │   ├── experiment.seed
│           │   └── ...
│           ├── metrics/
│           │   ├── episode_reward_mean
│           │   ├── episode_length_mean
│           │   └── convergence_episode
│           └── artifacts/
│               ├── config_snapshot.yaml        # Hydra config 快照
│               ├── reward_function.py          # LLM 生成的 reward 代码
│               ├── curriculum_stages.json      # 课程阶段定义
│               ├── training_curve.png          # matplotlib 训练曲线
│               ├── diagnosis_report.md         # LLM 诊断报告
│               ├── recommendation.md           # LLM 下一轮推荐
│               └── model.pt                    # 训练好的模型权重
├── logs/
│   └── benchpilot_run000.log
├── report/
│   └── final_report.md
└── _session.yaml            # 会话元数据（run_id, git_commit, timestamp）
```

---

## 6. Adapter 边界设计

### 6.1 通用接口

所有 adapter 实现统一接口：

```python
class BaseAdapter(ABC):
    """MARL 后端适配器基类"""

    @abstractmethod
    def create_env(self, config: HydraConfig) -> Any:
        """根据配置创建环境实例"""
        ...

    @abstractmethod
    def create_algorithm(self, config: HydraConfig, env: Any) -> Any:
        """根据配置创建算法实例"""
        ...

    @abstractmethod
    def train(
        self,
        config: HydraConfig,
        env: Any,
        algorithm: Any,
        run_id: str,
    ) -> TrainingMetrics:
        """执行训练，返回 metrics"""
        ...

    @abstractmethod
    def evaluate(
        self,
        algorithm: Any,
        env: Any,
        num_episodes: int,
    ) -> dict[str, float]:
        """评估模型"""
        ...
```

### 6.2 PettingZoo Adapter 边界

```
输入: HydraConfig (backend=pettingzoo)
内部:
  - 使用 pettingzoo + supersuit 创建 env
  - 使用手写 PPO（v2 用 EPyMARL 的 PPO 实现）
  - 调用 train() 循环
输出: TrainingMetrics + 模型文件 + MLflow artifact
```

**边界线**：PettingZoo adapter 只能调用 PettingZoo 的 env API 和 SuperSuit wrapper。不允许引入 BenchMARL 或 JaxMARL 的内部代码。

### 6.3 BenchMARL Adapter 边界

```
输入: HydraConfig (backend=benchmarl)
内部:
  - 翻译 HydraConfig → BenchMARL YAML config
  - 调用 BenchMARL 的 CLI 或 Python API
  - 监控 BenchMARL 的输出目录
输出: TrainingMetrics + 模型文件 + MLflow artifact
```

**边界线**：BenchMARL adapter 只能通过 BenchMARL 的公开 API（`benchmarl.run()` 或 subprocess CLI）进行交互。不修改 BenchMARL 源码。

### 6.4 JaxMARL Adapter 边界

```
输入: HydraConfig (backend=jaxmarl)
内部:
  - 创建 JaxMARL 环境
  - 使用 JaxMARL 内置的 baseline 算法
  - 利用 JAX vmap 做向量化训练
输出: TrainingMetrics + 模型文件 + MLflow artifact
```

**边界线**：JaxMARL adapter 只使用 JaxMARL 的环境和 baseline。不允许混用其他 backend 的算法。

---

## 7. LLM 节点的输入输出

### 7.1 Planner（实验设计）

**System prompt**：
```
你是一个 MARL 实验设计专家。用户描述了一个研究目标。
请设计一个完整的实验方案，包括：
1. 选择合适的环境
2. 确定算法
3. 设计 reward shaping（如果需要）
4. 设计 curriculum（如果需要）
5. 设定成功标准
```

**输入**：
```python
{
    "user_goal": "研究多智能体在协作导航任务中，奖励稀疏性对收敛速度的影响",
    "available_environments": ["mpe/simple_spread_v3", "mpe/simple_push_v3", ...],
    "available_algorithms": ["ippo", "mappo", "qmix", ...],
    "previous_experiments": [...],  # 历史实验的摘要
}
```

**输出** (structured JSON)：
```json
{
    "environment": "mpe/simple_spread_v3",
    "num_agents": 3,
    "algorithm": "ippo",
    "num_episodes": 5000,
    "reward_shaping": {
        "enabled": false,
        "reasoning": "先跑 baseline，再对比 reward shaping"
    },
    "curriculum": null,
    "success_criteria": "episode_reward_mean < -10（越小越好）且 1000 episodes 内收敛",
    "ablation_experiments": [...]
}
```

### 7.2 Analyzer（失败诊断）

**System prompt**：
```
你是一个 MARL 训练诊断专家。给定训练曲线和一些元数据，
请分析实验中可能出现的问题。常见问题包括：
- reward sparse：奖励信号太稀疏，导致学习缓慢
- credit assignment：多智能体间的信用分配问题
- exploration insufficient：探索不足
- hyperparameter suboptimal：超参不合适
- environment difficulty：环境难度过高或过低
```

**输入**：
```python
{
    "episode_rewards": [0.1, 0.2, 0.15, ...],     # 训练曲线
    "episode_lengths": [25, 24, 25, ...],
    "config": HydraConfig,
    "convergence_episode": None,                    # None = 未收敛
    "final_episode_reward_mean": -45.2,
}
```

**输出** (structured JSON)：
```json
{
    "summary": "训练未收敛。episode reward 在第 500 episode 后停滞在 -45 附近，波动不大，表明策略未学会有效协作。",
    "severity": "critical",
    "issues": [
        "reward 稀疏：agents 只在全部到达目标时获得正奖励，中间无引导信号",
        "信用分配困难：3 个 agent 同时行动，难以区分个体贡献",
        "探索不足：epsilon greedy 衰减过快"
    ],
    "possible_causes": [
        "环境 reward 结构本身稀疏",
        "IPPO 在 cooperative 场景中信用分配能力有限",
        "num_agents=3 增加了协调难度"
    ],
    "evidence": "episode_reward 曲线：前 200 episode 有轻微上升（-200→-100），之后 300 episode 完全平台化。episode_length 始终为 max_cycles=25，说明 agent 从未完成任何任务。",
    "failure_attribution": "reward_sparse"
}
```

### 7.3 Recommender（实验推荐）

**System prompt**：
```
你是一个 MARL 实验改进推荐专家。基于诊断报告和历史实验记录，
请推荐下一轮实验的改进方向。
```

**输入**：
```python
{
    "diagnosis": DiagnosisReport,
    "previous_recommendations": [...],  # 本轮之前的推荐（避免重复）
    "available_tools": ["reward_shaping", "curriculum", "hyperparameter_tuning", "algorithm_switch"]
}
```

**输出** (structured JSON)：
```json
{
    "recommendations": [
        {
            "action": "modify_reward_shaping",
            "rationale": "当前环境 reward 稀疏。建议添加 distance-based reward shaping：每个 agent 获得 -distance_to_nearest_landmark 作为辅助奖励。这是 MARL 中解决 reward sparse 的标准做法。",
            "expected_impact": "预期在 1000 episode 内观察到明确的学习趋势。",
            "config_delta": {
                "reward_shaping.enabled": true,
                "reward_shaping.type": "distance_based",
                "reward_shaping.scale": 0.1
            }
        },
        {
            "action": "adjust_curriculum",
            "rationale": "...",
            "expected_impact": "...",
            "config_delta": {...}
        }
    ]
}
```

---

## 8. 失败诊断机制

### 8.1 自动触发条件

| 条件 | 诊断级别 |
|------|---------|
| `final_episode_reward_mean` 未达到 `success_criteria` | `warning` |
| 训练曲线最后 20% 区间无显著改善（斜率 < threshold） | `critical` |
| `episode_length` 始终 = `max_cycles` | `critical` |
| reward 方差过大（CV > 1.0） | `warning` |
| NaN loss detected | `critical`（直接标记 ERROR） |

### 8.2 诊断信息来源

1. **MLflow metrics**：episode_reward, episode_length, loss, grad_norm
2. **训练日志**：stdout/stderr 中的 warning/error
3. **配置快照**：环境参数、算法超参
4. **LLM 先验知识**：从 prompt 注入的常见 MARL 失败模式

### 8.3 诊断报告格式

见 Analyzer 输出 schema。

---

## 9. 下一轮实验推荐机制

### 9.1 推荐策略

```
优先级 1：修复 critical 问题（reward shaping、hyperparameter tuning）
优先级 2：探索改进方向（curriculum、算法切换）
优先级 3：ablation（消融实验，验证各组件贡献）
```

### 9.2 推荐历史追踪

Recommender 接收 `previous_recommendations` 列表，避免重复推荐。如果上一轮的推荐已经被应用但问题未解决，Recommender 应考虑更激进的方案。

### 9.3 人工审核点（可选）

`configs/agent/default.yaml` 中 `require_approval: true` 时，Recommender 输出后暂停，等待用户确认再继续。

---

## 10. 目录结构映射

```
marl-benchpilot/
├── configs/                    # Hydra config
│   ├── config.yaml             # 主配置（defaults list）
│   ├── experiment/
│   ├── environment/
│   ├── algorithm/
│   ├── backend/
│   └── agent/
├── docs/                       # 设计文档（本文档所在目录）
├── outputs/                    # 实验输出
│   └── run000/
│       ├── mlruns/
│       ├── logs/
│       └── report/
├── scripts/                    # 辅助脚本
│   └── setup_env.sh
├── src/
│   ├── cli.py                  # Typer CLI 入口
│   ├── agent/                  # LangGraph Agent
│   │   ├── graph.py            # StateGraph 定义
│   │   ├── state.py            # Pydantic State
│   │   ├── nodes/
│   │   │   ├── planner.py
│   │   │   ├── configurator.py
│   │   │   ├── executor.py
│   │   │   ├── analyzer.py
│   │   │   ├── recommender.py
│   │   │   └── reporter.py
│   │   └── tools/
│   │       ├── run_experiment.py
│   │       ├── query_mlflow.py
│   │       └── llm_client.py
│   ├── adapters/
│   │   ├── base.py             # BaseAdapter
│   │   ├── pettingzoo_adapter.py
│   │   ├── benchmarl_adapter.py
│   │   └── jaxmarl_adapter.py
│   ├── envs/
│   │   ├── base.py             # EnvWrapper
│   │   ├── pettingzoo_env.py
│   │   └── env_registry.py
│   ├── schemas/                # Pydantic schemas
│   │   ├── state.py
│   │   ├── experiment.py
│   │   ├── llm_response.py
│   │   └── result.py
│   └── utils/
│       ├── config.py           # Hydra 工具函数
│       ├── mlflow_utils.py     # MLflow 工具函数
│       └── logging_utils.py
└── tests/
    ├── test_state.py
    ├── test_adapter.py
    └── test_llm_nodes.py
```
