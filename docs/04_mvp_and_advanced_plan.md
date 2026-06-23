# MVP 与进阶计划

> 文档版本：v0.1 | 日期：2026-06-23 | 阶段：Phase 0 设计

## MVP 总览

| 阶段 | 目标 | 预计时间 | 核心交付 | 状态 |
|------|------|----------|----------|------|
| **MVP v1** | 空壳跑通全链路 | 3 天 | LangGraph + PettingZoo random | 🔲 待开始 |
| **v2** | 真实 MARL baseline | 1 周 | IPPO/MAPPO + 可对比实验 | 🔲 规划中 |
| **v3** | 标准化实验矩阵 | 1 周 | BenchMARL 多环境/多算法 | 🔲 规划中 |
| **v4** | LLM 辅助实验设计 | 1-2 周 | reward shaping / curriculum | 🔲 规划中 |

---

## MVP v1：空壳跑通全链路（3 天）

### 目标

用最小的依赖和实现，验证 Agent 工作流的端到端可行性。

### 范围

- **LangGraph**：完整的 StateGraph（Planner → Configurator → Executor → Analyzer → Recommender）
- **PettingZoo**：仅创建环境，使用 random/heuristic agent 交互
- **Hydra**：完整的 config schema，支持 CLI 覆盖
- **MLflow**：参数/metrics 记录，本地 UI
- **Typer**：`benchpilot run` 命令
- **Pydantic**：State 和 config 的 schema 校验

**不包含**：任何真实 RL 训练、BenchMARL、JaxMARL、LLM reward shaping。

### 文件清单

| 文件 | 功能 | 预计行数 |
|------|------|----------|
| `src/cli.py` | Typer CLI 入口 | 50 |
| `src/agent/state.py` | Pydantic State schema | 80 |
| `src/agent/graph.py` | LangGraph StateGraph | 100 |
| `src/agent/nodes/planner.py` | LLM 实验设计（mock） | 60 |
| `src/agent/nodes/configurator.py` | Hydra config 生成 | 50 |
| `src/agent/nodes/executor.py` | 环境创建 + random agent 交互 | 80 |
| `src/agent/nodes/analyzer.py` | 结果分析（mock） | 50 |
| `src/agent/nodes/recommender.py` | 推荐（mock） | 40 |
| `src/adapters/base.py` | Adapter 基类 | 30 |
| `src/adapters/pettingzoo_adapter.py` | PettingZoo adapter | 100 |
| `src/envs/base.py` | Env wrapper 基类 | 40 |
| `src/envs/pettingzoo_env.py` | PettingZoo 环境封装 | 60 |
| `src/schemas/state.py` | State schema 定义 | 80 |
| `src/schemas/experiment.py` | Experiment config schema | 60 |
| `configs/config.yaml` | 主 Hydra config | 20 |
| `configs/experiment/default.yaml` | 实验配置 | 15 |
| `configs/environment/mpe_simple_spread.yaml` | 环境配置 | 15 |
| `configs/algorithm/random.yaml` | Random agent 配置 | 10 |
| `configs/backend/pettingzoo.yaml` | PettingZoo 后端配置 | 10 |
| `configs/agent/default.yaml` | Agent 工作流配置 | 15 |
| `tests/test_state.py` | State schema 单元测试 | 40 |
| `tests/test_adapter.py` | Adapter 单元测试 | 40 |

**总计：约 1000 行代码 + 测试**

### 验收标准

- [ ] `python -m src.cli run --config configs/config.yaml` 能完整执行，无报错
- [ ] PettingZoo 环境（simple_spread_v3）能创建并 reset
- [ ] Random agent 能完成 10 个 episode 的交互
- [ ] MLflow 能记录参数和 metrics
- [ ] `mlflow ui` 能在本地打开并查看实验
- [ ] Hydra config 能通过命令行覆盖（`--config environment.num_agents=5`）
- [ ] 所有 Pydantic schema 通过校验
- [ ] `pytest tests/` 全部通过
- [ ] 输出目录结构符合 `outputs/run001/` 规范

### 风险

| 风险 | 概率 | 缓解 |
|------|------|------|
| PettingZoo API 版本不兼容 | 中 | 锁定 `pettingzoo==1.24.x` |
| LangGraph 0.x API 变化 | 中 | 参考官方 quickstart，不使用实验性 API |
| MLflow 本地模式设置问题 | 低 | 已有经验 |
| Hydra 输出目录与 runXXX 冲突 | 低 | 已设计方案 |

---

## v2：真实 MARL Baseline（1 周）

### 目标

接入第一个真实的 MARL 算法（IPPO/MAPPO），能够跑 baseline 实验并产出训练曲线。

### 范围

- 接入 EPyMARL 的 IPPO 实现（或手写简化版 PPO）
- 完整的训练循环（env step → buffer → update）
- 真实的 MLflow 指标（episode_reward, loss, grad_norm）
- Analyzer 对真实训练曲线进行诊断（LLM）
- 支持多个环境的快速切换

### 文件清单

| 文件 | 功能 |
|------|------|
| `src/adapters/epymarl_adapter.py` | EPyMARL adapter |
| `src/algorithms/ppo.py` | 简化版 PPO 实现（fallback） |
| `src/agent/tools/run_experiment.py` | 真实训练执行工具 |
| `configs/algorithm/ippo.yaml` | IPPO 超参配置 |
| `configs/environment/mpe_simple_push.yaml` | 第二个环境 |
| `docs/experiments/exp001_baseline.md` | 实验报告 |

### 验收标准

- [ ] IPPO 在 simple_spread_v3 上能收敛（episode_reward 在 2000 episodes 内明显改善）
- [ ] 训练曲线写入 MLflow
- [ ] Analyzer 能正确识别「收敛正常」或「未收敛」
- [ ] 至少 2 个不同环境的 baseline 实验

### 风险

| 风险 | 概率 | 缓解 |
|------|------|------|
| IPPO 实现 bug（手写版） | 高 | 优先使用 EPyMARL 已验证的实现；手写版只做 fallback |
| 训练时间过长 | 中 | 使用 MPE（轻量环境），num_envs 不宜过大 |
| EPyMARL 依赖冲突 | 中 | 新 conda env |

---

## v3：接入 BenchMARL（1 周）

### 目标

接入 BenchMARL 标准化实验框架，获得多环境 + 多算法的实验矩阵能力。

### 范围

- BenchMARL adapter（翻译 Hydra config → BenchMARL YAML）
- 支持 BenchMARL 的全套环境（SMAC、MPE、VMAS、Overcooked）
- 支持 BenchMARL 的全套算法（IPPO、MAPPO、QMIX、MASAC、IDDPG）
- 多实验对比分析（LLM 辅助）
- rliable 统计分析

### 文件清单

| 文件 | 功能 |
|------|------|
| `src/adapters/benchmarl_adapter.py` | BenchMARL adapter |
| `configs/backend/benchmarl.yaml` | BenchMARL 后端配置 |
| `scripts/install_benchmarl.sh` | BenchMARL 安装脚本 |
| `docs/experiments/exp002_benchmarl_matrix.md` | 实验报告 |
| `src/tools/rliable_analysis.py` | rliable 统计分析 |

### 验收标准

- [ ] BenchMARL 能通过 adapter 正常启动
- [ ] 至少 3 个环境的实验（如 MPE spread + SMAC 3m + VMAS balance）
- [ ] 至少 3 个算法的实验（如 IPPO + MAPPO + QMIX）
- [ ] Analyzer 能对比不同环境的算法表现
- [ ] rliable 统计图（probability of improvement, interquartile mean）

### 风险

| 风险 | 概率 | 缓解 |
|------|------|------|
| BenchMARL 安装失败 | 中 | 预留充分时间；fallback 到 EPyMARL |
| SMAC 环境 license 问题 | 低 | 使用 SMACv2 |
| GPU 资源不足 | 中 | 使用小规模环境 + 短训练 |

---

## v4：LLM 辅助实验设计（1-2 周）

### 目标

实现项目的核心创新点：LLM 自动生成 reward shaping 和 curriculum learning 策略。

### 范围

- **Reward Shaping Generator**：LLM 读取环境描述 → 生成 Python reward 函数 → 注入训练
- **Curriculum Generator**：LLM 设计课程难度递进 → 生成 Hydra config 序列
- **闭环迭代**：Analyzer 诊断 → Recommender 推荐 → 新一轮实验自动执行
- **消融实验**：handcrafted reward vs LLM reward vs no shaping

### 文件清单

| 文件 | 功能 |
|------|------|
| `src/agent/nodes/reward_designer.py` | LLM reward shaping 生成 |
| `src/agent/nodes/curriculum_designer.py` | LLM curriculum 生成 |
| `src/tools/reward_injection.py` | 将 LLM reward 函数动态注入训练 |
| `configs/llm_prompts/reward_designer.yaml` | Reward designer prompt |
| `configs/llm_prompts/curriculum_designer.yaml` | Curriculum designer prompt |
| `docs/experiments/exp003_reward_shaping.md` | 实验报告 |
| `docs/experiments/exp004_curriculum.md` | 实验报告 |
| `docs/experiments/exp005_ablation.md` | 消融实验报告 |

### 验收标准

- [ ] LLM 能为 simple_spread_v3 生成合理的 reward shaping 函数
- [ ] LLM-reward 训练的实验结果**不差于** handcrafted reward，且在 sparse reward 场景下有改善
- [ ] LLM 能生成合理的 curriculum 阶段
- [ ] Curriculum 训练的实验结果有加速收敛的证据
- [ ] 完整的消融实验报告（至少对比 3 种 reward 策略 × 2 种 curriculum 策略）
- [ ] 系统能自动完成 3 轮以上「诊断→推荐→执行」闭环

### 风险

| 风险 | 概率 | 缓解 |
|------|------|------|
| LLM 生成的 reward 函数有 bug（语法错误/NaN） | 高 | 语法检查（`ast.parse` + sandbox exec）+ 运行时监控 + 自动 fallback |
| LLM reward 效果不比 handcrafted 好 | 中 | 本身也是发现——记录到报告中，分析原因 |
| 多轮迭代时间过长 | 中 | 限制每轮训练的 episode 数量（如 500） |
| LLM 生成的 curriculum 难度跳跃不合理 | 中 | 添加人工审查步骤（`require_approval: true`） |

---

## 未来方向（v4+，不属于本项目范围）

| 方向 | 说明 |
|------|------|
| Multi-backend 混合实验 | PettingZoo env + BenchMARL algorithm 的跨框架组合 |
| LLM-as-player | 将 LLM 作为 PettingZoo 中的一个 agent（zero-shot 决策） |
| 分布式实验 | 多 GPU / 多节点实验调度 |
| Web Dashboard | 前端展示实验矩阵和诊断报告 |
| 论文撰写 | 如果结果充分，整理为 workshop paper |

---

## 时间估算汇总

| 阶段 | 核心编码 | 调试 | 实验 | 文档 | 总计 |
|------|---------|------|------|------|------|
| MVP v1 | 2 天 | 1 天 | 0 | 含在设计中 | **3 天** |
| v2 | 3 天 | 2 天 | 2 天 | 1 天 | **~1 周** |
| v3 | 2 天 | 3 天 | 2 天 | 1 天 | **~1 周** |
| v4 | 3 天 | 3 天 | 4 天 | 2 天 | **~1.5 周** |
| **总计** | | | | | **约 3-4 周** |
