# MARL-BenchPilot

**面向多智能体强化学习的 LLM 辅助实验基准智能体**

## 一句话定位

MARL-BenchPilot 是一个**科研型个人项目**（非产品、非论文），目标是构建一个基于 LangGraph 的科研 Agent 工作流，通过 LLM 辅助实现「从自然语言研究目标 → 可复现 MARL 实验 → 失败诊断与迭代」的自动化闭环。系统以 PettingZoo / BenchMARL / JaxMARL 为后端，以 Hydra + MLflow 为实验管理基础设施，最终产出一套可展示的 benchmark 数据与分析报告。

## 为什么这是一个科研型个人项目？

- **不是脚本**：系统设计遵循 Agent 架构（LangGraph StateGraph），有明确的 State、Node、Edge、Tool 设计，而非线性脚本串联。
- **不是复现**：不满足于跑通别人的代码。项目核心创新在于「LLM 辅助实验设计」（reward shaping 生成、curriculum 生成、失败归因），这是 MARL 学术界正在探索但尚未标准化的方向。
- **不是产品**：不追求 UI、部署、并发、规模化，只追求**实验可复现性**和**分析深度**。
- **对标保研面试**：项目刻意留有大量设计决策、tradeoff 分析、失败案例记录，这些都是面试时可以展开讲的材料。

## 技术栈

| 层级 | 技术 | 用途 | 状态 |
|------|------|------|------|
| Agent 框架 | LangGraph | 科研工作流编排（状态图 + LLM 节点） | 设计中 |
| LLM 后端 | DeepSeek v4 Pro（通过 10818 CC Switch） | 实验设计、诊断、报告生成 | 已就绪 |
| MARL 环境 | PettingZoo, JaxMARL | 标准多智能体环境 | 设计中 |
| MARL 实验框架 | BenchMARL, EPyMARL | 标准化训练与 baseline | 规划中 |
| 配置管理 | Hydra | 实验配置的分层管理与覆盖 | MVP 阶段 |
| 实验追踪 | MLflow | 参数、指标、artifact 版本管理 | MVP 阶段 |
| CLI | Typer | 命令行入口 | MVP 阶段 |
| 数据校验 | Pydantic | State schema 与配置校验 | MVP 阶段 |
| RL 算法 | IPPO / MAPPO（后续接入） | baseline 算法 | 规划中 |

## MVP 路线（四阶段）

| 阶段 | 目标 | 预计时间 | 核心交付 |
|------|------|----------|----------|
| MVP v1 | LangGraph + PettingZoo random/heuristic baseline | 3 天 | 跑通 Agent 工作流全链路 |
| v2 | 接入 IPPO/MAPPO 真实 baseline | 1 周 | 可对比的 RL 训练实验 |
| v3 | 接入 BenchMARL 标准化实验 | 1 周 | 多环境/多算法矩阵实验 |
| v4 | LLM-reward shaping / curriculum generator | 1-2 周 | 核心创新点落地 |

详细计划见 `docs/04_mvp_and_advanced_plan.md`。

## 目录结构

```
marl-benchpilot/
├── configs/          # Hydra 实验配置文件
├── docs/             # 设计文档与调研报告
├── outputs/          # 实验输出（run000, run001, ...）
├── scripts/          # 辅助脚本
├── src/              # 核心代码
│   ├── agent/        # LangGraph Agent 定义
│   ├── adapters/     # MARL 后端适配器
│   ├── envs/         # 环境封装
│   ├── llm/          # LLM 接口封装
│   └── utils/        # 工具函数
├── tests/            # 单元测试
├── CLAUDE.md         # Claude Code 工作规范
├── README.md         # 本文件
└── .gitignore
```

## 免责声明

本项目为**个人研究训练项目**，不声称任何学术贡献。所有实验结果仅供学习与面试展示用途。任何引用外部论文的工作均会明确标注来源。
