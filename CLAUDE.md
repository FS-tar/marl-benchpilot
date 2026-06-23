# CLAUDE.md — MARL-BenchPilot 项目 Claude Code 工作规范

> 本文件为 Claude Code 在此项目中的行为准则。
> 任何对话开始时，Claude 应首先阅读本文件。

## 核心原则

### 1. 不删除文件

**禁止**使用 `rm`、`rm -rf`、`git rm` 或任何形式的文件删除命令。即使文件看似"多余"，也应保留并记录原因。所有历史文件都有可能在面试时作为"设计迭代证据"展示。

如确需清理，请与用户确认后由用户手动操作。

### 2. 不跑长训练

**禁止**运行任何训练脚本（包括 `python train.py`、`python -m src.*` 等），除非用户明确要求。默认假设所有对 MARL 环境的调用仅限于：

- 环境创建与 reset（验证环境可用）
- 单步 step（验证 API 正确）
- 随机 agent 交互（验证 adapter 正确）

实际的 RL 训练（PPO/MAPPO 等）**不在 Claude Code 会话中运行**。

### 3. 所有实验输出必须归档到 outputs/runXXX

- 当前实验保留在 `outputs/run000/`，后续实验递增编号。
- 每次产生实验产物（配置快照、日志、MLflow 数据、图表），必须保存在对应 `outputs/runXXX/` 下。
- 每次会话开始时应确认当前 run 编号。

### 4. 文档使用中文

所有 Markdown 文档（`docs/` 目录下）、README、注释说明均使用**中文**撰写。代码中的 docstring 可使用英文（便于与国际社区接轨），但模块级说明和设计文档必须用中文。

### 5. Commit 要小步提交

- 每次完成一个逻辑上独立的变更后立即 commit。
- Commit message 格式：`[类型]: 简短描述`，类型包括 `docs`、`feat`、`fix`、`chore`、`refactor`。
- 示例：
  - `docs: design marl-benchpilot research project`
  - `feat: add langgraph state schema`
  - `fix: correct hydra config interpolation`
- 禁止一个 commit 包含不相关的多个改动。

### 6. 环境约束

- **不要修改**：模型、代理、CC Switch Bridge 配置、VSCode 配置、WSL 配置。
- **不要修改**：`~/.bashrc`、`~/.profile`、`~/.zshrc` 等 shell 配置文件。
- **不要克隆**：大型仓库（如 BenchMARL、EPyMARL、JaxMARL 等完整源码）。如需参考 API，使用 `pip show`、`python -c "import xxx; help(xxx)"` 或在线查阅文档。
- **不要安装**：`torch`、`jax`、`ray` 等大型依赖，除非用户明确要求且对应 MVP 阶段需要。
- **禁止**泄露任何真实的 API key 或 token。

### 7. 代码质量

- 所有新代码必须通过 Pydantic 校验。
- 所有 Hydra config 必须有对应的 dataclass/BaseModel schema。
- 所有 LangGraph Node 必须有明确的输入输出类型注解。
- 单元测试放在 `tests/` 目录，文件名对应 `src/` 中的模块。

### 8. 会话初始化流程

每次会话开始时，Claude 应执行：

1. 读取本文件 `CLAUDE.md`。
2. 确认当前 `outputs/runXXX` 编号。
3. 列出当前 git 状态。
4. 复述用户目标，确认理解一致后再开始工作。

## 当前会话状态

- 项目阶段：**调研与设计阶段**（Phase 0）
- 当前 run：`outputs/run000/`
- 允许操作：文档撰写、调研、架构设计、schema 定义、少量验证性代码（不跑训练）
- 禁止操作：安装大型依赖、跑训练、删除文件
