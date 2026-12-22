# Minimal Viable Agent（从零手写最小可用 Agent Runtime）

一个**零 Agent 框架依赖**（不使用 LangGraph / OpenHands / OpenClaw / PI）的最小可用 Agent 实现，完整覆盖 **Think-Act-Observe 主循环、工具注册与 Schema 校验、LLM 输出解析、多窗口 Session 隔离、Context 上下文与基础压缩、四层安全预算、跨平台超时熔断、执行 Trace 与自动化测试**。

> **安全说明**：仓库中不包含任何真实 LLM API Key。所有密钥均通过本地 `.env` 或系统环境变量注入，`.gitignore` 已屏蔽 `.env` / `key.env` 等敏感文件。

---

## 一、快速开始与运行方式

### 1. 环境准备

要求 Python 3.10+。

```bash
# 创建并激活虚拟环境（Windows PowerShell 示例）
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 安装最小依赖（仅 openai、pydantic、pydantic-settings、pytest）
pip install -r requirements.txt
```

### 2. 运行离线自动化测试（无需 API Key）

测试全部基于确定性 `FakeLLMClient` 驱动，零费用、可在无网络/无 Key 环境下直接复现全部核心场景：

```bash
pytest -v
```

### 3. 配置环境变量并启动交互式 CLI

```bash
# 复制环境变量模板，并填入自己的 API Key（支持 DeepSeek / OpenAI / Qwen 等 OpenAI 兼容接口）
copy .env.example .env
# 编辑 .env，设置 LLM_API_KEY=...

# 启动纯 CLI 多窗口交互终端
python cli.py
```

### 4. 多窗口独立 Session 交互示例

启动 `python cli.py` 后，默认进入 `window-1`：

```text
[window-1] 你> 帮我查一下北京今天天气，如果下雨就记个带伞待办
Agent> 北京今天小雨转阴，气温 12°C ~ 19°C，已帮你记录待办 [#1]：带伞出门。
[trace=a1b2c3d4 | status=ok | steps=3 | tools=['weather', 'todo'] | 1420ms]

[window-1] 你> /switch window-2
Agent> 已切换到会话 [window-2]（累计 0 轮，当前保留 0 条消息）

[window-2] 你> 帮我查一下周报怎么写，再记一个周五前交周报的待办
Agent> 建议采用 STAR + 量化成果四段式结构……已记录待办 [#1]：周五前提交周报。

[window-2] 你> /switch window-1
Agent> 已切换到会话 [window-1]（累计 1 轮，当前保留 6 条消息）

[window-1] 你> 那明天天气呢？顺便看看我这个窗口记的待办
Agent> 北京明天转晴……你当前窗口的待办为 [#1] 带伞出门（与 window-2 完全隔离）。
```

常用 CLI 命令：

| 命令 | 说明 |
|---|---|
| `/switch <窗口名>` | 切换或新建独立 Session（如 `/switch window-2`） |
| `/sessions` | 查看所有会话窗口的轮次、消息数与压缩状态 |
| `/trace` | 查看当前窗口最近一次执行的完整 Trace（思考、工具、耗时、Token） |
| `/history` | 查看当前窗口保留在上下文中的近期消息 |
| `/memory` | 查看当前窗口的压缩历史记忆摘要 |
| `/todos` | 查看当前窗口专属的待办列表 |
| `/tools` | 查看已注册的全部工具声明 |
| `/reset` | 清空当前窗口的对话历史、记忆摘要与待办 |
| `/quit` | 退出 CLI |

---

## 二、系统架构设计

### 1. 整体执行流程

```mermaid
flowchart TD
    U["Step 1: 接收用户输入 (session_id, text)"] --> S["SessionManager 定位独立 Session"]
    S --> C1["ContextManager.maybe_compress()<br/>超限时按原子轮次压缩早期对话"]
    C1 --> B["ContextManager.build_messages()<br/>System + Memory摘要 + 近期轮次 + 本轮消息"]
    B --> L["LLMClient.chat(messages, tools=schemas)"]
    L --> P["Step 2: parse_llm_output(choice)<br/>提取 thought / tool_calls / final_answer"]
    P -->|"无 tool_calls"| F["正常收口: 写入 Session + RunTrace + 日志"]
    P -->|"包含 tool_calls"| T["Step 3: 遍历工具调用<br/>预算检查 -> Schema校验 -> 超时熔断/重试"]
    T --> R["Step 4: 截断工具输出并以 role=tool 回填"]
    R -->|"未达 max_steps"| B
    R -->|"超过预算/步数上限"| A["优雅降级收口: 写入干净 fallback 避免污染 Session"]
```

### 2. 核心模块职责

| 模块 | 文件 | 职责 |
|---|---|---|
| 配置中心 | [config/settings.py](config/settings.py) | 基于 `pydantic-settings` 从 `.env` 读取 LLM 参数、四层预算与上下文阈值 |
| 日志系统 | [utils/logger.py](utils/logger.py) | 1MB 轮转文件日志（`logs/agent.log`），记录模型 Token、上下文压缩与每次 Run 摘要 |
| LLM 调用层 | [agent/llm_client.py](agent/llm_client.py) | 懒加载 OpenAI 兼容客户端，统一异常映射为 `LLMError`，支持 DeepSeek/OpenAI/Qwen |
| 输出解析器 | [agent/parser.py](agent/parser.py) | 提取 `thought`（`reasoning_content` / `<thought>` / 工具前说明）、容错解析 `tool_calls` JSON 或抽取 `final_answer` |
| 工具注册中心 | [agent/tool_registry.py](agent/tool_registry.py) | `ToolSpec` + `ToolRegistry`，统一导出 OpenAI Schema 并在执行前做严格类型/必填/枚举校验 |
| 内置工具集 | [agent/builtin_tools.py](agent/builtin_tools.py) | `calculator`（AST 安全求值）、`search`（Mock 知识库）、`weather`（Mock 天气）、`todo`（按 `session_id` 隔离待办） |
| 会话管理 | [agent/session.py](agent/session.py) | `Session` 与 `SessionManager`，隔离每个窗口的 `messages`、`memory_summary`、`traces` 与待办 |
| 上下文管理 | [agent/context.py](agent/context.py) | Token 估算、原子轮次切分、安全压缩（支持规则压缩与可选 LLM 摘要降级）、上下文组装 |
| 执行追踪 | [agent/trace.py](agent/trace.py) | `RunTrace` / `StepTrace` / `ToolCallTrace` 模型及 CLI 可视化渲染 |
| 核心运行时 | [agent/runtime.py](agent/runtime.py) | `AgentRuntime` 主循环、四层预算护栏、Windows 兼容线程池超时熔断、瞬态重试与协议安全收口 |

### 3. 四层安全预算与异常处理

1. **`max_steps`（默认 6）**：单次用户提问最多执行几轮“LLM 思考 → 工具调用”循环，防止死循环。
2. **`max_tool_calls`（默认 8）**：单轮提问内累计工具调用总次数上限（按次计数而非按轮计数，防止单步并行调用过多）。
3. **`max_regen`（默认 2）**：遇到坏 JSON 或 Schema 参数错误（`ToolError`）时，绝不无脑重试工具，而是将具体错误原因回填给模型自纠；连续超限即优雅终止。
4. **`max_retries`（默认 1）+ `tool_timeout`（默认 5.0s）**：非参数类的瞬态执行异常自动重试；使用 `ThreadPoolExecutor` 跨平台控制超时，超时后通过 `shutdown(wait=False)` 立即熔断不阻塞主线程。
5. **异常中止不污染 Session**：任何中途超限或异常退出时，`_finalize(..., commit_full_turn=False)` 只向 `session.messages` 写入干净的 `[user, fallback_assistant]`，杜绝残留孤立 `assistant(tool_calls)` 导致下一轮调用 API 报 HTTP 400。

---

## 三、Context 准入原则与 Memory 的召回时机、放置方式说明

### 1. 哪些信息进入 Context，哪些不进？

| 信息类型 | 是否进入 LLM Context | 处理策略与原因 |
|---|---|---|
| 用户输入（`user`） | 进入 | 对话意图核心来源，近期保留原文，早期折叠进摘要 |
| 最终回复（`assistant`） | 进入 | 保持对话连贯性与状态承诺，近期保留原文，早期折叠进摘要 |
| 工具调用与结果（`assistant(tool_calls)` + `tool`） | 进入（受控） | 近期轮次完整保留以支持多轮追问（如“那明天呢？”）；单条结果超过 `max_tool_output_chars` 自动截断；早期轮次提炼为关键事实存入摘要 |
| Agent 思考过程（`thought` / `reasoning_content`） | **不进入后续 Context** | 完整写入 `RunTrace` 与日志供调试审计，但**不回灌**到历史 `messages` 中——避免 Token 快速膨胀与旧思维链误导后续决策（亦符合 DeepSeek 官方多轮 API 建议） |
| Trace 元数据（`trace_id` / 耗时 / 重试次数） | 不进入 | 仅用于可观测性与排障，与对话语义无关 |

### 2. Memory 的分类、召回时机与放置方式

本系统区分两类会话记忆，采用**「自动常驻摘要 + 工具按需召回」**双轨机制：

#### （1）两类 Memory
- **对话压缩摘要记忆（`session.memory_summary`）**：存储因上下文过长而被移出近期窗口的早期对话要点（用户目标、历史查询结论、决策事实）。
- **结构化领域状态记忆（`TodoStore[session_id]`）**：存储当前窗口精确的待办条目列表（编号、标题、优先级、完成状态）。

#### （2）召回时机（When）
1. **压缩摘要记忆 —— 每轮请求组装时自动召回**：
   - 在 `AgentRuntime.run()` 的每一个 Step 调用 `ContextManager.build_messages(session, turn_messages)` 时，只要 `session.memory_summary` 非空，就会自动召回并注入本次请求上下文，确保即使对话已进行十几轮，模型依然记得早期的背景设定与关键事实。
2. **结构化待办记忆 —— 由 LLM 按需主动召回**：
   - 不把完整待办列表无脑硬塞进每一轮 System Prompt（避免用户在问天气/算数学时浪费 Token 并引入无关干扰）；
   - 当用户追问“我记了哪些待办？”或需要增删改查时，模型基于工具 Schema 自主调用 `todo(action="list")`，实现**按需精准召回**。
3. **记忆写入与更新时机（压缩触发点）**：
   - 每次对话轮次开始前与提交后，均调用 `ContextManager.maybe_compress(session)`；
   - 当 `len(session.messages) > max_history_messages` **或** 估算 Token 数超过 `max_context_tokens` 时触发压缩：按**原子轮次（Atomic Turn）**切分，完整保留最近 `keep_recent_turns` 轮，将更早的完整轮次合并进 `session.memory_summary`（默认确定性规则压缩；开启 `COMPRESS_USE_LLM=true` 时优先用 LLM 摘要，失败自动降级规则压缩）。

#### （3）放置方式（Where）

发给 LLM 的 `messages` 数组严格遵循以下 4 段顺序：

```text
Index 0      : {"role": "system", "content": DEFAULT_SYSTEM_PROMPT}
               └─ 固定静态前缀：行为准则不变，最大化利用大模型服务端 Prefix / KV-Cache

Index 1      : {"role": "system", "content": "以下是本会话较早轮次的压缩记忆摘要...\n{memory_summary}"}
               └─ 仅在 memory_summary 非空时插入：
                  1) 位于静态 System 之后，不破坏第 0 条前缀稳定性；
                  2) 位于近期原始对话之前，保持严格的“远期记忆 -> 近期对话 -> 当前输入”时间序；
                  3) 显式声明“若与最新对话或工具结果冲突，以最新内容为准”，避免陈旧记忆压过新事实。

Index 2..k   : session.messages（最近 keep_recent_turns 个完整原子轮次）
               └─ 按原子轮次整体保留，绝不拆散 assistant(tool_calls) 与 role="tool" 配对

Index k+1..n : turn_messages（当前轮次的 user + 已执行的 tool_calls / tool）
               └─ 模型紧邻上下文，注意力权重最高，直接指导下一步决策
```

---

## 四、项目目录结构

```text
.
├── .env.example                    # 环境变量模板（无真实 Key）
├── .gitignore                      # 忽略 .env / key.env / .venv / logs / 缓存
├── pyproject.toml                  # pytest 配置
├── requirements.txt                # 最小依赖列表
├── cli.py                          # 纯 CLI 多窗口交互入口
├── config/
│   └── settings.py                 # pydantic-settings 集中配置
├── utils/
│   └── logger.py                   # 轮转文件日志
├── agent/
│   ├── llm_client.py               # OpenAI 兼容 LLM 客户端封装
│   ├── parser.py                   # LLM 输出解析器（思考 / 工具 / 答案）
│   ├── tool_registry.py            # 工具注册中心与严格 Schema 校验
│   ├── builtin_tools.py            # calculator / search / weather / todo
│   ├── session.py                  # 多窗口 Session 管理器
│   ├── context.py                  # Context 组装与原子轮次安全压缩
│   ├── trace.py                    # 结构化执行 Trace 与格式化输出
│   └── runtime.py                  # 核心 AgentRuntime 主循环
├── tests/
│   ├── helpers.py                  # FakeLLMClient 与假 Choice 构造器
│   ├── test_tools.py               # 工具注册、Schema 校验与 4 工具单测
│   ├── test_parser.py              # LLM 输出解析与坏 JSON 容错单测
│   ├── test_runtime.py             # 主循环、重试、超时、预算与 Trace 单测
│   ├── test_session_context.py     # 多窗口隔离、两类追问与安全压缩单测
│   └── test_cli.py                 # CLI 命令交互单测
└── docs/
    ├── AI_PROMPT_AND_SOLUTIONS.md  # AI Prompt 与问题解决记录
    └── ARCHITECTURE_QA.md          # 架构题目回答：Agent 与后端数据一致性设计
```

---

## 五、相关文档

- AI 辅助开发 Prompt 与问题解决记录：[docs/AI_PROMPT_AND_SOLUTIONS.md](docs/AI_PROMPT_AND_SOLUTIONS.md)
- 架构题目回答（Agent 与后端数据一致性设计）：[docs/ARCHITECTURE_QA.md](docs/ARCHITECTURE_QA.md)
