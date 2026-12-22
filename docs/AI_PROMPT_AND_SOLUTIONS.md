# AI Prompt 与问题解决记录

本文档**如实记录**完成本次「从零实现最小可用 Agent」任务时，我与 AI 助手的真实多轮协作 Prompt、设计取舍过程，以及开发和测试阶段实际暴露并解决的工程问题。

---

## 一、真实协作过程与 Prompt 记录

### 第 1 轮：明确题目要求与复用诉求

- **我的真实 Prompt**：
  - 粘贴完整的 Vibe Coding 题目要求（零 Agent 框架、4 步主循环、至少 3 个工具与注册/解析机制、多窗口独立 Session、Context 管理与基础压缩、异常处理与 Trace、测试用例与提交规范）。
  - 补充约束：*「这是我的面试题目，一道 vibecoding 的题目，要求后面能按照代码一行行讲清楚，所以你能复用我现有的 ai-service 就复用那边的代码，有什么问题问我即可」*。
- **AI 反馈与发现**：
  - 检查当前工作区 `d:\agent` 为空，未找到 `ai-service`；反问 `ai-service` 本地路径以及交互入口、解析协议、文档配套偏好。

### 第 2 轮：指向现有项目 + 追问核心概念

- **我的真实 Prompt**：
  - *「`@[d:\PythonProjects\ai-service]` 你先看，看完有问题再问我，Agent Runtime 这是什么」*。
- **AI 调研与对齐结果**：
  - 通读了 `ai-service` 的 `config/settings.py`、`utils/logger.py`、`service/llm_client.py`、`service/chat_session.py`、`service/tools.py`、`service/agent.py`、`controller/chat.py`、`tests/test_agent.py` 和 `docs/设计决策.md`。
  - 结合 `ai-service` 两条链路解释了 **Agent Runtime**：`service/agent_graph.py` 使用的 LangGraph 是现成框架运行时（本题禁用），而 `service/agent.py` 手写的 `for step in range(1, MAX_STEPS + 1)` 主循环 + 预算护栏本质上就是一个最小化的自研 Agent Runtime。
  - 盘点了可直接复用与需新建的边界，并提出 3 个确认项：是否新建独立仓库、交互入口选纯 CLI 还是 CLI+FastAPI、是否附带代码逐行讲解速查表。

### 第 3 轮：锁定边界，进入编码与测试

- **我的真实 Prompt**：
  - *「1可以，2纯cli吧，3需要」*。
- **执行与产出**：
  - 确认在 `d:\agent` 新建零框架依赖的独立项目，复用 `ai-service` 的编码与测试风格，剔除 LangGraph / FAISS / Redis 等重依赖。
  - 依次落地配置、日志、LLM 客户端、输出解析器、工具注册中心与 4 个内置工具、Session 管理、Context 安全压缩、Agent Runtime 主循环、纯 CLI 多窗口入口，以及 24 条离线 `pytest` 用例（`pytest -v` 全部通过）。

### 第 4 轮：如实沉淀文档与补齐核心代码行尾注释

- **我的真实 Prompt**：
  - 要求 `AI_PROMPT_AND_SOLUTIONS.md` 按真实协作与排错过程书写，并为重要源码补齐清晰的行尾注释，便于逐行复盘与讲解。
- **执行与产出**：
  - 将本文档按真实协作过程与实际发现的问题如实重写；
  - 为核心 Python 文件的关键代码行补齐行尾注释，并重跑 `pytest -v` 确认全部 24 条测试通过。

---

## 二、开发与复用过程中实际遇到的问题与解决记录

### 1. 复用 `ai-service/config/settings.py` 时的启动强依赖问题
- **实际情况**：原 `ai-service/config/settings.py` 把 `deepseek_api_key: str` 设为必填并在模块 import 阶段实例化 `OpenAI(...)`。放到新仓库后，如果面试官从 GitHub 拉取代码但尚未创建 `.env`，直接运行 `pytest` 就会在导入阶段报错。
- **解决**：`config/settings.py` 中 `llm_api_key` 默认空串；`agent/llm_client.py` 改为懒加载 `_get_client()`，仅在真正发起外部模型请求时校验 Key 并给出明确提示，确保无 `.env` 也能直接跑通全部离线单测。

### 2. 复用 `ai-service/service/agent.py` 时发现的 `json.loads` 未容错隐患
- **实际情况**：阅读原 `ai-service/service/agent.py` 第 127 行时，发现直接执行 `args = json.loads(tc.function.arguments)` 而未做异常捕获；一旦模型吐出截断 JSON 或数组而非对象，主循环会直接崩溃。
- **解决**：单独拆出 `agent/parser.py`，在 `_parse_single_tool_call()` 中捕获 `JSONDecodeError` 并校验顶层类型为 `dict`，异常时不崩，而是记录 `parse_error` 并作为 `role="tool"` 回填给模型自纠（计入 `max_regen` 预算）。

### 3. 编写 `agent/context.py` 首版时发现的并行工具摘要错位 Bug
- **实际情况**：第一版 `_format_turns_for_summary()` 在压缩旧轮次时，遇到 `role == "tool"` 直接把结果拼接到 `tools_brief[-1]`。回看代码时意识到：如果同一轮模型并行发起了 2 个工具调用（例如同时查 `weather` 和 `todo`），第一条 `tool` 结果会被错挂到第二个工具后面。
- **解决**：立刻改写为维护 `call_id_to_idx` 字典，严格按 `tool_call_id` 把工具输出精准关联回对应的调用记录。

### 4. 上下文压缩与中途超限中止的 OpenAI 消息协议约束
- **实际情况**：OpenAI 兼容协议要求每条带 `tool_calls` 的 `assistant` 消息后面必须紧跟所有对应 `tool_call_id` 的 `role="tool"` 消息，否则直接报 HTTP 400。在两种场景下极易踩坑：
  1. 压缩时按固定条数硬切 `messages[-N:]`；
  2. 单轮工具调用在 `for tc in parsed.tool_calls` 中途触发 `max_tool_calls` 或 `max_regen` 提前退出。
- **解决**：
  1. `agent/context.py` 实现 `split_into_atomic_turns()`，只按完整原子轮次折叠早期历史；
  2. `agent/runtime.py` 使用临时 `turn_messages` + `_finalize(..., commit_full_turn=...)`，正常完成提交完整轨迹，异常/超限中止只提交干净的 `[user, fallback_assistant]`，并在 `tests/test_session_context.py` 中用 `_assert_tool_protocol_valid()` 强校验。

### 5. Windows 环境下工具超时控制的阻塞陷阱
- **实际情况**：延续 `ai-service` 的 `ADR-08` 经验，Windows 不支持 `signal.SIGALRM`，采用 `ThreadPoolExecutor` + `future.result(timeout=...)`。但如果写成 `with ThreadPoolExecutor() as ex:`，超时退出 `with` 时会调用 `shutdown(wait=True)`，导致主线程依然傻等卡死线程结束。
- **解决**：在 `agent/runtime.py` 的 `_execute_with_timeout()` 中显式 `try ... finally: executor.shutdown(wait=False, cancel_futures=True)`，并用 `test_tool_timeout_guard_does_not_hang` 实测 1 秒慢任务可在 0.15 秒准时返回。

### 6. Schema 校验与计算器工具的两个细节防线
- **实际情况**：
  1. Python 中 `isinstance(True, int)` 为 `True`，普通 `isinstance` 检查会让布尔值绕过 `integer/number` 校验；
  2. `calculator` 若直接用 `eval()` 会引入任意代码执行和大指数 DoS 风险。
- **解决**：
  1. `agent/tool_registry.py` 的 `_check_json_type()` 对 `integer/number` 显式加 `and not isinstance(value, bool)`；
  2. `agent/builtin_tools.py` 使用 `ast.parse(..., mode="eval")` 白名单递归求值，并拦截除零和指数绝对值超过 1000 的表达式。
