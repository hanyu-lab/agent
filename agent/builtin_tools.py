"""内置工具集（4 个工具：calculator / search / weather / todo）。

设计要点：
1. calculator：基于 Python AST 白名单实现安全四则与数学函数计算，绝不使用裸 eval()。
2. search：内置 Mock 知识检索库，按关键词匹配打分返回相关摘要。
3. weather：Mock 天气查询，贴合「窗口 1 查天气记待办」业务场景。
4. todo：按 session_id 隔离的待办管理（增/查/完成/删），确保窗口 1 与窗口 2 的待办互不串扰。
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass
from typing import Any

from agent.tool_registry import ToolError, ToolRegistry

# ── 1. 安全数学计算器（AST 白名单） ──────────────────────────────────────────

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "pow": pow,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return float(node.value)                                                                   # 仅放行数字常量，拒绝字符串与 bool
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:                                  # 二元算术运算（白名单内）
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:                                     # 防止 10**100000 之类的 DoS 算力攻击
            raise ToolError("BAD_ARGS", "指数过大，拒绝计算（绝对值上限 1000）")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:                   # 显式拦截除零，返回友好错误给模型
            raise ToolError("BAD_ARGS", "除数不能为 0")
        return float(_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:                              # 一元正负号（如 -5）
        return float(_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):                             # 函数调用仅允许白名单内纯数学函数
        func_name = node.func.id
        if func_name not in _SAFE_FUNCS:
            raise ToolError("BAD_ARGS", f"不支持的数学函数：{func_name}")
        if node.keywords:
            raise ToolError("BAD_ARGS", "计算器函数不支持关键字参数")
        call_args = [_eval_ast_node(a) for a in node.args]
        return float(_SAFE_FUNCS[func_name](*call_args))
    raise ToolError("BAD_ARGS", f"表达式包含不允许的语法元素：{type(node).__name__}")              # 拦截属性访问/导入/推导式等任意代码执行


def calculator_tool(expression: str) -> str:
    """安全计算数学表达式。"""
    expr = expression.strip()
    if not expr:
        raise ToolError("BAD_ARGS", "expression 不能为空")
    if len(expr) > 200:
        raise ToolError("BAD_ARGS", "expression 过长（上限 200 字符）")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as e:
        raise ToolError("BAD_ARGS", f"数学表达式语法错误：{e.msg}") from e

    value = _eval_ast_node(tree.body)
    if value.is_integer():
        return f"{expr} = {int(value)}"
    return f"{expr} = {round(value, 6)}"


# ── 2. Mock 知识/网页搜索工具 ────────────────────────────────────────────────

MOCK_SEARCH_CORPUS: list[dict[str, str]] = [
    {
        "title": "周报撰写规范（STAR + 量化成果）",
        "tags": "周报 模板 汇报 工作总结 写法",
        "snippet": "标准工程周报包含四部分：1) 本周核心产出（带量化指标，如延迟降低 30%）；2) 进展中的事项与里程碑；3) 风险与阻塞项（明确需要谁协助）；4) 下周 Top 3 优先级计划。",
    },
    {
        "title": "Agent Runtime 设计要点",
        "tags": "agent runtime loop react tool calling 架构",
        "snippet": "最小可用 Agent Runtime 由四层组成：主循环调度器（Think-Act-Observe）、LLM 输出解析器、工具注册与校验中心、以及带压缩能力的 Session/Context 管理器。",
    },
    {
        "title": "Context 压缩与 Memory 召回最佳实践",
        "tags": "context memory 压缩 摘要 上下文 token",
        "snippet": "上下文过长时应按原子轮次（user + assistant tool_calls + tool）切分，避免拆散 tool_call_id 配对导致 API 400；历史旧轮次压缩为摘要并置于 System Prompt 之后、近期原始对话之前。",
    },
    {
        "title": "北京与上海差旅出行贴士",
        "tags": "北京 上海 出差 天气 带伞 穿搭 交通",
        "snippet": "雨雪天气出行建议预留 30 分钟通勤冗余并随身携带折叠伞；北京春秋早晚温差常超过 10°C，建议洋葱式穿搭。",
    },
    {
        "title": "Python 异步与线程池超时控制",
        "tags": "python timeout 线程池 windows signal",
        "snippet": "Windows 不支持 signal.SIGALRM，跨平台工具超时控制推荐使用 ThreadPoolExecutor 配合 future.result(timeout=...) 进行熔断。",
    },
]


def _tokenize(text: str) -> set[str]:
    lowered = text.lower()
    # 英文单词/数字 + 中文单字/双字切片，保证简短中文查询也能稳健命中
    ascii_tokens = set(re.findall(r"[a-z0-9_]+", lowered))
    cjk_chars = re.findall(r"[\u4e00-\u9fff]", lowered)
    cjk_bigrams = {cjk_chars[i] + cjk_chars[i + 1] for i in range(len(cjk_chars) - 1)}
    return ascii_tokens | set(cjk_chars) | cjk_bigrams


def search_tool(query: str, top_k: int = 3) -> str:
    """在内置 Mock 知识库中按关键词检索最相关条目。"""
    q = query.strip()
    if not q:
        raise ToolError("BAD_ARGS", "query 不能为空")
    if top_k < 1 or top_k > 5:
        raise ToolError("BAD_ARGS", "top_k 取值必须在 1 到 5 之间")

    q_tokens = _tokenize(q)
    scored: list[tuple[int, dict[str, str]]] = []
    for doc in MOCK_SEARCH_CORPUS:
        haystack = f"{doc['title']} {doc['tags']} {doc['snippet']}"
        doc_tokens = _tokenize(haystack)
        overlap = len(q_tokens & doc_tokens)
        # 完整子串命中额外加权
        bonus = 5 if q.lower() in haystack.lower() else 0
        score = overlap + bonus
        if score > 0:
            scored.append((score, doc))

    scored.sort(key=lambda item: item[0], reverse=True)
    hits = scored[:top_k]
    if not hits:
        return f"未检索到与「{q}」直接相关的资料。"

    lines = [
        f"[{idx}] {doc['title']}\n    {doc['snippet']}"
        for idx, (_, doc) in enumerate(hits, start=1)
    ]
    return "\n".join(lines)


# ── 3. Mock 天气查询工具 ─────────────────────────────────────────────────────

MOCK_WEATHER_DATA: dict[str, dict[str, dict[str, str]]] = {
    "北京": {
        "today": {"condition": "小雨转阴", "temp": "12°C ~ 19°C", "wind": "北风 3 级", "advice": "有小雨，建议带伞并穿薄外套"},
        "tomorrow": {"condition": "晴", "temp": "10°C ~ 22°C", "wind": "微风", "advice": "天气转晴，适合户外活动，早晚偏凉"},
    },
    "上海": {
        "today": {"condition": "中雨", "temp": "16°C ~ 21°C", "wind": "东南风 4 级", "advice": "降雨明显，务必带伞并注意路滑"},
        "tomorrow": {"condition": "多云", "temp": "17°C ~ 24°C", "wind": "东风 3 级", "advice": "体感舒适，无需带伞"},
    },
    "深圳": {
        "today": {"condition": "雷阵雨", "temp": "24°C ~ 30°C", "wind": "南风 3 级", "advice": "午后有雷阵雨，建议随身带伞"},
        "tomorrow": {"condition": "多云间晴", "temp": "25°C ~ 31°C", "wind": "东南风 2 级", "advice": "气温偏高，注意防晒补水"},
    },
    "杭州": {
        "today": {"condition": "阴有阵雨", "temp": "15°C ~ 22°C", "wind": "东北风 3 级", "advice": "可能有短时阵雨，建议备伞"},
        "tomorrow": {"condition": "晴转多云", "temp": "14°C ~ 25°C", "wind": "微风", "advice": "适宜出行"},
    },
    "成都": {
        "today": {"condition": "阴", "temp": "14°C ~ 20°C", "wind": "微风", "advice": "体感微凉，无需带伞"},
        "tomorrow": {"condition": "小雨", "temp": "13°C ~ 18°C", "wind": "北风 2 级", "advice": "有小雨，出门请带伞"},
    },
}


def weather_tool(city: str, day: str = "today") -> str:
    """查询指定城市今天或明天的天气（Mock 数据）。"""
    normalized = city.strip().removesuffix("市")
    city_info = MOCK_WEATHER_DATA.get(normalized)
    if city_info is None:
        supported = "、".join(MOCK_WEATHER_DATA.keys())
        return f"暂未收录「{city}」的天气数据（当前支持城市：{supported}）。"

    info = city_info[day]
    day_label = "今天" if day == "today" else "明天"
    return (
        f"{normalized}{day_label}天气：{info['condition']}，气温 {info['temp']}，"
        f"{info['wind']}。出行建议：{info['advice']}。"
    )


# ── 4. 按 Session 隔离的待办工具 ─────────────────────────────────────────────

@dataclass
class TodoItem:
    item_id: int
    title: str
    done: bool = False
    priority: str = "normal"


class TodoStore:
    """按 session_id 物理隔离的内存待办存储，避免多窗口待办串味。"""

    def __init__(self) -> None:
        self._items_by_session: dict[str, list[TodoItem]] = {}                                     # key=session_id，每个窗口拥有独立待办列表
        self._next_id_by_session: dict[str, int] = {}                                              # 每个窗口待办编号独立从 #1 自增

    def add(self, session_id: str, title: str, priority: str = "normal") -> TodoItem:
        items = self._items_by_session.setdefault(session_id, [])                                  # 取当前窗口专属列表
        next_id = self._next_id_by_session.get(session_id, 1)
        item = TodoItem(item_id=next_id, title=title.strip(), done=False, priority=priority)
        items.append(item)
        self._next_id_by_session[session_id] = next_id + 1
        return item

    def list_items(self, session_id: str) -> list[TodoItem]:
        return list(self._items_by_session.get(session_id, []))

    def complete(self, session_id: str, item_id: int) -> TodoItem | None:
        for item in self._items_by_session.get(session_id, []):
            if item.item_id == item_id:
                item.done = True
                return item
        return None

    def delete(self, session_id: str, item_id: int) -> TodoItem | None:
        items = self._items_by_session.get(session_id, [])
        for idx, item in enumerate(items):
            if item.item_id == item_id:
                return items.pop(idx)
        return None

    def clear_session(self, session_id: str) -> None:
        self._items_by_session.pop(session_id, None)
        self._next_id_by_session.pop(session_id, None)


def create_default_registry(todo_store: TodoStore | None = None) -> tuple[ToolRegistry, TodoStore]:
    """创建并注册默认 4 个工具的注册表，返回 (registry, todo_store)。"""
    store = todo_store or TodoStore()
    registry = ToolRegistry()

    registry.register(
        name="calculator",
        description="计算数学表达式，支持加减乘除、乘方、括号及 sqrt/round/abs/min/max 函数。遇到数值计算时优先调用，不要心算。",
        parameters={
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "要计算的数学表达式，例如 '(128 + 64) * 3.5' 或 'sqrt(144)'",
                }
            },
            "required": ["expression"],
        },
        handler=calculator_tool,
    )

    registry.register(
        name="search",
        description="搜索内置知识库（包含周报模板、Agent 架构、上下文压缩、出差贴士等资料）。需要查阅规范或背景知识时调用。",
        parameters={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "检索关键词，例如 '周报模板' 或 'Context 压缩'",
                },
                "top_k": {
                    "type": "integer",
                    "description": "返回条数，1 到 5 之间，默认 3",
                },
            },
            "required": ["query"],
        },
        handler=search_tool,
    )

    registry.register(
        name="weather",
        description="查询指定城市今天或明天的天气与出行建议（支持北京、上海、深圳、杭州、成都）。",
        parameters={
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "城市名称，例如 '北京'、'上海'",
                },
                "day": {
                    "type": "string",
                    "enum": ["today", "tomorrow"],
                    "description": "查询日期：today（今天）或 tomorrow（明天），默认 today",
                },
            },
            "required": ["city"],
        },
        handler=weather_tool,
    )

    def todo_tool(
        action: str,
        title: str = "",
        item_id: int | None = None,
        priority: str = "normal",
        context: dict[str, Any] | None = None,                                                     # 由 Runtime 注入，不在 Schema 中暴露给 LLM
    ) -> str:
        session_id = (context or {}).get("session_id", "default")                                  # 从可信上下文取窗口 ID，杜绝跨窗口越权操作
        if action == "add":
            if not title.strip():
                raise ToolError("BAD_ARGS", "新增待办（action=add）必须提供非空 title")
            item = store.add(session_id, title=title, priority=priority)
            return f"已在当前会话记录待办 [#{item.item_id}]：{item.title}（优先级：{item.priority}）"

        if action == "list":
            items = store.list_items(session_id)
            if not items:
                return "当前会话暂无待办事项。"
            lines = [
                f"[#{it.item_id}] [{'x' if it.done else ' '}] {it.title}（优先级：{it.priority}）"
                for it in items
            ]
            return "当前会话待办列表：\n" + "\n".join(lines)

        if action == "complete":
            if item_id is None:
                raise ToolError("BAD_ARGS", "完成待办（action=complete）必须提供 item_id")
            item = store.complete(session_id, item_id)
            if item is None:
                return f"未找到编号为 #{item_id} 的待办事项。"
            return f"已将待办 [#{item.item_id}]「{item.title}」标记为完成。"

        if action == "delete":
            if item_id is None:
                raise ToolError("BAD_ARGS", "删除待办（action=delete）必须提供 item_id")
            item = store.delete(session_id, item_id)
            if item is None:
                return f"未找到编号为 #{item_id} 的待办事项。"
            return f"已删除待办 [#{item.item_id}]「{item.title}」。"

        raise ToolError("BAD_ARGS", f"不支持的 action：{action}")

    registry.register(
        name="todo",
        description="管理当前对话窗口（Session）专属的待办事项：支持新增(add)、查看列表(list)、标记完成(complete)、删除(delete)。",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add", "list", "complete", "delete"],
                    "description": "操作类型：add / list / complete / delete",
                },
                "title": {
                    "type": "string",
                    "description": "待办内容（action=add 时必填）",
                },
                "item_id": {
                    "type": "integer",
                    "description": "待办编号（action=complete 或 delete 时必填）",
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high"],
                    "description": "优先级，默认 normal",
                },
            },
            "required": ["action"],
        },
        handler=todo_tool,
        needs_context=True,
    )

    return registry, store
