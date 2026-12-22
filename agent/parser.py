"""LLM 输出解析模块。

负责将模型原始 Choice 对象解析为结构化的 ParsedOutput，统一提取：
1. thought（思考过程）：兼容推理模型的 reasoning_content、正文中 <thought>...</thought> 标签、
   以及带 tool_calls 时模型附带的规划文本。
2. tool_calls（工具调用列表）：对每个 tool_call 的 arguments JSON 做容错解析，
   避免坏 JSON 直接炸掉主循环，而是将 parse_error 回传给模型自纠。
3. final_answer（最终回复）：剔除 <thought> 标签后的干净用户回复。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

THOUGHT_TAG_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL | re.IGNORECASE)


@dataclass
class ParsedToolCall:
    """解析后的单个工具调用请求。"""

    id: str
    name: str
    raw_arguments: str
    arguments: dict[str, Any] | None = None
    parse_error: str | None = None


@dataclass
class ParsedOutput:
    """单步 LLM 输出的结构化解析结果。"""

    thought: str = ""
    tool_calls: list[ParsedToolCall] = field(default_factory=list)
    final_answer: str = ""
    raw_content: str = ""
    finish_reason: str = "stop"

    @property
    def is_tool_call(self) -> bool:
        return len(self.tool_calls) > 0


def _extract_thought_from_text(content: str) -> tuple[str, str]:
    """从文本中提取 <thought>...</thought> 标签，并返回 (思考文本, 清理后的正文)。"""
    if not content:
        return "", ""
    matches = THOUGHT_TAG_RE.findall(content)                                                      # 抽取所有 <thought> 内部文本
    thought = "\n".join(m.strip() for m in matches if m.strip())                                   # 多段思考拼接成一份 thought
    cleaned = THOUGHT_TAG_RE.sub("", content).strip()                                              # 从用户可见回复中剥离思考标签
    return thought, cleaned


def _parse_single_tool_call(tc: Any) -> ParsedToolCall:
    """解析单个 OpenAI tool_call 对象，对坏 JSON / 非 dict 参数做容错。"""
    call_id = getattr(tc, "id", "") or ""                                                          # 工具调用唯一 ID，回填 role="tool" 时必填
    func = getattr(tc, "function", None)
    name = getattr(func, "name", "") if func is not None else ""                                   # 模型决策调用的工具名
    raw_args = getattr(func, "arguments", "") if func is not None else ""                          # 模型生成的 JSON 字符串参数

    if raw_args is None or raw_args == "":                                                         # 无参工具可能返回空串，统一规范为 {}
        return ParsedToolCall(id=call_id, name=name, raw_arguments="{}", arguments={})

    if isinstance(raw_args, dict):                                                                 # 兼容部分 Mock 或 SDK 直接给 dict 的情况
        return ParsedToolCall(
            id=call_id,
            name=name,
            raw_arguments=json.dumps(raw_args, ensure_ascii=False),
            arguments=raw_args,
        )

    try:
        parsed = json.loads(raw_args)                                                              # 反序列化模型吐出的 JSON 参数
    except (json.JSONDecodeError, TypeError) as e:
        return ParsedToolCall(                                                                     # 坏 JSON 不抛异常炸循环，封装 parse_error 回传自纠
            id=call_id,
            name=name,
            raw_arguments=str(raw_args),
            arguments=None,
            parse_error=f"工具参数不是合法 JSON：{e}",
        )

    if not isinstance(parsed, dict):                                                               # 防御模型输出 JSON 数组/数字（如 '["1+1"]'）
        return ParsedToolCall(
            id=call_id,
            name=name,
            raw_arguments=str(raw_args),
            arguments=None,
            parse_error=f"工具参数顶层必须是 JSON 对象（dict），实际收到：{type(parsed).__name__}",
        )

    return ParsedToolCall(
        id=call_id,
        name=name,
        raw_arguments=str(raw_args),
        arguments=parsed,
    )


def parse_llm_output(choice: Any) -> ParsedOutput:
    """将模型返回的 Choice 解析为统一的 ParsedOutput。"""
    finish_reason = getattr(choice, "finish_reason", "stop") or "stop"                             # stop=正常结束，tool_calls=模型请求调工具
    message = getattr(choice, "message", None)
    if message is None:
        return ParsedOutput(finish_reason=finish_reason)

    raw_content = getattr(message, "content", None) or ""                                          # 模型正文输出
    reasoning_content = getattr(message, "reasoning_content", None) or ""                          # DeepSeek 等推理模型的原生思考链字段
    raw_tool_calls = getattr(message, "tool_calls", None) or []                                    # 模型原生 Function Calling 列表

    # 1. 提取思考过程：先取模型原生 reasoning_content，再补抽正文里的 <thought> 标签
    tag_thought, cleaned_content = _extract_thought_from_text(raw_content)
    thought_parts = [p.strip() for p in (reasoning_content, tag_thought) if p and p.strip()]

    # 2. 如果包含工具调用，提取所有 tool_calls；此时正文残留文本视为模型调用前的思考说明
    if raw_tool_calls:
        if cleaned_content:
            thought_parts.append(cleaned_content)                                                  # 工具调用前的解释文本也归入 thought，不直接展示给用户
        parsed_calls = [_parse_single_tool_call(tc) for tc in raw_tool_calls]                      # 逐个安全解析工具参数
        return ParsedOutput(
            thought="\n".join(thought_parts),
            tool_calls=parsed_calls,
            final_answer="",
            raw_content=raw_content,
            finish_reason=finish_reason,
        )

    # 3. 否则视为最终回复
    return ParsedOutput(
        thought="\n".join(thought_parts),
        tool_calls=[],
        final_answer=cleaned_content,                                                              # 剔除 <thought> 后的干净回答
        raw_content=raw_content,
        finish_reason=finish_reason,
    )
