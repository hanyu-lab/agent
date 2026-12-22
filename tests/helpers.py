"""测试辅助构造器（复用 ai-service/tests/test_agent.py 假 Choice 风格）。"""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any


def make_tc(call_id: str, name: str, arguments: str) -> SimpleNamespace:
    """构造模拟的 OpenAI tool_call 对象。"""
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def make_choice(
    finish_reason: str = "stop",
    content: str = "",
    tool_calls: list[Any] | None = None,
    reasoning_content: str = "",
) -> SimpleNamespace:
    """构造模拟的 OpenAI Choice 对象。"""
    return SimpleNamespace(
        finish_reason=finish_reason,
        message=SimpleNamespace(
            content=content,
            tool_calls=tool_calls or [],
            reasoning_content=reasoning_content,
        ),
    )


def make_usage(prompt_tokens: int = 20, completion_tokens: int = 10) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )


class FakeLLMClient:
    """可录制全部请求上下文的假 LLM 客户端，零 API 费用、100% 确定性复现。"""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        thinking: bool | None = None,
        raw_message: bool = False,
        return_usage: bool = False,
    ) -> Any:
        # 深拷贝记录每次发给模型的完整 messages，方便断言上下文组装与隔离
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "thinking": thinking,
                "raw_message": raw_message,
            }
        )
        if not self._responses:
            raise AssertionError("FakeLLMClient 预设响应已耗尽，请检查测试脚本")

        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item

        if callable(item):
            item = item(messages, tools)

        if raw_message:
            choice = item
            if return_usage:
                return choice, make_usage()
            return choice

        # 非 raw_message 场景（例如 LLM 摘要压缩）
        text = item if isinstance(item, str) else item.message.content
        if return_usage:
            return text, make_usage()
        return text
