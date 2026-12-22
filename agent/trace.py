"""执行追踪（Trace）模型与终端格式化工具。

记录一次 Agent 运行中每一步的思考过程、工具调用参数、执行耗时、重试次数、
Token 消耗与上下文压缩状态，用于排查问题、审计和面试演示。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class ToolCallTrace:
    """单次工具调用的执行追踪记录。"""

    call_id: str
    tool_name: str
    arguments: Any
    status: str  # ok | parse_error | bad_args | timeout | error | limit_exceeded
    output_preview: str
    latency_ms: int
    attempts: int = 1


@dataclass
class StepTrace:
    """Agent 主循环中单个 Step（一次 LLM 决策 + 该步工具执行）的追踪记录。"""

    step: int
    thought: str = ""
    tool_calls: list[ToolCallTrace] = field(default_factory=list)
    final_answer: str = ""
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0


@dataclass
class RunTrace:
    """一次用户提问的完整执行追踪。"""

    trace_id: str
    session_id: str
    user_input: str
    status: str  # ok | max_steps | max_tool_calls | max_regen | llm_error
    answer: str
    tools_used: list[str] = field(default_factory=list)
    steps: list[StepTrace] = field(default_factory=list)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_ms: int = 0
    compressed: bool = False
    created_at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))

    @property
    def step_count(self) -> int:
        return len(self.steps)


def format_trace(trace: RunTrace) -> str:
    """将 RunTrace 格式化为可读文本，便于 CLI `/trace` 命令展示。"""
    lines = [
        f"=== Trace [{trace.trace_id}] | session={trace.session_id} | status={trace.status} ===",
        f"时间: {trace.created_at} | 步数: {trace.step_count} | 耗时: {trace.total_latency_ms}ms | "
        f"Tokens: {trace.total_prompt_tokens}+{trace.total_completion_tokens} | 触发压缩: {trace.compressed}",
        f"输入: {trace.user_input}",
        f"使用工具: {trace.tools_used or ['(无)']}",
    ]
    for st in trace.steps:
        lines.append(
            f"  [Step {st.step}] finish={st.finish_reason} | "
            f"tok={st.prompt_tokens}+{st.completion_tokens} | {st.latency_ms}ms"
        )
        if st.thought:
            preview = st.thought.replace("\n", " ")[:160]
            lines.append(f"    Thought: {preview}")
        for tc in st.tool_calls:
            lines.append(
                f"    Tool -> {tc.tool_name}({tc.arguments}) | status={tc.status} | "
                f"attempts={tc.attempts} | {tc.latency_ms}ms"
            )
            lines.append(f"    Result -> {tc.output_preview}")
        if st.final_answer:
            preview = st.final_answer.replace("\n", " ")[:160]
            lines.append(f"    Answer -> {preview}")
    return "\n".join(lines)
