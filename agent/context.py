"""Context 上下文管理与基础压缩模块。

核心设计决策（面试高频考点）：
1. 哪些信息进入 Context？
   - 进入：System Prompt、历史压缩摘要（Session Memory）、用户输入、近期轮次的
     assistant(tool_calls) 与截断后的 tool 执行结果、assistant 最终回复。
   - 不进入：Agent 中间思考过程（thought / reasoning_content）和 trace 元数据。
     思考过程仅写入 RunTrace 与日志，避免跨轮回灌导致 Token 膨胀与思维链污染。
2. Memory 的放置位置与召回时机：
   - 位置：紧跟静态 System Prompt 之后、近期原始对话之前（前缀稳定，时序清晰）。
   - 召回时机：每轮构造请求时自动注入压缩摘要；结构化业务状态（如 todo 列表）
     则通过工具按需召回，避免无关轮次浪费 Token。
3. 安全压缩（原子轮次切分）：
   - 绝不能按固定条数硬切 messages，否则会把 assistant(tool_calls) 和对应的
     role="tool" 拆散，导致 OpenAI 兼容接口直接报 HTTP 400。
   - 必须先按 user 消息分组为“原子轮次”，完整保留最近 keep_recent_turns 轮，
     将更早的完整轮次折叠进 session.memory_summary。
"""

from __future__ import annotations

import json
import math
from typing import Any

from agent.session import Session
from config.settings import settings
from utils.logger import logger

DEFAULT_SYSTEM_PROMPT = (
    "你是一个高效、可靠的中文智能助手，可以通过调用工具来解决用户问题。\n"
    "工作原则：\n"
    "1. 需要查询天气、搜索知识库、做数学计算或管理待办时，优先依据工具 Schema 调用对应工具，不要凭空编造结果。\n"
    "2. 简单寒暄或基于已有对话上下文即可直接回答的追问，无需重复调用工具。\n"
    "3. 回答简洁清晰、条理分明，准确引用工具返回的事实。\n"
    "4. 如果工具返回错误或无结果，请先检查参数是否可修正；确实无法完成时，如实向用户说明原因。"
)


def estimate_tokens(text: str) -> int:
    """轻量级中英文混合 Token 估算（无额外 tokenizer 依赖）。

    经验值延续 ai-service/service/llm_client.py 的实测注释：
    - 1 个中文字符 ≈ 0.65 token
    - 4 个英文/ASCII 字符 ≈ 1 token
    """
    if not text:
        return 0
    cjk_count = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other_count = len(text) - cjk_count
    return math.ceil(cjk_count * 0.65 + other_count * 0.25)


def estimate_messages_tokens(messages: list[dict[str, Any]]) -> int:
    """估算整个 messages 列表的 Token 总量（含每条消息的协议框架开销）。"""
    total = 20  # 基础对话模板开销
    for msg in messages:
        total += 8  # 每条消息 role / 分隔符框架开销
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_tokens(content)
        tool_calls = msg.get("tool_calls")
        if tool_calls:
            total += estimate_tokens(json.dumps(tool_calls, ensure_ascii=False))
    return total


def truncate_tool_output(text: str, max_chars: int) -> str:
    """截断过长的工具输出，防止单条工具结果撑爆上下文窗口。"""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return f"{text[:max_chars]}\n...(输出已截断，原长 {len(text)} 字符)"


def split_into_atomic_turns(messages: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """按 user 消息将扁平 messages 切分为若干“原子轮次”。

    每个原子轮次 = [user, (assistant+tool_calls, tool...)*, assistant_final]。
    按原子轮次裁剪可 100% 保证不会破坏 tool_calls 与 tool_call_id 的配对协议。
    """
    turns: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for msg in messages:
        if msg.get("role") == "user" and current:                                                  # 遇到新一轮 user 消息，就把上一整轮封箱
            turns.append(current)
            current = [msg]
        else:
            current.append(msg)                                                                    # 同属一轮的 assistant(tool_calls)/tool/assistant 留在同一组
    if current:
        turns.append(current)                                                                      # 别漏掉最后一轮
    return turns


def _format_turns_for_summary(turns: list[list[dict[str, Any]]]) -> str:
    """将若干旧轮次提炼为紧凑文本，供规则压缩或 LLM 摘要消费。"""
    lines: list[str] = []
    for turn in turns:
        user_text = ""
        tools_brief: list[str] = []
        call_id_to_idx: dict[str, int] = {}
        assistant_text = ""

        for msg in turn:
            role = msg.get("role")
            if role == "user":
                user_text = (msg.get("content") or "").strip().replace("\n", " ")[:120]
            elif role == "assistant" and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    idx = len(tools_brief)
                    tools_brief.append(f"{fn.get('name', '?')}({fn.get('arguments', '')[:60]})")
                    tc_id = tc.get("id")
                    if tc_id:
                        call_id_to_idx[tc_id] = idx
            elif role == "tool":
                out = (msg.get("content") or "").strip().replace("\n", " ")[:100]
                tc_id = msg.get("tool_call_id")
                if tc_id and tc_id in call_id_to_idx:
                    idx = call_id_to_idx[tc_id]
                    tools_brief[idx] = f"{tools_brief[idx]} => {out}"
                elif tools_brief:
                    tools_brief[-1] = f"{tools_brief[-1]} => {out}"
            elif role == "assistant":
                assistant_text = (msg.get("content") or "").strip().replace("\n", " ")[:140]

        parts = [f"- 用户：{user_text}"]
        if tools_brief:
            parts.append(f"  工具：{'; '.join(tools_brief)}")
        if assistant_text:
            parts.append(f"  助手：{assistant_text}")
        lines.append("\n".join(parts))
    return "\n".join(lines)


class ContextManager:
    """上下文组装器与压缩器。"""

    def __init__(
        self,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_context_tokens: int | None = None,
        max_history_messages: int | None = None,
        keep_recent_turns: int | None = None,
        max_tool_output_chars: int | None = None,
        compress_use_llm: bool | None = None,
        max_summary_chars: int = 1200,
    ) -> None:
        self.system_prompt = system_prompt
        self.max_context_tokens = (
            settings.max_context_tokens if max_context_tokens is None else max_context_tokens
        )
        self.max_history_messages = (
            settings.max_history_messages if max_history_messages is None else max_history_messages
        )
        self.keep_recent_turns = (
            settings.keep_recent_turns if keep_recent_turns is None else keep_recent_turns
        )
        self.max_tool_output_chars = (
            settings.max_tool_output_chars
            if max_tool_output_chars is None
            else max_tool_output_chars
        )
        self.compress_use_llm = (
            settings.compress_use_llm if compress_use_llm is None else compress_use_llm
        )
        self.max_summary_chars = max_summary_chars

    def build_messages(
        self,
        session: Session,
        current_turn_messages: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """组装发送给 LLM 的完整 messages 列表。

        排布顺序：
        [0] 静态 System Prompt（固定前缀，利于 KV-Cache 复用）
        [1] 历史压缩摘要 Memory（仅当 session.memory_summary 非空时召回注入）
        [2..k] 近期完整原始轮次（session.messages）
        [k+1..] 当前进行中的轮次消息（user + 本轮已产生的 tool_calls/tool）
        """
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]        # [0] 固定静态 System Prompt，利于前缀缓存
        if session.memory_summary:                                                                 # [1] 召回时机：只要存在历史摘要，每轮自动注入
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "以下是本会话较早轮次的压缩记忆摘要，用于在长对话中保持状态连续性"
                        "（若与最新对话或工具结果冲突，以最新内容为准）：\n"
                        f"{session.memory_summary}"
                    ),
                }
            )
        messages.extend(session.messages)                                                          # [2..k] 放入完整保留的近期原子轮次
        if current_turn_messages:
            messages.extend(current_turn_messages)                                                 # [k+1..] 放入当前轮次正在进行的消息
        return messages

    def needs_compression(self, session: Session) -> bool:
        """判断是否触发基础压缩：条数超限或估算 Token 超限。"""
        if len(session.messages) > self.max_history_messages:                                      # 条件 1：消息条数超过阈值
            return True
        assembled = self.build_messages(session)
        return estimate_messages_tokens(assembled) > self.max_context_tokens                       # 条件 2：估算总 Token 超过阈值

    def _rule_based_compress(
        self, existing_summary: str, evicted_turns: list[list[dict[str, Any]]]
    ) -> str:
        """确定性规则压缩：无需额外模型调用，也作为 LLM 摘要失败时的安全兜底。"""
        new_block = _format_turns_for_summary(evicted_turns)
        combined = f"{existing_summary}\n{new_block}".strip() if existing_summary else new_block
        if len(combined) > self.max_summary_chars:
            # 超出摘要上限时保留最新部分，避免摘要自身无限膨胀
            combined = "...(更早历史已省略)\n" + combined[-self.max_summary_chars :]
        return combined

    def _llm_compress(
        self,
        existing_summary: str,
        evicted_turns: list[list[dict[str, Any]]],
        llm_client: Any,
    ) -> str:
        """可选 LLM 摘要压缩：将旧摘要与待归档轮次合并为精简要点。"""
        turns_text = _format_turns_for_summary(evicted_turns)
        prompt = (
            "请把下面的历史对话合并成一份简明的中文会话记忆摘要（不超过 300 字），"
            "重点保留：用户目标、已确认的偏好/约束、关键工具查询结果（如城市天气、计算数值、待办事项编号与内容）以及未完成事项。"
            "不要编造内容。\n\n"
            f"【已有摘要】\n{existing_summary or '（无）'}\n\n"
            f"【待压缩的新增旧轮次】\n{turns_text}"
        )
        summary = llm_client.chat(
            [
                {"role": "system", "content": "你是对话记忆压缩助手，只输出精炼要点。"},
                {"role": "user", "content": prompt},
            ],
            thinking=False,
        )
        cleaned = (summary or "").strip()
        if not cleaned:
            raise ValueError("LLM 返回空摘要")
        return cleaned[: self.max_summary_chars]

    def maybe_compress(self, session: Session, llm_client: Any = None) -> bool:
        """若会话上下文超限，则按原子轮次折叠早期对话至 session.memory_summary。"""
        if not self.needs_compression(session):                                                    # 未超限直接跳过，零开销
            return False

        turns = split_into_atomic_turns(session.messages)                                          # 按完整轮次分组，绝不拆散 tool_calls/tool
        if len(turns) <= self.keep_recent_turns:                                                   # 总轮次不足保留底线时不做强剪
            return False

        evicted_turns = turns[: -self.keep_recent_turns]                                           # 需要折叠进摘要的早期轮次
        kept_turns = turns[-self.keep_recent_turns :]                                              # 原样保留的最近 keep_recent_turns 轮

        if self.compress_use_llm and llm_client is not None:                                       # 可选：优先调 LLM 做语义摘要
            try:
                new_summary = self._llm_compress(session.memory_summary, evicted_turns, llm_client)
            except Exception as e:                                                                 # 摘要模型异常时自动降级规则压缩，不阻断对话
                logger.warning("context | LLM 摘要压缩失败，降级规则压缩: %s", e)
                new_summary = self._rule_based_compress(session.memory_summary, evicted_turns)
        else:
            new_summary = self._rule_based_compress(session.memory_summary, evicted_turns)         # 默认确定性规则压缩（无额外 API 耗时）

        session.memory_summary = new_summary                                                       # 更新会话记忆摘要
        session.compressed_turns += len(evicted_turns)                                             # 累加已压缩轮次计数
        session.messages = [msg for turn in kept_turns for msg in turn]                            # 展平近期保留轮次，写回 session.messages
        session.touch()

        logger.info(
            "context | compress | session=%s | evicted_turns=%d | kept_turns=%d | summary_chars=%d",
            session.session_id,
            len(evicted_turns),
            len(kept_turns),
            len(new_summary),
        )
        return True
