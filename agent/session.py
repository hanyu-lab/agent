"""多窗口 Session 会话管理模块（基于 ai-service/service/chat_session.py 扩展）。

设计要点：
- 每个窗口对应独立的 session_id（例如 "window-1"、"window-2"）。
- 每个 Session 独占：
  1. messages：近期完整原始对话历史（不含静态 system prompt）
  2. memory_summary：旧轮次压缩后的会话记忆摘要
  3. traces：该会话历次运行的执行追踪
- 不同 Session 之间完全物理隔离，随时切换继续聊互不影响。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable

from agent.trace import RunTrace


def _now_str() -> str:
    return datetime.now().isoformat(timespec="seconds")


@dataclass
class Session:
    """单个独立对话窗口的完整状态容器。"""

    session_id: str                                                                                # 窗口唯一标识（如 window-1 / window-2）
    messages: list[dict[str, Any]] = field(default_factory=list)                                   # 近期完整原始轮次（不含静态 system prompt）
    memory_summary: str = ""                                                                       # 早期旧轮次压缩折叠后的会话摘要
    compressed_turns: int = 0                                                                      # 已折叠进 memory_summary 的轮次数
    traces: list[RunTrace] = field(default_factory=list)                                           # 该窗口历次运行的 Trace 列表
    created_at: str = field(default_factory=_now_str)
    updated_at: str = field(default_factory=_now_str)

    @property
    def active_turn_count(self) -> int:
        """当前未压缩的近期完整对话轮次数（按 user 消息计数）。"""
        return sum(1 for m in self.messages if m.get("role") == "user")

    @property
    def total_turn_count(self) -> int:
        """累计总轮次 = 已压缩旧轮次 + 近期未压缩轮次。"""
        return self.compressed_turns + self.active_turn_count

    def touch(self) -> None:
        self.updated_at = _now_str()


class SessionManager:
    """多 Session 管理器，支持按 session_id 隔离读写、列举与重置。"""

    def __init__(self, on_reset: Callable[[str], None] | None = None) -> None:
        self._sessions: dict[str, Session] = {}
        self._on_reset = on_reset

    def get_or_create(self, session_id: str) -> Session:
        sid = session_id.strip()
        if not sid:
            raise ValueError("session_id 不能为空")
        if sid not in self._sessions:                                                              # 首次访问该窗口 ID 时自动分配独立 Session 实例
            self._sessions[sid] = Session(session_id=sid)
        return self._sessions[sid]                                                                 # 返回该窗口专属状态，与其他窗口完全隔离

    def get(self, session_id: str) -> Session | None:
        return self._sessions.get(session_id.strip())

    def list_sessions(self) -> list[dict[str, Any]]:
        result = []
        for sid, sess in self._sessions.items():
            result.append(
                {
                    "session_id": sid,
                    "total_turns": sess.total_turn_count,
                    "active_turns": sess.active_turn_count,
                    "compressed_turns": sess.compressed_turns,
                    "message_count": len(sess.messages),
                    "has_memory": bool(sess.memory_summary),
                    "updated_at": sess.updated_at,
                }
            )
        return result

    def reset(self, session_id: str) -> Session:
        sid = session_id.strip()
        self._sessions[sid] = Session(session_id=sid)
        if self._on_reset is not None:
            self._on_reset(sid)
        return self._sessions[sid]

    def delete(self, session_id: str) -> bool:
        sid = session_id.strip()
        existed = sid in self._sessions
        self._sessions.pop(sid, None)
        if existed and self._on_reset is not None:
            self._on_reset(sid)
        return existed
