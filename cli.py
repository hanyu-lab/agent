"""纯 CLI 多窗口交互入口。

运行方式：
    python cli.py

支持多 Session 窗口随时切换（例如 `/switch window-1`、`/switch window-2`），
直观演示“窗口 1 查天气记待办”与“窗口 2 写周报记待办”互不干扰。
"""

from __future__ import annotations

import sys

from agent.builtin_tools import TodoStore, create_default_registry
from agent.context import ContextManager
from agent.llm_client import LLMClient
from agent.runtime import AgentRuntime
from agent.session import SessionManager
from agent.trace import format_trace

HELP_TEXT = """可用命令：
  /switch <窗口名>   切换到指定独立 Session（不存在则自动新建），例如 /switch window-2
  /sessions          查看所有已创建的 Session 窗口及其轮次、记忆状态
  /trace             查看当前窗口最近一次对话的完整执行 Trace（含思考、工具与耗时）
  /history           查看当前窗口保留在上下文中的近期消息
  /memory            查看当前窗口的压缩历史记忆摘要
  /todos             查看当前窗口专属的待办列表
  /tools             查看已注册的工具列表与说明
  /reset             清空当前窗口的对话历史、记忆与待办
  /help              显示本帮助
  /quit 或 /exit     退出程序"""


class CLIApp:
    """可独立测试的 CLI 交互控制器。"""

    def __init__(
        self,
        runtime: AgentRuntime | None = None,
        todo_store: TodoStore | None = None,
        default_session: str = "window-1",
    ) -> None:
        if runtime is None:
            registry, store = create_default_registry(todo_store)                                  # 装配 4 个内置工具与按 session 隔离的 TodoStore
            session_manager = SessionManager(on_reset=store.clear_session)                         # 绑定 /reset 回调，清空会话时同步清理该窗口待办
            runtime = AgentRuntime(                                                                # 组装完整零框架 AgentRuntime
                registry=registry,
                llm_client=LLMClient(),
                session_manager=session_manager,
                context_manager=ContextManager(),
            )
            self.todo_store = store
        else:
            self.todo_store = todo_store or TodoStore()

        self.runtime = runtime
        self.current_session_id = default_session                                                  # 当前 CLI 激活的窗口 ID（默认 window-1）
        self.runtime.session_manager.get_or_create(self.current_session_id)                        # 启动即预建默认会话窗口

    def handle_line(self, raw_line: str) -> tuple[str, bool]:
        """处理一行用户输入，返回 (输出文本, 是否继续循环)。"""
        line = raw_line.strip()
        if not line:
            return "", True

        if line in ("/quit", "/exit"):
            return "再见！", False

        if line == "/help":
            return HELP_TEXT, True

        if line.startswith("/switch"):
            parts = line.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                return "用法：/switch <窗口名>，例如 /switch window-2", True
            target = parts[1].strip()
            self.current_session_id = target
            sess = self.runtime.session_manager.get_or_create(target)
            return (
                f"已切换到会话 [{target}]（累计 {sess.total_turn_count} 轮，当前保留 {len(sess.messages)} 条消息）",
                True,
            )

        if line == "/sessions":
            items = self.runtime.session_manager.list_sessions()
            lines = ["当前所有会话窗口："]
            for it in items:
                marker = "*" if it["session_id"] == self.current_session_id else " "
                mem_flag = "有压缩记忆" if it["has_memory"] else "无压缩记忆"
                lines.append(
                    f" {marker} {it['session_id']} | 累计 {it['total_turns']} 轮 "
                    f"(近期 {it['active_turns']} / 已压缩 {it['compressed_turns']}) | "
                    f"{it['message_count']} 条消息 | {mem_flag}"
                )
            return "\n".join(lines), True

        if line == "/trace":
            sess = self.runtime.session_manager.get_or_create(self.current_session_id)
            if not sess.traces:
                return f"会话 [{self.current_session_id}] 暂无执行记录。", True
            return format_trace(sess.traces[-1]), True

        if line == "/history":
            sess = self.runtime.session_manager.get_or_create(self.current_session_id)
            if not sess.messages:
                return f"会话 [{self.current_session_id}] 暂无对话历史。", True
            lines = [f"会话 [{self.current_session_id}] 近期上下文（共 {len(sess.messages)} 条）："]
            for idx, msg in enumerate(sess.messages, start=1):
                role = msg.get("role", "?")
                if role == "assistant" and msg.get("tool_calls"):
                    names = [tc["function"]["name"] for tc in msg["tool_calls"]]
                    lines.append(f"  {idx}. [assistant->tools] {', '.join(names)}")
                else:
                    content = (msg.get("content") or "").replace("\n", " ")[:120]
                    lines.append(f"  {idx}. [{role}] {content}")
            return "\n".join(lines), True

        if line == "/memory":
            sess = self.runtime.session_manager.get_or_create(self.current_session_id)
            if not sess.memory_summary:
                return f"会话 [{self.current_session_id}] 尚未触发上下文压缩，暂无历史摘要。", True
            return (
                f"会话 [{self.current_session_id}] 压缩记忆摘要（已折叠 {sess.compressed_turns} 轮）：\n"
                f"{sess.memory_summary}"
            ), True

        if line == "/todos":
            items = self.todo_store.list_items(self.current_session_id)
            if not items:
                return f"会话 [{self.current_session_id}] 暂无待办事项。", True
            lines = [f"会话 [{self.current_session_id}] 待办列表："]
            for it in items:
                lines.append(
                    f"  [#{it.item_id}] [{'x' if it.done else ' '}] {it.title}（优先级：{it.priority}）"
                )
            return "\n".join(lines), True

        if line == "/tools":
            lines = ["已注册工具："]
            for schema in self.runtime.registry.to_openai_schemas():
                fn = schema["function"]
                lines.append(f"  - {fn['name']}: {fn['description']}")
            return "\n".join(lines), True

        if line == "/reset":
            self.runtime.session_manager.reset(self.current_session_id)
            return f"已清空会话 [{self.current_session_id}] 的历史消息、记忆摘要与待办。", True

        if line.startswith("/"):
            return f"未知命令：{line}。输入 /help 查看所有可用命令。", True

        # 普通用户输入 -> 交由 AgentRuntime 执行
        trace = self.runtime.run(self.current_session_id, line)
        meta = (
            f"[trace={trace.trace_id} | status={trace.status} | steps={trace.step_count} | "
            f"tools={trace.tools_used or '无'} | {trace.total_latency_ms}ms"
            + (" | 已触发压缩" if trace.compressed else "")
            + "]"
        )
        return f"{trace.answer}\n{meta}", True

    def serve_forever(self) -> None:
        print("=" * 64)
        print("Minimal Viable Agent CLI（零框架手写 Runtime）")
        print("输入 /help 查看命令，输入 /switch window-2 体验多窗口独立会话")
        print("=" * 64)
        while True:
            try:
                raw = input(f"\n[{self.current_session_id}] 你> ")
            except (EOFError, KeyboardInterrupt):
                print("\n再见！")
                break

            output, keep_running = self.handle_line(raw)
            if output:
                print(f"\nAgent> {output}")
            if not keep_running:
                break


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    app = CLIApp()
    app.serve_forever()


if __name__ == "__main__":
    main()
