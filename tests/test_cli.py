"""CLI 多窗口命令交互测试。"""

from agent.builtin_tools import create_default_registry
from agent.runtime import AgentRuntime
from agent.session import SessionManager
from cli import CLIApp
from tests.helpers import FakeLLMClient, make_choice, make_tc


def test_cli_multi_session_commands():
    registry, store = create_default_registry()
    llm = FakeLLMClient(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "todo", '{"action": "add", "title": "带伞"}')]),
            make_choice("stop", content="已在窗口 1 记下待办：带伞。"),
            make_choice("stop", content="窗口 2 收到，开始写周报。"),
        ]
    )
    runtime = AgentRuntime(
        registry=registry,
        llm_client=llm,
        session_manager=SessionManager(on_reset=store.clear_session),
    )
    app = CLIApp(runtime=runtime, todo_store=store, default_session="window-1")

    # 窗口 1 记待办
    out1, cont = app.handle_line("帮我记个带伞的待办")
    assert cont is True and "带伞" in out1

    todos_w1, _ = app.handle_line("/todos")
    assert "带伞" in todos_w1

    # 切换到窗口 2
    sw_out, _ = app.handle_line("/switch window-2")
    assert "window-2" in sw_out

    todos_w2, _ = app.handle_line("/todos")
    assert "暂无待办" in todos_w2

    out2, _ = app.handle_line("帮我写周报")
    assert "写周报" in out2

    # 查看会话列表、trace、tools、history、reset、quit
    sessions_out, _ = app.handle_line("/sessions")
    assert "window-1" in sessions_out and "window-2" in sessions_out

    trace_out, _ = app.handle_line("/trace")
    assert "window-2" in trace_out

    tools_out, _ = app.handle_line("/tools")
    assert "calculator" in tools_out and "weather" in tools_out

    hist_out, _ = app.handle_line("/history")
    assert "帮我写周报" in hist_out

    reset_out, _ = app.handle_line("/reset")
    assert "已清空" in reset_out

    quit_out, cont_quit = app.handle_line("/quit")
    assert "再见" in quit_out and cont_quit is False
