"""Agent Runtime 核心循环、异常处理、重试、超时与 Trace 单元测试。"""

import time

from agent.builtin_tools import create_default_registry
from agent.context import ContextManager
from agent.llm_client import LLMError
from agent.runtime import AgentRuntime
from agent.session import SessionManager
from agent.trace import format_trace
from tests.helpers import FakeLLMClient, make_choice, make_tc


def _build_runtime(responses, **kwargs):
    registry, todo_store = create_default_registry()
    llm = FakeLLMClient(responses)
    session_mgr = SessionManager(on_reset=todo_store.clear_session)
    runtime = AgentRuntime(
        registry=registry,
        llm_client=llm,
        session_manager=session_mgr,
        context_manager=ContextManager(),
        **kwargs,
    )
    return runtime, llm, registry, todo_store


def test_direct_reply_without_tools():
    runtime, llm, _, _ = _build_runtime(
        [make_choice("stop", content="你好！有什么我可以帮你的？", reasoning_content="简单寒暄无需调工具")]
    )
    trace = runtime.run("s1", "你好")

    assert trace.status == "ok"
    assert trace.answer == "你好！有什么我可以帮你的？"
    assert trace.tools_used == []
    assert trace.step_count == 1
    assert "简单寒暄无需调工具" in trace.steps[0].thought
    assert len(llm.calls) == 1


def test_multi_step_tool_chain_and_thought_not_leaked_to_context():
    """验证多步工具循环（查天气 -> 记待办 -> 回复），且思考过程只进 trace 不回灌 messages。"""
    runtime, llm, _, todo_store = _build_runtime(
        [
            make_choice(
                "tool_calls",
                reasoning_content="第一步先查询北京天气",
                tool_calls=[make_tc("c1", "weather", '{"city": "北京", "day": "today"}')],
            ),
            make_choice(
                "tool_calls",
                reasoning_content="北京有小雨，帮用户记一条带伞待办",
                tool_calls=[make_tc("c2", "todo", '{"action": "add", "title": "带伞出门", "priority": "high"}')],
            ),
            make_choice("stop", content="北京今天有小雨，已帮你记录待办：带伞出门。"),
        ]
    )

    trace = runtime.run("window-1", "查一下北京今天天气，如果下雨就帮我记个带伞待办")

    assert trace.status == "ok"
    assert trace.step_count == 3
    assert trace.tools_used == ["weather", "todo"]
    assert len(todo_store.list_items("window-1")) == 1
    assert todo_store.list_items("window-1")[0].title == "带伞出门"

    # 验证思考过程进入 trace，但不会污染发给下一轮 LLM 的 messages
    assert "第一步先查询北京天气" in trace.steps[0].thought
    sent_to_step3 = llm.calls[2]["messages"]
    for msg in sent_to_step3:
        assert "第一步先查询北京天气" not in str(msg.get("content") or "")

    rendered = format_trace(trace)
    assert "weather" in rendered and "todo" in rendered and trace.trace_id in rendered


def test_parallel_tool_calls_in_single_step():
    runtime, _, _, _ = _build_runtime(
        [
            make_choice(
                "tool_calls",
                tool_calls=[
                    make_tc("p1", "calculator", '{"expression": "18 * 5"}'),
                    make_tc("p2", "weather", '{"city": "上海"}'),
                ],
            ),
            make_choice("stop", content="18*5=90；上海今天中雨，记得带伞。"),
        ]
    )
    trace = runtime.run("s1", "算一下 18*5，顺便查上海天气")

    assert trace.status == "ok"
    assert trace.step_count == 2
    assert trace.tools_used == ["calculator", "weather"]
    assert len(trace.steps[0].tool_calls) == 2
    assert all(tc.status == "ok" for tc in trace.steps[0].tool_calls)


def test_bad_json_and_bad_args_self_correction():
    """验证坏 JSON 与缺参 ToolError 都会回填给模型自纠，且工具本体在非法参数下不被调用。"""
    runtime, llm, _, _ = _build_runtime(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "weather", '{"city": "北京"')]),  # 坏 JSON
            make_choice("tool_calls", tool_calls=[make_tc("c2", "weather", "{}")]),               # 缺 city
            make_choice("tool_calls", tool_calls=[make_tc("c3", "weather", '{"city": "北京"}')]),  # 修正成功
            make_choice("stop", content="北京今天小雨转阴，记得带伞。"),
        ],
        max_regen=2,
    )

    trace = runtime.run("s1", "北京天气怎么样")

    assert trace.status == "ok"
    assert trace.steps[0].tool_calls[0].status == "parse_error"
    assert trace.steps[1].tool_calls[0].status == "bad_args"
    assert trace.steps[2].tool_calls[0].status == "ok"
    # 检查回填给模型的错误提示确实包含原因
    step2_tool_msg = llm.calls[1]["messages"][-1]
    assert step2_tool_msg["role"] == "tool" and "JSON" in step2_tool_msg["content"]
    step3_tool_msg = llm.calls[2]["messages"][-1]
    assert step3_tool_msg["role"] == "tool" and "BAD_ARGS" in step3_tool_msg["content"]


def test_exceed_max_regen_aborts_cleanly_without_corrupting_session():
    runtime, _, _, _ = _build_runtime(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "weather", "{}")]),
            make_choice("tool_calls", tool_calls=[make_tc("c2", "weather", "{}")]),
            make_choice("stop", content="下一轮应该还能正常聊"),
        ],
        max_regen=1,
    )
    t1 = runtime.run("s1", "查天气")
    assert t1.status == "max_regen"
    assert "参数连续非法" in t1.answer

    # 关键：中止后 session.messages 里不能残留孤立的 tool_calls
    sess = runtime.session_manager.get("s1")
    assert sess is not None
    assert all("tool_calls" not in m for m in sess.messages)

    # 下一轮对话依然可以正常进行
    t2 = runtime.run("s1", "那算了，聊聊别的")
    assert t2.status == "ok"
    assert t2.answer == "下一轮应该还能正常聊"


def test_transient_tool_error_retried_and_succeeds():
    runtime, _, registry, _ = _build_runtime(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "flaky", "{}")]),
            make_choice("stop", content="重试后拿到了数据：ok-data"),
        ],
        max_retries=1,
    )
    calls = {"n": 0}

    def flaky_handler() -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("临时网络抖动")
        return "ok-data"

    registry.register("flaky", "模拟瞬态失败的工具", {"type": "object", "properties": {}, "required": []}, flaky_handler)

    trace = runtime.run("s1", "调用不稳定工具")
    assert trace.status == "ok"
    assert calls["n"] == 2
    assert trace.steps[0].tool_calls[0].attempts == 2
    assert trace.steps[0].tool_calls[0].status == "ok"


def test_tool_timeout_guard_does_not_hang():
    runtime, llm, registry, _ = _build_runtime(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "slow", "{}")]),
            make_choice("stop", content="该工具超时了，我已为您说明。"),
        ],
        tool_timeout=0.15,
    )

    def slow_handler() -> str:
        time.sleep(1.0)
        return "too late"

    registry.register("slow", "慢工具", {"type": "object", "properties": {}, "required": []}, slow_handler)

    t0 = time.perf_counter()
    trace = runtime.run("s1", "执行耗时任务")
    elapsed = time.perf_counter() - t0

    assert trace.status == "ok"
    assert elapsed < 0.8  # 证明不会卡住等满 1.0 秒
    assert trace.steps[0].tool_calls[0].status == "timeout"
    assert "超时" in llm.calls[1]["messages"][-1]["content"]


def test_max_steps_and_max_tool_calls_limits():
    # 1. 触发 max_steps
    runtime_steps, _, _, _ = _build_runtime(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "weather", '{"city": "北京"}')]),
            make_choice("tool_calls", tool_calls=[make_tc("c2", "weather", '{"city": "上海"}')]),
        ],
        max_steps=2,
    )
    t_steps = runtime_steps.run("s_steps", "不停查天气")
    assert t_steps.status == "max_steps"
    assert "最大推理步数" in t_steps.answer

    # 2. 触发 max_tool_calls（一轮里并行 3 个，超过上限 2）
    runtime_calls, _, _, _ = _build_runtime(
        [
            make_choice(
                "tool_calls",
                tool_calls=[
                    make_tc("c1", "weather", '{"city": "北京"}'),
                    make_tc("c2", "weather", '{"city": "上海"}'),
                    make_tc("c3", "weather", '{"city": "深圳"}'),
                ],
            )
        ],
        max_tool_calls=2,
    )
    t_calls = runtime_calls.run("s_calls", "一口气查三个城市")
    assert t_calls.status == "max_tool_calls"
    assert "最大工具调用次数" in t_calls.answer


def test_llm_error_handled_gracefully():
    runtime, _, _, _ = _build_runtime([LLMError("请求过于频繁或余额不足")])
    trace = runtime.run("s1", "你好")

    assert trace.status == "llm_error"
    assert "模型服务调用失败" in trace.answer
    assert "余额不足" in trace.answer
