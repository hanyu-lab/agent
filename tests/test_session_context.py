"""Session 隔离、多轮追问（纯对话 + 带工具）与 Context 安全压缩单元测试。"""

from agent.builtin_tools import create_default_registry
from agent.context import ContextManager, split_into_atomic_turns
from agent.runtime import AgentRuntime
from agent.session import SessionManager
from tests.helpers import FakeLLMClient, make_choice, make_tc


def _assert_tool_protocol_valid(messages: list[dict]) -> None:
    """断言 messages 中每一个 assistant(tool_calls) 后面都紧跟完整的对应 tool 消息。"""
    i = 0
    while i < len(messages):
        msg = messages[i]
        assert msg.get("role") != "tool", f"发现没有前置 tool_calls 的孤立 tool 消息: {msg}"
        if msg.get("role") == "assistant" and msg.get("tool_calls"):
            expected_ids = [tc["id"] for tc in msg["tool_calls"]]
            actual_ids = []
            j = i + 1
            while j < len(messages) and messages[j].get("role") == "tool":
                actual_ids.append(messages[j]["tool_call_id"])
                j += 1
            assert actual_ids == expected_ids, (
                f"tool_calls 与 tool 响应不匹配：expected={expected_ids}, actual={actual_ids}"
            )
            i = j
        else:
            i += 1


def test_multi_window_session_isolation_weather_vs_weekly_report():
    """核心场景测试：
    - 窗口 1（window-1）：查天气 + 记待办
    - 窗口 2（window-2）：查周报规范 + 记周报待办
    - 交错切回窗口 1 / 窗口 2 追问，彼此对话历史与待办完全隔离。
    """
    registry, todo_store = create_default_registry()
    llm = FakeLLMClient(
        [
            # 1) 窗口 1：查北京天气 -> 记带伞待办 -> 回复
            make_choice("tool_calls", tool_calls=[make_tc("w1_c1", "weather", '{"city": "北京"}')]),
            make_choice("tool_calls", tool_calls=[make_tc("w1_c2", "todo", '{"action": "add", "title": "北京下雨带伞"}')]),
            make_choice("stop", content="北京今天小雨，已为你记下待办：北京下雨带伞。"),
            # 2) 窗口 2：搜周报规范 -> 记周报待办 -> 回复
            make_choice("tool_calls", tool_calls=[make_tc("w2_c1", "search", '{"query": "周报模板"}')]),
            make_choice("tool_calls", tool_calls=[make_tc("w2_c2", "todo", '{"action": "add", "title": "周五前写完STAR周报"}')]),
            make_choice("stop", content="已按 STAR 规范整理周报结构，并记录待办：周五前写完STAR周报。"),
            # 3) 切回窗口 1：纯对话追问（不调工具，但模型能看到窗口 1 的天气历史，看不到窗口 2 的周报）
            make_choice("stop", content="刚才查的是北京今天的天气，气温 12°C ~ 19°C，记得穿薄外套。"),
            # 4) 切回窗口 2：带工具追问（查窗口 2 待办列表）
            make_choice("tool_calls", tool_calls=[make_tc("w2_c3", "todo", '{"action": "list"}')]),
            make_choice("stop", content="你目前只有 1 条待办：周五前写完STAR周报。"),
        ]
    )
    runtime = AgentRuntime(
        registry=registry,
        llm_client=llm,
        session_manager=SessionManager(on_reset=todo_store.clear_session),
        context_manager=ContextManager(),
    )

    r_w1_1 = runtime.run("window-1", "查一下北京今天天气，顺便记个待办")
    r_w2_1 = runtime.run("window-2", "帮我查下周报怎么写，再记个写周报的待办")
    r_w1_2 = runtime.run("window-1", "那穿什么衣服合适？")
    r_w2_2 = runtime.run("window-2", "帮我看看我这里记了哪些待办")

    assert r_w1_1.status == "ok" and r_w2_1.status == "ok"
    assert r_w1_2.status == "ok" and r_w2_2.status == "ok"

    # 验证窗口 1 追问时发给 LLM 的上下文里：有“北京”，绝没有“周报”
    w1_followup_msgs = llm.calls[6]["messages"]
    w1_text = str(w1_followup_msgs)
    assert "北京" in w1_text and "北京下雨带伞" in w1_text
    assert "周报" not in w1_text

    # 验证窗口 2 追问时发给 LLM 的上下文里：有“周报”，绝没有“北京”
    w2_followup_msgs = llm.calls[7]["messages"]
    w2_text = str(w2_followup_msgs)
    assert "周报" in w2_text
    assert "北京下雨带伞" not in w2_text

    # 验证窗口 2 调用 todo(list) 返回的结果也只包含窗口 2 的待办
    w2_tool_list_result = llm.calls[8]["messages"][-1]["content"]
    assert "周五前写完STAR周报" in w2_tool_list_result
    assert "带伞" not in w2_tool_list_result


def test_tool_assisted_followup_preserves_prior_state():
    """带工具追问测试：第一轮查北京今天天气，第二轮追问“那明天呢？”。"""
    registry, _ = create_default_registry()
    llm = FakeLLMClient(
        [
            make_choice("tool_calls", tool_calls=[make_tc("c1", "weather", '{"city": "北京", "day": "today"}')]),
            make_choice("stop", content="北京今天小雨。"),
            make_choice("tool_calls", tool_calls=[make_tc("c2", "weather", '{"city": "北京", "day": "tomorrow"}')]),
            make_choice("stop", content="北京明天转晴，气温 10°C ~ 22°C。"),
        ]
    )
    runtime = AgentRuntime(registry=registry, llm_client=llm)

    runtime.run("s-follow", "北京今天天气如何？")
    r2 = runtime.run("s-follow", "那明天呢？")

    assert r2.status == "ok"
    assert "明天转晴" in r2.answer
    # 第二轮请求发给 LLM 的上下文应完整包含第一轮的 weather 工具调用与结果
    second_turn_req = llm.calls[2]["messages"]
    assert any(m.get("role") == "tool" and "北京今天天气" in m.get("content", "") for m in second_turn_req)
    _assert_tool_protocol_valid(second_turn_req)


def test_context_compression_preserves_atomic_turns_and_injects_memory():
    """验证上下文过长时自动压缩：
    1. 折叠早期轮次至 session.memory_summary
    2. 完整保留最近 keep_recent_turns 个原子轮次，绝不拆散 tool_calls / tool 配对
    3. 下一轮自动把 memory_summary 召回放在 System Prompt 之后、近期对话之前
    """
    registry, _ = create_default_registry()
    llm = FakeLLMClient(
        [
            # Turn 1（带工具，后续应被压缩进 memory_summary）
            make_choice("tool_calls", tool_calls=[make_tc("t1_c1", "weather", '{"city": "上海"}')]),
            make_choice("stop", content="上海今天中雨，记得带伞。"),
            # Turn 2（纯对话，后续应被压缩进 memory_summary）
            make_choice("stop", content="好的，已记住你出差住浦东。"),
            # Turn 3（带工具，保留在近期窗口）
            make_choice("tool_calls", tool_calls=[make_tc("t3_c1", "calculator", '{"expression": "250 * 4"}')]),
            make_choice("stop", content="报销总额是 1000 元。"),
            # Turn 4（保留在近期窗口，此时应触发压缩）
            make_choice("stop", content="收到，已整理进出差清单。"),
            # Turn 5（验证压缩记忆被召回注入）
            make_choice("stop", content="结合记忆，你今天在上海出差且住浦东，报销总额 1000 元。"),
        ]
    )
    ctx_mgr = ContextManager(
        max_history_messages=6,
        max_context_tokens=10000,
        keep_recent_turns=2,
        compress_use_llm=False,
    )
    runtime = AgentRuntime(registry=registry, llm_client=llm, context_manager=ctx_mgr)

    runtime.run("s-comp", "查一下上海天气")
    runtime.run("s-comp", "我这次出差住在浦东")
    runtime.run("s-comp", "帮我算下 250 * 4 的报销总额")
    t4 = runtime.run("s-comp", "把这些记进我的出差清单")

    assert t4.compressed is True
    sess = runtime.session_manager.get("s-comp")
    assert sess is not None
    assert sess.compressed_turns == 2
    assert sess.active_turn_count == 2
    assert "上海" in sess.memory_summary
    assert "浦东" in sess.memory_summary

    # 验证保留下来的 messages 严格满足原子轮次与 tool_calls/tool 配对协议
    _assert_tool_protocol_valid(sess.messages)
    turns = split_into_atomic_turns(sess.messages)
    assert len(turns) == 2

    # Turn 5 发起时，验证 Memory 被放在位置 1（紧跟 System Prompt 之后、近期对话之前）
    t5 = runtime.run("s-comp", "帮我总结一下刚才的出差信息")
    assert t5.status == "ok"
    req_t5 = llm.calls[-1]["messages"]
    assert req_t5[0]["role"] == "system"
    assert req_t5[1]["role"] == "system"
    assert "压缩记忆摘要" in req_t5[1]["content"]
    assert "上海" in req_t5[1]["content"] and "浦东" in req_t5[1]["content"]
    assert req_t5[2]["role"] == "user"
    _assert_tool_protocol_valid(req_t5)


def test_llm_compression_with_graceful_fallback():
    """验证开启 LLM 摘要压缩时：LLM 失败会自动降级为规则压缩，不阻断主流程。"""
    registry, _ = create_default_registry()
    llm = FakeLLMClient(
        [
            make_choice("stop", content="回复 1"),
            make_choice("stop", content="回复 2"),
            make_choice("stop", content="回复 3"),
            # Turn 3 结束触发压缩，此时模拟 LLM 摘要调用抛错 -> 自动降级规则压缩
            RuntimeError("摘要模型临时不可用"),
        ]
    )
    ctx_mgr = ContextManager(
        max_history_messages=4,
        keep_recent_turns=1,
        compress_use_llm=True,
    )
    runtime = AgentRuntime(registry=registry, llm_client=llm, context_manager=ctx_mgr)

    runtime.run("s-fb", "第一句话：记住项目代号 Apollo")
    runtime.run("s-fb", "第二句话：截止时间周五")
    t3 = runtime.run("s-fb", "第三句话：开始执行")

    assert t3.status == "ok"
    assert t3.compressed is True
    sess = runtime.session_manager.get("s-fb")
    assert sess is not None
    assert "Apollo" in sess.memory_summary


def test_long_tool_output_is_truncated():
    registry, _ = create_default_registry()
    registry.register(
        "huge_doc",
        "返回超长文本的工具",
        {"type": "object", "properties": {}, "required": []},
        lambda: "A" * 2000,
    )
    llm = FakeLLMClient(
        [
            make_choice("tool_calls", tool_calls=[make_tc("h1", "huge_doc", "{}")]),
            make_choice("stop", content="已阅读截断后的文档。"),
        ]
    )
    ctx_mgr = ContextManager(max_tool_output_chars=100)
    runtime = AgentRuntime(registry=registry, llm_client=llm, context_manager=ctx_mgr)

    trace = runtime.run("s-trunc", "读大文档")
    assert trace.status == "ok"
    tool_msg = llm.calls[1]["messages"][-1]
    assert "输出已截断" in tool_msg["content"]
    assert len(tool_msg["content"]) < 160
