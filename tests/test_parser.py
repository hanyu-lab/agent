"""LLM 输出解析器单元测试：思考过程提取、工具调用解析、坏 JSON 容错。"""

from agent.parser import parse_llm_output
from tests.helpers import make_choice, make_tc


def test_parse_direct_answer_with_thought_tag_and_reasoning():
    choice = make_choice(
        finish_reason="stop",
        reasoning_content="先确认用户不需要查外部工具。",
        content="<thought>整理简洁回答</thought>你好，我可以帮你查天气、算数学和记待办。",
    )
    parsed = parse_llm_output(choice)

    assert not parsed.is_tool_call
    assert "先确认用户不需要查外部工具" in parsed.thought
    assert "整理简洁回答" in parsed.thought
    assert parsed.final_answer == "你好，我可以帮你查天气、算数学和记待办。"
    assert "<thought>" not in parsed.final_answer


def test_parse_tool_calls_with_pre_tool_thought():
    choice = make_choice(
        finish_reason="tool_calls",
        content="我先查一下北京今天的天气。",
        tool_calls=[make_tc("call_1", "weather", '{"city": "北京", "day": "today"}')],
    )
    parsed = parse_llm_output(choice)

    assert parsed.is_tool_call
    assert "我先查一下北京今天的天气" in parsed.thought
    assert len(parsed.tool_calls) == 1
    tc = parsed.tool_calls[0]
    assert tc.id == "call_1"
    assert tc.name == "weather"
    assert tc.arguments == {"city": "北京", "day": "today"}
    assert tc.parse_error is None


def test_parse_malformed_json_does_not_crash():
    choice = make_choice(
        finish_reason="tool_calls",
        tool_calls=[
            make_tc("call_bad_json", "weather", '{"city": "北京"'),
            make_tc("call_non_dict", "calculator", '["1+1"]'),
        ],
    )
    parsed = parse_llm_output(choice)

    assert parsed.is_tool_call
    assert len(parsed.tool_calls) == 2
    assert parsed.tool_calls[0].arguments is None
    assert "合法 JSON" in (parsed.tool_calls[0].parse_error or "")
    assert parsed.tool_calls[1].arguments is None
    assert "JSON 对象" in (parsed.tool_calls[1].parse_error or "")
