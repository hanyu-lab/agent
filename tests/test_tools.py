"""工具注册机制、Schema 校验与 4 个内置工具单元测试。"""

import pytest

from agent.builtin_tools import TodoStore, calculator_tool, create_default_registry, search_tool, weather_tool
from agent.tool_registry import ToolError, ToolRegistry


def test_registry_register_and_export_schema():
    registry, _ = create_default_registry()
    names = registry.list_names()
    assert names == ["calculator", "search", "weather", "todo"]

    schemas = registry.to_openai_schemas()
    assert len(schemas) == 4
    for s in schemas:
        assert s["type"] == "function"
        fn = s["function"]
        assert fn["name"] and fn["description"]
        assert fn["parameters"]["type"] == "object"


def test_registry_rejects_duplicate_tool_name():
    reg = ToolRegistry()
    reg.register("ping", "test", {"type": "object", "properties": {}, "required": []}, lambda: "pong")
    with pytest.raises(ValueError, match="重复注册"):
        reg.register("ping", "dup", {"type": "object", "properties": {}, "required": []}, lambda: "pong")


def test_registry_argument_validation():
    registry, _ = create_default_registry()

    with pytest.raises(ToolError) as exc_unknown:
        registry.execute("non_existent", {})
    assert exc_unknown.value.code == "UNKNOWN_TOOL"

    with pytest.raises(ToolError) as exc_missing:
        registry.execute("weather", {})
    assert exc_missing.value.code == "BAD_ARGS"
    assert "city" in exc_missing.value.message

    with pytest.raises(ToolError) as exc_extra:
        registry.execute("weather", {"city": "北京", "hack": 1})
    assert exc_extra.value.code == "BAD_ARGS"

    with pytest.raises(ToolError) as exc_enum:
        registry.execute("weather", {"city": "北京", "day": "next_year"})
    assert exc_enum.value.code == "BAD_ARGS"

    # Python 中 isinstance(True, int) 为 True，必须显式拒绝把 bool 当成 integer
    with pytest.raises(ToolError) as exc_bool_as_int:
        registry.execute("search", {"query": "周报", "top_k": True})
    assert exc_bool_as_int.value.code == "BAD_ARGS"


def test_calculator_safe_and_accurate():
    assert calculator_tool("(12 + 8) * 3") == "(12 + 8) * 3 = 60"
    assert calculator_tool("sqrt(144) + 2 ** 3") == "sqrt(144) + 2 ** 3 = 20"
    assert calculator_tool("10 / 4") == "10 / 4 = 2.5"

    with pytest.raises(ToolError):
        calculator_tool("1 / 0")
    with pytest.raises(ToolError):
        calculator_tool("10 ** 10000")
    with pytest.raises(ToolError):
        calculator_tool("__import__('os').system('echo hack')")


def test_search_and_weather_tools():
    res = search_tool("周报模板")
    assert "STAR" in res

    empty = search_tool("xyz_totally_unrelated_999")
    assert "未检索到" in empty

    bj_today = weather_tool("北京市", "today")
    assert "北京今天天气" in bj_today and "带伞" in bj_today

    sh_tomorrow = weather_tool("上海", "tomorrow")
    assert "上海明天天气" in sh_tomorrow

    unknown = weather_tool("火星")
    assert "暂未收录" in unknown


def test_todo_tool_isolated_by_session():
    store = TodoStore()
    registry, _ = create_default_registry(store)

    r1 = registry.execute(
        "todo", {"action": "add", "title": "带伞出门", "priority": "high"}, context={"session_id": "window-1"}
    )
    r2 = registry.execute(
        "todo", {"action": "add", "title": "周五前交周报"}, context={"session_id": "window-2"}
    )
    assert "#1" in r1 and "#1" in r2

    list_w1 = registry.execute("todo", {"action": "list"}, context={"session_id": "window-1"})
    list_w2 = registry.execute("todo", {"action": "list"}, context={"session_id": "window-2"})
    assert "带伞出门" in list_w1 and "周报" not in list_w1
    assert "周五前交周报" in list_w2 and "带伞" not in list_w2

    done_w1 = registry.execute("todo", {"action": "complete", "item_id": 1}, context={"session_id": "window-1"})
    assert "标记为完成" in done_w1
    assert store.list_items("window-1")[0].done is True
    assert store.list_items("window-2")[0].done is False
