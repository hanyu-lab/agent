"""工具注册机制与参数校验中心（基于 ai-service/service/tools.py 升级封装）。

核心能力：
1. ToolSpec：统一描述一个工具的名称、说明、JSON Schema 参数与执行函数。
2. ToolRegistry：集中注册/查询工具、导出 OpenAI Function Calling 协议 Schema。
3. 严格参数校验：在真正执行工具函数前校验未知工具、必填项、非法参数、类型与 enum，
   参数不合法直接抛 ToolError（不触发无意义重试，而是回填给模型自纠）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


class ToolError(Exception):
    """可预期、可回填给模型自纠的工具错误（如未知工具、参数缺失或类型不合法）。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class ToolSpec:
    """单个工具的完整注册定义。"""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., str]
    needs_context: bool = False  # True 时由 Runtime 注入运行时上下文（如 session_id）

    def to_openai_schema(self) -> dict[str, Any]:
        """导出为 OpenAI Chat Completions 标准的 tools schema。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _check_json_type(value: Any, expected_type: str) -> bool:
    """校验 Python 值是否符合 JSON Schema 基础类型。

    注意 Python 中 isinstance(True, int) 为 True，因此 integer/number 必须显式排除 bool。
    """
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


class ToolRegistry:
    """工具注册中心：统一管理声明、校验与调度。"""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: Callable[..., str],
        needs_context: bool = False,
    ) -> ToolSpec:
        if not name or not name.strip():
            raise ValueError("工具名不能为空")
        if name in self._tools:
            raise ValueError(f"工具名重复注册：{name}")
        spec = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            needs_context=needs_context,
        )
        self._tools[name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())

    def to_openai_schemas(self) -> list[dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def validate_args(self, name: str, args: dict[str, Any]) -> ToolSpec:
        """按注册的 JSON Schema 严格校验工具名与参数。"""
        spec = self._tools.get(name)                                                               # 第 1 关：校验工具是否已注册
        if spec is None:
            available = ", ".join(self._tools.keys()) or "(无)"
            raise ToolError("UNKNOWN_TOOL", f"没有这个工具：{name}（可用工具：{available}）")

        if not isinstance(args, dict):
            raise ToolError("BAD_ARGS", "工具参数必须是对象字典")

        schema = spec.parameters
        required = schema.get("required", [])                                                      # Schema 声明的必填字段列表
        properties = schema.get("properties", {})                                                  # Schema 允许的全部字段定义

        for key in required:                                                                       # 第 2 关：检查是否缺少必填参数
            if key not in args or args[key] is None:
                raise ToolError("BAD_ARGS", f"缺少必填参数：{key}")

        for key in args:                                                                           # 第 3 关：拦截 Schema 外未声明的非法字段
            if key not in properties:
                raise ToolError("BAD_ARGS", f"存在未声明的非法参数：{key}")

        for key, value in args.items():                                                            # 第 4 关：逐个校验字段类型与 enum 枚举值
            prop_schema = properties[key]
            expected_type = prop_schema.get("type")
            if expected_type and not _check_json_type(value, expected_type):                       # 已显式拦截 Python 中 bool 冒充 int
                raise ToolError(
                    "BAD_ARGS",
                    f"参数 {key} 类型错误：期望 {expected_type}，实际收到 {type(value).__name__}",
                )
            enum_values = prop_schema.get("enum")
            if enum_values is not None and value not in enum_values:
                raise ToolError(
                    "BAD_ARGS",
                    f"参数 {key} 取值非法：{value!r}，允许值为 {enum_values}",
                )

        return spec

    def execute(
        self,
        name: str,
        args: dict[str, Any],
        context: dict[str, Any] | None = None,
    ) -> str:
        """校验参数并执行工具，统一返回字符串结果。"""
        spec = self.validate_args(name, args)                                                      # 先校验后执行，非法参数绝不触发工具本体
        if spec.needs_context:                                                                     # 需上下文的工具（如 todo）由 Runtime 注入 session_id
            result = spec.handler(**args, context=context or {})
        else:
            result = spec.handler(**args)
        return str(result)                                                                         # 工具输出统一转 str，方便直接填入 role="tool"
