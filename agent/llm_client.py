"""LLM 外部调用层（复用 ai-service/service/llm_client.py 设计）。

职责：
1. 懒加载 OpenAI 兼容客户端（避免 import 阶段强依赖真实 Key，单测零配置即可运行）。
2. 统一封装 chat completions 请求、工具 schema 透传与 token usage 日志。
3. 将底层 SDK 异常映射为统一的 LLMError，向上屏蔽厂商差异。
"""

from __future__ import annotations

from typing import Any

from openai import APIConnectionError, APITimeoutError, AuthenticationError, OpenAI, RateLimitError

from config.settings import settings
from utils.logger import logger


class LLMError(Exception):
    """统一的模型调用层异常。"""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class LLMClient:
    """OpenAI 兼容协议客户端（适配 DeepSeek / OpenAI / Qwen 等）。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        timeout: int | None = None,
        thinking: bool | None = None,
    ):
        self.api_key = settings.llm_api_key if api_key is None else api_key
        self.base_url = settings.llm_base_url if base_url is None else base_url
        self.model = settings.llm_model if model is None else model
        self.timeout = settings.llm_timeout if timeout is None else timeout
        self.thinking = settings.llm_thinking if thinking is None else thinking
        self._client: OpenAI | None = None

    def _get_client(self) -> OpenAI:
        if self._client is None:                                                                   # 懒加载：仅在真正发请求时初始化，单测零 Key 也能跑
            if not self.api_key or self.api_key == "your_api_key_here":
                raise LLMError(
                    "未配置有效的 LLM_API_KEY，请复制 .env.example 为 .env 并填入你的 API Key"
                )
            self._client = OpenAI(                                                                 # 构造 OpenAI 兼容 SDK 客户端（DeepSeek/OpenAI/Qwen）
                api_key=self.api_key,
                base_url=self.base_url,
                timeout=self.timeout,
            )
        return self._client

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        thinking: bool | None = None,
        raw_message: bool = False,
        return_usage: bool = False,
    ) -> Any:
        """发送对话补全请求。

        参数与返回值契约延续 ai-service/service/llm_client.py：
        - raw_message=True 时返回完整 Choice（含 finish_reason / message.tool_calls）
        - return_usage=True 时返回 (result, usage) 元组
        """
        use_thinking = self.thinking if thinking is None else thinking
        params: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            params["tools"] = tools

        # 仅在 DeepSeek 兼容端点按需透传 thinking 开关，避免非 DeepSeek 网关报参数错误
        if "deepseek" in self.base_url.lower() and "reasoner" not in self.model.lower():
            if use_thinking:
                params["extra_body"] = {"thinking": {"type": "enabled"}}
            elif "flash" in self.model.lower():
                params["extra_body"] = {"thinking": {"type": "disabled"}}

        try:
            client = self._get_client()
            response = client.chat.completions.create(**params)                                    # **params 解包发 HTTP POST /chat/completions
            usage = getattr(response, "usage", None)
            if usage is not None:
                logger.info(                                                                       # 每次调用记录 Token 消耗，便于成本核算与排障
                    "llm | model=%s | prompt=%s completion=%s total=%s",
                    self.model,
                    getattr(usage, "prompt_tokens", 0),
                    getattr(usage, "completion_tokens", 0),
                    getattr(usage, "total_tokens", 0),
                )

            choice = response.choices[0]
            result = choice if raw_message else choice.message.content                             # Agent 循环需要完整 Choice，普通摘要只要纯文本
            if return_usage:
                return result, usage
            return result

        except LLMError:
            raise
        except AuthenticationError as e:
            logger.warning("LLM 认证失败: %s", e)
            raise LLMError("API Key 无效，请检查 .env 中的 LLM_API_KEY") from e
        except RateLimitError as e:
            logger.warning("LLM 限流或余额不足: %s", e)
            raise LLMError("模型请求过于频繁或账户余额不足") from e
        except APITimeoutError as e:
            logger.warning("LLM 请求超时: %s", e)
            raise LLMError(f"模型服务响应超时（>{self.timeout}s）") from e
        except APIConnectionError as e:
            logger.warning("LLM 连接失败: %s", e)
            raise LLMError("无法连接模型服务，请检查网络或 LLM_BASE_URL") from e
        except Exception as e:
            logger.warning("LLM 未知异常: %s", e)
            raise LLMError(f"模型服务调用异常: {e}") from e


# 模块级默认实例，方便直接复用；测试中可通过 monkeypatch 或注入替换
default_client = LLMClient()
