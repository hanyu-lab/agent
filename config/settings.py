"""集中配置模块（复用 ai-service/config/settings.py 风格）。

所有敏感信息（如 LLM_API_KEY）均通过环境变量或本地 .env 文件注入，
代码中严禁硬编码任何 API Key。
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8-sig",
        extra="ignore",
    )

    # ── LLM 连接配置（不写死任何真实 Key）──
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    llm_timeout: int = 30
    llm_thinking: bool = False

    # ── Agent Runtime 四层预算与超时保护（复用 ai-service 护栏设计）──
    agent_max_steps: int = 6         # 单次用户提问内，Agent 最多循环几步
    agent_max_tool_calls: int = 8    # 单次提问内，累计最多执行几个工具调用
    agent_max_regen: int = 2         # 参数错误 / JSON 损坏时，最多让模型自纠几次
    agent_max_retries: int = 1       # 工具运行时非参数异常的自动重试次数
    tool_timeout: float = 5.0        # 单个工具调用超时时间（秒）

    # ── Context 上下文与压缩配置 ──
    max_context_tokens: int = 3000   # 估算 token 超过此阈值触发压缩
    max_history_messages: int = 20   # 历史消息条数超过此阈值触发压缩
    keep_recent_turns: int = 3       # 压缩时完整保留最近几轮（按原子轮次保底）
    max_tool_output_chars: int = 800 # 单条工具结果塞入上下文的最大字符数
    compress_use_llm: bool = False   # True 时优先调用 LLM 摘要，失败自动降级规则压缩


settings = Settings()
