"""核心 Agent Runtime 执行引擎（零框架依赖，复用 ai-service/service/agent.py 护栏架构）。

主循环四步（ReAct / Tool-Use Loop）：
  Step 1：接收用户输入，读取对应 Session 并组装上下文（含必要时的历史压缩）
  Step 2：调用 LLM 并通过 parse_llm_output 判断是直接回复，还是需要调用工具
  Step 3：按 ToolRegistry 校验参数、超时熔断与异常重试，执行工具调用
  Step 4：将工具结果以标准 role="tool" 回填上下文，继续循环，直至模型输出最终答案或触及预算上限
"""

from __future__ import annotations

import time
import uuid
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from agent.context import ContextManager, truncate_tool_output
from agent.llm_client import LLMClient, LLMError, default_client
from agent.parser import parse_llm_output
from agent.session import Session, SessionManager
from agent.tool_registry import ToolError, ToolRegistry
from agent.trace import RunTrace, StepTrace, ToolCallTrace
from config.settings import settings
from utils.logger import logger


class AgentRuntime:
    """从零实现的最小可用 Agent Runtime。"""

    def __init__(
        self,
        registry: ToolRegistry,
        llm_client: LLMClient | None = None,
        session_manager: SessionManager | None = None,
        context_manager: ContextManager | None = None,
        max_steps: int | None = None,
        max_tool_calls: int | None = None,
        max_regen: int | None = None,
        max_retries: int | None = None,
        tool_timeout: float | None = None,
    ) -> None:
        self.registry = registry
        self.llm_client = llm_client or default_client
        self.session_manager = session_manager or SessionManager()
        self.context_manager = context_manager or ContextManager()

        # 四层预算 + 跨平台超时保护（沿用 ai-service/service/agent.py 与 ADR-08 设计）
        self.max_steps = settings.agent_max_steps if max_steps is None else max_steps              # 单轮提问内最多循环几步（防死循环）
        self.max_tool_calls = (
            settings.agent_max_tool_calls if max_tool_calls is None else max_tool_calls            # 单轮累计工具调用总次数上限（含并行调用）
        )
        self.max_regen = settings.agent_max_regen if max_regen is None else max_regen              # 坏 JSON / 坏参数最多让模型自纠几次
        self.max_retries = settings.agent_max_retries if max_retries is None else max_retries      # 非参数类瞬态异常的自动重试次数
        self.tool_timeout = settings.tool_timeout if tool_timeout is None else tool_timeout        # 单次工具执行超时阈值（秒）

    def _execute_with_timeout(
        self, name: str, args: dict[str, Any], tool_ctx: dict[str, Any]
    ) -> str:
        """基于线程池的跨平台工具超时熔断（Windows 下无 signal.SIGALRM）。

        注意不能使用 `with ThreadPoolExecutor()`，因为其 __exit__ 默认 wait=True，
        超时后仍会阻塞等待卡死的工作线程；这里显式 shutdown(wait=False)。
        """
        executor = ThreadPoolExecutor(max_workers=1)                                               # 单工作线程执行当前工具，隔离阻塞
        future = executor.submit(self.registry.execute, name, args, tool_ctx)                      # 异步提交工具校验与执行任务
        try:
            return future.result(timeout=self.tool_timeout)                                        # 限时等待结果，超时抛 FuturesTimeoutError
        finally:
            executor.shutdown(wait=False, cancel_futures=True)                                     # 关键：不等待卡死线程，立刻释放主线程

    def _run_tool_with_retry(
        self, name: str, args: dict[str, Any], tool_ctx: dict[str, Any]
    ) -> tuple[str, int]:
        """执行工具：非参数类瞬态异常自动重试 max_retries 次。

        - ToolError（未知工具 / 参数错）：绝不重试，立即上抛给主循环让模型改参数。
        - FuturesTimeoutError（超时）：立即上抛，避免翻倍阻塞。
        - 其他 Exception：重试至多 max_retries 次。
        """
        for attempt in range(1, self.max_retries + 2):                                             # 第 1 次为正常执行，后续为最多 max_retries 次重试
            try:
                output = self._execute_with_timeout(name, args, tool_ctx)                          # 带超时保护地执行工具
                return output, attempt                                                             # 返回 (工具结果, 实际尝试次数)
            except (ToolError, FuturesTimeoutError):
                raise                                                                              # 参数错/超时不重试，直接交回主循环处理
            except Exception:
                if attempt > self.max_retries:                                                     # 重试次数耗尽后仍失败才向上抛
                    raise
        raise RuntimeError("unreachable")

    def _finalize(
        self,
        session: Session,
        trace_id: str,
        user_input: str,
        status: str,
        answer: str,
        tools_used: list[str],
        steps: list[StepTrace],
        total_pt: int,
        total_ct: int,
        started_at: float,
        compressed: bool,
        turn_messages: list[dict[str, Any]],
        commit_full_turn: bool,
    ) -> RunTrace:
        """统一收口：安全提交会话状态、按需压缩上下文、写入 trace 与日志。

        关键协议保护：
        - 正常完成（commit_full_turn=True）：提交本轮完整的 user + tool_calls + tool + assistant，
          保证后续追问能看到工具调用细节。
        - 异常/超限中止（commit_full_turn=False）：只提交干净的 [user, fallback_assistant]，
          绝不在 session.messages 中留下没有匹配 role="tool" 的孤立 tool_calls，
          防止下一轮请求直接触发 API 400。
        """
        if commit_full_turn:
            session.messages.extend(turn_messages)                                                 # 正常完成：保留完整工具轨迹，供后续追问引用
        else:
            session.messages.extend(                                                               # 异常/超限中止：只记干净问答对，防止残留孤立 tool_calls
                [
                    {"role": "user", "content": user_input},
                    {"role": "assistant", "content": answer},
                ]
            )
        session.touch()                                                                            # 刷新会话活跃时间戳

        # 轮次结束后检查是否超限，若超限则立刻折叠早期轮次并更新 memory_summary
        post_compressed = self.context_manager.maybe_compress(session, llm_client=self.llm_client) # 写后即检，保证 /memory 立即可见压缩结果
        total_latency_ms = round((time.perf_counter() - started_at) * 1000)                        # 计算整轮端到端总耗时（毫秒）

        run_trace = RunTrace(
            trace_id=trace_id,
            session_id=session.session_id,
            user_input=user_input,
            status=status,
            answer=answer,
            tools_used=tools_used,
            steps=steps,
            total_prompt_tokens=total_pt,
            total_completion_tokens=total_ct,
            total_latency_ms=total_latency_ms,
            compressed=compressed or post_compressed,
        )
        session.traces.append(run_trace)

        logger.info(
            "agent | trace=%s | session=%s | status=%s | steps=%d | tools=%s | "
            "tok=%d | %dms | compressed=%s",
            trace_id,
            session.session_id,
            status,
            len(steps),
            tools_used,
            total_pt + total_ct,
            total_latency_ms,
            run_trace.compressed,
        )
        return run_trace

    def run(self, session_id: str, user_input: str) -> RunTrace:
        """执行一次完整的 Agent 对话轮次（四步主循环）。"""
        text = user_input.strip()
        if not text:
            raise ValueError("用户输入不能为空")

        # ── Step 1：接收用户输入，定位独立 Session 并确保上下文未超限 ──
        session = self.session_manager.get_or_create(session_id)                                   # 按窗口 ID 取得隔离会话（无则新建）
        pre_compressed = self.context_manager.maybe_compress(session, llm_client=self.llm_client)  # 发送前检查上下文是否超限，超限先折叠旧轮次

        trace_id = uuid.uuid4().hex[:8]                                                            # 本次提问唯一链路 ID，串联日志与 Trace
        started_at = time.perf_counter()                                                           # 高精度计时起点
        turn_messages: list[dict[str, Any]] = [{"role": "user", "content": text}]                  # 本轮暂存消息，结束时统一安全提交到 session
        tool_schemas = self.registry.to_openai_schemas()                                           # 导出所有已注册工具的 JSON Schema 给模型决策
        tool_ctx = {"session_id": session.session_id}                                              # 运行时可信上下文（由代码注入，不让 LLM 传）

        total_pt = 0                                                                               # 累计输入 prompt_tokens
        total_ct = 0                                                                               # 累计输出 completion_tokens
        tool_calls_count = 0                                                                       # 本轮累计已调用工具次数（按次计数）
        regen_count = 0                                                                            # 本轮参数解析/校验错误自纠次数
        tools_used: list[str] = []                                                                 # 去重记录本轮用过哪些工具
        steps_trace: list[StepTrace] = []                                                          # 记录每一步的思考、工具和耗时

        for step in range(1, self.max_steps + 1):                                                  # 核心循环：受 max_steps 保护
            step_t0 = time.perf_counter()
            request_messages = self.context_manager.build_messages(session, turn_messages)         # 拼装：System + Memory摘要 + 近期轮次 + 本轮消息

            # ── Step 2：调用 LLM 并解析输出（思考 / 工具调用 / 最终答案）──
            try:
                choice, usage = self.llm_client.chat(
                    request_messages,
                    tools=tool_schemas or None,                                                    # 把工具 Schema 发给模型做自主决策
                    raw_message=True,                                                              # 要回完整 Choice 以读取 finish_reason 和 tool_calls
                    return_usage=True,                                                             # 同时拿回 token 用量做统计
                )
            except LLMError as e:
                fallback = f"模型服务调用失败：{e.message}"
                return self._finalize(
                    session,
                    trace_id,
                    text,
                    "llm_error",
                    fallback,
                    tools_used,
                    steps_trace,
                    total_pt,
                    total_ct,
                    started_at,
                    pre_compressed,
                    turn_messages,
                    commit_full_turn=False,
                )
            except Exception as e:
                logger.warning("agent | unexpected llm exception trace=%s: %s", trace_id, e)
                fallback = f"模型调用发生未预期异常：{e}"
                return self._finalize(
                    session,
                    trace_id,
                    text,
                    "llm_error",
                    fallback,
                    tools_used,
                    steps_trace,
                    total_pt,
                    total_ct,
                    started_at,
                    pre_compressed,
                    turn_messages,
                    commit_full_turn=False,
                )

            pt = getattr(usage, "prompt_tokens", 0) if usage is not None else 0
            ct = getattr(usage, "completion_tokens", 0) if usage is not None else 0
            total_pt += pt
            total_ct += ct

            parsed = parse_llm_output(choice)                                                      # 统一抽取 thought / tool_calls / final_answer

            # ── 正常出口：模型不再请求工具，直接返回最终答案 ──
            if not parsed.is_tool_call:                                                            # 无工具调用 => 本轮循环结束
                answer = parsed.final_answer or "（模型未返回有效文本内容）"
                step_trace = StepTrace(
                    step=step,
                    thought=parsed.thought,                                                        # 思考过程仅进 Trace，不回灌下一轮 messages
                    final_answer=answer,
                    finish_reason=parsed.finish_reason,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=round((time.perf_counter() - step_t0) * 1000),
                )
                steps_trace.append(step_trace)
                turn_messages.append({"role": "assistant", "content": answer})                     # 记入最终回复
                return self._finalize(
                    session,
                    trace_id,
                    text,
                    "ok",
                    answer,
                    tools_used,
                    steps_trace,
                    total_pt,
                    total_ct,
                    started_at,
                    pre_compressed,
                    turn_messages,
                    commit_full_turn=True,                                                         # 正常收口：完整写入本轮对话与工具记录
                )

            # ── Step 3：记录 assistant(tool_calls) 并逐个执行工具 ──
            # 手写标准字段（不调用 model_dump），避免带入 API 不接受的冗余属性；
            # 同时不把 thought 回灌进 content，避免跨轮思维链污染。
            turn_messages.append(
                {
                    "role": "assistant",
                    "content": None,                                                               # 刻意留空，防止把中间思考写进多轮历史
                    "tool_calls": [
                        {
                            "id": tc.id,                                                           # 凭据 ID：必须与后续 role="tool" 的 tool_call_id 一一对应
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": tc.raw_arguments,                                     # 保持原始 JSON 字符串发回 API
                            },
                        }
                        for tc in parsed.tool_calls
                    ],
                }
            )

            step_tool_traces: list[ToolCallTrace] = []
            for tc in parsed.tool_calls:                                                           # for 而非 if：原生支持模型一轮并行调用多个工具
                tool_calls_count += 1                                                              # 每执行一个工具就记一次数
                if tool_calls_count > self.max_tool_calls:                                         # 超过单轮工具预算 -> 熔断中止
                    step_tool_traces.append(
                        ToolCallTrace(
                            call_id=tc.id,
                            tool_name=tc.name,
                            arguments=tc.arguments if tc.arguments is not None else tc.raw_arguments,
                            status="limit_exceeded",
                            output_preview="超过单轮工具调用上限",
                            latency_ms=0,
                            attempts=0,
                        )
                    )
                    steps_trace.append(
                        StepTrace(
                            step=step,
                            thought=parsed.thought,
                            tool_calls=step_tool_traces,
                            finish_reason=parsed.finish_reason,
                            prompt_tokens=pt,
                            completion_tokens=ct,
                            latency_ms=round((time.perf_counter() - step_t0) * 1000),
                        )
                    )
                    fallback = f"已达到单轮最大工具调用次数上限（{self.max_tool_calls} 次），本次任务中止。"
                    return self._finalize(
                        session,
                        trace_id,
                        text,
                        "max_tool_calls",
                        fallback,
                        tools_used,
                        steps_trace,
                        total_pt,
                        total_ct,
                        started_at,
                        pre_compressed,
                        turn_messages,
                        commit_full_turn=False,
                    )

                if tc.name and tc.name not in tools_used:
                    tools_used.append(tc.name)

                tc_t0 = time.perf_counter()
                attempts = 0
                tc_status = "ok"

                if tc.parse_error is not None:
                    regen_count += 1
                    tc_status = "parse_error"
                    raw_output = f"参数 JSON 解析失败：{tc.parse_error}。请修正为合法 JSON 对象后重新调用。"
                    if regen_count > self.max_regen:
                        step_tool_traces.append(
                            ToolCallTrace(
                                call_id=tc.id,
                                tool_name=tc.name,
                                arguments=tc.raw_arguments,
                                status=tc_status,
                                output_preview=raw_output[:160],
                                latency_ms=round((time.perf_counter() - tc_t0) * 1000),
                                attempts=0,
                            )
                        )
                        steps_trace.append(
                            StepTrace(
                                step=step,
                                thought=parsed.thought,
                                tool_calls=step_tool_traces,
                                finish_reason=parsed.finish_reason,
                                prompt_tokens=pt,
                                completion_tokens=ct,
                                latency_ms=round((time.perf_counter() - step_t0) * 1000),
                            )
                        )
                        fallback = f"模型生成的工具参数连续出错超过 {self.max_regen} 次，已终止执行。"
                        return self._finalize(
                            session,
                            trace_id,
                            text,
                            "max_regen",
                            fallback,
                            tools_used,
                            steps_trace,
                            total_pt,
                            total_ct,
                            started_at,
                            pre_compressed,
                            turn_messages,
                            commit_full_turn=False,
                        )
                else:
                    try:
                        raw_output, attempts = self._run_tool_with_retry(
                            tc.name, tc.arguments or {}, tool_ctx
                        )
                    except ToolError as e:
                        regen_count += 1
                        tc_status = "bad_args"
                        raw_output = f"参数错误（{e.code}）：{e.message}，请修正后重新调用。"
                        if regen_count > self.max_regen:
                            step_tool_traces.append(
                                ToolCallTrace(
                                    call_id=tc.id,
                                    tool_name=tc.name,
                                    arguments=tc.arguments,
                                    status=tc_status,
                                    output_preview=raw_output[:160],
                                    latency_ms=round((time.perf_counter() - tc_t0) * 1000),
                                    attempts=0,
                                )
                            )
                            steps_trace.append(
                                StepTrace(
                                    step=step,
                                    thought=parsed.thought,
                                    tool_calls=step_tool_traces,
                                    finish_reason=parsed.finish_reason,
                                    prompt_tokens=pt,
                                    completion_tokens=ct,
                                    latency_ms=round((time.perf_counter() - step_t0) * 1000),
                                )
                            )
                            fallback = f"参数连续非法超过 {self.max_regen} 次，终止：{e.message}"
                            return self._finalize(
                                session,
                                trace_id,
                                text,
                                "max_regen",
                                fallback,
                                tools_used,
                                steps_trace,
                                total_pt,
                                total_ct,
                                started_at,
                                pre_compressed,
                                turn_messages,
                                commit_full_turn=False,
                            )
                    except FuturesTimeoutError:
                        tc_status = "timeout"
                        attempts = 1
                        raw_output = (
                            f"工具 {tc.name} 执行超时（超过 {self.tool_timeout} 秒），"
                            "请向用户说明超时情况或尝试其他方式。"
                        )
                    except Exception as e:
                        tc_status = "error"
                        attempts = self.max_retries + 1
                        raw_output = f"工具 {tc.name} 执行失败（已重试 {self.max_retries} 次）：{e}"

                tool_content = truncate_tool_output(
                    raw_output, self.context_manager.max_tool_output_chars                         # 截断超长工具结果，防止撑爆上下文窗口
                )
                # ── Step 4：以标准 tool role 回填结果，下一轮交由 LLM 决定继续调用还是回复 ──
                turn_messages.append(
                    {
                        "role": "tool",                                                            # OpenAI 协议标准工具结果角色
                        "tool_call_id": tc.id,                                                     # 与上一步 assistant.tool_calls[].id 精准配对
                        "content": tool_content,
                    }
                )
                step_tool_traces.append(
                    ToolCallTrace(
                        call_id=tc.id,
                        tool_name=tc.name,
                        arguments=tc.arguments if tc.arguments is not None else tc.raw_arguments,
                        status=tc_status,
                        output_preview=tool_content.replace("\n", " ")[:160],
                        latency_ms=round((time.perf_counter() - tc_t0) * 1000),
                        attempts=attempts,
                    )
                )

            steps_trace.append(
                StepTrace(
                    step=step,
                    thought=parsed.thought,
                    tool_calls=step_tool_traces,
                    finish_reason=parsed.finish_reason,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=round((time.perf_counter() - step_t0) * 1000),
                )
            )

        # ── 兜底出口：达到 max_steps 仍未产出最终答案 ──
        fallback = f"已达到最大推理步数上限（{self.max_steps} 步），未能得出最终答案。"
        return self._finalize(
            session,
            trace_id,
            text,
            "max_steps",
            fallback,
            tools_used,
            steps_trace,
            total_pt,
            total_ct,
            started_at,
            pre_compressed,
            turn_messages,
            commit_full_turn=False,
        )
