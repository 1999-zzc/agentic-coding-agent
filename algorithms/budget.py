"""所有策略共享的预算与官方回调：创建新子图不会创建新预算。"""

import threading
import time
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langchain_core.outputs import LLMResult

from algorithms.react import BudgetExceeded


class ExecutionBudget:
    """原子计数调用、实际词元与墙钟时间；超限标志对整个运行保持有效。"""

    def __init__(
        self,
        max_model_calls: int,
        max_tool_calls: int,
        max_total_tokens: int | None = None,
        total_timeout_seconds: float = 300,
    ) -> None:
        if max_model_calls < 1 or max_tool_calls < 1 or total_timeout_seconds <= 0:
            raise ValueError("调用上限和总运行期限必须大于零")
        if max_total_tokens is not None and max_total_tokens < 1:
            raise ValueError("总词元上限必须大于零或不设置")
        self.max_model_calls = max_model_calls
        self.max_tool_calls = max_tool_calls
        self.max_total_tokens = max_total_tokens
        self.total_timeout_seconds = total_timeout_seconds
        self.model_calls = 0
        self.tool_calls = 0
        self.verification_calls = 0
        self.known_total_tokens = 0
        self.known_input_tokens = 0
        self.known_output_tokens = 0
        self.missing_usage_calls = 0
        self._missing_input = False
        self._missing_output = False
        self._started = time.monotonic()
        self._reason: str | None = None
        self._lock = threading.Lock()

    def _check_locked(self) -> None:
        if self._reason is not None:
            raise BudgetExceeded(self._reason)
        if time.monotonic() - self._started >= self.total_timeout_seconds:
            self._reason = "全局时间预算耗尽"
            raise BudgetExceeded(self._reason)

    def check(self) -> None:
        with self._lock:
            self._check_locked()

    def consume_model(self) -> None:
        """每次实际模型请求前调用，规划修复及框架内部调用也走这里。"""
        with self._lock:
            self._check_locked()
            if self.model_calls >= self.max_model_calls:
                self._reason = "全局模型调用预算耗尽"
                raise BudgetExceeded(self._reason)
            if (
                self.max_total_tokens is not None
                and self.known_total_tokens >= self.max_total_tokens
            ):
                self._reason = "全局词元预算耗尽"
                raise BudgetExceeded(self._reason)
            self.model_calls += 1

    def consume_tool(self, kind: str = "tool") -> None:
        """包括模型工具与控制器初始、步骤、最终验证，均使用同一上限。"""
        with self._lock:
            self._check_locked()
            if self.tool_calls >= self.max_tool_calls:
                self._reason = "全局工具调用预算耗尽"
                raise BudgetExceeded(self._reason)
            self.tool_calls += 1
            if kind == "verification":
                self.verification_calls += 1

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        """只记录供应商实际返回值；启用词元上限却缺失用量时立即终止。"""
        with self._lock:
            total = usage.get("total_tokens") if usage else None
            if isinstance(total, bool) or not isinstance(total, int) or total < 0:
                self.missing_usage_calls += 1
                self._missing_input = self._missing_output = True
                if self.max_total_tokens is not None:
                    self._reason = "供应商未提供有效用量，无法执行全局词元预算"
            else:
                self.known_total_tokens += total
                for key in ("input_tokens", "output_tokens"):
                    value = usage.get(key) if usage else None
                    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                        if key == "input_tokens":
                            self.known_input_tokens += value
                        else:
                            self.known_output_tokens += value
                    elif key == "input_tokens":
                        self._missing_input = True
                    else:
                        self._missing_output = True
                if (
                    self.max_total_tokens is not None
                    and self.known_total_tokens > self.max_total_tokens
                ):
                    self._reason = "实际返回用量超过全局词元预算"
            self._check_locked()

    def remaining_seconds(self) -> float:
        with self._lock:
            self._check_locked()
            return max(0.0, self.total_timeout_seconds - (time.monotonic() - self._started))

    def snapshot(self) -> dict[str, Any]:
        """诊断快照即使预算耗尽也可读取；缺失实际用量用 None 表示。"""
        with self._lock:
            elapsed = max(0.0, time.monotonic() - self._started)
            return {
                "model_calls": self.model_calls,
                "tool_calls": self.tool_calls,
                "verification_calls": self.verification_calls,
                "remaining_model_calls": max(0, self.max_model_calls - self.model_calls),
                "remaining_tool_calls": max(0, self.max_tool_calls - self.tool_calls),
                "total_tokens": None if self.missing_usage_calls else self.known_total_tokens,
                "input_tokens": None if self._missing_input else self.known_input_tokens,
                "output_tokens": None if self._missing_output else self.known_output_tokens,
                "known_total_tokens": self.known_total_tokens,
                "missing_usage_calls": self.missing_usage_calls,
                "max_total_tokens": self.max_total_tokens,
                "remaining_total_tokens": (
                    None
                    if self.max_total_tokens is None or self.missing_usage_calls
                    else max(0, self.max_total_tokens - self.known_total_tokens)
                ),
                "elapsed_seconds": elapsed,
                "remaining_seconds": max(0.0, self.total_timeout_seconds - elapsed),
                "exhausted_reason": self._reason,
            }


class BudgetCallback(BaseCallbackHandler):
    """继承官方回调，异常必须向上传播，防止预算失败被当成普通日志。"""

    raise_error = True

    def __init__(self, budget: ExecutionBudget) -> None:
        self.budget = budget
        self._seen_starts: set[UUID] = set()
        self._seen_ends: set[UUID] = set()
        self._lock = threading.Lock()

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            if run_id in self._seen_starts:
                return
            self.budget.consume_model()
            self._seen_starts.add(run_id)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            if run_id in self._seen_ends:
                return
            self._seen_ends.add(run_id)
        usages = []
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                usage = getattr(message, "usage_metadata", None)
                if usage:
                    usages.append(usage)
                    break  # 每个输入只计一次请求用量，不按候选答案重复计数。
        if usages:
            combined = {
                key: sum(usage[key] for usage in usages)
                for key in ("input_tokens", "output_tokens", "total_tokens")
                if all(
                    isinstance(usage.get(key), int)
                    and not isinstance(usage.get(key), bool)
                    and usage[key] >= 0
                    for usage in usages
                )
            }
            self.budget.record_usage(combined)
            return
        token_usage = (response.llm_output or {}).get("token_usage")
        if isinstance(token_usage, dict):
            token_usage = {
                "input_tokens": token_usage.get("prompt_tokens"),
                "output_tokens": token_usage.get("completion_tokens"),
                "total_tokens": token_usage.get("total_tokens"),
            }
        self.budget.record_usage(token_usage if isinstance(token_usage, dict) else None)

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        with self._lock:
            if run_id in self._seen_ends:
                return
            self._seen_ends.add(run_id)
        # 请求失败可能已产生供应商用量，不能将未知值记为零。
        try:
            self.budget.record_usage(None)
        except BudgetExceeded as exc:
            # 框架仍会抛出原始模型异常；补充预算诊断而不将其覆盖。
            error.add_note(f"模型请求失败后的预算诊断：{exc}")
