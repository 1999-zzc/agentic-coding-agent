"""恢复时沿用已消耗预算；保留在途模型请求用量未知。"""

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from algorithms.budget import ExecutionBudget
from configs.settings import Settings
from harness.checkpoint import DurableSaver


class DurableBudget(ExecutionBudget):
    def __init__(self, settings: Settings, store: DurableSaver) -> None:
        super().__init__(
            settings.max_model_calls,
            settings.max_tool_calls,
            settings.max_total_tokens,
            settings.total_timeout_seconds,
        )
        self.store = store
        saved = store.read("budget")
        self.pending = False
        if saved is not None:
            counters = saved.get("counters", {})
            valid = isinstance(counters, dict) and set(counters) == set(self.fields)
            valid = valid and all(
                type(counters[k]) is int and counters[k] >= 0 for k in self.fields[:7]
            )
            valid = valid and all(
                type(counters[k]) is bool for k in ("_missing_input", "_missing_output")
            )
            valid = valid and (counters["_reason"] is None or isinstance(counters["_reason"], str))
            elapsed = saved.get("active_elapsed")
            valid = (
                valid and type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0
            )
            valid = valid and type(saved.get("pending")) is bool
            valid = (
                valid
                and counters["model_calls"] <= self.max_model_calls
                and counters["tool_calls"] <= self.max_tool_calls
            )
            if not valid:
                raise ValueError("预算检查点损坏，禁止重开或重置预算")
            for name, value in counters.items():
                if name not in self.fields:
                    raise ValueError("预算检查点字段不合法")
                setattr(self, name, value)
            self._started = time.monotonic() - saved["active_elapsed"]
            if saved["pending"]:
                # 已预约请求可能已经计费；不重置次数，也不将未知用量记作0。
                self.missing_usage_calls += 1
                self._missing_input = self._missing_output = True
                if self.max_total_tokens is not None:
                    self._reason = "在途模型调用中断，用量未知，不能继续累计词元预算"
            self.persist()

    fields = (
        "model_calls",
        "tool_calls",
        "verification_calls",
        "known_total_tokens",
        "known_input_tokens",
        "known_output_tokens",
        "missing_usage_calls",
        "_missing_input",
        "_missing_output",
        "_reason",
    )

    def persist(self) -> None:
        self.store.write(
            "budget",
            {
                "counters": {k: getattr(self, k) for k in self.fields},
                "active_elapsed": time.monotonic() - self._started,
                "pending": self.pending,
            },
        )

    @contextmanager
    def _persist_after(self) -> Iterator[None]:
        """成功时持久化失败须停止；已有主异常时保留它并附加写入诊断。"""
        try:
            yield
        except BaseException as primary:
            try:
                self.persist()
            except BaseException as diagnostic_error:
                primary.add_note("预算持久化失败：" + str(diagnostic_error))
            raise
        else:
            self.persist()

    def consume_model(self) -> None:
        with self._persist_after():
            super().consume_model()
            self.pending = True

    def consume_tool(self, kind: str = "tool") -> None:
        with self._persist_after():
            super().consume_tool(kind)

    def record_usage(self, usage: dict[str, Any] | None) -> None:
        self.pending = False
        with self._persist_after():
            super().record_usage(usage)
