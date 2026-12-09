"""默认只写本地，记录可见事件与时间；不记录隐藏思维链。"""

import time
from typing import Any

from memory.trajectory import Trajectory


class LocalObserver(Trajectory):
    def __init__(self, path: Any, run_id: str, console: bool = False) -> None:
        super().__init__(path)
        self.run_id = run_id
        self.step_id: str | None = None
        self.console = console
        self._starts: dict[str, float] = {}

    def record(self, kind: str, **data: Any) -> None:
        if kind == "harness_step_start":
            self.step_id = data.get("step_id")
        if kind == "recovery_transition":
            self.step_id = data.get("current_step")
        super().record(
            kind, step_id=self.step_id, **{k: v for k, v in data.items() if k != "step_id"}
        )
        if self.console and kind in {
            "plan_validated",
            "recovery_transition",
            "tool_execution",
            "checkpoint_recovery",
            "sandbox_start",
            "run_end",
        }:
            print(f"[{kind}] {data}", flush=True)

    def on_chat_model_start(
        self, serialized: Any, messages: Any, *, run_id: Any, **kwargs: Any
    ) -> None:
        self._starts[str(run_id)] = time.monotonic()
        super().on_chat_model_start(serialized, messages, run_id=run_id, **kwargs)

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        super().on_llm_end(response, run_id=run_id, **kwargs)
        started = self._starts.pop(str(run_id), None)
        self.record(
            "model_duration",
            call_id=str(run_id),
            duration_seconds=None if started is None else time.monotonic() - started,
        )

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        super().on_llm_error(error, run_id=run_id, **kwargs)
        started = self._starts.pop(str(run_id), None)
        self.record(
            "model_duration",
            call_id=str(run_id),
            failed=True,
            duration_seconds=None if started is None else time.monotonic() - started,
        )

    def on_tool_start(self, serialized: Any, input_str: str, *, run_id: Any, **kwargs: Any) -> None:
        self._starts[str(run_id)] = time.monotonic()
        super().on_tool_start(serialized, input_str, run_id=run_id, **kwargs)

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        super().on_tool_end(output, run_id=run_id, **kwargs)
        started = self._starts.pop(str(run_id), None)
        self.record(
            "tool_duration",
            tool_run_id=str(run_id),
            tool_call_id=getattr(output, "tool_call_id", None),
            duration_seconds=None if started is None else time.monotonic() - started,
        )
        if self.console:
            print(f"[工具反馈] {getattr(output, 'content', output)}", flush=True)

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        super().on_tool_error(error, run_id=run_id, **kwargs)
        started = self._starts.pop(str(run_id), None)
        self.record(
            "tool_duration",
            tool_run_id=str(run_id),
            tool_call_id=None,
            failed=True,
            duration_seconds=None if started is None else time.monotonic() - started,
        )
