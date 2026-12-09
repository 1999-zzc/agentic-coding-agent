"""逐事件刷新 JSONL（逐行 JSON）记录，不收集环境变量或隐藏思维链。"""

import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler

from algorithms.react import BudgetExceeded


class Trajectory(BaseCallbackHandler):
    raise_error = True

    def __init__(self, path: Path, model_limit: int | None = None) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = str(uuid4())
        self._lock = threading.Lock()
        self._seq = 0
        self._model_limit = model_limit
        self._model_calls = 0
        # 独占创建，避免覆盖已有实验。
        self._stream = path.open("x", encoding="utf-8")
        path.chmod(0o600)

    def record(self, kind: str, **data: Any) -> None:
        with self._lock:
            self._seq += 1
            event = {
                "schema_version": 1,
                "run_id": self.run_id,
                "seq": self._seq,
                "time": datetime.now(UTC).isoformat(),
                "kind": kind,
                **data,
            }
            self._stream.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
            self._stream.flush()

    def record_phase(
        self,
        phase: str,
        before: dict[str, Any],
        after: dict[str, Any],
        **data: Any,
    ) -> None:
        """记录额外算法调用的实际成本差；用量缺失不填零，调用方负责预算计费。"""
        cost: dict[str, int | float | None] = {}
        for key in ("model_calls", "tool_calls", "total_tokens", "elapsed_seconds"):
            start, end = before.get(key), after.get(key)
            if (
                isinstance(start, (int, float))
                and not isinstance(start, bool)
                and isinstance(end, (int, float))
                and not isinstance(end, bool)
            ):
                cost[key] = end - start
            else:
                cost[key] = None
        self.record(
            "algorithm_phase",
            phase=phase,
            budget_before=before,
            budget_after=after,
            cost=cost,
            **data,
        )

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: Any, *, run_id: Any, **kwargs: Any
    ) -> None:
        with self._lock:
            if self._model_limit is not None and self._model_calls >= self._model_limit:
                raise BudgetExceeded("模型请求总预算耗尽（包含框架内部调用）")
            self._model_calls += 1
        self.record(
            "model_start",
            call_id=str(run_id),
            messages=[[m.model_dump(mode="json") for m in batch] for batch in messages],
        )

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                self.record(
                    "model_end",
                    call_id=str(run_id),
                    message=message.model_dump(mode="json") if message else generation.text,
                    usage=getattr(message, "usage_metadata", None),
                    llm_output=response.llm_output,
                )

    def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self.record(
            "model_error", call_id=str(run_id), error_type=type(error).__name__, error=str(error)
        )

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: Any, **kwargs: Any
    ) -> None:
        self.record("tool_start", call_id=str(run_id), name=serialized.get("name"), input=input_str)

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        self.record(
            "tool_end",
            call_id=str(run_id),
            output=output.model_dump(mode="json") if hasattr(output, "model_dump") else output,
        )

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self.record(
            "tool_error", call_id=str(run_id), error_type=type(error).__name__, error=str(error)
        )

    def close(self) -> None:
        self._stream.close()
