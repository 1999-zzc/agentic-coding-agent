"""逐事件刷新 JSONL（逐行 JSON）记录，不收集环境变量或隐藏思维链。"""

import json
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any, ParamSpec, TypeVar
from uuid import uuid4

from langchain_core.callbacks import BaseCallbackHandler
from langsmith import tracing_context

from algorithms.react import BudgetExceeded

P = ParamSpec("P")
R = TypeVar("R")


def local_tracing_only(function: Callable[P, R]) -> Callable[P, R]:
    """入口显式关闭第三方跟踪，不让其他项目的环境设置自动授权外发。"""

    @wraps(function)
    def wrapped(*args: P.args, **kwargs: P.kwargs) -> R:
        with tracing_context(enabled=False):
            return function(*args, **kwargs)

    return wrapped


_OMITTED = "[已省略：包含推理标记的内容]"
_DROP = object()
_PRIVATE_KEYS = frozenset(
    {
        "additional_kwargs",
        "llm_output",
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "reasoning_text",
        "thinking",
        "redacted_thinking",
        "analysis",
        "chain_of_thought",
        "api_key",
        "authorization",
        "access_token",
        "refresh_token",
        "secret_key",
    }
)
_REASONING_TYPES = frozenset(
    {
        "reasoning",
        "reasoning_content",
        "reasoning_text",
        "thinking",
        "redacted_thinking",
        "analysis",
    }
)
_MODEL_METADATA = frozenset({"model_name", "model", "model_version"})
_MESSAGE_FIELDS = frozenset(
    {
        "content",
        "type",
        "id",
        "name",
        "tool_call_id",
        "status",
        "tool_calls",
        "invalid_tool_calls",
        "usage_metadata",
        "response_metadata",
    }
)


def _public_value(value: Any, depth: int = 0) -> Any:
    """仅过滤已知敏感结构/标记，不承诺识别普通正文中的所有秘密。

    带推理标记的字符串整段省略，不解析或抽取标记内外的回答。
    未知供应商对象不转成repr，防止其隐式包含响应头或凭据。
    """
    if depth > 64:
        return "[已省略：嵌套过深]"
    if isinstance(value, str):
        lowered = value.casefold()
        if any(marker in lowered for marker in ("<think", "</think", "<analysis", "</analysis")):
            return _OMITTED
        return value
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, Path):
        return _public_value(str(value), depth + 1)
    if hasattr(value, "model_dump"):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        block_type = value.get("type")
        if isinstance(block_type, str) and block_type.casefold() in _REASONING_TYPES:
            return _DROP
        # 文本内容块的额外字段可能包含供应商注解、签名或推理，不整块透传。
        if isinstance(block_type, str) and block_type in {"text", "input_text", "output_text"}:
            value = {key: value[key] for key in ("type", "text") if key in value}
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                continue
            normalized = key.casefold().replace("-", "_")
            if normalized in _PRIVATE_KEYS or _public_value(key, depth + 1) == _OMITTED:
                continue
            if normalized == "response_metadata":
                item = (
                    {
                        name: text
                        for name, text in item.items()
                        if name in _MODEL_METADATA and isinstance(text, str)
                    }
                    if isinstance(item, dict)
                    else {}
                )
            public = _public_value(item, depth + 1)
            if public is not _DROP:
                result[key] = public
        return result
    if isinstance(value, (list, tuple)):
        values = (_public_value(item, depth + 1) for item in value)
        return [item for item in values if item is not _DROP]
    return "[已省略：未授权序列化对象]"


def public_message(message: Any) -> dict[str, Any]:
    """只记录可见消息、工具请求和实际用量；模型版本元数据保留供评测核验。"""
    data = message.model_dump(mode="json")
    return dict(
        _public_value({key: value for key, value in data.items() if key in _MESSAGE_FIELDS})
    )


def public_usage(message: Any, response: Any) -> dict[str, Any] | None:
    """保留实际用量；仅从已知供应商计数字段回退，不保存完整原始响应。"""
    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        return dict(usage)
    output = getattr(response, "llm_output", None)
    tokens = output.get("token_usage") if isinstance(output, dict) else None
    if not isinstance(tokens, dict):
        return None
    names = {
        "input_tokens": "prompt_tokens",
        "output_tokens": "completion_tokens",
        "total_tokens": "total_tokens",
    }
    result = {
        public: value
        for public, vendor in names.items()
        if isinstance(value := tokens.get(vendor), int)
        and not isinstance(value, bool)
        and value >= 0
    }
    return result or None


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
            self._stream.write(json.dumps(_public_value(event), ensure_ascii=False) + "\n")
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
            messages=[[public_message(m) for m in batch] for batch in messages],
        )

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        for batch in response.generations:
            for generation in batch:
                message = getattr(generation, "message", None)
                self.record(
                    "model_end",
                    call_id=str(run_id),
                    message=public_message(message) if message else generation.text,
                    usage=public_usage(message, response),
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
