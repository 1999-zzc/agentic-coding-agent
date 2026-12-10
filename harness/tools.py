"""受限工具的参数、权限、操作日志与可核验重放；不提供宿主命令。"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable
from typing import Any
from uuid import uuid4

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import Field

from algorithms.failure_classifier import classify_failure
from harness.checkpoint import DurableSaver, RecoveryError


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


class ApprovalRequired(RecoveryError):
    """审批只来自控制器；技能文本、模型或目标文件不能批准。"""


class ToolExecutor:
    def __init__(
        self,
        tools: list[BaseTool],
        allowed: set[str],
        store: DurableSaver,
        capture: Callable[[], dict[str, str]],
        record: Callable[..., None],
        *,
        budget: Any = None,
        max_read_retries: int = 1,
        high_risk: set[str] | None = None,
    ) -> None:
        if not 0 <= max_read_retries <= 2:
            raise ValueError("安全读取最多重试2次")
        self.registry = {tool.name: tool for tool in tools}
        if len(self.registry) != len(tools) or not allowed <= self.registry.keys():
            raise ValueError("工具注册重复或授权未知工具")
        self.allowed, self.store, self.capture, self.record = allowed, store, capture, record
        self.budget, self.max_read_retries = budget, max_read_retries
        self.high_risk = high_risk or set()
        self.lock = threading.RLock()  # 包含读取/修改/快照核验，禁止同工作区并行写。

    def _snapshot(self) -> dict[str, str]:
        if self.budget is not None:
            self.budget.consume_tool(kind="export")
        return self.capture()

    def approve(self, call_id: str, request_digest: str) -> None:
        self.store.write("approval:" + call_id, request_digest)

    def invoke(
        self,
        name: str,
        args: dict[str, Any],
        call_id: str,
        handler: Callable[[], Any],
        *,
        charged: bool = True,
    ) -> Any:
        with self.lock:
            if name not in self.allowed:
                raise PermissionError(f"未授权工具：{name}")
            schema: Any = self.registry[name].get_input_schema()
            if not set(args) <= schema.model_fields.keys():
                raise ValueError("工具参数包含未知字段")
            schema.model_validate(args)
            request_hash = digest([name, args])
            if name in self.high_risk and self.store.read("approval:" + call_id) != request_hash:
                self.record(
                    "approval_required",
                    tool_call_id=call_id,
                    tool=name,
                    request_digest=request_hash,
                )
                raise ApprovalRequired(f"需人工批准 {call_id}={request_hash}")
            if not charged and self.budget:
                self.budget.consume_tool()
            journal = self.store.read("operations") or {}
            prior = journal.get(call_id)
            if prior and prior["request_hash"] != request_hash:
                raise RecoveryError("相同工具调用标识的参数发生变化")
            before = self._snapshot()
            before_hash = digest(before)
            if prior and prior["state"] == "applied" and before_hash == prior["after_hash"]:
                self.record(
                    "tool_execution",
                    tool_call_id=call_id,
                    tool=name,
                    outcome="cached",
                    duration_seconds=0.0,
                )
                return self._decode(prior["result"])
            # 新的模型调用ID也不得重复套用同一非幂等替换。
            if name == "replace_source":
                for old in reversed(list(journal.values())):
                    if old["request_hash"] == request_hash and old["state"] == "applied":
                        if before_hash == old["after_hash"]:
                            self.record(
                                "tool_execution",
                                tool_call_id=call_id,
                                tool=name,
                                outcome="duplicate_verified",
                                duration_seconds=0.0,
                            )
                            return self._decode(old["result"])
                        raise RecoveryError("重复修改参数但工作区已变化，需人工核查")
            if prior and prior["state"] in {"prepared", "uncertain"}:
                if before_hash == prior.get("expected_hash"):
                    result = {"replaced": True, "recovered_by_hash": True}
                    journal[call_id] = {
                        **prior,
                        "state": "applied",
                        "after_hash": before_hash,
                        "result": self._encode(result),
                    }
                    self.store.write("operations", journal)
                    self.store.write("workspace", before)
                    return result
                if before_hash != prior["before_hash"]:
                    raise RecoveryError("未完成操作与当前工作区均不一致，停止恢复")
            expected = None
            if name == "replace_source":
                path, old, new = args["path"], args["old"], args["new"]
                if path not in before or not old or before[path].count(old) != 1:
                    raise ValueError("替换需授权文件内唯一且非空的原文")
                expected = {**before, path: before[path].replace(old, new, 1)}
            entry: dict[str, Any] = {
                "tool": name,
                "request_hash": request_hash,
                "state": "prepared",
                "before_hash": before_hash,
                "expected_hash": digest(expected) if expected else None,
            }
            journal[call_id] = entry
            self.store.write("operations", journal)
            started = time.monotonic()
            attempts = 0
            while True:
                try:
                    result = handler()
                    after = self._snapshot()
                    if expected is not None and digest(after) not in {
                        digest(expected),
                        before_hash,
                    }:
                        raise RecoveryError("写入结果不符合预期，禁止盲目重试")
                    entry.update(
                        state="applied", after_hash=digest(after), result=self._encode(result)
                    )
                    # 先提交工作区，再允许工具返回；graph稍后checkpoint可能落后，日志可核验去重。
                    self.store.write("workspace", after)
                    self.store.write("operations", journal)
                    self.record(
                        "tool_execution",
                        tool_call_id=call_id,
                        tool=name,
                        outcome="applied",
                        attempts=attempts + 1,
                        before_hash=before_hash,
                        after_hash=digest(after),
                        duration_seconds=time.monotonic() - started,
                    )
                    return result
                except Exception as exc:
                    pure_read = name in {"list_files", "read_source", "search_source"}
                    if (
                        pure_read
                        and isinstance(exc, (ConnectionError, TimeoutError))
                        and attempts < self.max_read_retries
                    ):
                        attempts += 1
                        if self.budget:
                            self.budget.consume_tool()
                        continue
                    entry.update(state="uncertain", error_type=type(exc).__name__, error=str(exc))
                    # 诊断落盘失败不能覆盖工具主异常；两个记录出口都应尝试。
                    try:
                        self.store.write("operations", journal)
                    except BaseException as diagnostic_error:
                        exc.add_note("工具不确定状态保存失败：" + str(diagnostic_error))
                    try:
                        self.record(
                            "tool_execution",
                            tool_call_id=call_id,
                            tool=name,
                            outcome="uncertain",
                            error_type=type(exc).__name__,
                            failure_type=classify_failure({"exception": exc}).failure_type,
                            duration_seconds=time.monotonic() - started,
                        )
                    except BaseException as diagnostic_error:
                        exc.add_note("工具异常事件记录失败：" + str(diagnostic_error))
                    raise

    @staticmethod
    def _encode(result: Any) -> dict[str, Any]:
        return (
            {"tool_message": result.model_dump(mode="json")}
            if isinstance(result, ToolMessage)
            else {"value": result}
        )

    @staticmethod
    def _decode(value: dict[str, Any]) -> Any:
        return (
            ToolMessage.model_validate(value["tool_message"])
            if "tool_message" in value
            else value["value"]
        )

    def wrap(self) -> list[BaseTool]:
        return [
            JournaledTool(
                name=t.name,
                description=t.description,
                args_schema=t.args_schema,
                original=t,
                executor=self,
            )
            for t in self.registry.values()
            if t.name in self.allowed
        ]


class JournaledTool(BaseTool):
    original: BaseTool = Field(exclude=True)
    executor: Any = Field(exclude=True)

    def invoke(self, input: Any, config: Any = None, **kwargs: Any) -> Any:
        is_call = isinstance(input, dict) and input.get("type") == "tool_call"
        args = input["args"] if is_call else input
        if not isinstance(args, dict):
            raise ValueError("运行控制工具只接受结构化参数")
        call_id = str(input["id"]) if is_call else uuid4().hex
        result = self.executor.invoke(
            self.name, args, call_id, lambda: self.original.invoke(input, config, **kwargs)
        )
        if is_call and isinstance(result, ToolMessage):
            # 同参数的新模型调用可复用已核验结果，但消息必须回应当前调用标识。
            return result.model_copy(
                update={"tool_call_id": call_id, "name": self.name, "id": "harness-tool-" + call_id}
            )
        if is_call and not isinstance(result, ToolMessage):
            return ToolMessage(
                content=json.dumps(result, ensure_ascii=False),
                tool_call_id=call_id,
                name=self.name,
                id="harness-tool-" + call_id,
            )
        return result

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        raise RecoveryError("必须经invoke执行经过日志校验的工具")
