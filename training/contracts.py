"""只表达授权可见交互；隐藏裁判和推理文本不属于训练输入模式。"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Split = Literal["train", "validation", "test"]
Status = Literal["passed", "failed", "error", "timeout", "budget_exhausted", "incomplete"]
TOOLS = frozenset({"list_files", "read_source", "search_source", "replace_source", "run_tests"})
ARGS = {
    "list_files": set(),
    "read_source": {"path"},
    "search_source": {"query"},
    "replace_source": {"path", "old", "new"},
    "run_tests": set(),
}
BLOCKED = (
    "/judge",
    "/oracle",
    "final_tests",
    "test_patch",
    "fail_to_pass",
    "pass_to_pass",
    "reasoning_content",
    "<think>",
    "</think>",
    "chain_of_thought",
)


class DataError(ValueError):
    """数据质量或隔离不合格；拒绝训练而不是静默修复。"""


def fingerprint(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def public_text(value: Any) -> None:
    text = json.dumps(
        value, ensure_ascii=False, default=lambda v: v.model_dump(mode="json")
    ).lower()
    if any(marker in text for marker in BLOCKED):
        raise DataError("发现隐藏材料或推理标识，不允许进入可见数据")
    if re.search(r"\bsk-(?:proj-)?[a-z0-9_-]{28,}|-----begin .*private key", text):
        raise DataError("发现疑似敏感材料，拒绝导出（不输出值）")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class PublicTask(Strict):
    task_id: str
    version: str
    family: str
    split: Split
    issue: str = Field(min_length=1, max_length=32000)
    initial_sources_hash: str = Field(pattern=r"^[0-9a-f]{64}$")


class Action(Strict):
    tool: str = Field(min_length=1, max_length=100)
    args: dict[str, Any] = Field(default_factory=dict)
    call_id: str = Field(min_length=1, max_length=200)

    def valid(self) -> bool:
        from algorithms.contracts import validate_python_path

        if self.tool not in TOOLS or set(self.args) != ARGS[self.tool]:
            return False
        if any(not isinstance(value, str) for value in self.args.values()):
            return False
        try:
            if "path" in self.args:
                validate_python_path(self.args["path"])
        except ValueError:
            return False
        return self.tool != "replace_source" or bool(self.args["old"])

    def wire(self) -> str:
        return json.dumps(
            {"tool": self.tool, "args": self.args}, sort_keys=True, ensure_ascii=False
        )


class VisibleMessage(Strict):
    role: Literal["user", "tool"]
    content: str = Field(max_length=64000)


class ToolResult(Strict):
    payload: dict[str, Any]
    controller_event_seq: int = Field(ge=1)

    @model_validator(mode="after")
    def only_public_payload(self) -> ToolResult:
        allowed = {
            "exit_code",
            "output",
            "error",
            "content",
            "files",
            "matches",
            "written",
            "replaced",
            "path",
            "checks",
        }
        if not set(self.payload) <= allowed:
            raise DataError("工具结果含未授权字段")
        if len(json.dumps(self.payload, ensure_ascii=False).encode()) > 64000:
            raise DataError("可见结果超过64KB")
        public_text(self.payload)
        return self


class VisibleTestEvidence(Strict):
    scope: Literal["visible"] = "visible"
    exit_code: int
    source_event_seq: int = Field(ge=1)
    passed_tests: int | None = Field(default=None, ge=0)
    total_tests: int | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def counts(self) -> VisibleTestEvidence:
        if (
            self.passed_tests is not None
            and self.total_tests is not None
            and self.passed_tests > self.total_tests
        ):
            raise DataError("测试数量不一致")
        return self


class Transition(Strict):
    task: PublicTask
    observation: list[VisibleMessage]
    action: Action
    tool_result: ToolResult
    next_observation: list[VisibleMessage]
    terminal_status: Status
    reward: float | None = Field(default=None, allow_inf_nan=False)
    test_evidence: VisibleTestEvidence | None = None
    invalid_action: bool = False
    duplicate_action: bool = False
    model_calls: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class Episode(Strict):
    run_id: str
    task: PublicTask
    transitions: list[Transition]
    status: Status
    source_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    origin: Literal["real_agent", "engineering_fixture"]

    @model_validator(mode="after")
    def consistent(self) -> Episode:
        if any(t.task != self.task or t.terminal_status != self.status for t in self.transitions):
            raise DataError("轨迹任务或终局身份不一致")
        public_text(self.task.model_dump())
        for t in self.transitions:
            public_text(t.observation)
            public_text(t.next_observation)
            public_text(t.action.model_dump())
        return self
