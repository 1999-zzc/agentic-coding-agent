"""操作日志、安全重试和审批；仅操作可信测试内存，不执行目标代码。"""

import json

import pytest
from langchain_core.tools import tool

from harness.checkpoint import DurableSaver, RecoveryError
from harness.tools import ApprovalRequired, ToolExecutor, digest


@tool
def replace_source(path: str, old: str, new: str) -> dict:
    """修改受限源码。"""
    return {}


@tool
def read_source(path: str) -> dict:
    """读取受限源码。"""
    return {}


@pytest.fixture
def setup(tmp_path):
    saver = DurableSaver(tmp_path / "state.sqlite")
    workspace = {"app.py": "bad"}
    executor = ToolExecutor(
        [replace_source, read_source],
        {"replace_source", "read_source"},
        saver,
        lambda: dict(workspace),
        lambda *a, **kw: None,
    )
    yield saver, workspace, executor
    saver.close()


def test_non_idempotent_write_duplicate_and_new_call_id_do_not_apply_twice(setup):
    saver, workspace, executor = setup
    calls = []
    args = {"path": "app.py", "old": "bad", "new": "good"}

    def apply():
        calls.append(1)
        workspace["app.py"] = "good"
        return {"replaced": True}

    executor.invoke("replace_source", args, "a", apply)
    executor.invoke("replace_source", args, "a", apply)
    executor.invoke("replace_source", args, "b", apply)
    assert len(calls) == 1
    assert saver.read("workspace") == {"app.py": "good"}


def test_prepared_operation_can_be_confirmed_after_snapshot_commit_before_journal_commit(setup):
    saver, workspace, executor = setup
    args = {"path": "app.py", "old": "bad", "new": "good"}
    saver.write(
        "operations",
        {
            "x": {
                "tool": "replace_source",
                "state": "prepared",
                "request_hash": digest(["replace_source", args]),
                "before_hash": digest(workspace),
                "expected_hash": digest({"app.py": "good"}),
            }
        },
    )
    workspace["app.py"] = "good"
    result = executor.invoke("replace_source", args, "x", lambda: pytest.fail("不能重复修改"))
    assert result["recovered_by_hash"]
    assert saver.read("operations")["x"]["state"] == "applied"


def test_uncertain_mutation_is_not_blindly_retried(setup):
    _, workspace, executor = setup
    attempts = []
    events = []
    executor.record = lambda kind, **data: events.append({"kind": kind, **data})

    def partial():
        attempts.append(1)
        workspace["app.py"] = "unexpected"
        raise TimeoutError("uncertain")

    args = {"path": "app.py", "old": "bad", "new": "good"}
    with pytest.raises(TimeoutError):
        executor.invoke("replace_source", args, "x", partial)
    with pytest.raises(RecoveryError):
        executor.invoke("replace_source", args, "x", partial)
    assert len(attempts) == 1
    assert events[-1]["failure_type"] == "tool_timeout"


def test_only_safe_read_failures_retry_and_retries_are_bounded(setup):
    _, _, executor = setup
    attempts = []

    def transient():
        attempts.append(1)
        if len(attempts) == 1:
            raise ConnectionError("temporary")
        return {"content": "bad"}

    assert executor.invoke("read_source", {"path": "app.py"}, "read", transient)["content"] == "bad"
    assert len(attempts) == 2


def test_validation_authorization_and_request_bound_approval(setup):
    _, _, executor = setup
    with pytest.raises(PermissionError):
        executor.invoke("execute", {}, "x", lambda: None)
    with pytest.raises(ValueError):
        executor.invoke("read_source", {"path": "app.py", "shell": "bad"}, "x", lambda: None)
    executor.high_risk = {"read_source"}
    args = {"path": "app.py"}
    with pytest.raises(ApprovalRequired):
        executor.invoke("read_source", args, "x", lambda: None)
    executor.approve("x", digest(["read_source", args]))
    assert executor.invoke("read_source", args, "x", lambda: {"content": "bad"})["content"] == "bad"
    with pytest.raises(ApprovalRequired):
        executor.invoke("read_source", args, "y", lambda: None)


def test_journaled_tool_returns_current_tool_call_id_on_verified_duplicate(setup):
    _, workspace, executor = setup
    original = executor.registry["replace_source"]
    from unittest.mock import patch

    from langchain_core.messages import ToolMessage

    def apply(input, config, **kwargs):
        workspace["app.py"] = "good"
        return ToolMessage(content=json.dumps({"replaced": True}), tool_call_id=input["id"])

    wrapped = {t.name: t for t in executor.wrap()}["replace_source"]
    args = {"path": "app.py", "old": "bad", "new": "good"}
    with patch.object(type(original), "invoke", side_effect=apply):
        first = wrapped.invoke(
            {"type": "tool_call", "name": "replace_source", "args": args, "id": "one"}
        )
        second = wrapped.invoke(
            {"type": "tool_call", "name": "replace_source", "args": args, "id": "two"}
        )
    assert first.tool_call_id == "one" and second.tool_call_id == "two"


def test_snapshot_exports_share_the_global_tool_budget(setup):
    from algorithms.budget import ExecutionBudget
    from algorithms.react import BudgetExceeded

    saver, workspace, executor = setup
    executor.budget = ExecutionBudget(2, 3)
    args = {"path": "app.py", "old": "bad", "new": "good"}

    def apply():
        workspace["app.py"] = "good"
        return {"replaced": True}

    executor.invoke("replace_source", args, "first", apply, charged=False)
    assert executor.budget.tool_calls == 3  # logical call + before/after export
    with pytest.raises(BudgetExceeded):
        executor.invoke("read_source", {"path": "app.py"}, "next", lambda: None, charged=False)
