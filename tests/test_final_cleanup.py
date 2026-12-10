"""诊断持久化故障不得覆盖真实工具/预算主异常；不执行目标代码。"""

import pytest
from langchain_core.tools import tool

from algorithms.react import BudgetExceeded
from configs.settings import Settings
from harness.budget import DurableBudget
from harness.checkpoint import DurableSaver
from harness.tools import ToolExecutor


@tool
def read_source(path: str) -> dict:
    """读取可信测试字典替身。"""
    return {}


def test_tool_error_survives_both_journal_and_event_write_failures(tmp_path, monkeypatch):
    store = DurableSaver(tmp_path / "operations.sqlite")
    original = TimeoutError("trusted primary tool failure")
    writes = []
    write = store.write

    def fail_uncertain(key, value):
        if key == "operations" and any(item["state"] == "uncertain" for item in value.values()):
            writes.append("journal")
            raise OSError("trusted journal failure")
        write(key, value)

    def fail_event(*args, **kwargs):
        writes.append("event")
        raise OSError("trusted event failure")

    def handler():
        raise original

    executor = ToolExecutor(
        [read_source],
        {"read_source"},
        store,
        lambda: {"app.py": "trusted fixture"},
        fail_event,
        max_read_retries=0,
    )
    monkeypatch.setattr(store, "write", fail_uncertain)
    try:
        with pytest.raises(TimeoutError) as caught:
            executor.invoke("read_source", {"path": "app.py"}, "call-1", handler)
        assert caught.value is original
        assert writes == ["journal", "event"]
        notes = " ".join(original.__notes__)
        assert "journal failure" in notes and "event failure" in notes
        # prepared记录仍在，恢复不能将未知操作误判为成功。
        assert store.read("operations")["call-1"]["state"] == "prepared"
    finally:
        store.close()


@pytest.mark.parametrize("operation", ["model", "tool", "usage"])
def test_budget_error_survives_persistence_failure(tmp_path, monkeypatch, operation):
    store = DurableSaver(tmp_path / "budget.sqlite")
    budget = DurableBudget(
        Settings(model="test", max_model_calls=1, max_tool_calls=1, max_total_tokens=5), store
    )
    if operation == "model":
        budget.consume_model()
    elif operation == "tool":
        budget.consume_tool()

    def fail():
        raise OSError("trusted persist failure")

    monkeypatch.setattr(budget, "persist", fail)
    action = {
        "model": budget.consume_model,
        "tool": budget.consume_tool,
        "usage": lambda: budget.record_usage(
            {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6}
        ),
    }[operation]
    try:
        with pytest.raises(BudgetExceeded) as caught:
            action()
        assert "persist failure" in " ".join(caught.value.__notes__)
        assert budget.snapshot()["exhausted_reason"] is not None
    finally:
        store.close()


def test_successful_budget_operation_still_fails_closed_when_commit_fails(tmp_path, monkeypatch):
    store = DurableSaver(tmp_path / "budget.sqlite")
    budget = DurableBudget(Settings(model="test"), store)
    original = OSError("trusted commit failure before provider request")

    def fail():
        raise original

    monkeypatch.setattr(budget, "persist", fail)
    try:
        with pytest.raises(OSError) as caught:
            budget.consume_model()
        assert caught.value is original
        assert budget.model_calls == 1 and budget.pending  # 不回滚成免费调用额度。
    finally:
        store.close()


def test_original_cli_preserves_primary_across_all_failure_diagnostics(tmp_path, monkeypatch):
    from pathlib import Path

    from agents import cli
    from memory.trajectory import Trajectory
    from sandbox.docker import SandboxError

    original = SandboxError("trusted original container failure")

    class Box:
        def __enter__(self):
            raise original

        def __exit__(self, *args):
            pass

    record = Trajectory.record
    close = Trajectory.close
    write = Path.write_text

    def record_failure(self, kind, **data):
        if kind == "run_error":
            raise OSError("trusted trace failure")
        record(self, kind, **data)

    def close_failure(self):
        close(self)
        raise OSError("trusted close failure")

    def write_failure(self, *args, **kwargs):
        if self.name == "result.json":
            raise OSError("trusted result failure")
        return write(self, *args, **kwargs)

    monkeypatch.setattr(cli, "DockerSandbox", lambda *a, **k: Box())
    monkeypatch.setattr(Trajectory, "record", record_failure)
    monkeypatch.setattr(Trajectory, "close", close_failure)
    monkeypatch.setattr(Path, "write_text", write_failure)
    with pytest.raises(SandboxError) as caught:
        cli.run(Settings(model="test"), Path("evaluation/tasks/off_by_one"), tmp_path / "run")
    assert caught.value is original
    notes = " ".join(original.__notes__)
    assert all(word in notes for word in ["trace failure", "close failure", "result failure"])


def test_subagent_record_failure_preserves_error_and_releases_workspace():
    from unittest.mock import patch

    from langchain_core.messages import AIMessage, HumanMessage
    from test_agent import ScriptedModel
    from test_subagents_phase5 import delegation, read_source

    from algorithms.budget import BudgetCallback, ExecutionBudget
    from harness.subagents import build_subagents

    original = TimeoutError("trusted child timeout")
    budget = ExecutionBudget(8, 8, total_timeout_seconds=1)

    class Graph:
        def invoke(self, *args, **kwargs):
            raise original

    def record(kind, **kwargs):
        if kind == "subagent_error":
            raise OSError("trusted child record failure")

    with patch("harness.subagents.create_agent", return_value=Graph()):
        bundle = build_subagents(
            ScriptedModel(replies=[AIMessage(content="unused")]),
            [read_source],
            {"read_source"},
            budget,
            record,
            {"app.py"},
        )
    spec = bundle.middleware[0]._subagents[0]
    state = {"messages": [HumanMessage(content=delegation().tool_calls[0]["args"]["description"])]}

    def invoke():
        return spec["runnable"].invoke(state, config={"callbacks": [BudgetCallback(budget)]})

    with pytest.raises(TimeoutError) as caught:
        invoke()
    assert caught.value is original
    # RLock同线程可重入，必须换线程证明工作区已释放；期限保证失败测试也不会挂起。
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(TimeoutError) as repeated:
            pool.submit(invoke).result(timeout=2)
    assert repeated.value is original
    assert "child record failure" in " ".join(original.__notes__)
