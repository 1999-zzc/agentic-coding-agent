"""运行控制故障注入与工具消息关联回归；全部使用明确工程替身。"""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import tool
from test_harness_sandbox import FakeBox, task

from algorithms.contracts import RunResult
from configs.settings import Settings
from harness import session as session_module
from harness.checkpoint import DurableSaver, RecoveryError
from harness.session import HarnessSession
from harness.tools import ToolExecutor
from sandbox.manager import SandboxManager


class SessionBox(FakeBox):
    def export_sources(self):
        return dict(self.sources)

    def run_visible_tests(self):
        return {"exit_code": 0, "output": "fixture visible evidence"}


class Observer:
    def __init__(self, events, *, close_error=False, record_error=False):
        self.events = events
        self.close_error = close_error
        self.record_error = record_error

    def record(self, kind, **values):
        self.events.append(kind)
        if kind == "run_error" and self.record_error:
            raise OSError("fixture error-record failure")

    def close(self):
        self.events.append("observer_close")
        if self.close_error:
            raise OSError("fixture trace-close failure")


def test_cached_tool_message_binds_new_call_id_without_repeating_mutation(tmp_path):
    source = {"app.py": "x = 1"}
    calls = []

    @tool
    def replace_source(path: str, old: str, new: str) -> dict:
        """可信工程夹具，仅修改测试内置字典。"""
        calls.append((path, old, new))
        source[path] = source[path].replace(old, new, 1)
        return {"replaced": True}

    store = DurableSaver(tmp_path / "ops.sqlite")
    try:
        executor = ToolExecutor(
            [replace_source], {"replace_source"}, store, lambda: dict(source), lambda *a, **k: None
        )
        wrapped = executor.wrap()[0]
        args = {"path": "app.py", "old": "1", "new": "2"}
        first = wrapped.invoke(
            {"type": "tool_call", "name": "replace_source", "id": "first", "args": args}
        )
        second = wrapped.invoke(
            {"type": "tool_call", "name": "replace_source", "id": "second", "args": args}
        )
        assert isinstance(first, ToolMessage) and isinstance(second, ToolMessage)
        assert first.tool_call_id == "first" and second.tool_call_id == "second"
        assert first.id != second.id
        assert len(calls) == 1 and source["app.py"] == "x = 2"
        assert json.loads(second.content)["replaced"]
        replay = wrapped.invoke(
            {"type": "tool_call", "name": "replace_source", "id": "second", "args": args}
        )
        assert replay.id == second.id and len(calls) == 1
    finally:
        store.close()


def test_all_cleanup_steps_run_and_original_exception_survives(tmp_path, monkeypatch):
    events = []
    original = RuntimeError("fixture primary failure")
    active = {"fail": False}
    observer = Observer(events, close_error=True, record_error=True)
    monkeypatch.setattr(session_module, "LocalObserver", lambda *args: observer)
    manager = SandboxManager(factory=SessionBox)
    manager_close = manager.close

    def failed_manager_close(primary_error=None):
        events.append("manager_close")
        manager_close(primary_error)
        raise OSError("fixture manager-close failure")

    monkeypatch.setattr(manager, "close", failed_manager_close)

    def strategy(ctx):
        active["fail"] = True
        raise original

    monkeypatch.setattr(session_module, "get_strategy", lambda _: SimpleNamespace(run=strategy))
    with HarnessSession(
        tmp_path / "run",
        task(),
        Settings(model="test"),
        manager=manager,
        image_digest="sha256:" + "a" * 64,
    ) as harness:
        store_write = harness.store.write

        def failed_write(key, value):
            if key == "context_runtime" and active["fail"]:
                events.append("context_write")
                raise OSError("fixture context-write failure")
            return store_write(key, value)

        monkeypatch.setattr(harness.store, "write", failed_write)
        real_persist = session_module.DurableBudget.persist

        def failed_persist(self):
            if active["fail"]:
                events.append("budget_persist")
                raise OSError("fixture budget-persist failure")
            return real_persist(self)

        monkeypatch.setattr(session_module.DurableBudget, "persist", failed_persist)
        with pytest.raises(RuntimeError) as caught:
            harness.run(model=object())
        assert caught.value is original
        assert {"context_write", "budget_persist", "manager_close", "observer_close"} <= set(events)
        notes = " ".join(original.__notes__)
        for message in [
            "error-record",
            "context-write",
            "budget-persist",
            "manager-close",
            "trace-close",
        ]:
            assert message in notes
        assert harness.store.read("completed") is None
        assert all(not state.slot_held for state in manager.states())


def test_cleanup_failure_cannot_leave_passed_completion_marker(tmp_path, monkeypatch):
    events = []
    observer = Observer(events, close_error=True)
    monkeypatch.setattr(session_module, "LocalObserver", lambda *args: observer)
    manager = SandboxManager(factory=SessionBox)
    passed = RunResult(task_id=task().task_id, strategy="react", status="passed")
    monkeypatch.setattr(
        session_module, "get_strategy", lambda _: SimpleNamespace(run=lambda ctx: passed)
    )
    with HarnessSession(
        tmp_path / "run",
        task(),
        Settings(model="test"),
        manager=manager,
        image_digest="sha256:" + "a" * 64,
    ) as harness:
        with pytest.raises(RecoveryError, match="轨迹关闭"):
            harness.run(model=object())
        assert harness.store.read("completed") is None
        output = json.loads((harness.directory / "result.json").read_text())
        assert output["status"] == "error"
        assert RunResult.model_validate(output).observations[-1]["kind"] == "cleanup_error"
        assert "observer_close" in events
        assert all(not state.slot_held for state in manager.states())


def test_session_close_releases_lock_even_when_database_close_fails():
    harness = HarnessSession.__new__(HarnessSession)
    harness.store = SimpleNamespace(
        close=Mock(side_effect=OSError("fixture database-close failure"))
    )
    harness._lock = SimpleNamespace(close=Mock())
    original = ValueError("primary")
    harness.close(primary_error=original)
    harness._lock.close.assert_called_once()
    assert "database-close failure" in " ".join(original.__notes__)
    assert not harness._resources_closed


def test_session_close_reports_cleanup_failure_without_primary_error():
    harness = HarnessSession.__new__(HarnessSession)
    harness.store = SimpleNamespace(
        close=Mock(side_effect=OSError("fixture database-close failure"))
    )
    harness._lock = SimpleNamespace(close=Mock())
    with pytest.raises(RecoveryError, match="检查点连接关闭"):
        harness.close()
    harness._lock.close.assert_called_once()
