"""真实官方工具节点的并发回归；仅操作可信字典夹具，不运行目标源码。"""

import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, cast

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError
from test_agent import ScriptedModel

from agents.react import build_agent
from agents.tools import make_tools
from algorithms.budget import BudgetCallback, ExecutionBudget
from configs.settings import Settings
from sandbox.docker import DockerSandbox, SandboxError


class BatchModel(ScriptedModel):
    def _generate(self, *args: Any, **kwargs: Any) -> Any:
        response = super()._generate(*args, **kwargs)
        for index, call in enumerate(response.generations[0].message.tool_calls):
            call["id"] = f"call-{self._index}-{index}"
        return response


class DictionaryBox:
    def __init__(self) -> None:
        self.settings = Settings(model="fixture")
        self.source = "x=0;y=0"
        self.barrier = threading.Barrier(2)
        self.monitor = threading.Lock()
        self.active = self.peak = 0
        self.operations: list[str] = []

    def _enter(self, name: str) -> str:
        with self.monitor:
            self.active += 1
            self.peak = max(self.peak, self.active)
            self.operations.append(name)
        snapshot = self.source
        # 未串行化时两操作均读到旧值；串行时限时等待后继续，绝不死锁。
        try:
            self.barrier.wait(timeout=0.1)
        except threading.BrokenBarrierError:
            pass
        return snapshot

    def operation(self, op: str, **values: str) -> dict[str, Any]:
        snapshot = self._enter(op)
        try:
            if op == "replace":
                self.source = snapshot.replace(values["old"], values["new"], 1)
                return {"replaced": True}
            return {"content": snapshot}
        finally:
            with self.monitor:
                self.active -= 1

    def run_tests(self) -> dict[str, Any]:
        self._enter("tests")
        try:
            return {"exit_code": 0, "output": "可信测试夹具结果"}
        finally:
            with self.monitor:
                self.active -= 1


def edit_call(identifier: str, old: str, new: str) -> dict[str, Any]:
    return {
        "id": identifier,
        "name": "replace_source",
        "args": {"path": "app.py", "old": old, "new": new},
    }


def invoke_batch(box: DictionaryBox, calls: list[dict[str, Any]]) -> tuple[Any, ExecutionBudget]:
    model = BatchModel(replies=[AIMessage(content="", tool_calls=calls), AIMessage(content="结束")])
    budget = ExecutionBudget(3, 3)
    graph = build_agent(
        model,
        make_tools(cast(DockerSandbox, box)),
        box.settings,
        budget=budget,
    )
    result = graph.invoke(
        {"messages": [HumanMessage(content="可信并发工程夹具")]},
        config={"callbacks": [BudgetCallback(budget)]},
    )
    return result, budget


def test_official_parallel_tool_node_preserves_both_edits_and_shared_budget() -> None:
    box = DictionaryBox()
    result, budget = invoke_batch(box, [edit_call("x", "x=0", "x=1"), edit_call("y", "y=0", "y=1")])
    assert box.source == "x=1;y=1"
    assert box.peak == 1
    tool_messages = [message for message in result["messages"] if message.type == "tool"]
    assert len(tool_messages) == 2
    assert all(message.status == "success" for message in tool_messages)
    assert budget.model_calls == 2 and budget.tool_calls == 2


def test_visible_test_cannot_overlap_source_edit_in_official_node() -> None:
    box = DictionaryBox()
    _, budget = invoke_batch(
        box, [{"id": "tests", "name": "run_tests", "args": {}}, edit_call("x", "x=0", "x=1")]
    )
    assert set(box.operations) == {"tests", "replace"}
    assert box.peak == 1 and box.source == "x=1;y=0"
    assert budget.tool_calls == 2


def test_lock_wait_timeout_does_not_execute_or_retry_operation() -> None:
    entered, release = threading.Event(), threading.Event()

    class HeldBox(DictionaryBox):
        def operation(self, op: str, **values: str) -> dict[str, Any]:
            self.operations.append(op)
            if op == "replace":
                entered.set()
                if not release.wait(timeout=2):
                    raise RuntimeError("可信夹具释放期限到达")
                return {"replaced": True}
            return {"content": self.source}

    box = HeldBox()
    tools = {
        tool.name: tool for tool in make_tools(cast(DockerSandbox, box), lock_timeout_seconds=0.05)
    }
    with ThreadPoolExecutor(max_workers=1) as pool:
        first = pool.submit(
            tools["replace_source"].invoke, {"path": "app.py", "old": "x=0", "new": "x=1"}
        )
        try:
            assert entered.wait(timeout=1)
            blocked = tools["read_source"].invoke({"path": "app.py"})
            assert blocked["timed_out"] is True and blocked["error_type"] == "TimeoutError"
            assert box.operations == ["replace"]
        finally:
            release.set()
        assert first.result(timeout=1) == {"replaced": True}
    assert tools["read_source"].invoke({"path": "app.py"}) == {"content": "x=0;y=0"}
    assert box.operations == ["replace", "read"]


@pytest.mark.parametrize("error", [SandboxError("容器错误夹具"), RuntimeError("其他错误夹具")])
def test_tool_exception_releases_serial_lock(error: Exception) -> None:
    class FailedBox(DictionaryBox):
        def operation(self, op: str, **values: str) -> dict[str, Any]:
            if op == "replace":
                raise error
            return {"content": self.source}

    box = FailedBox()
    tools = {
        tool.name: tool for tool in make_tools(cast(DockerSandbox, box), lock_timeout_seconds=0.05)
    }
    args = {"path": "app.py", "old": "x=0", "new": "x=1"}
    if isinstance(error, SandboxError):
        assert tools["replace_source"].invoke(args) == {"error": "容器错误夹具"}
    else:
        with pytest.raises(RuntimeError, match="其他错误夹具"):
            tools["replace_source"].invoke(args)
    assert tools["read_source"].invoke({"path": "app.py"}) == {"content": "x=0;y=0"}


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf"), 1e20, True])
def test_invalid_serial_wait_bound_is_rejected(timeout: float) -> None:
    with pytest.raises(ValueError, match="有限正数"):
        make_tools(cast(DockerSandbox, DictionaryBox()), lock_timeout_seconds=timeout)


def test_react_memory_is_rejected_instead_of_silently_doing_nothing() -> None:
    with pytest.raises(ValidationError, match="ReAct 尚未接入可见经验写回"):
        Settings(model="fixture", strategy="react", memory_enabled=True)
    assert not Settings(model="fixture", strategy="react").memory_enabled


@pytest.mark.parametrize("strategy", ["plan_execute", "plan_reflection", "adaptive_replanning"])
def test_planning_strategies_keep_their_connected_memory_option(strategy: str) -> None:
    assert Settings(model="fixture", strategy=strategy, memory_enabled=True).memory_enabled


def test_repeated_factory_calls_share_one_workspace_lock() -> None:
    box = DictionaryBox()
    with ThreadPoolExecutor(max_workers=2) as pool:
        groups = list(pool.map(lambda _: make_tools(cast(DockerSandbox, box)), range(2)))
        edits = [{tool.name: tool for tool in group}["replace_source"] for group in groups]
        futures = [
            pool.submit(
                tool.invoke,
                {"path": "app.py", "old": old, "new": new},
            )
            for tool, old, new in zip(edits, ["x=0", "y=0"], ["x=1", "y=1"], strict=True)
        ]
        assert all(future.result(timeout=2) == {"replaced": True} for future in futures)
    assert box.source == "x=1;y=1" and box.peak == 1


def test_workspace_lock_creation_wait_is_also_bounded() -> None:
    from agents import tools as module

    box = DictionaryBox()
    assert module._LOCK_CREATION.acquire(timeout=1)
    try:
        with pytest.raises(SandboxError, match="初始化等待超时"):
            make_tools(cast(DockerSandbox, box), lock_timeout_seconds=0.01)
    finally:
        module._LOCK_CREATION.release()
    assert len(make_tools(cast(DockerSandbox, box))) == 5
