"""持久化与工作区一致性的离线故障注入：目标只存在于字典，从不导入或执行。"""

from __future__ import annotations

import json
from operator import add
from typing import Annotated, TypedDict
from unittest.mock import patch
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from test_agent import ScriptedModel

from algorithms.contracts import TaskSpec
from algorithms.react import BudgetExceeded
from configs.settings import Settings
from harness.budget import DurableBudget
from harness.checkpoint import DurableSaver, RecoveryError
from harness.session import HarnessSession
from sandbox.docker import SandboxError
from sandbox.manager import SandboxManager


class InterruptedModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.replies[min(self._index, len(self.replies) - 1)].content == "INTERRUPT_FIXTURE":
            self._index += 1
            raise KeyboardInterrupt("fixture model request interrupted")
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def task():
    return TaskSpec(
        task_id="checkpoint_fixture",
        issue="修复VALUE的可见错误",
        sources={"app.py": "VALUE = 0\n"},
        visible_tests={"test_visible.py": "# visible fixture, never executed\n"},
        final_tests={"test_final.py": "# HIDDEN_FIXTURE, never executed\n"},
    )


def settings(strategy="react", **changes):
    return Settings(
        model="test",
        strategy=strategy,
        max_model_calls=20,
        max_tool_calls=60,
        total_timeout_seconds=60,
        **changes,
    )


def plan():
    return AIMessage(
        content=json.dumps(
            {
                "steps": [
                    {
                        "step_id": "repair",
                        "objective": "修改VALUE实现",
                        "dependencies": [],
                        "allowed_tools": ["replace_source"],
                        "success_criteria": "可见测试通过",
                    }
                ]
            }
        )
    )


def edit():
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": "replace-non-idempotent",
                "name": "replace_source",
                "args": {"path": "app.py", "old": "0", "new": "10"},
            }
        ],
        usage_metadata={"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
    )


def done():
    return AIMessage(
        content="完成可见操作",
        usage_metadata={
            "input_tokens": 4,
            "output_tokens": 2,
            "total_tokens": 6,
        },
    )


class DictionarySandbox:
    """纯控制器夹具，所有检测都比较字符串，不执行目标或裁判。"""

    def __init__(self, settings, *, isolated_tests=True, visible_failure=False):
        self.settings, self.isolated_tests = settings, isolated_tests
        self.name = "checkpoint-fixture-" + uuid4().hex
        self.active = self._cleanup_pending = False
        self.docker = "fixture-not-an-executable"
        self.sources = {}
        self.replacements = 0
        self.final = False
        self.visible_failure = visible_failure

    def __enter__(self):
        self.active = self._cleanup_pending = True
        return self

    def install_task(self, value):
        self.sources = dict(value.sources)
        self.final = False

    def install_evaluation(self, value, sources):
        self.sources = dict(sources)
        self.final = True

    def close(self, primary_error=None):
        self.active = self._cleanup_pending = False

    def export_sources(self):
        if not self.active:
            raise SandboxError("fixture container stopped")
        return dict(self.sources)

    def operation(self, op, **values):
        if not self.active:
            raise SandboxError("fixture container stopped")
        if op == "list":
            return {"files": list(self.sources)}
        if op == "search":
            return {"matches": []}
        path = values["path"]
        if path not in self.sources:
            return {"error": "fixture path denied"}
        if op == "read":
            return {"content": self.sources[path]}
        if op == "replace":
            old, new = values["old"], values["new"]
            if not old or self.sources[path].count(old) != 1:
                return {"error": "fixture unique replacement required"}
            self.sources[path] = self.sources[path].replace(old, new, 1)
            self.replacements += 1
            return {"replaced": True}
        raise SandboxError("fixture unsupported operation")

    def check_syntax(self):
        return {"exit_code": 0, "output": "fixture static result"}

    def run_tests(self):
        return self.run_visible_tests()

    def run_visible_tests(self):
        if self.visible_failure:
            raise SandboxError("fixture container crashed before visible verification")
        return self._verdict()

    def run_final_tests(self, command):
        assert self.final
        return self._verdict()

    def _verdict(self):
        passed = self.sources["app.py"] == "VALUE = 10\n"
        return {
            "exit_code": 0 if passed else 1,
            "output": "1 passed" if passed else "AssertionError: fixture VALUE\n1 failed",
        }


def factory_for(boxes, *, fail_first_visible=False):
    def factory(settings, *, isolated_tests=True):
        box = DictionarySandbox(
            settings,
            isolated_tests=isolated_tests,
            visible_failure=fail_first_visible and not boxes,
        )
        boxes.append(box)
        return box

    return factory


def session(directory, strategy="react", *, resume=False, boxes=None, factory=None, task_spec=None):
    boxes = [] if boxes is None else boxes
    manager = SandboxManager(factory=factory or factory_for(boxes))
    return HarnessSession(
        directory,
        task_spec or task(),
        settings(strategy),
        resume=resume,
        manager=manager,
        image_digest="sha256:" + "b" * 64,
    )


class State(TypedDict):
    events: Annotated[list[str], add]


def test_real_stategraph_interrupt_survives_saver_close_and_restart(tmp_path):
    calls = {"first": 0, "second": 0}

    def first(state):
        calls["first"] += 1
        return {"events": ["first"]}

    def second(state):
        calls["second"] += 1
        answer = interrupt("controller approval fixture")
        return {"events": [str(answer)]}

    builder = StateGraph(State)
    builder.add_node("first", first)
    builder.add_node("second", second)
    builder.add_edge(START, "first")
    builder.add_edge("first", "second")
    builder.add_edge("second", END)
    config = {"configurable": {"thread_id": "durable-interrupt"}}
    path = tmp_path / "checkpoint.sqlite"
    first_store = DurableSaver(path)
    result = builder.compile(checkpointer=first_store).invoke({"events": []}, config)
    assert result["__interrupt__"]
    first_store.close()
    second_store = DurableSaver(path)
    try:
        graph = builder.compile(checkpointer=second_store)
        restored = graph.invoke(Command(resume="approved"), config)
        assert restored["events"] == ["first", "approved"]
        assert calls["first"] == 1 and calls["second"] == 2
        graph.invoke(None, config)
        assert calls == {"first": 1, "second": 2}
    finally:
        second_store.close()


def test_pending_writes_do_not_rerun_completed_sibling_after_restart(tmp_path):
    calls = {"completed": 0, "interrupted": 0}

    def completed(state):
        calls["completed"] += 1
        return {"events": ["completed"]}

    def interrupted(state):
        calls["interrupted"] += 1
        if calls["interrupted"] == 1:
            raise KeyboardInterrupt("fixture parallel sibling stopped")
        return {"events": ["recovered"]}

    builder = StateGraph(State)
    builder.add_node("completed", completed)
    builder.add_node("interrupted", interrupted)
    builder.add_edge(START, "completed")
    builder.add_edge(START, "interrupted")
    builder.add_edge("completed", END)
    builder.add_edge("interrupted", END)
    config = {"configurable": {"thread_id": "pending-writes"}}
    path = tmp_path / "checkpoint.sqlite"
    store = DurableSaver(path)
    with pytest.raises(KeyboardInterrupt):
        builder.compile(checkpointer=store).invoke({"events": []}, config)
    store.close()
    restored = DurableSaver(path)
    try:
        result = builder.compile(checkpointer=restored).invoke(None, config)
        assert set(result["events"]) == {"completed", "recovered"}
        assert calls == {"completed": 1, "interrupted": 2}
    finally:
        restored.close()


def test_budget_counters_and_known_usage_survive_restart(tmp_path):
    path = tmp_path / "checkpoint.sqlite"
    store = DurableSaver(path)
    budget = DurableBudget(settings(), store)
    budget.consume_model()
    budget.record_usage({"input_tokens": 7, "output_tokens": 3, "total_tokens": 10})
    budget.consume_tool(kind="verification")
    store.close()
    restarted = DurableSaver(path)
    try:
        recovered = DurableBudget(settings(), restarted)
        snapshot = recovered.snapshot()
        assert snapshot["model_calls"] == snapshot["tool_calls"] == 1
        assert snapshot["verification_calls"] == 1 and snapshot["total_tokens"] == 10
        recovered.consume_model()
        recovered.record_usage({"input_tokens": 2, "output_tokens": 1, "total_tokens": 3})
        assert recovered.snapshot()["total_tokens"] == 13
    finally:
        restarted.close()


@pytest.mark.parametrize("token_cap", [None, 100])
def test_inflight_model_usage_stays_unknown_and_token_cap_fails_closed(tmp_path, token_cap):
    path = tmp_path / "checkpoint.sqlite"
    config = settings(max_total_tokens=token_cap)
    store = DurableSaver(path)
    budget = DurableBudget(config, store)
    budget.consume_model()  # request reserved; no response, no invented usage
    store.close()
    restarted = DurableSaver(path)
    try:
        recovered = DurableBudget(config, restarted)
        assert recovered.model_calls == 1
        assert recovered.snapshot()["total_tokens"] is None
        assert recovered.snapshot()["missing_usage_calls"] == 1
        if token_cap:
            with pytest.raises(BudgetExceeded, match="在途模型调用中断"):
                recovered.check()
        else:
            recovered.check()
            recovered.consume_model()
            assert recovered.model_calls == 2
    finally:
        restarted.close()


@pytest.mark.parametrize(
    "strategy", ["react", "plan_execute", "plan_reflection", "adaptive_replanning"]
)
def test_four_strategies_use_dictionary_workspace_and_fresh_final_judge(tmp_path, strategy):
    boxes = []
    replies = ([plan()] if strategy != "react" else []) + [edit(), done()]
    with session(tmp_path / "run", strategy, boxes=boxes) as run:
        result = run.run(model=ScriptedModel(replies=replies))
        assert result.status == "passed"
        assert run.store.read("workspace") == {"app.py": "VALUE = 10\n"}
        assert run.store.read("completed")["status"] == "passed"
    assert len(boxes) == 2 and boxes[0].name != boxes[1].name
    assert not boxes[0].final and boxes[1].final
    assert all(not box.active for box in boxes)
    assert sum(box.replacements for box in boxes) == 1
    assert "+VALUE = 10" in (tmp_path / "run" / "final.patch").read_text()


@pytest.mark.parametrize(
    "strategy", ["react", "plan_execute", "plan_reflection", "adaptive_replanning"]
)
def test_model_interrupt_restart_preserves_patch_and_does_not_repeat_non_idempotent_edit(
    tmp_path, strategy
):
    directory, boxes = tmp_path / "run", []
    replies = ([plan()] if strategy != "react" else []) + [
        edit(),
        AIMessage(content="INTERRUPT_FIXTURE"),
    ]
    with session(directory, strategy, boxes=boxes) as run:
        with pytest.raises(KeyboardInterrupt, match="model request interrupted"):
            run.run(model=InterruptedModel(replies=replies))
        assert run.store.read("workspace") == {"app.py": "VALUE = 10\n"}
        calls_before = run.budget.model_calls
        assert run.store.read("completed") is None
    assert sum(box.replacements for box in boxes) == 1
    resumed_model = ScriptedModel(replies=[done()])
    with session(directory, strategy, resume=True, boxes=boxes) as run:
        recovered = run.run(model=resumed_model)
        assert recovered.status == "passed"
        assert run.budget.model_calls == calls_before + 1
        assert run.budget.snapshot()["total_tokens"] is None
    assert sum(box.replacements for box in boxes) == 1
    count = len(boxes)
    repeated = ScriptedModel(replies=[AIMessage(content="must never be requested")])
    with session(directory, strategy, resume=True, boxes=boxes) as run:
        assert run.run(model=repeated).status == "passed"
    assert repeated._index == 0 and len(boxes) == count


def test_container_failure_before_first_model_is_rebuilt_from_initial_snapshot(tmp_path):
    directory, boxes = tmp_path / "run", []
    factory = factory_for(boxes, fail_first_visible=True)
    model = ScriptedModel(replies=[edit(), done()])
    with session(directory, boxes=boxes, factory=factory) as run:
        with pytest.raises(SandboxError, match="container crashed"):
            run.run(model=model)
    assert model._index == 0 and not boxes[0].active
    with session(directory, resume=True, boxes=boxes) as run:
        assert run.run(model=ScriptedModel(replies=[edit(), done()])).status == "passed"
    assert sum(box.replacements for box in boxes) == 1


def test_task_identity_drift_is_rejected_before_any_new_workspace(tmp_path):
    directory, boxes = tmp_path / "run", []
    with session(directory, boxes=boxes) as run:
        assert run.run(model=ScriptedModel(replies=[edit(), done()])).status == "passed"
    changed = task().model_copy(update={"issue": "different issue"})
    count = len(boxes)
    with session(directory, resume=True, boxes=boxes, task_spec=changed) as run:
        with pytest.raises(RecoveryError, match="发生变化"):
            run.run(model=ScriptedModel(replies=[done()]))
    assert len(boxes) == count


def test_old_container_cleanup_failure_blocks_new_container_and_model(tmp_path):
    boxes = []
    # external分支被截断在模型构造之前；没有任何供应商请求。
    with (
        patch(
            "harness.session.cleanup_owned_containers",
            side_effect=RecoveryError("fixture old cleanup failed"),
        ) as cleanup,
        patch("langchain.chat_models.init_chat_model") as provider,
        session(tmp_path / "run", boxes=boxes) as run,
    ):
        with pytest.raises(RecoveryError, match="old cleanup failed"):
            run.run(paid_authorized=True)
    cleanup.assert_called_once()
    provider.assert_not_called()
    assert not boxes
