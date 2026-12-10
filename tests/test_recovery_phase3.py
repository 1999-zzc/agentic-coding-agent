"""真实框架纠错图的离线集成；工具和测试反馈均为显式工程夹具。"""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from test_agent import ScriptedModel

from agents.runtime import StrategyContext, get_strategy
from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.contracts import TaskSpec
from configs.settings import Settings
from memory.context_selector import ContextSelector
from memory.episodic_memory import EpisodicMemory
from memory.trajectory import Trajectory


class EvidenceModel(ScriptedModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.replies[min(self._index, len(self.replies) - 1)].content == "REFLECT":
            payload = json.loads(messages[-1].content)
            reply = AIMessage(
                content=json.dumps(
                    {
                        "root_cause": "当前变更可能没有修复断言",
                        "supporting_evidence": payload["feedback"]["evidence"][:1],
                        "previous_attempts": [],
                        "proposed_fix": "检查边界再修改app.py",
                        "affected_files": ["app.py"],
                        "suggested_action": "LOCAL_REPAIR",
                    }
                )
            )
            self._index += 1
            return ChatResult(generations=[ChatGeneration(message=reply)])
        return super()._generate(messages, stop, run_manager, **kwargs)


def planned():
    return AIMessage(
        content=json.dumps(
            {
                "steps": [
                    {
                        "step_id": "repair",
                        "objective": "修改实现",
                        "dependencies": [],
                        "allowed_tools": ["replace_source"],
                        "success_criteria": "可见测试通过",
                    }
                ]
            }
        )
    )


def edit(value):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": "edit",
                "name": "replace_source",
                "args": {"path": "app.py", "old": "old", "new": value},
            }
        ],
    )


def context(tmp_path, name, *, responses=None, results=None, memory=False, settings_changes=None):
    source = {"app.py": "VALUE = 0\n"}

    @tool
    def replace_source(path: str, old: str, new: str) -> dict:
        """只改测试夹具字符串，不执行目标代码。"""
        source[path] = new
        return {"replaced": True}

    task = TaskSpec(
        task_id="toy",
        issue="修复VALUE",
        sources=dict(source),
        visible_tests={"test_visible.py": "# visible\n"},
        final_tests={"test_final.py": "# HIDDEN_ONLY_SENTINEL\n"},
    )
    settings = Settings(
        model="test",
        strategy=name,
        max_model_calls=20,
        max_tool_calls=60,
        memory_enabled=memory,
        context_token_budget=4000,
        **(settings_changes or {}),
    )
    budget = ExecutionBudget(settings.max_model_calls, settings.max_tool_calls)
    trace = Trajectory(tmp_path / "trace.jsonl")
    model = EvidenceModel(
        replies=responses
        or [
            planned(),
            edit("bad"),
            AIMessage(content="done"),
            AIMessage(content="REFLECT"),
            edit("good"),
            AIMessage(content="done"),
        ]
    )
    queue = list(
        results
        or [
            {
                "exit_code": 1,
                "output": "FAILED test_value.py::test_value - AssertionError\n1 failed",
            },
            {"exit_code": 0, "output": "1 passed"},
        ]
    )
    final_calls = []

    def visible():
        budget.consume_tool(kind="verification")
        return queue.pop(0) if queue else {"exit_code": 0, "output": "1 passed"}

    def static():
        budget.consume_tool(kind="verification")
        return {"exit_code": 0, "output": "fixture syntax passed"}

    def capture():
        budget.consume_tool(kind="export")
        return dict(source)

    def final():
        budget.consume_tool(kind="verification")
        final_calls.append(True)
        return {"exit_code": 0, "output": "hidden-only final output"}

    ctx = StrategyContext(
        task,
        model,
        [replace_source],
        settings,
        budget,
        [trace, BudgetCallback(budget)],
        trace,
        visible,
        final,
        static,
        capture,
        EpisodicMemory(tmp_path / "memory.jsonl"),
    )
    if memory:
        ctx.context_selector = ContextSelector(4000, mode="relevance")
    return ctx, trace, final_calls


@pytest.mark.parametrize("name", ["plan_reflection", "adaptive_replanning"])
def test_first_fix_fails_second_succeeds_with_independent_reflection(tmp_path, name):
    ctx, trace, final_calls = context(tmp_path, name, memory=True)
    try:
        result = get_strategy(name).run(ctx)
    finally:
        trace.close()
    assert result.status == "passed", result
    assert [step.status for step in result.steps] == ["failed", "completed"]
    assert final_calls == [True]
    assert ctx.budget.snapshot()["model_calls"] == 6
    events = [json.loads(line) for line in trace.path.read_text().splitlines()]
    assert sum(event["kind"] == "reflection_start" for event in events) == 1
    selection = [e for e in events if e["kind"] == "context_selection"]
    assert selection and all(e["count_kind"] == "estimated" for e in selection)
    memory_text = (tmp_path / "memory.jsonl").read_text()
    assert "HIDDEN_ONLY_SENTINEL" not in memory_text
    assert "hidden-only final output" not in memory_text


def test_same_failure_triggers_bounded_replan_then_success(tmp_path):
    responses = [
        planned(),
        edit("bad"),
        AIMessage(content="done"),
        AIMessage(content="REFLECT"),
        edit("bad"),
        AIMessage(content="done"),
        AIMessage(content="REFLECT"),
        planned(),
        edit("good"),
        AIMessage(content="done"),
    ]
    failure = {
        "exit_code": 1,
        "output": "FAILED test_value.py::test_value - AssertionError\n1 failed",
    }
    ctx, trace, final_calls = context(
        tmp_path,
        "adaptive_replanning",
        responses=responses,
        results=[failure, failure, {"exit_code": 0, "output": "1 passed"}],
    )
    try:
        result = get_strategy("adaptive_replanning").run(ctx)
    finally:
        trace.close()
    assert result.status == "passed", result
    assert any(ob.get("action") == "REPLAN" for ob in result.observations)
    assert result.steps[-1].step_id.startswith("r1_")
    assert final_calls == [True]


@pytest.mark.parametrize("name", ["plan_reflection", "adaptive_replanning"])
def test_environment_failure_aborts_without_reflection(tmp_path, name):
    ctx, trace, final_calls = context(
        tmp_path, name, results=[{"exit_code": 3, "output": "environment failed"}]
    )
    try:
        result = get_strategy(name).run(ctx)
    finally:
        trace.close()
    assert result.status == "failed"
    assert final_calls == []
    assert "reflection_start" not in trace.path.read_text()


def test_fixed_reflection_stops_at_limit(tmp_path):
    failure = {
        "exit_code": 1,
        "output": "FAILED test_value.py::test_value - AssertionError\n1 failed",
    }
    ctx, trace, final_calls = context(
        tmp_path, "plan_reflection", results=[failure], settings_changes={"max_reflections": 0}
    )
    try:
        result = get_strategy("plan_reflection").run(ctx)
    finally:
        trace.close()
    assert result.status == "failed"
    assert final_calls == []
    assert ctx.budget.snapshot()["model_calls"] == 3


def test_final_hidden_failure_is_terminal_not_reflected_or_memorized(tmp_path):
    ctx, trace, final_calls = context(
        tmp_path,
        "adaptive_replanning",
        results=[{"exit_code": 0, "output": "1 passed"}],
        responses=[planned(), edit("candidate"), AIMessage(content="done")],
    )
    ctx.verify_final = lambda: {"exit_code": 1, "output": "FINAL_SECRET_FAILURE"}
    try:
        result = get_strategy("adaptive_replanning").run(ctx)
    finally:
        trace.close()
    assert result.status == "failed"
    assert "reflection_start" not in trace.path.read_text()
    assert "FINAL_SECRET_FAILURE" not in (tmp_path / "memory.jsonl").read_text()


def test_new_failed_test_with_same_pass_count_replans_conservatively(tmp_path):
    responses = [
        planned(),
        edit("bad"),
        AIMessage(content="done"),
        AIMessage(content="REFLECT"),
        edit("different_bad"),
        AIMessage(content="done"),
        AIMessage(content="REFLECT"),
        planned(),
        edit("good"),
        AIMessage(content="done"),
    ]
    ctx, trace, _ = context(
        tmp_path,
        "adaptive_replanning",
        responses=responses,
        results=[
            {
                "exit_code": 1,
                "output": "FAILED test_value.py::A - AssertionError\n1 passed, 1 failed",
            },
            {
                "exit_code": 1,
                "output": "FAILED test_value.py::B - AssertionError\n1 passed, 1 failed",
            },
            {"exit_code": 0, "output": "2 passed"},
        ],
    )
    try:
        result = get_strategy("adaptive_replanning").run(ctx)
    finally:
        trace.close()
    assert result.status == "passed", result
    assert any(item.get("rule_id") == "dependency_or_regression" for item in result.observations)


def test_budget_reserve_stops_before_extra_reflection(tmp_path):
    ctx, trace, called = context(tmp_path, "adaptive_replanning")
    # 第三次模型调用后余额只有一次，不足配置的修复余量。
    ctx.budget.max_model_calls = 4
    try:
        result = get_strategy("adaptive_replanning").run(ctx)
    finally:
        trace.close()
    assert result.status == "failed"
    assert called == []
    assert "reflection_start" not in trace.path.read_text()
    assert ctx.budget.snapshot()["model_calls"] == 3


@pytest.mark.parametrize("retained_id", ["inspect", "r1_s0", "z" * 64])
def test_independent_completed_step_survives_replan(tmp_path, retained_id):
    first = {
        "steps": [
            {
                "step_id": retained_id,
                "objective": "读取独立配置",
                "dependencies": [],
                "allowed_tools": ["read_source"],
                "success_criteria": "获取观察",
            },
            {
                "step_id": "repair",
                "objective": "修复app",
                "dependencies": [retained_id],
                "allowed_tools": ["replace_source"],
                "success_criteria": "可见测试通过",
            },
        ]
    }
    read_call = AIMessage(
        content="", tool_calls=[{"id": "read", "name": "read_source", "args": {"path": "other.py"}}]
    )
    responses = [
        AIMessage(content=json.dumps(first)),
        read_call,
        AIMessage(content="read"),
        edit("bad"),
        AIMessage(content="done"),
        AIMessage(content="REFLECT"),
        edit("bad"),
        AIMessage(content="done"),
        AIMessage(content="REFLECT"),
        planned(),
        edit("good"),
        AIMessage(content="done"),
    ]
    failure = {"exit_code": 1, "output": "FAILED test_value.py::A - AssertionError\n1 failed"}
    ctx, trace, called = context(
        tmp_path,
        "adaptive_replanning",
        responses=responses,
        results=[failure, failure, {"exit_code": 0, "output": "1 passed"}],
    )

    @tool
    def read_source(path: str) -> dict:
        """返回独立模块夹具，不读取目标环境。"""
        return {"content": "CONFIG = True"}

    ctx.tools.append(read_source)
    data = ctx.task.model_dump(exclude={"hashes"})
    data["sources"]["other.py"] = "CONFIG = True\n"
    ctx.task = TaskSpec.model_validate(data)
    try:
        result = get_strategy("adaptive_replanning").run(ctx)
    finally:
        trace.close()
    assert result.status == "passed", result
    assert [step.step_id for step in result.steps].count(retained_id) == 1
    assert result.steps[-1].step_id.startswith("r1_")
    events = [json.loads(line) for line in trace.path.read_text().splitlines()]
    plans = [e["plan"] for e in events if e.get("node") == "planner"]
    assert plans[-1][0]["step_id"] == retained_id and plans[-1][0]["status"] == "completed"
    assert called == [True]


@pytest.mark.parametrize(
    "strategy", ["react", "plan_execute", "plan_reflection", "adaptive_replanning"]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_cli_memory_support_is_explicit(monkeypatch, capsys, strategy, enabled):
    from agents import cli

    captured = []
    monkeypatch.setattr(cli, "run", lambda settings, *args: captured.append(settings) or True)
    monkeypatch.setattr(
        "sys.argv",
        [
            "coding-agent",
            "--strategy",
            strategy,
            "--memory" if enabled else "--no-memory",
            "--memory-strategy",
            "relevance",
        ],
    )
    with pytest.raises(SystemExit) as stopped:
        cli.main()
    if strategy == "react" and enabled:
        assert stopped.value.code == 2
        assert captured == []
        assert "ReAct 尚未接入可见经验写回" in capsys.readouterr().err
    else:
        assert stopped.value.code == 0
        assert captured[0].strategy == strategy
        assert captured[0].memory_enabled is enabled
        assert captured[0].memory_strategy == "relevance"
