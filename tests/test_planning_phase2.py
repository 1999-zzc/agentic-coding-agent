"""脚本化模型驱动真实状态图，不代表模型修复能力或真实容器验收。"""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from test_agent import ScriptedModel, call

from agents.runtime import StrategyContext
from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.contracts import TaskSpec
from algorithms.plan_execute import PlanExecuteStrategy, StateTransitionError, next_ready_step
from algorithms.planner import Planner, PlanningError, validate_plan
from algorithms.react import BudgetExceeded
from configs.settings import Settings
from memory.trajectory import Trajectory

TOOLS = {"observe"}


def step(step_id: str = "a", dependencies: list[str] | None = None, **values: Any) -> dict:
    return {
        "step_id": step_id,
        "objective": "读取源码并观察",
        "dependencies": dependencies or [],
        "allowed_tools": ["observe"],
        "success_criteria": "取得成功读取证据",
        **values,
    }


def plan_json(steps: list[dict] | None = None) -> str:
    return json.dumps({"steps": steps if steps is not None else [step()]})


def task() -> TaskSpec:
    return TaskSpec(
        task_id="test",
        issue="请修复项目",
        sources={"pkg/a.py": "x = 1"},
        visible_tests={"test_public.py": "assert True"},
        final_tests={"test_secret.py": "assert 'SECRET_FINAL_CONTENT'"},
    )


@pytest.mark.parametrize(
    "raw, message",
    [
        ("not-json", "JSON"),
        ("[]", "模式"),
        ("{}", "模式"),
        (plan_json([]), "模式"),
        (plan_json([step(), step()]), "重复"),
        (plan_json([step(dependencies=["missing"])]), "不存在"),
        (plan_json([step(dependencies=["a"])]), "循环"),
        (plan_json([step("a", ["b"]), step("b", ["a"])]), "循环"),
        (plan_json([step(allowed_tools=["execute"])]), "非法"),
        (plan_json([step(status="completed")]), "pending"),
        (plan_json([step(objective=" ")]), "模式"),
    ],
)
def test_illegal_plans_are_rejected(raw: str, message: str) -> None:
    with pytest.raises(PlanningError, match=message):
        validate_plan(raw, TOOLS, 4)


def test_plan_limit_and_deterministic_topological_order() -> None:
    raw = plan_json([step("second", ["first"]), step("first")])
    with pytest.raises(PlanningError, match="上限"):
        validate_plan(raw, TOOLS, 1)
    plan = validate_plan(raw, TOOLS, 2)
    first = next_ready_step(plan.steps, [])
    assert first is not None and first.step_id == "first"
    first.status = "completed"
    second = next_ready_step(plan.steps, ["first"])
    assert second is not None and second.step_id == "second"
    with pytest.raises(StateTransitionError, match="重复"):
        next_ready_step(plan.steps, ["first", "first"])


def test_planner_repairs_only_within_shared_budget() -> None:
    budget = ExecutionBudget(2, 4)
    model = ScriptedModel(replies=[AIMessage(content="broken"), AIMessage(content=plan_json())])
    planner = Planner(
        model,
        TOOLS,
        repair_attempts=1,
        callbacks=[BudgetCallback(budget)],
        check_budget=budget.check,
    )
    assert planner.plan(task()).steps[0].step_id == "a"
    assert budget.model_calls == 2
    with pytest.raises(BudgetExceeded):
        planner.plan(task())
    assert model._index == 2


def test_planner_repair_exhaustion_and_nontext_or_tool_output() -> None:
    model = ScriptedModel(replies=[AIMessage(content="broken")])
    with pytest.raises(PlanningError, match="修复次数耗尽"):
        Planner(model, TOOLS, repair_attempts=1).plan(task())
    assert model._index == 2
    model = ScriptedModel(replies=[call("observe")])
    with pytest.raises(PlanningError, match="不能调用工具"):
        Planner(model, TOOLS, repair_attempts=0).plan(task())


@tool
def observe() -> str:
    """模拟成功的受限读取，不执行目标代码。"""
    return "trusted observation"


def context(tmp_path: Path, replies: list[AIMessage], model_limit: int = 12):
    model = ScriptedModel(replies=replies)
    budget = ExecutionBudget(model_limit, 20)
    trace = Trajectory(tmp_path / "trajectory.jsonl")
    calls = []

    def final():
        budget.consume_tool(kind="verification")
        calls.append("final")
        return {"exit_code": 0, "output": "stub final verdict"}

    ctx = StrategyContext(
        task=task(),
        model=model,
        tools=[observe],
        settings=Settings(model="test", max_model_calls=model_limit),
        budget=budget,
        callbacks=[trace, BudgetCallback(budget)],
        trace=trace,
        verify_visible=lambda: {"exit_code": 0},
        verify_final=final,
    )
    return ctx, calls


def test_real_graph_executes_dependencies_and_all_nodes(tmp_path: Path) -> None:
    replies = [
        AIMessage(content=plan_json([step("b", ["a"]), step("a")])),
        call("observe"),
        AIMessage(content="步骤完成"),
        call("observe"),
        AIMessage(content="步骤完成"),
    ]
    ctx, calls = context(tmp_path, replies)
    try:
        result = PlanExecuteStrategy().run(ctx)
        assert result.status == "passed", result.error
        assert [s.step_id for s in result.steps] == ["a", "b"]
        assert all(s.messages == [] for s in result.steps)
        assert ctx.budget.model_calls == 5
        assert ctx.budget.tool_calls == 3  # 两次工具及一次控制器最终判定。
        assert calls == ["final"]
        events = [json.loads(line) for line in ctx.trace.path.read_text().splitlines()]
        transitions = [e["node"] for e in events if e["kind"] == "graph_transition"]
        assert transitions == [
            "planner",
            "executor",
            "step_verification",
            "next_step",
            "executor",
            "step_verification",
            "next_step",
            "final_verification",
        ]
        assert "SECRET_FINAL_CONTENT" not in ctx.trace.path.read_text()
    finally:
        ctx.trace.close()


def test_step_failure_stops_without_final_judge(tmp_path: Path) -> None:
    ctx, calls = context(tmp_path, [AIMessage(content=plan_json()), AIMessage(content="声称成功")])
    try:
        result = PlanExecuteStrategy().run(ctx)
        assert result.status == "failed"
        assert result.steps[0].status == "failed"
        assert "工具证据" in (result.error or "")
        assert calls == []
    finally:
        ctx.trace.close()


def test_tool_permission_failure_stops_graph(tmp_path: Path) -> None:
    ctx, calls = context(
        tmp_path, [AIMessage(content=plan_json()), call("execute"), AIMessage(content="不应继续")]
    )
    try:
        result = PlanExecuteStrategy().run(ctx)
        assert result.status == "failed"
        assert "越权" in (result.error or "")
        assert calls == []
        assert result.steps[0].status == "failed"
    finally:
        ctx.trace.close()


def test_planner_budget_cannot_be_reset_by_executor(tmp_path: Path) -> None:
    ctx, calls = context(tmp_path, [AIMessage(content=plan_json()), call("observe")], model_limit=1)
    try:
        result = PlanExecuteStrategy().run(ctx)
        assert result.status == "budget_exhausted", result.error
        assert ctx.model._index == 1
        assert ctx.budget.model_calls == 1
        assert calls == []
    finally:
        ctx.trace.close()


def test_state_rejects_noninitial_status(tmp_path: Path) -> None:
    ctx, calls = context(tmp_path, [AIMessage(content=plan_json())])
    try:
        state = (
            PlanExecuteStrategy()
            .build_graph(ctx)
            .invoke(
                {
                    "task_id": "test",
                    "messages": [HumanMessage(content="任务")],
                    "plan": [],
                    "current_step": None,
                    "completed_steps": [],
                    "observations": [],
                    "remaining_budget": {},
                    "status": "passed",
                    "step_results": [],
                    "error": None,
                }
            )
        )
        assert state["status"] == "failed"
        assert ctx.model._index == 0
        assert calls == []
    finally:
        ctx.trace.close()


def test_step_verifier_failure_is_terminal(tmp_path: Path, monkeypatch) -> None:
    ctx, calls = context(
        tmp_path, [AIMessage(content=plan_json()), call("observe"), AIMessage(content="已完成")]
    )
    monkeypatch.setattr(ctx, "verify_step", lambda *args: {"exit_code": 1, "output": "failed"})
    try:
        result = PlanExecuteStrategy().run(ctx)
        assert result.status == "failed"
        assert result.steps[0].status == "failed"
        assert calls == []
    finally:
        ctx.trace.close()


def test_multiple_deep_agents_share_model_budget(tmp_path: Path) -> None:
    replies = [
        AIMessage(content=plan_json([step("a"), step("b", ["a"])])),
        call("observe"),
        AIMessage(content="第一步完成"),
        call("observe"),
        AIMessage(content="第二步不应获得额外预算"),
    ]
    ctx, calls = context(tmp_path, replies, model_limit=4)
    try:
        result = PlanExecuteStrategy().run(ctx)
        assert result.status == "budget_exhausted", result.error
        assert ctx.model._index == 4
        assert ctx.budget.model_calls == 4
        assert [s.status for s in result.steps] == ["completed", "failed"]
        assert calls == []
    finally:
        ctx.trace.close()


def test_empty_tools_cannot_produce_unverifiable_step() -> None:
    with pytest.raises(PlanningError, match="至少授权"):
        validate_plan(plan_json([step(allowed_tools=[])]), TOOLS, 3)
