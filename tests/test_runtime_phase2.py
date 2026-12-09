"""真实官方双层图的离线集成；工具/裁判是明确的工程存根。"""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from test_agent import ScriptedModel

from agents.runtime import StrategyContext, get_strategy
from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.contracts import TaskSpec
from configs.settings import Settings
from memory.trajectory import Trajectory


@tool
def read_source(path: str) -> dict:
    """返回测试自写的观察数据，不执行目标代码。"""
    return {"content": "x = 1"}


def response_call(name="read_source"):
    return AIMessage(
        content="", tool_calls=[{"id": "read", "name": name, "args": {"path": "app.py"}}]
    )


def plan_reply():
    return AIMessage(
        content=json.dumps(
            {
                "steps": [
                    {
                        "step_id": "inspect",
                        "objective": "读取代码",
                        "dependencies": [],
                        "allowed_tools": ["read_source"],
                        "success_criteria": "得到源码观察",
                    },
                    {
                        "step_id": "confirm",
                        "objective": "检查依赖代码",
                        "dependencies": ["inspect"],
                        "allowed_tools": ["read_source"],
                        "success_criteria": "得到依赖观察",
                    },
                ]
            }
        )
    )


def make_context(tmp_path, strategy, model, budget):
    task = TaskSpec(
        task_id="shared",
        issue="检查模块",
        sources={"app.py": "x = 1\n"},
        visible_tests={"test_visible.py": "# visible\n"},
        final_tests={"test_final.py": "# SECRET_FINAL_CRITERION\n"},
    )
    trace = Trajectory(tmp_path / (strategy + ".jsonl"))
    seen = []

    def final():
        budget.consume_tool(kind="verification")
        seen.append(task.task_id)
        return {"exit_code": 0, "output": "stub final verdict"}

    context = StrategyContext(
        task,
        model,
        [read_source],
        Settings(model="test", strategy=strategy),
        budget,
        [trace, BudgetCallback(budget)],
        trace,
        lambda: {"exit_code": 0},
        final,
    )
    return context, trace, seen


def test_real_plan_graph_shares_budget_across_new_executors(tmp_path):
    model = ScriptedModel(
        replies=[
            plan_reply(),
            response_call(),
            AIMessage(content="完成一"),
            response_call(),
            AIMessage(content="完成二"),
        ]
    )
    budget = ExecutionBudget(5, 5)
    ctx, trace, seen = make_context(tmp_path, "plan_execute", model, budget)
    try:
        result = get_strategy("plan_execute").run(ctx)
    finally:
        trace.close()
    assert result.status == "passed", result
    assert [step.step_id for step in result.steps] == ["inspect", "confirm"]
    assert all(not step.messages for step in result.steps)
    assert budget.snapshot()["model_calls"] == 5
    assert budget.snapshot()["tool_calls"] == 3
    assert seen == ["shared"]
    events = trace.path.read_text()
    assert "SECRET_FINAL_CRITERION" not in events
    assert "step_verification" in events


def test_global_model_budget_survives_executor_recreation(tmp_path):
    model = ScriptedModel(
        replies=[
            plan_reply(),
            response_call(),
            AIMessage(content="一"),
            response_call(),
            AIMessage(content="二"),
        ]
    )
    budget = ExecutionBudget(4, 10)
    ctx, trace, seen = make_context(tmp_path, "plan_execute", model, budget)
    try:
        result = get_strategy("plan_execute").run(ctx)
    finally:
        trace.close()
    assert result.status == "budget_exhausted"
    assert budget.snapshot()["model_calls"] == 4
    assert seen == []


@pytest.mark.parametrize("strategy", ["react", "plan_execute"])
def test_strategies_use_same_task_and_final_judge(tmp_path, strategy):
    replies = [response_call(), AIMessage(content="已检查")]
    if strategy == "plan_execute":
        replies = [plan_reply(), *replies, response_call(), AIMessage(content="已检查依赖")]
    ctx, trace, seen = make_context(
        tmp_path, strategy, ScriptedModel(replies=replies), ExecutionBudget(8, 10)
    )
    try:
        result = get_strategy(strategy).run(ctx)
    finally:
        trace.close()
    assert result.status == "passed"
    assert seen == ["shared"]
    assert result.final_verification["output"] == "stub final verdict"


def test_unauthorized_model_tool_cannot_reach_handler(tmp_path):
    ctx, trace, seen = make_context(
        tmp_path,
        "react",
        ScriptedModel(replies=[response_call("execute"), AIMessage(content="忽略错误")]),
        ExecutionBudget(5, 5),
    )
    try:
        with pytest.raises(RuntimeError, match="越权"):
            get_strategy("react").run(ctx)
    finally:
        trace.close()
    assert seen == []


@pytest.mark.parametrize("name", ["react", "plan_execute"])
def test_cli_strategy_switch_and_default_compatibility(monkeypatch, name):
    from agents import cli

    captured = []

    def run(settings, task_dir, output):
        captured.append((settings.strategy, str(task_dir)))
        return True

    monkeypatch.setattr(cli, "run", run)
    monkeypatch.setattr("sys.argv", ["coding-agent", "--strategy", name])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 0
    assert captured == [(name, "evaluation/tasks/off_by_one")]


def test_edit_authorized_step_cannot_pass_by_only_reading(tmp_path):
    from algorithms.contracts import PlanStep, StepResult

    context, trace, _ = make_context(
        tmp_path, "react", ScriptedModel(replies=[AIMessage(content="done")]), ExecutionBudget(5, 5)
    )
    checks = []

    def fail_visible():
        checks.append(True)
        return {"exit_code": 1, "output": "bug remains"}

    context.verify_visible = fail_visible
    step = PlanStep(
        step_id="repair",
        objective="修复",
        success_criteria="测试通过",
        allowed_tools=["read_source", "replace_source"],
    )
    result = StepResult(
        step_id="repair",
        status="completed",
        observations=[
            {"tool": "read_source", "status": "success", "content": '{"content": "old"}'}
        ],
    )
    try:
        verdict = context.verify_step(step, result)
    finally:
        trace.close()
    assert verdict["exit_code"] == 1
    assert checks == [True]


@pytest.mark.parametrize("tamper", [{"task_id": "other"}, {"completed_steps": ["fake"]}])
def test_graph_rejects_injected_initial_state(tmp_path, tamper):
    from algorithms.plan_execute import PlanExecuteStrategy

    model = ScriptedModel(replies=[plan_reply()])
    context, trace, seen = make_context(tmp_path, "plan_execute", model, ExecutionBudget(5, 5))
    initial = {
        "task_id": context.task.task_id,
        "messages": [],
        "plan": [],
        "completed_steps": [],
        "step_results": [],
        "current_step": None,
        "observations": [],
        "status": "pending",
        **tamper,
    }
    try:
        state = PlanExecuteStrategy().build_graph(context).invoke(initial)
    finally:
        trace.close()
    assert state["status"] == "failed"
    assert context.budget.snapshot()["model_calls"] == 0
    assert not seen
