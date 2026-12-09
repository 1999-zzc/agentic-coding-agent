"""显式规划后执行状态图；固定计划执行中不反思、不动态重规划。"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from algorithms.contracts import AgentState, Plan, PlanStep, RunResult, StepResult
from algorithms.planner import Planner, PlanningError, validate_plan
from algorithms.react import BudgetExceeded

if TYPE_CHECKING:
    from agents.runtime import StrategyContext


class StateTransitionError(RuntimeError):
    """状态、依赖或步骤结果不满足确定性转移约束。"""


def next_ready_step(plan: list[PlanStep], completed_steps: list[str]) -> PlanStep | None:
    """按计划声明顺序选择首个就绪节点，实现稳定的拓扑调度。"""
    completed = set(completed_steps)
    if len(completed) != len(completed_steps):
        raise StateTransitionError("已完成步骤出现重复")
    known = {step.step_id for step in plan}
    if not completed <= known:
        raise StateTransitionError("完成集合包含未知步骤")
    for step in plan:
        if (step.status == "completed") != (step.step_id in completed):
            raise StateTransitionError("计划步骤状态与完成集合不一致")
    for step in plan:
        if step.status == "pending" and set(step.dependencies) <= completed:
            return step
    if len(completed) != len(plan):
        raise StateTransitionError("存在未完成步骤但无可执行节点")
    return None


class PlanExecuteStrategy:
    name: Literal["plan_execute"] = "plan_execute"

    def build_graph(self, ctx: StrategyContext) -> Any:
        """复用 LangGraph（状态图运行时），节点只返回增量状态。"""

        def record(node: str, state: AgentState, **data: Any) -> None:
            ctx.trace.record(
                "graph_transition",
                node=node,
                task_id=ctx.task.task_id,
                status=state.get("status"),
                current_step=state.get("current_step"),
                **data,
            )

        def failure(state: AgentState, exc: Exception) -> dict[str, Any]:
            ctx.trace.record(
                "graph_failure",
                current_step=state.get("current_step"),
                error_type=type(exc).__name__,
                error=str(exc),
                notes=getattr(exc, "__notes__", []),
            )
            plan = [step.model_copy(deep=True) for step in state.get("plan", [])]
            for step in plan:
                if step.step_id == state.get("current_step") and step.status in {
                    "pending",
                    "running",
                }:
                    step.status = "failed"
            results = list(state.get("step_results", []))
            current = state.get("current_step")
            if current is not None and not any(r.step_id == current for r in results):
                active_step = next((s for s in plan if s.step_id == current), None)
                results.append(
                    StepResult(
                        step_id=current,
                        status="failed",
                        input=active_step.objective if active_step else "",
                        error=str(exc),
                    )
                )
            return {
                "status": "budget_exhausted" if isinstance(exc, BudgetExceeded) else "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "plan": plan,
                "step_results": results,
                "remaining_budget": ctx.budget.snapshot(),
                "observations": [
                    *state.get("observations", []),
                    {
                        "kind": "failure",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                        "notes": getattr(exc, "__notes__", []),
                    },
                ],
            }

        def planning(state: AgentState) -> dict[str, Any]:
            try:
                if (
                    state.get("status") != "pending"
                    or state.get("plan")
                    or state.get("task_id") != ctx.task.task_id
                    or state.get("completed_steps")
                    or state.get("step_results")
                    or state.get("current_step") is not None
                ):
                    raise StateTransitionError("规划节点只能从空的待执行状态开始")
                ctx.budget.check()
                planner = Planner(
                    ctx.model,
                    {tool.name for tool in ctx.tools},
                    max_steps=ctx.settings.max_plan_steps,
                    repair_attempts=ctx.settings.plan_repair_attempts,
                    callbacks=ctx.callbacks,
                    check_budget=ctx.budget.check,
                    record=ctx.trace.record,
                )
                plan = planner.plan(ctx.task)
                first = next_ready_step(plan.steps, [])
                if first is None:
                    raise PlanningError("计划没有可执行步骤")
                record("planner", state, plan=plan.model_dump())
                return {
                    "plan": plan.steps,
                    "current_step": first.step_id,
                    "status": "running",
                    "messages": [AIMessage(content=plan.model_dump_json())],
                    "remaining_budget": ctx.budget.snapshot(),
                }
            except Exception as exc:
                return failure(state, exc)

        def execution(state: AgentState) -> dict[str, Any]:
            try:
                ctx.budget.check()
                if state.get("status") != "running":
                    raise StateTransitionError("执行节点要求运行中状态")
                # 再检查整个计划的静态结构，运行状态单独验证，防止外部状态注入。
                pending_plan = [
                    step.model_copy(update={"status": "pending"}) for step in state["plan"]
                ]
                validate_plan(
                    Plan(steps=pending_plan),
                    {tool.name for tool in ctx.tools},
                    ctx.settings.max_plan_steps,
                )
                step = next_ready_step(state["plan"], state["completed_steps"])
                if step is None or step.step_id != state["current_step"]:
                    raise StateTransitionError("当前步骤与拓扑调度结果不一致")
                plan = [s.model_copy(deep=True) for s in state["plan"]]
                active = next(s for s in plan if s.step_id == step.step_id)
                active.status = "running"
                record("executor", state, step=active.model_dump())
                result = ctx.execute_step(active, state["messages"])
                if result.step_id != step.step_id:
                    raise StateTransitionError("执行器返回的步骤标识不匹配")
                # 消息只合并到官方 messages 通道；步骤摘要不再存第二份消息。
                messages = list(result.messages)
                summary = result.model_copy(update={"messages": []})
                return {
                    "plan": plan,
                    "step_results": [*state["step_results"], summary],
                    "messages": messages,
                    "remaining_budget": ctx.budget.snapshot(),
                }
            except Exception as exc:
                return failure(state, exc)

        def step_verification(state: AgentState) -> dict[str, Any]:
            try:
                ctx.budget.check()
                if state.get("status") != "running" or not state["step_results"]:
                    raise StateTransitionError("步骤验证缺少运行中的执行结果")
                result = state["step_results"][-1]
                step = next(s for s in state["plan"] if s.step_id == state["current_step"])
                if step.status != "running" or result.step_id != step.step_id:
                    raise StateTransitionError("步骤验证状态不一致")
                if result.status != "completed":
                    raise StateTransitionError(result.error or "执行步骤失败")
                verdict = ctx.verify_step(step, result)
                ctx.budget.check()
                record("step_verification", state, verdict=verdict)
                observation = {"kind": "step_verification", "step_id": step.step_id, **verdict}
                if verdict.get("exit_code") != 0 or "error" in verdict:
                    raise StateTransitionError(f"步骤验证失败：{verdict}")
                plan = [s.model_copy(deep=True) for s in state["plan"]]
                next(s for s in plan if s.step_id == step.step_id).status = "completed"
                updated = result.model_copy(
                    update={"observations": [*result.observations, observation]}
                )
                return {
                    "plan": plan,
                    "completed_steps": [*state["completed_steps"], step.step_id],
                    "step_results": [*state["step_results"][:-1], updated],
                    "observations": [*state["observations"], observation],
                    "messages": [HumanMessage(content=f"步骤 {step.step_id} 验证通过：{verdict}")],
                    "remaining_budget": ctx.budget.snapshot(),
                }
            except Exception as exc:
                failed = failure(state, exc)
                if state.get("step_results"):
                    result = state["step_results"][-1].model_copy(
                        update={"status": "failed", "error": str(exc)}
                    )
                    failed["step_results"] = [*state["step_results"][:-1], result]
                return failed

        def advance(state: AgentState) -> dict[str, Any]:
            try:
                ctx.budget.check()
                if state.get("status") != "running":
                    raise StateTransitionError("推进节点要求运行中状态")
                ready = next_ready_step(state["plan"], state["completed_steps"])
                record("next_step", state, next_step=ready.step_id if ready else None)
                return {
                    "current_step": ready.step_id if ready else None,
                    "remaining_budget": ctx.budget.snapshot(),
                }
            except Exception as exc:
                return failure(state, exc)

        def final_verification(state: AgentState) -> dict[str, Any]:
            try:
                ctx.budget.check()
                if (
                    state.get("status") != "running"
                    or state.get("current_step") is not None
                    or next_ready_step(state["plan"], state["completed_steps"]) is not None
                ):
                    raise StateTransitionError("最终验证前仍有未完成步骤")
                verdict = ctx.verify_final()
                ctx.budget.check()
                record("final_verification", state, verdict=verdict)
                passed = verdict.get("exit_code") == 0 and "error" not in verdict
                return {
                    "status": "passed" if passed else "failed",
                    "final_verification": verdict,
                    "error": None if passed else "独立最终验收失败",
                    "remaining_budget": ctx.budget.snapshot(),
                    "observations": [
                        *state["observations"],
                        {"kind": "final_verification", **verdict},
                    ],
                }
            except Exception as exc:
                return failure(state, exc)

        def continue_or_end(state: AgentState) -> str:
            return "continue" if state.get("status") == "running" else "end"

        def next_or_final(state: AgentState) -> str:
            if state.get("status") != "running":
                return "end"
            return "executor" if state.get("current_step") is not None else "final_verification"

        graph = StateGraph(AgentState)
        graph.add_node("planner", planning)
        graph.add_node("executor", execution)
        graph.add_node("step_verification", step_verification)
        graph.add_node("next_step", advance)
        graph.add_node("final_verification", final_verification)
        graph.add_edge(START, "planner")
        graph.add_conditional_edges(
            "planner", continue_or_end, {"continue": "executor", "end": END}
        )
        graph.add_conditional_edges(
            "executor", continue_or_end, {"continue": "step_verification", "end": END}
        )
        graph.add_conditional_edges(
            "step_verification", continue_or_end, {"continue": "next_step", "end": END}
        )
        graph.add_conditional_edges(
            "next_step",
            next_or_final,
            {"executor": "executor", "final_verification": "final_verification", "end": END},
        )
        graph.add_edge("final_verification", END)
        return graph.compile(checkpointer=ctx.checkpointer)

    def run(self, ctx: StrategyContext) -> RunResult:
        initial: AgentState = {
            "task_id": ctx.task.task_id,
            "messages": [HumanMessage(content=ctx.task.issue)],
            "plan": [],
            "current_step": None,
            "completed_steps": [],
            "observations": [],
            "remaining_budget": ctx.budget.snapshot(),
            "status": "pending",
            "step_results": [],
            "error": None,
        }
        graph = self.build_graph(ctx)
        state = graph.invoke(
            None if ctx.resume else initial,
            config={
                "recursion_limit": 8 * ctx.settings.max_plan_steps + 8,
                **(
                    {"configurable": {"thread_id": ctx.thread_id}}
                    if ctx.checkpointer is not None
                    else {}
                ),
            },
        )
        return RunResult(
            task_id=ctx.task.task_id,
            strategy=self.name,
            status=state["status"],
            steps=state["step_results"],
            observations=state["observations"],
            budget=ctx.budget.snapshot(),
            error=state.get("error"),
            final_verification=state.get("final_verification"),
        )
