"""基于可见执行反馈的显式纠错图；最终隐藏裁判是不可反馈的终点。"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, NotRequired, cast

from langchain_core.messages import HumanMessage
from langgraph.graph import END, START, StateGraph

from algorithms.adaptive_replanning import AdaptivePolicy, DecisionInput, PolicyConfig
from algorithms.contracts import AgentState, Plan, PlanStep, RunResult, StepResult
from algorithms.failure_classifier import classify_failure
from algorithms.plan_execute import next_ready_step
from algorithms.planner import Planner, validate_plan
from algorithms.react import BudgetExceeded
from algorithms.reflection import ReflectionEngine
from algorithms.verifier import VerificationResult, Verifier

if TYPE_CHECKING:
    from agents.runtime import StrategyContext


class RecoveryState(AgentState):
    attempts: NotRequired[int]
    replans: NotRequired[int]
    reflections: NotRequired[int]
    feedback: NotRequired[dict[str, Any]]
    history: NotRequired[list[dict[str, Any]]]
    signatures: NotRequired[dict[str, int]]
    consecutive: NotRequired[int]
    action: NotRequired[str]
    reflection: NotRequired[dict[str, Any] | None]
    should_reflect: NotRequired[bool]
    previous_verification: NotRequired[dict[str, Any] | None]
    source_snapshot: NotRequired[dict[str, str]]
    step_files: NotRequired[dict[str, list[str]]]


def signature_of(feedback: dict[str, Any]) -> str:
    from algorithms.adaptive_replanning import failure_signature

    return failure_signature(str(feedback.get("failure_type")), feedback.get("evidence", []))


class RecoveryStrategy:
    """固定反思和规则自适应策略共用一套执行/验证状态机。"""

    def __init__(self, name: str) -> None:
        if name not in {"plan_reflection", "adaptive_replanning"}:
            raise ValueError("非法纠错策略")
        self.name = cast(Literal["plan_reflection", "adaptive_replanning"], name)

    def run(self, ctx: StrategyContext) -> RunResult:
        settings = ctx.settings
        policy = AdaptivePolicy(
            PolicyConfig(
                max_attempts=settings.max_attempts,
                max_replans=settings.max_replans,
                max_reflections=settings.max_reflections,
                repeated_failure_threshold=settings.repeated_failure_threshold,
                max_transient_retries=settings.max_step_retries,
                min_remaining_model_calls=settings.min_remaining_model_calls,
                min_remaining_tool_calls=settings.min_remaining_tool_calls,
                min_remaining_seconds=settings.min_remaining_seconds,
                min_remaining_total_tokens=settings.min_remaining_total_tokens,
            )
        )
        reflector = ReflectionEngine(
            ctx.model,
            ctx.budget,
            ctx.callbacks,
            max_reflections=settings.max_reflections,
            record=ctx.trace.record,
        )
        verifier = Verifier()

        def event(node: str, state: RecoveryState, **values: Any) -> None:
            ctx.trace.record(
                "recovery_transition",
                node=node,
                strategy=self.name,
                current_step=state.get("current_step"),
                attempt=state.get("attempts", 0),
                replan_count=state.get("replans", 0),
                reflection_count=state.get("reflections", 0),
                budget=ctx.budget.snapshot(),
                **values,
            )

        def stop(state: RecoveryState, exc: Exception) -> dict[str, Any]:
            event("abort", state, error=str(exc), notes=getattr(exc, "__notes__", []))
            return {
                "status": "budget_exhausted" if isinstance(exc, BudgetExceeded) else "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "action": "ABORT",
            }

        def plan(state: RecoveryState) -> dict[str, Any]:
            try:
                ctx.budget.check()
                phase_start = ctx.budget.snapshot()
                retained = [
                    step.model_copy(deep=True)
                    for step in state["plan"]
                    if step.step_id in state["completed_steps"]
                ]
                remaining = settings.max_plan_steps - len(retained)
                if remaining < 1:
                    raise ValueError("剩余规划步骤额度不足")
                issue = ctx.task.issue
                if state["replans"]:
                    issue += "\n仅规划未完成任务；已完成且有效的步骤：" + json.dumps(
                        [step.model_dump() for step in retained], ensure_ascii=False
                    )
                    issue += "\n可见失败证据：" + json.dumps(state["feedback"], ensure_ascii=False)
                task = ctx.task.model_copy(update={"issue": issue})
                planned = Planner(
                    ctx.model,
                    {tool.name for tool in ctx.tools},
                    max_steps=remaining,
                    repair_attempts=settings.plan_repair_attempts,
                    callbacks=ctx.callbacks,
                    check_budget=ctx.budget.check,
                    record=ctx.trace.record,
                ).plan(task)
                if state["replans"]:
                    occupied = {step.step_id for step in retained}
                    names: dict[str, str] = {}
                    for index, step in enumerate(planned.steps):
                        candidate = f"r{state['replans']}_s{index}"
                        while candidate in occupied:
                            candidate += "_x"
                        occupied.add(candidate)
                        names[step.step_id] = candidate
                    remapped = []
                    for step in planned.steps:
                        dependencies = [names[name] for name in step.dependencies]
                        if not dependencies:
                            dependencies = [saved.step_id for saved in retained]
                        remapped.append(
                            PlanStep.model_validate(
                                {
                                    **step.model_dump(),
                                    "step_id": names[step.step_id],
                                    "dependencies": dependencies,
                                }
                            )
                        )
                    planned = Plan(steps=remapped)
                combined = [*retained, *planned.steps]
                validate_plan(
                    Plan(
                        steps=[step.model_copy(update={"status": "pending"}) for step in combined]
                    ),
                    {tool.name for tool in ctx.tools},
                    settings.max_plan_steps,
                )
                first = next_ready_step(combined, state["completed_steps"])
                event("planner", state, plan=[step.model_dump() for step in combined])
                ctx.trace.record_phase(
                    "replanning" if state["replans"] else "planning",
                    phase_start,
                    ctx.budget.snapshot(),
                )
                return {
                    "plan": combined,
                    "current_step": first.step_id if first else None,
                    "status": "running",
                    "action": "EXECUTE",
                    "step_files": {
                        sid: paths
                        for sid, paths in state["step_files"].items()
                        if sid in state["completed_steps"]
                    },
                }
            except Exception as exc:
                return stop(state, exc)

        def execute(state: RecoveryState) -> dict[str, Any]:
            if state["attempts"] >= settings.max_attempts:
                return stop(state, RuntimeError("最大尝试次数耗尽"))
            active = next(step for step in state["plan"] if step.step_id == state["current_step"])
            before = state["source_snapshot"]
            try:
                ctx.budget.check()
                if ctx.capture_sources is not None:
                    before = ctx.capture_sources()
                instruction = active.model_copy(deep=True)
                if state.get("reflection"):
                    instruction.objective += "\n反思假设与建议：" + json.dumps(
                        state["reflection"], ensure_ascii=False
                    )
                ctx.current_feedback = state["feedback"]
                ctx.completed_history = state["completed_steps"]
                result = ctx.execute_step(instruction, state["messages"])
            except Exception as exc:
                result = StepResult(
                    step_id=active.step_id,
                    status="failed",
                    input=active.objective,
                    error=str(exc),
                    observations=[{"error_type": type(exc).__name__, "error": str(exc)}],
                )
            event("executor", state, result=result.model_dump(exclude={"messages"}))
            return {
                "attempts": state["attempts"] + 1,
                "step_results": [
                    *state["step_results"],
                    result.model_copy(update={"messages": []}),
                ],
                "messages": result.messages,
                "source_snapshot": before,
            }

        def verify(state: RecoveryState) -> dict[str, Any]:
            try:
                result = state["step_results"][-1]
                if ctx.check_static is None:
                    raise RuntimeError("未配置独立语法检查")
                syntax = ctx.check_static()
                active_step = next(
                    step for step in state["plan"] if step.step_id == state["current_step"]
                )
                visible = (
                    ctx.verify_visible()
                    if set(active_step.allowed_tools) & {"replace_source", "run_tests"}
                    else None
                )
                previous = (
                    VerificationResult.model_validate(
                        {
                            key: value
                            for key, value in (state.get("previous_verification") or {}).items()
                            if key in VerificationResult.model_fields
                        }
                    )
                    if state.get("previous_verification")
                    else None
                )
                verified = verifier.verify(
                    syntax_result=syntax,
                    step_result=(
                        next(
                            step for step in state["plan"] if step.step_id == state["current_step"]
                        ),
                        result,
                    ),
                    visible_result=visible,
                    previous=previous,
                )
                feedback = verified.for_agent()
                after = ctx.capture_sources() if ctx.capture_sources is not None else {}
                changed = sorted(
                    name for name in after if state["source_snapshot"].get(name) != after[name]
                )
                observed_paths = [item.get("args", {}).get("path") for item in result.observations]
                files = sorted(
                    {name for name in [*changed, *observed_paths] if name in ctx.task.sources}
                )
                feedback["has_visible_tests"] = visible is not None
                feedback["affected_files"] = files
                feedback["changed_files"] = changed
                event("verification", state, verification=feedback)
                return {"feedback": feedback, "source_snapshot": after}
            except Exception as exc:
                feedback = {
                    "passed": False,
                    "failure_type": classify_failure(
                        {"error_type": type(exc).__name__, "error": str(exc)}
                    ).failure_type,
                    "evidence": [f"{type(exc).__name__}: {exc}"],
                    "failed_tests": [],
                    "error_message": str(exc),
                    "progress": {},
                    "scope": "visible",
                    "affected_files": [],
                    "changed_files": [],
                }
                event("verification_error", state, feedback=feedback)
                return {"feedback": feedback}

        def assess(state: RecoveryState) -> dict[str, Any]:
            feedback = state["feedback"]
            result = state["step_results"][-1]
            current = state["current_step"]
            if current is None:
                raise ValueError("步骤结果缺少当前步骤")
            summary = result.model_copy(
                update={
                    "status": "completed" if feedback.get("passed") else "failed",
                    "error": feedback.get("error_message"),
                }
            )
            summaries = [*state["step_results"][:-1], summary]
            history = [
                *state["history"],
                {
                    "step_id": current,
                    "attempt": state["attempts"],
                    "attempt_id": str(state["attempts"]),
                    **feedback,
                },
            ]
            ctx.remember_attempt(
                result,
                feedback,
                state["attempts"],
                state["completed_steps"],
                state.get("reflection"),
            )
            if feedback.get("passed"):
                planned = [step.model_copy(deep=True) for step in state["plan"]]
                next(step for step in planned if step.step_id == current).status = "completed"
                done = [*state["completed_steps"], current]
                following = next_ready_step(planned, done)
                files = {**state["step_files"], str(current): feedback.get("affected_files", [])}
                affected = [
                    sid
                    for sid, paths in state["step_files"].items()
                    if set(paths) & set(feedback.get("changed_files", []))
                ]
                event(
                    "step_completed",
                    state,
                    revalidated_steps=affected if feedback.get("has_visible_tests") else [],
                    revalidation_kind="shared_visible_suite_only",
                )
                return {
                    "plan": planned,
                    "completed_steps": done,
                    "current_step": following.step_id if following else None,
                    "history": history,
                    "previous_verification": feedback
                    if feedback.get("has_visible_tests")
                    else state.get("previous_verification"),
                    "step_files": files,
                    "consecutive": 0,
                    "step_results": summaries,
                    "reflection": None,
                    "action": "EXECUTE" if following else "FINAL",
                }
            signature = signature_of(feedback)
            counts = {**state["signatures"], signature: state["signatures"].get(signature, 0) + 1}
            from algorithms.failure_classifier import FailureClassification, FailureClassifier

            before_classification = ctx.budget.snapshot()
            classification = FailureClassification(
                failure_type=feedback.get("failure_type") or "unknown",
                evidence=feedback.get("evidence", []),
                error_message=feedback.get("error_message"),
            )
            if counts[
                signature
            ] >= settings.repeated_failure_threshold and classification.failure_type not in {
                "environment_error",
                "budget_exhausted",
                "invalid_tool_call",
            }:
                classification.underlying_type = classification.failure_type
                classification.failure_type = "repeated_failure"
            if classification.failure_type == "unknown" and settings.failure_llm_enabled:
                classification = FailureClassifier(
                    ctx.model, callbacks=ctx.callbacks, budget=ctx.budget
                ).classify(
                    {**feedback, "output": "\n".join(feedback.get("evidence", []))},
                    repeat_count=counts[signature],
                )
            event(
                "classification",
                state,
                cost_before=before_classification,
                cost_after=ctx.budget.snapshot(),
                result=classification.model_dump(),
            )
            decision: dict[str, Any]
            if self.name == "plan_reflection":
                # 固定对照：每次可见失败均触发独立反思；没有自适应动作选择。
                snapshot = ctx.budget.snapshot()
                eligible = (
                    state["reflections"] < settings.max_reflections
                    and state["attempts"] < settings.max_attempts
                    and snapshot["remaining_model_calls"] >= settings.min_remaining_model_calls
                    and snapshot["remaining_tool_calls"] >= settings.min_remaining_tool_calls
                    and classification.failure_type
                    not in {"environment_error", "budget_exhausted", "invalid_tool_call"}
                )
                decision = {
                    "action": "LOCAL_REPAIR" if eligible else "ABORT",
                    "reason": "固定失败后反思" if eligible else "固定反思边界到达",
                    "should_reflect": eligible,
                    "invalidated_steps": [],
                }
            else:
                affected = [
                    sid
                    for sid, paths in state["step_files"].items()
                    if set(paths) & set(feedback.get("changed_files", []))
                ]
                progress = feedback.get("progress", {})
                decision = policy.decide(
                    DecisionInput(
                        failure_type=(
                            classification.failure_type
                            if settings.local_failure_rules_enabled
                            or classification.failure_type
                            not in {"syntax_error", "assertion_failure", "logic_error"}
                            else "unknown"
                        ),
                        current_step=current,
                        consecutive_failures=state["consecutive"] + 1,
                        signature=signature,
                        signature_count=counts[signature],
                        passed_tests_delta=progress.get("passed_delta"),
                        completed_steps=state["completed_steps"],
                        plan=state["plan"],
                        budget=ctx.budget.snapshot(),
                        attempt_count=state["attempts"],
                        replan_count=state["replans"],
                        reflection_count=state["reflections"],
                        history=history,
                        affected_step_ids=affected,
                        regression_detected=bool(
                            progress.get("regression") or progress.get("regression_suspected")
                        ),
                    )
                ).model_dump(mode="json")
            history[-1]["action"] = decision["action"]
            history[-1]["failure_type"] = classification.failure_type
            event("decision", state, classification=classification.model_dump(), decision=decision)
            invalidated = set(decision.get("invalidated_steps", []))
            planned = [step.model_copy(deep=True) for step in state["plan"]]
            for step in planned:
                if step.step_id in invalidated:
                    step.status = "pending"
            observations = [
                *state["observations"],
                {
                    "kind": "decision",
                    **decision,
                    "classification": classification.model_dump(),
                    "signature": signature,
                },
            ]
            return {
                "plan": planned,
                "completed_steps": [
                    sid for sid in state["completed_steps"] if sid not in invalidated
                ],
                "history": history,
                "signatures": counts,
                "consecutive": state["consecutive"] + 1,
                "previous_verification": feedback
                if feedback.get("has_visible_tests")
                else state.get("previous_verification"),
                "observations": observations,
                "action": decision["action"],
                "should_reflect": decision.get("should_reflect", False),
                "step_results": summaries,
                "messages": [
                    HumanMessage(
                        content="可见验证反馈：" + json.dumps(feedback, ensure_ascii=False)
                    )
                ],
                "error": feedback.get("error_message"),
                "status": "running"
                if decision["action"] != "ABORT"
                else (
                    "budget_exhausted"
                    if classification.failure_type == "budget_exhausted"
                    else "failed"
                ),
            }

        def reflect(state: RecoveryState) -> dict[str, Any]:
            try:
                before = ctx.budget.snapshot()
                result = reflector.reflect(
                    task=ctx.task,
                    feedback=state["feedback"],
                    plan=state["plan"],
                    previous_attempts=state["history"],
                )
                event(
                    "reflection",
                    state,
                    reflection=result.model_dump(),
                    cost_before=before,
                    cost_after=ctx.budget.snapshot(),
                )
                return {"reflections": state["reflections"] + 1, "reflection": result.model_dump()}
            except Exception as exc:
                return stop(state, exc)

        def recover(state: RecoveryState) -> dict[str, Any]:
            action = state["action"]
            if action == "REPLAN":
                if state["replans"] >= settings.max_replans:
                    return stop(state, RuntimeError("最大重规划次数耗尽"))
                return {"replans": state["replans"] + 1}
            planned = [step.model_copy(deep=True) for step in state["plan"]]
            next(
                step for step in planned if step.step_id == state["current_step"]
            ).status = "pending"
            ready = next_ready_step(planned, state["completed_steps"])
            return {"plan": planned, "current_step": ready.step_id if ready else None}

        def final(state: RecoveryState) -> dict[str, Any]:
            try:
                ctx.budget.check()
                verdict = ctx.verify_final()
                # 隐藏裁判只能是终点，绝不写memory或触发分类/反思/重规划。
                result = verifier.verify_final(verdict)
                event("final_verification", state, verification=result.model_dump())
                return {
                    "status": "passed" if result.passed else "failed",
                    "final_verification": verdict,
                    "error": None if result.passed else "独立最终验收失败",
                }
            except Exception as exc:
                return stop(state, exc)

        def route(state: RecoveryState) -> str:
            if state.get("status") != "running":
                return "end"
            if state["action"] in {"LOCAL_REPAIR", "REPLAN"} and state.get("should_reflect"):
                return "REFLECT"
            return state["action"]

        graph = StateGraph(RecoveryState)
        for name, handler in (
            ("planner", plan),
            ("executor", execute),
            ("verifier", verify),
            ("classification_decision", assess),
            ("reflection", reflect),
            ("recovery", recover),
            ("final_verification", final),
        ):

            def guarded(state: RecoveryState, selected: Any = handler) -> dict[str, Any]:
                try:
                    return selected(state)
                except Exception as exc:
                    return stop(state, exc)

            graph.add_node(name, guarded)
        graph.add_edge(START, "planner")
        graph.add_conditional_edges("planner", route, {"EXECUTE": "executor", "end": END})
        graph.add_conditional_edges(
            "executor",
            lambda state: "verify" if state["status"] == "running" else "end",
            {"verify": "verifier", "end": END},
        )
        graph.add_edge("verifier", "classification_decision")
        graph.add_conditional_edges(
            "classification_decision",
            route,
            {
                "EXECUTE": "executor",
                "FINAL": "final_verification",
                "end": END,
                "LOCAL_REPAIR": "recovery",
                "REFLECT": "reflection",
                "RETRY_STEP": "recovery",
                "REPLAN": "recovery",
            },
        )
        graph.add_conditional_edges(
            "reflection",
            lambda state: "end" if state["status"] != "running" else "recover",
            {"end": END, "recover": "recovery"},
        )
        graph.add_conditional_edges(
            "recovery",
            lambda state: (
                "end"
                if state["status"] != "running"
                else ("planner" if state["action"] == "REPLAN" else "executor")
            ),
            {"end": END, "planner": "planner", "executor": "executor"},
        )
        graph.add_edge("final_verification", END)
        initial: RecoveryState = {
            "task_id": ctx.task.task_id,
            "messages": [HumanMessage(content=ctx.task.issue)],
            "plan": [],
            "current_step": None,
            "completed_steps": [],
            "observations": [],
            "remaining_budget": ctx.budget.snapshot(),
            "status": "running",
            "step_results": [],
            "attempts": 0,
            "replans": 0,
            "reflections": 0,
            "history": [],
            "signatures": {},
            "consecutive": 0,
            "feedback": {},
            "action": "EXECUTE",
            "reflection": None,
            "previous_verification": None,
            "source_snapshot": {},
            "step_files": {},
            "error": None,
        }
        state = graph.compile(checkpointer=ctx.checkpointer).invoke(
            None if ctx.resume else initial,
            config={
                "recursion_limit": 12 * (settings.max_attempts + settings.max_replans) + 20,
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
