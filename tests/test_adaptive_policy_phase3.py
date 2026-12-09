"""自适应决策的确定性分支、依赖失效与终止条件测试。"""

import pytest
from pydantic import ValidationError

from algorithms.adaptive_replanning import (
    Action,
    AdaptivePolicy,
    DecisionInput,
    PolicyConfig,
    failure_signature,
    invalidate_dependents,
    retain_valid_completed,
)
from algorithms.contracts import PlanStep


def step(name, dependencies=()):
    return PlanStep(
        step_id=name,
        objective=name,
        dependencies=list(dependencies),
        allowed_tools=["read_source"],
        success_criteria="observed",
    )


def data(**changes):
    return DecisionInput.model_validate(
        {
            "failure_type": "assertion_failure",
            "signature": "abc",
            "current_step": "repair",
            "budget": {
                "remaining_model_calls": 10,
                "remaining_tool_calls": 12,
                "remaining_seconds": 30,
                "model_calls": 2,
                "tool_calls": 3,
            },
            **changes,
        }
    )


@pytest.mark.parametrize("kind", ["syntax_error", "assertion_failure", "logic_error"])
def test_local_failure_prefers_local_repair(kind):
    result = AdaptivePolicy().decide(data(failure_type=kind))
    assert result.action == Action.LOCAL_REPAIR
    assert result.should_reflect
    assert result.rule_id == "local_failure"
    assert "consumed_models=2; consumed_tools=3" in result.evidence


@pytest.mark.parametrize("kind", ["environment_error", "missing_dependency", "invalid_tool_call"])
def test_environment_or_permission_failure_never_asks_for_infinite_model_repair(kind):
    decision = AdaptivePolicy().decide(data(failure_type=kind))
    assert decision.action == Action.ABORT
    assert not decision.should_reflect


def test_timeout_allows_only_finite_retry():
    policy = AdaptivePolicy()
    assert policy.decide(data(failure_type="tool_timeout")).action == Action.RETRY_STEP
    repeated = data(
        failure_type="tool_timeout",
        history=[{"action": "RETRY_STEP", "failure_type": "tool_timeout"}],
    )
    assert policy.decide(repeated).action == Action.REPLAN
    assert policy.decide(repeated.model_copy(update={"replan_count": 2})).action == Action.ABORT


def test_unknown_failure_retry_then_replan():
    policy = AdaptivePolicy()
    assert policy.decide(data(failure_type="unknown")).action == Action.RETRY_STEP
    assert (
        policy.decide(data(failure_type="unknown", consecutive_failures=2)).action == Action.REPLAN
    )
    assert policy.decide(data(failure_type="repeated_failure")).action == Action.REPLAN


def test_same_signature_without_progress_triggers_replan():
    policy = AdaptivePolicy()
    for delta in [None, 0, -1]:
        result = policy.decide(data(signature_count=2, passed_tests_delta=delta))
        assert result.action == Action.REPLAN
    progressing = policy.decide(data(signature_count=2, passed_tests_delta=1))
    assert progressing.action == Action.LOCAL_REPAIR


def test_dependency_impact_invalidates_transitive_completed_steps_only():
    plan = [step("parse"), step("service", ["parse"]), step("api", ["service"]), step("other")]
    completed = [s.step_id for s in plan]
    assert invalidate_dependents(plan, completed, ["parse"]) == ["parse", "service", "api"]
    assert retain_valid_completed(plan, completed, ["parse"]) == ["other"]
    result = AdaptivePolicy().decide(
        data(plan=plan, completed_steps=completed, affected_step_ids=["parse"])
    )
    assert result.action == Action.REPLAN
    assert result.retained_completed_steps == ["other"]
    assert result.invalidated_steps == ["parse", "service", "api"]
    assert all(s.status == "pending" for s in plan)  # 输入未被改写。


def test_regression_replans_even_if_current_failure_differs():
    decision = AdaptivePolicy().decide(data(failure_type="unknown", regression_detected=True))
    assert decision.action == Action.REPLAN
    assert decision.rule_id == "dependency_or_regression"


@pytest.mark.parametrize(
    "budget",
    [
        {},
        {"remaining_model_calls": 1, "remaining_tool_calls": 9, "remaining_seconds": 20},
        {"remaining_model_calls": 9, "remaining_tool_calls": 1, "remaining_seconds": 20},
        {"remaining_model_calls": 9, "remaining_tool_calls": 9, "remaining_seconds": 0.5},
        {"remaining_model_calls": True, "remaining_tool_calls": 9, "remaining_seconds": 30},
    ],
)
def test_budget_nearly_exhausted_or_unknown_aborts(budget):
    assert AdaptivePolicy().decide(data(budget=budget)).action == Action.ABORT


def test_budget_lock_and_loop_limits_are_terminal():
    policy = AdaptivePolicy()
    assert policy.decide(data(failure_type="budget_exhausted")).action == Action.ABORT
    assert policy.decide(data(attempt_count=8)).rule_id == "attempt_limit"
    assert policy.decide(data(signature_count=2, replan_count=2)).rule_id == "replan_limit"
    exhausted = data().budget | {"exhausted_reason": "usage unavailable"}
    assert policy.decide(data(budget=exhausted)).action == Action.ABORT


def test_reflection_is_independently_capped_and_budgeted():
    policy = AdaptivePolicy(PolicyConfig(max_reflections=1))
    assert policy.decide(data()).should_reflect
    assert not policy.decide(data(reflection_count=1)).should_reflect
    small_budget = data().budget | {"remaining_model_calls": 2}
    decision = policy.decide(data(budget=small_budget))
    assert decision.action == Action.LOCAL_REPAIR
    assert not decision.should_reflect


@pytest.mark.parametrize(
    "config",
    [{"max_attempts": 0}, {"max_replans": -1}, {"repeated_failure_threshold": 1}, {"other": 1}],
)
def test_invalid_policy_thresholds_rejected(config):
    with pytest.raises(ValidationError):
        PolicyConfig.model_validate(config)


@pytest.mark.parametrize(
    "plan,completed,affected",
    [
        ([step("a"), step("a")], [], []),
        ([step("a", ["missing"])], [], []),
        ([step("a", ["b"]), step("b", ["a"])], [], []),
        ([step("a")], ["missing"], []),
        ([step("a")], [], ["missing"]),
        ([step("a")], ["a", "a"], []),
    ],
)
def test_dependency_input_rejects_invalid_state(plan, completed, affected):
    with pytest.raises(ValueError):
        invalidate_dependents(plan, completed, affected)


def test_signature_deduplicates_noise_but_retains_assertion_evidence():
    one = "FAILED test_a.py::test_one\n<object at 0x123a>\n/tmp/run-1/app.py\n1 failed in 0.02s"
    two = "FAILED test_a.py::test_one\n<object at 0x456b>\n/tmp/run-2/app.py\n1 failed in 0.11s"
    assert failure_signature("assertion_failure", one) == failure_signature(
        "assertion_failure", two
    )
    assert failure_signature("assertion_failure", "assert 1 == 2") != failure_signature(
        "assertion_failure", "assert 1 == 3"
    )
    assert failure_signature("assertion_failure", "assert '1s' == x") != failure_signature(
        "assertion_failure", "assert '2s' == x"
    )
    assert failure_signature("logic_error", one) != failure_signature("assertion_failure", one)
    assert failure_signature("assertion_failure", "0x12 != 2") != failure_signature(
        "assertion_failure", "0x13 != 2"
    )


def test_known_token_budget_also_stops_extra_work():
    baseline = data().budget
    policy = AdaptivePolicy()
    assert (
        policy.decide(
            data(budget=baseline | {"max_total_tokens": 100, "remaining_total_tokens": 0})
        ).action
        == Action.ABORT
    )
    assert (
        policy.decide(
            data(budget=baseline | {"max_total_tokens": 100, "remaining_total_tokens": None})
        ).action
        == Action.ABORT
    )
    assert (
        policy.decide(
            data(budget=baseline | {"max_total_tokens": 100, "remaining_total_tokens": 20})
        ).action
        == Action.LOCAL_REPAIR
    )
    assert (
        policy.decide(data(budget=baseline | {"remaining_seconds": float("nan")})).action
        == Action.ABORT
    )


def test_repeated_classification_does_not_discard_known_progress():
    result = AdaptivePolicy().decide(
        data(failure_type="repeated_failure", passed_tests_delta=2, signature_count=3)
    )
    assert result.action == Action.LOCAL_REPAIR
    assert result.rule_id == "repeated_with_progress"
