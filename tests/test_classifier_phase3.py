"""失败归因基于实际可见字段，不导入目标项目。"""

import pytest
from langchain_core.messages import AIMessage
from test_agent import ScriptedModel

from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.failure_classifier import FailureClassifier, classify_failure
from algorithms.react import BudgetExceeded


@pytest.mark.parametrize(
    "feedback, expected",
    [
        ({"exit_code": 1, "output": "SyntaxError: invalid syntax"}, "syntax_error"),
        ({"exit_code": 1, "output": "AssertionError: assert 2 == 3"}, "assertion_failure"),
        ({"expected": 3, "actual": 2}, "logic_error"),
        ({"output": "ModuleNotFoundError: No module named 'project_lib'"}, "missing_dependency"),
        ({"error": "禁止调用此工具"}, "invalid_tool_call"),
        ({"error_type": "TimeoutExpired", "output": "command interrupted"}, "tool_timeout"),
        ({"error": "未找到 Docker；禁止回退到宿主机执行"}, "environment_error"),
        ({"error_type": "BudgetExceeded", "error": "全局工具调用预算耗尽"}, "budget_exhausted"),
        ({"exit_code": 1, "output": "process failed"}, "unknown"),
        ({"exit_code": 5, "output": "no tests ran"}, "environment_error"),
    ],
)
def test_rule_classification(feedback, expected):
    result = classify_failure(feedback)
    assert result.failure_type == expected
    assert result.source == "rule"
    assert result.evidence


def test_repeat_signature_keeps_underlying_basis():
    result = classify_failure({"output": "AssertionError: assert 1 == 2"}, repeat_count=2)
    assert result.failure_type == "repeated_failure"
    assert result.underlying_type == "assertion_failure"
    assert any("2" in evidence for evidence in result.evidence)
    assert classify_failure({"error": "未找到 Docker"}, 10).failure_type == "environment_error"
    assert classify_failure({"budget_exhausted": True}, 10).failure_type == "budget_exhausted"


def test_nonzero_exit_does_not_invent_assertion_or_logic_error():
    result = classify_failure({"exit_code": 1, "failed_tests": ["test_a"]})
    assert result.failure_type == "unknown"
    assert "缺少明确异常" in result.evidence[0]
    with pytest.raises(ValueError):
        classify_failure({}, -1)


def test_known_rule_never_calls_model():
    model = ScriptedModel(replies=[AIMessage(content="unused")])
    result = FailureClassifier(model).classify({"output": "SyntaxError: unexpected EOF"})
    assert result.failure_type == "syntax_error"
    assert model._index == 0


def test_unknown_model_assistance_is_structured_hypothesis_and_budgeted():
    model = ScriptedModel(
        replies=[
            AIMessage(
                content=(
                    '{"failure_type":"logic_error", "evidence":["actual differs"],'
                    '"error_message":null}'
                )
            )
        ]
    )
    budget = ExecutionBudget(1, 3)
    result = FailureClassifier(model, budget=budget, callbacks=[BudgetCallback(budget)]).classify(
        {"output": "actual differs"}
    )
    assert result.failure_type == "logic_error"
    assert result.source == "llm_hypothesis"
    assert budget.snapshot()["model_calls"] == 1
    with pytest.raises(BudgetExceeded):
        FailureClassifier(model, budget=budget).classify({"output": "actual differs"})
    assert model._index == 1


@pytest.mark.parametrize(
    "reply",
    [
        "not json",
        '{"failure_type":"logic_error", "evidence":["invented"]}',
        '{"failure_type":"budget_exhausted", "evidence":["observed"]}',
    ],
)
def test_bad_assisted_reason_remains_unknown(reply):
    result = FailureClassifier(
        ScriptedModel(replies=[AIMessage(content=reply)]), budget=ExecutionBudget(2, 3)
    ).classify({"output": "observed"})
    assert result.failure_type == "unknown"
    assert result.source == "rule"


def test_hidden_feedback_never_reaches_assisted_classifier():
    model = ScriptedModel(replies=[AIMessage(content="unused")])
    classifier = FailureClassifier(model, budget=ExecutionBudget(1, 1))
    with pytest.raises(ValueError, match="隐藏"):
        classifier.classify({"scope": "final", "output": "secret"})
    assert model._index == 0


def test_aggregated_visible_evidence_is_used_without_invented_root_cause():
    result = classify_failure(
        {
            "error_message": "步骤缺少工具观察",
            "evidence": ["layer=visible_tests, passed=False", "AssertionError: assert 1 == 2"],
        }
    )
    assert result.failure_type == "assertion_failure"
    assert any("AssertionError" in item for item in result.evidence)


def test_assisted_classifier_rejects_wrong_budget_and_deduplicates_same_budget():
    model = ScriptedModel(
        replies=[AIMessage(content='{"failure_type":"unknown","evidence":["observed"]}')]
    )
    budget = ExecutionBudget(2, 2)
    with pytest.raises(ValueError, match="同一个"):
        FailureClassifier(
            model, budget=budget, callbacks=[BudgetCallback(ExecutionBudget(2, 2))]
        ).classify({"output": "observed"})
    result = FailureClassifier(
        model, budget=budget, callbacks=[BudgetCallback(budget), BudgetCallback(budget)]
    ).classify({"output": "observed"})
    assert result.source == "llm_hypothesis"
    assert budget.snapshot()["model_calls"] == 1


def test_nested_hidden_payload_is_rejected_before_model():
    model = ScriptedModel(replies=[AIMessage(content="unused")])
    with pytest.raises(ValueError, match="隐藏"):
        FailureClassifier(model, budget=ExecutionBudget(2, 2)).classify(
            {"output": "unknown", "history": [{"final_verification": {"output": "secret"}}]}
        )
    assert model._index == 0
