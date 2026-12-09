"""独立反思的证据、格式、范围、费用与共享预算边界。"""

import json

import pytest
from langchain_core.messages import AIMessage
from test_agent import ScriptedModel

from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.contracts import TaskSpec
from algorithms.react import BudgetExceeded
from algorithms.reflection import ReflectionEngine, ReflectionError, ReflectionLimitError


def task():
    return TaskSpec(
        task_id="reflection",
        issue="修复边界",
        sources={"app.py": "x = 1\n"},
        visible_tests={"test_visible.py": "# visible\n"},
        final_tests={"test_hidden.py": "# NEVER_SEND_FINAL_CRITERION\n"},
    )


def response(**changes):
    data = {
        "root_cause": "边界可能遗漏",
        "supporting_evidence": ["assert 1 == 2"],
        "previous_attempts": ["try1"],
        "proposed_fix": "检查边界并重跑可见测试",
        "affected_files": ["app.py"],
        "suggested_action": "LOCAL_REPAIR",
        **changes,
    }
    return AIMessage(content=json.dumps(data))


def invoke(engine, **changes):
    arguments = {
        "task": task(),
        "feedback": {
            "scope": "visible",
            "evidence": ["assert 1 == 2"],
            "failure_type": "assertion_failure",
        },
        "plan": [],
        "previous_attempts": [{"attempt_id": "try1", "outcome": "failed"}],
        **changes,
    }
    return engine.reflect(**arguments)


def test_structured_reflection_is_separate_budgeted_request_and_hypothesis():
    budget = ExecutionBudget(3, 5)
    events = []
    engine = ReflectionEngine(
        ScriptedModel(replies=[response()]),
        budget,
        [],
        record=lambda kind, **data: events.append((kind, data)),
    )
    result = invoke(engine)
    assert result.root_cause.startswith("假设：")
    assert result.supporting_evidence == ["assert 1 == 2"]
    assert result.affected_files == ["app.py"]
    assert budget.snapshot()["model_calls"] == 1
    assert budget.snapshot()["total_tokens"] is None  # 脚本消息未提供用量。
    assert [event[0] for event in events] == ["reflection_start", "reflection_end"]


@pytest.mark.parametrize(
    "change",
    [
        {"supporting_evidence": ["invented failure"]},
        {"affected_files": ["/etc/passwd"]},
        {"previous_attempts": ["invented-attempt"]},
        {"suggested_action": "RUN_ARBITRARY_SHELL"},
        {"proposed_fix": " "},
        {"supporting_evidence": []},
    ],
)
def test_unfounded_or_unauthorized_reflection_is_rejected(change):
    engine = ReflectionEngine(
        ScriptedModel(replies=[response(**change)]), ExecutionBudget(5, 5), []
    )
    with pytest.raises(ReflectionError):
        invoke(engine)
    assert engine.calls == 1
    assert engine.budget.snapshot()["model_calls"] == 1


@pytest.mark.parametrize(
    "reply",
    [
        AIMessage(content="not json"),
        AIMessage(content="[]"),
        AIMessage(content="", tool_calls=[{"name": "execute", "id": "x", "args": {}}]),
    ],
)
def test_bad_format_and_tool_calls_are_not_silently_repaired(reply):
    engine = ReflectionEngine(ScriptedModel(replies=[reply]), ExecutionBudget(5, 5), [])
    with pytest.raises(ReflectionError):
        invoke(engine)
    assert engine.calls == 1
    assert engine.budget.snapshot()["model_calls"] == 1


def test_failed_reflection_still_counts_toward_limit():
    engine = ReflectionEngine(
        ScriptedModel(replies=[AIMessage(content="not JSON")]),
        ExecutionBudget(5, 5),
        [],
        max_reflections=1,
    )
    with pytest.raises(ReflectionError):
        invoke(engine)
    with pytest.raises(ReflectionLimitError):
        invoke(engine)
    assert engine.budget.snapshot()["model_calls"] == 1


def test_no_reflection_when_disabled_or_budget_exhausted():
    budget = ExecutionBudget(1, 5)
    engine = ReflectionEngine(ScriptedModel(replies=[response()]), budget, [], max_reflections=0)
    with pytest.raises(ReflectionLimitError):
        invoke(engine)
    assert budget.snapshot()["model_calls"] == 0
    budget.consume_model()
    enabled = ReflectionEngine(ScriptedModel(replies=[response()]), budget, [])
    with pytest.raises(BudgetExceeded):
        invoke(enabled)
    assert budget.snapshot()["model_calls"] == 1


def test_recreating_reflector_never_resets_global_budget():
    budget = ExecutionBudget(1, 5)
    model = ScriptedModel(replies=[response()])
    invoke(ReflectionEngine(model, budget, []))
    with pytest.raises(BudgetExceeded):
        invoke(ReflectionEngine(model, budget, []))
    assert model._index == 1


@pytest.mark.parametrize(
    "feedback",
    [
        {"scope": "final", "evidence": ["assert 1 == 2"]},
        {"scope": "visible", "evidence": ["assert 1 == 2"], "final_tests": "secret"},
        {"evidence": []},
        {"evidence": [None]},
    ],
)
def test_hidden_or_missing_evidence_rejected_before_call(feedback):
    model = ScriptedModel(replies=[response()])
    engine = ReflectionEngine(model, ExecutionBudget(5, 5), [])
    with pytest.raises(ReflectionError):
        invoke(engine, feedback=feedback)
    assert engine.calls == 0
    assert model._index == 0


def test_hidden_history_is_rejected_before_call():
    model = ScriptedModel(replies=[response()])
    engine = ReflectionEngine(model, ExecutionBudget(5, 5), [])
    with pytest.raises(ReflectionError):
        invoke(engine, previous_attempts=[{"final_verification": "hidden"}])
    assert model._index == 0


def test_reflection_model_never_receives_task_final_tests():
    class CapturingModel(ScriptedModel):
        def _generate(self, messages, *args, **kwargs):
            assert "NEVER_SEND_FINAL_CRITERION" not in str(messages)
            return super()._generate(messages, *args, **kwargs)

    invoke(ReflectionEngine(CapturingModel(replies=[response()]), ExecutionBudget(5, 5), []))


def test_duplicate_callback_does_not_double_count_but_other_budget_rejected():
    budget = ExecutionBudget(2, 5)
    engine = ReflectionEngine(
        ScriptedModel(replies=[response()]),
        budget,
        [BudgetCallback(budget), BudgetCallback(budget)],
    )
    invoke(engine)
    assert budget.snapshot()["model_calls"] == 1
    with pytest.raises(ValueError, match="相同"):
        ReflectionEngine(
            ScriptedModel(replies=[response()]), budget, [BudgetCallback(ExecutionBudget(2, 5))]
        )


def test_nested_hidden_feedback_cannot_be_smuggled_into_history():
    model = ScriptedModel(replies=[response()])
    engine = ReflectionEngine(model, ExecutionBudget(5, 5), [])
    with pytest.raises(ReflectionError):
        invoke(
            engine,
            previous_attempts=[
                {"attempt_id": "try1", "nested": {"scope": "final", "evidence": ["do not expose"]}}
            ],
        )
    assert model._index == 0
