"""上下文选择只处理可见记忆，不再压缩完整会话，不请求额外模型。"""

import json
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from memory.context_selector import ContextBudgetExceeded, ContextSelector
from memory.episodic_memory import AttemptRecord


def episode(number, **changes):
    return AttemptRecord.model_validate(
        {
            "task_id": "pricing",
            "task_version": "1",
            "scope_hash": "scope",
            "attempt_id": number,
            "step_id": "repair",
            "record_id": f"record-{number}",
            "created_at": datetime(2026, 12, 9, tzinfo=UTC) + timedelta(seconds=number),
            "failure_type": "assertion_failure",
            "evidence": ["expected total 12"],
            "affected_files": ["tax.py"],
            "completed_steps": ["inspect"],
            **changes,
        }
    )


CRITICAL = {
    "critical_evidence": ["CURRENT: total 10 != 12"],
    "critical_files": ["tax.py"],
    "completed_steps": ["inspect"],
}


def test_recent_and_relevance_choose_different_histories():
    older = episode(1, proposed_fix="repair tax multiplier")
    newer = episode(
        2,
        failure_type="missing_dependency",
        affected_files=["unrelated.py"],
        proposed_fix="install unrelated import",
    )
    options = {"query": "tax multiplier", "failure_type": "assertion_failure", **CRITICAL}
    unlimited = ContextSelector(10000, counter=len)
    one_size = max(unlimited.select([entry], **options).after_tokens for entry in [older, newer])
    recent = ContextSelector(one_size, mode="recent", counter=len).select([older, newer], **options)
    relevant = ContextSelector(one_size, mode="relevance", counter=len).select(
        [older, newer], **options
    )
    assert [entry.record_id for entry in recent.selected_records] == ["record-2"]
    assert [entry.record_id for entry in relevant.selected_records] == ["record-1"]
    assert recent.dropped_records == relevant.dropped_records == 1
    assert recent.count_kind == relevant.count_kind == "estimated"


def test_critical_evidence_files_and_completed_steps_survive_selection():
    empty_size = ContextSelector(10000, counter=len).select([], **CRITICAL).after_tokens
    selection = ContextSelector(empty_size, counter=len).select(
        [episode(1, evidence=["old evidence" * 100])], **CRITICAL
    )
    parsed = json.loads(selection.text)
    assert parsed["critical"]["evidence"] == CRITICAL["critical_evidence"]
    assert parsed["critical"]["affected_files"] == ["tax.py"]
    assert parsed["critical"]["completed_steps"] == ["inspect"]
    assert parsed["episodes"] == []
    assert selection.after_tokens <= empty_size < selection.before_tokens


def test_insufficient_budget_does_not_silently_truncate_critical_evidence():
    with pytest.raises(ContextBudgetExceeded, match="关键"):
        ContextSelector(2).select([episode(1)], **CRITICAL)


def test_retained_episode_is_not_rewritten_as_summary():
    original = episode(1, root_cause="hypothesis: missing multiplier", evidence=["a.py:7 exact"])
    selection = ContextSelector(10000).select([original], **CRITICAL)
    assert json.loads(selection.text)["episodes"][0]["evidence"] == ["a.py:7 exact"]
    assert selection.selected_records[0].root_cause == original.root_cause
    assert selection.before_tokens == selection.after_tokens


def test_default_count_is_explicitly_estimated():
    result = ContextSelector(10000).select([episode(1)])
    assert result.count_kind == "estimated"
    assert result.before_tokens > 0 and result.after_tokens > 0


def test_actual_count_requires_explicit_counter():
    with pytest.raises(ValueError, match="计数器"):
        ContextSelector(100, count_kind="actual")
    # 注入确定性计数夹具仅校验计数契约，不声称是某供应商用量。
    result = ContextSelector(10000, counter=len, count_kind="actual").select([episode(1)])
    assert result.count_kind == "actual"
    assert result.after_tokens == len(result.text)


@pytest.mark.parametrize("counter", [lambda text: -1, lambda text: True, lambda text: 1.2])
def test_invalid_token_counter_fails_closed(counter):
    with pytest.raises(ValueError, match="非负整数"):
        ContextSelector(1000, counter=counter).select([episode(1)])


@pytest.mark.parametrize("mode,budget", [("unknown", 100), ("recent", 0)])
def test_invalid_selector_configuration_is_rejected(mode, budget):
    with pytest.raises(ValueError):
        ContextSelector(budget, mode=mode)


def test_direct_record_injection_cannot_bypass_source_boundary():
    bypass = AttemptRecord.model_construct(
        task_id="task",
        task_version="1",
        scope_hash="hash",
        attempt_id=1,
        step_id="repair",
        source="final_verification",
    )
    with pytest.raises(ValidationError):
        ContextSelector(10000).select([bypass])


def test_equal_rank_is_deterministic_and_conflicts_are_preserved():
    first = episode(1, proposed_fix="change plus")
    second = episode(1, record_id="other", proposed_fix="change minus")
    selector = ContextSelector(10000, mode="relevance")
    selection = selector.select([first, second], failure_type="assertion_failure")
    assert {entry.proposed_fix for entry in selection.selected_records} == {
        "change plus",
        "change minus",
    }
    assert selection.text == selector.select([first, second], failure_type="assertion_failure").text


def test_mixed_task_context_requires_explicit_experiment_flag():
    selector = ContextSelector(10000)
    records = [episode(1), episode(2, task_id="other-task")]
    with pytest.raises(ValueError, match="默认禁止"):
        selector.select(records)
    assert len(selector.select(records, cross_task_experiment=True).selected_records) == 2
    with pytest.raises(ValueError, match="布尔值"):
        selector.select(records, cross_task_experiment="false")
