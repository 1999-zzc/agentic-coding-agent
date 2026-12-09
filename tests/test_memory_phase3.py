"""记忆边界与持久化测试；不执行目标代码或请求外部模型。"""

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from memory.episodic_memory import AttemptRecord, EpisodicMemory
from memory.trajectory import Trajectory


def record(**changes):
    return AttemptRecord.model_validate(
        {
            "task_id": "pricing",
            "task_version": "1",
            "scope_hash": "hash-a",
            "attempt_id": 1,
            "step_id": "repair",
            "failure_type": "assertion_failure",
            "failure_signature": "assert-line-4",
            "evidence": ["test_total failed: expected 12"],
            "affected_files": ["pricing.py"],
            "completed_steps": ["inspect"],
            **changes,
        }
    )


def test_duplicate_experience_keeps_all_attempts_and_reload(tmp_path: Path):
    path = tmp_path / "memory.jsonl"
    memory = EpisodicMemory(path)
    first = memory.add(record())
    second = memory.add(record(attempt_id=2))
    assert second.record_id == first.record_id
    assert second.occurrences == 2
    assert len(memory.attempts("pricing", "1", "hash-a")) == 2
    assert memory.signature_count("pricing", "1", "hash-a", "assert-line-4") == 2
    assert path.stat().st_mode & 0o777 == 0o600
    reloaded = EpisodicMemory(path)
    selected = reloaded.retrieve("pricing", "1", "hash-a")
    assert len(selected) == 1 and selected[0].occurrences == 2
    assert len(path.read_text().splitlines()) == 2


def test_conflicting_fixes_or_results_are_preserved():
    memory = EpisodicMemory()
    memory.add(record(proposed_fix="multiply tax"))
    memory.add(record(attempt_id=2, proposed_fix="add tax"))
    memory.add(record(attempt_id=3, proposed_fix="multiply tax", passed=True))
    records = memory.records("pricing", "1", "hash-a")
    assert len(records) == 3
    assert {entry.proposed_fix for entry in records} == {"multiply tax", "add tax"}
    assert {entry.passed for entry in records} == {True, False}


@pytest.mark.parametrize(
    "changes",
    [
        {"task_id": "different"},
        {"task_version": "2"},
        {"scope_hash": "hash-b"},
    ],
)
def test_default_isolation_uses_task_version_and_source_scope(changes):
    memory = EpisodicMemory()
    memory.add(record())
    memory.add(record(**changes))
    assert len(memory.retrieve("pricing", "1", "hash-a")) == 1
    assert len(memory.retrieve("pricing", "1", "hash-a", cross_task_experiment=True)) == 2


@pytest.mark.parametrize(
    "changes",
    [
        {"source": "final_verification"},
        {"source": "reference_answer"},
        {"final_tests": {"secret.py": "answer"}},
        {"standard_answer": "answer"},
        {"affected_files": ["judge/test_final.py"]},
        {"affected_files": ["../secret.py"]},
        {"created_at": datetime(2026, 12, 9)},
        {"task_id": "  "},
    ],
)
def test_hidden_sources_or_unsafe_records_are_rejected(changes):
    with pytest.raises(ValidationError):
        record(**changes)


def test_memory_revalidates_constructed_or_mutated_records():
    memory = EpisodicMemory()
    bypass = AttemptRecord.model_construct(
        task_id="pricing",
        task_version="1",
        scope_hash="hash-a",
        attempt_id=1,
        step_id="repair",
        source="final_verification",
    )
    with pytest.raises(ValidationError):
        memory.add(bypass)
    original = record()
    original.affected_files.append("oracle/answer.py")
    with pytest.raises(ValidationError):
        memory.add(original)


def test_returned_records_cannot_modify_stored_lists():
    memory = EpisodicMemory()
    entry = record()
    returned = memory.add(entry)
    returned.evidence.append("untrusted later edit")
    entry.evidence.append("external alias edit")
    stored = memory.retrieve("pricing", "1", "hash-a")[0]
    assert stored.evidence == ["test_total failed: expected 12"]


def test_invalid_json_and_symlink_are_explicit_errors(tmp_path: Path):
    path = tmp_path / "broken.jsonl"
    path.write_text("not-json")
    with pytest.raises(ValueError, match="第1行"):
        EpisodicMemory(path)
    link = tmp_path / "link.jsonl"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="符号链接"):
        EpisodicMemory(link)


def test_concurrent_attempts_are_not_lost(tmp_path: Path):
    memory = EpisodicMemory(tmp_path / "parallel.jsonl")
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda number: memory.add(record(attempt_id=number)), range(1, 17)))
    assert len(memory.attempts("pricing", "1", "hash-a")) == 16
    assert memory.retrieve("pricing", "1", "hash-a")[0].occurrences == 16
    assert EpisodicMemory(memory.path).retrieve("pricing", "1", "hash-a")[0].occurrences == 16


def test_algorithm_phase_cost_preserves_missing_metrics(tmp_path: Path):
    trace = Trajectory(tmp_path / "trace.jsonl")
    trace.record_phase(
        "reflection",
        {"model_calls": 2, "tool_calls": 3, "total_tokens": None, "elapsed_seconds": 1.0},
        {"model_calls": 3, "tool_calls": 3, "total_tokens": None, "elapsed_seconds": 2.5},
    )
    trace.close()
    event = json.loads(trace.path.read_text())
    assert event["phase"] == "reflection"
    assert event["cost"] == {
        "model_calls": 1,
        "tool_calls": 0,
        "total_tokens": None,
        "elapsed_seconds": 1.5,
    }


def test_algorithm_phase_cost_with_shared_model_callback(tmp_path: Path):
    # 用量为脚本模型夹具，不作为真实供应商性能数据。
    from langchain_core.messages import AIMessage
    from test_agent import ScriptedModel

    from algorithms.budget import BudgetCallback, ExecutionBudget

    budget = ExecutionBudget(2, 2)
    model = ScriptedModel(
        replies=[
            AIMessage(
                content="fixture",
                usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
            )
        ]
    )
    trace = Trajectory(tmp_path / "cost.jsonl")
    before = budget.snapshot()
    model.invoke("反思夹具", config={"callbacks": [trace, BudgetCallback(budget)]})
    trace.record_phase("reflection", before, budget.snapshot())
    trace.close()
    event = json.loads(trace.path.read_text().splitlines()[-1])
    assert event["cost"]["model_calls"] == 1
    assert event["cost"]["total_tokens"] == 12


def test_cross_task_flag_cannot_be_enabled_by_truthy_strings():
    memory = EpisodicMemory()
    memory.add(record(task_id="other-task"))
    with pytest.raises(ValueError, match="布尔值"):
        memory.retrieve("pricing", "1", "hash-a", cross_task_experiment="false")
