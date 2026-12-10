"""所有事件为工程夹具；不运行目标、不生成正式训练成绩。"""

import hashlib
import json

import pytest
from pydantic import ValidationError

from algorithms.contracts import TaskSpec
from training.contracts import DataError, PublicTask
from training.data import (
    DataManifest,
    Source,
    build_dataset,
    convert_events,
    read_episodes,
    write_dataset,
)


def task():
    return PublicTask(
        task_id="fixture",
        version="1",
        family="fixture-family",
        split="train",
        issue="修复公开bug",
        initial_sources_hash="a" * 64,
    )


def events(*, tool="read_source", args=None, output=None, status="passed"):
    args = {"path": "app.py"} if args is None else args
    data = [
        {"kind": "run_start", "task": "fixture", "execution_kind": "engineering_fixture"},
        {
            "kind": "model_end",
            "message": {
                "content": "<think>PRIVATE_REASONING_SENTINEL</think>",
                "additional_kwargs": {"reasoning_content": "PRIVATE_OTHER"},
                "tool_calls": [{"name": tool, "args": args, "id": "action-1", "type": "tool_call"}],
            },
        },
        {"kind": "tool_start", "call_id": "tool-run", "name": tool, "input": json.dumps(args)},
        {
            "kind": "tool_end",
            "call_id": "tool-run",
            "output": {
                "tool_call_id": "action-1",
                "content": json.dumps(output or {"content": "VALUE = 0"}),
            },
        },
        {"kind": "visible_verification", "exit_code": 0, "output": "2 passed"},
        {
            "kind": "final_verification",
            "output": "HIDDEN_JUDGE_SENTINEL",
            "final_tests": "SECRET_ORACLE",
        },
        {"kind": "run_end", "status": status},
    ]
    return [
        {**row, "run_id": "fixture-run", "seq": i, "schema_version": 1}
        for i, row in enumerate(data, 1)
    ]


def episode():
    return convert_events(events(), task(), "b" * 64, "engineering_fixture")


def test_visible_transition_excludes_model_text_and_hidden_oracle():
    e = episode()
    dump = e.model_dump_json()
    assert len(e.transitions) == 1 and e.transitions[0].test_evidence.total_tests == 2
    assert all(
        s not in dump
        for s in ["PRIVATE_REASONING", "PRIVATE_OTHER", "HIDDEN_JUDGE", "SECRET_ORACLE"]
    )
    assert "VALUE = 0" in dump


@pytest.mark.parametrize(
    "change",
    [
        "sequence",
        "run_id",
        "mismatch",
        "unknown_field",
        "hidden_result",
        "incomplete",
        "invalid_json_call",
    ],
)
def test_bad_or_leaking_events_are_rejected(change):
    raw = events()
    if change == "sequence":
        raw[1]["seq"] = 1
    elif change == "run_id":
        raw[1]["run_id"] = "other"
    elif change == "mismatch":
        raw[3]["output"]["tool_call_id"] = "wrong"
    elif change == "unknown_field":
        raw[3]["output"]["content"] = json.dumps({"not_authorized": "value"})
    elif change == "hidden_result":
        raw[3]["output"]["content"] = json.dumps({"content": "/judge/secret.py"})
    elif change == "incomplete":
        raw = [r for r in raw if r["kind"] != "tool_end"]
    elif change == "invalid_json_call":
        raw[1]["message"]["invalid_tool_calls"] = [{"name": "bad"}]
    with pytest.raises((DataError, ValidationError)):
        convert_events(raw, task(), "b" * 64, "engineering_fixture")


def test_fixture_origin_cannot_be_relabelled_real():
    with pytest.raises(DataError):
        convert_events(events(), task(), "b" * 64, "real_agent")


def test_invalid_tool_call_is_detected_without_execution():
    e = convert_events(
        events(
            tool="execute",
            args={"command": "no host execution"},
            output={"error": "denied"},
            status="failed",
        ),
        task(),
        "b" * 64,
        "engineering_fixture",
    )
    assert e.transitions[0].invalid_action


def source(tmp_path, *, split="train", family="fixture-family", name="trace.jsonl"):
    spec = TaskSpec(
        task_id="fixture",
        issue="修复公开bug",
        sources={"app.py": "VALUE=0"},
        visible_tests={"test_v.py": "# never run"},
        final_tests={"test_f.py": "# never run"},
    )
    (tmp_path / "task.json").write_text(spec.model_dump_json())
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in events()))
    return Source(
        trajectory=name,
        task_path="task.json",
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        family=family,
        split=split,
        origin="engineering_fixture",
        authorized=True,
        rights_reference="trusted unit fixture",
    )


def test_pipeline_deduplicates_filters_and_never_promotes_fixture(tmp_path):
    s = source(tmp_path)
    result = build_dataset(
        DataManifest(sources=[s, s]), tmp_path, allow_fixtures=True, selection="success"
    )
    assert result.quality["duplicate_episodes"] == 1 and len(result.episodes) == 1
    assert result.quality["trainable"] is False
    assert not build_dataset(
        DataManifest(sources=[s]), tmp_path, allow_fixtures=True, selection="failure"
    ).episodes
    out = tmp_path / "data"
    write_dataset(result, out)
    with pytest.raises(DataError):
        read_episodes(out / "train.jsonl", "train")
    with pytest.raises(DataError):
        write_dataset(result, out)


@pytest.mark.parametrize("case", ["hash", "traversal", "consent", "cross_split"])
def test_source_quality_and_split_boundaries(tmp_path, case):
    s = source(tmp_path)
    if case == "hash":
        s = s.model_copy(update={"sha256": "0" * 64})
    elif case == "traversal":
        s = s.model_copy(update={"trajectory": "../escape.jsonl"})
    elif case == "consent":
        with pytest.raises((ValidationError, DataError)):
            Source.model_validate({**s.model_dump(), "authorized": 1})
        return
    manifest = DataManifest(
        sources=[s, s.model_copy(update={"split": "test"})] if case == "cross_split" else [s]
    )
    with pytest.raises(DataError):
        build_dataset(manifest, tmp_path, allow_fixtures=True)


def test_known_holdout_cannot_be_copied_and_renamed_for_training(tmp_path):
    from evaluation.catalog import select_tasks
    from evaluation.task_loader import load_task

    original = load_task(select_tasks("test")[0].path)
    renamed = TaskSpec.model_validate({**original.model_dump(), "task_id": "fixture", "hashes": {}})
    (tmp_path / "task.json").write_text(renamed.model_dump_json())
    p = tmp_path / "trace.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in events()))
    s = Source(
        trajectory=p.name,
        task_path="task.json",
        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        family="new",
        split="train",
        origin="engineering_fixture",
        authorized=True,
        rights_reference="test",
    )
    with pytest.raises(DataError, match="重命名"):
        build_dataset(DataManifest(sources=[s]), tmp_path, allow_fixtures=True)


def test_environment_only_real_log_has_no_training_actions():
    raw = [
        {
            "kind": "run_start",
            "task": "fixture",
            "run_id": "real-env",
            "schema_version": 1,
            "seq": 1,
        },
        {
            "kind": "run_error",
            "error_type": "SandboxError",
            "run_id": "real-env",
            "schema_version": 1,
            "seq": 2,
        },
    ]
    e = convert_events(raw, task(), "0" * 64, "real_agent")
    assert e.status == "error" and not e.transitions


def test_export_hash_prevents_silent_dataset_edit(tmp_path):
    s = source(tmp_path)
    result = build_dataset(DataManifest(sources=[s]), tmp_path, allow_fixtures=True)
    out = tmp_path / "export"
    write_dataset(result, out)
    (out / "train.jsonl").write_text("")
    with pytest.raises(DataError, match="摘要"):
        read_episodes(out / "train.jsonl", "train")


@pytest.mark.parametrize("output", ["1 passed, 1 failed", "no tests ran", "1 failed"])
def test_success_filter_rejects_inconsistent_or_empty_visible_evidence(tmp_path, output):
    s = source(tmp_path)
    raw = events()
    raw[4]["output"] = output
    path = tmp_path / s.trajectory
    path.write_text("\n".join(json.dumps(r) for r in raw))
    s = s.model_copy(update={"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    manifest = DataManifest(sources=[s])
    successful = build_dataset(manifest, tmp_path, allow_fixtures=True, selection="success")
    failed = build_dataset(manifest, tmp_path, allow_fixtures=True, selection="failure")
    assert not successful.episodes and not successful.quality["trainable"]
    assert len(failed.episodes) == 1


@pytest.mark.parametrize(
    "output,trainable", [("2 passed", True), ("1 passed, 1 failed", False), ("no tests ran", False)]
)
def test_trainable_quality_uses_the_same_verified_success_rule(tmp_path, output, trainable):
    # 可信来源元数据也使用测试替身，仅验证质量门槛；不作为真实数据导出或训练。
    s = source(tmp_path)
    raw = events()
    raw[0].pop("execution_kind")
    raw[4]["output"] = output
    path = tmp_path / s.trajectory
    path.write_text("\n".join(json.dumps(r) for r in raw))
    s = s.model_copy(
        update={"origin": "real_agent", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    )
    result = build_dataset(DataManifest(sources=[s]), tmp_path)
    assert result.quality["trainable"] is trainable
