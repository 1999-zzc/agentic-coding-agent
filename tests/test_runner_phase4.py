"""平台调度测试使用显式工程执行器，绝不冒充模型成绩。"""

import json
import threading
import time
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from configs.settings import Settings
from evaluation.contracts import EvaluationRecord, ExperimentConfig, Variant
from evaluation.runner import execute_job, prepare_plan, run_experiment
from sandbox.docker import SandboxError, evaluation_labels


def config(**changes):
    return ExperimentConfig.model_validate(
        {
            "experiment_id": "engineering",
            "tasks": ["evaluation/tasks/off_by_one"],
            "settings": Settings(model="test").model_dump(),
            "variants": [
                {"name": "A", "strategy": "react"},
                {"name": "B", "strategy": "plan_execute"},
            ],
            "repeats": 3,
            "workers": 2,
            **changes,
        }
    )


def record(job, cfg, output):
    return EvaluationRecord(
        key=job["key"],
        task_id=job["task"]["task_id"],
        task_version=job["task"]["version"],
        strategy=job["variant"].strategy,
        variant=job["variant"].name,
        repeat=job["repeat"],
        status="failed",
        elapsed_seconds=0.01,
        artifact_dir=str(output / "fixture"),
        metadata={"execution_kind": "test_fixture"},
    )


def test_preflight_no_model_and_missing_cost_is_missing():
    plan = prepare_plan(config())
    assert plan["forecast"]["job_count"] == 6
    assert plan["forecast"]["model_calls_limit"] == 72
    assert plan["forecast"]["cost_usd_scenario_estimate"] is None
    assert len(plan["fingerprint"]) == 64


def test_explicit_scenario_is_not_invoice_or_hard_cap():
    plan = prepare_plan(
        config(
            input_tokens_per_call_estimate=100,
            input_usd_per_million_estimate=1,
            output_usd_per_million_estimate=2,
        )
    )
    assert plan["forecast"]["cost_usd_scenario_estimate"] > 0
    assert plan["forecast"]["cost_is_hard_cap"] is False


@pytest.mark.parametrize(
    "changes",
    [
        {"workers": 0},
        {"repeats": 0},
        {"tasks": []},
        {"variants": [{"name": "A", "strategy": "react", "overrides": {"max_model_calls": 99}}]},
        {"settings": Settings(model="test", cross_task_memory=True).model_dump()},
    ],
)
def test_invalid_or_unfair_configuration(changes):
    with pytest.raises(ValidationError):
        config(**changes)


def test_paid_run_requires_matching_authorization_and_cost_forecast(tmp_path):
    cfg = config()
    with pytest.raises(PermissionError):
        run_experiment(cfg, tmp_path, authorization=None)
    with pytest.raises(PermissionError, match="费用|镜像"):
        run_experiment(cfg, tmp_path, authorization=prepare_plan(cfg)["fingerprint"])
    assert not (tmp_path / "results.jsonl").exists()


def test_completed_tasks_resume_without_reexecution_and_workers_are_bounded(tmp_path):
    calls = []
    active = 0
    peak = 0
    lock = threading.Lock()

    def executor(job, cfg, output):
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.01)
        calls.append(job["key"])
        with lock:
            active -= 1
        return record(job, cfg, output)

    first = run_experiment(config(), tmp_path, executor=executor, authorization="test_fixture")
    second = run_experiment(config(), tmp_path, executor=executor, authorization="test_fixture")
    assert len(first) == len(second) == len(calls) == 6
    assert len(set(calls)) == 6 and peak <= 2
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 6
    assert len(list((tmp_path / "records").glob("*.json"))) == 6


def test_interruption_after_one_task_can_resume_missing_tasks(tmp_path):
    original = record
    rows = run_experiment(config(), tmp_path, executor=original, authorization="test_fixture")
    removed = rows[0]
    (tmp_path / "records" / (removed.key + ".json")).unlink()
    (tmp_path / "results.jsonl").write_text(
        "".join(row.model_dump_json() + "\n" for row in rows[1:])
    )
    calls = []

    def executor(job, cfg, output):
        calls.append(job["key"])
        return record(job, cfg, output)

    resumed = run_experiment(config(), tmp_path, executor=executor, authorization="test_fixture")
    assert calls == [removed.key]
    assert len(resumed) == 6


def test_resume_rejects_drift_and_unknown_results(tmp_path):
    run_experiment(config(), tmp_path, executor=record, authorization="test_fixture")
    with pytest.raises(ValueError, match="变化"):
        run_experiment(config(repeats=2), tmp_path, executor=record, authorization="test_fixture")
    manifest = tmp_path / "records" / "bad.json"
    wrong = record(
        {
            "key": "bad",
            "task": {"task_id": "x", "version": "1"},
            "variant": Variant(name="A", strategy="react"),
            "repeat": 0,
        },
        config(),
        tmp_path,
    )
    manifest.write_text(wrong.model_dump_json())
    with pytest.raises(ValueError, match="不属于"):
        run_experiment(config(), tmp_path, executor=record, authorization="test_fixture")


def test_backend_exception_is_persisted_and_not_removed_from_denominator(tmp_path):
    def broken(*args):
        raise OSError("fixture failure")

    rows = run_experiment(config(), tmp_path, executor=broken, authorization="test_fixture")
    assert len(rows) == 6 and all(
        row.status == "environment_error" and not row.resolved for row in rows
    )
    assert all(not row.environment_valid for row in rows)
    assert all(row.elapsed_seconds is None for row in rows)


def test_worker_timeout_sends_termination_and_cleanup_is_always_attempted(tmp_path):
    import subprocess

    from evaluation import runner

    cfg = config(task_timeout_seconds=1)
    plan = prepare_plan(cfg)
    job = {"key": "a" * 64, "task": plan["tasks"][0], "variant": cfg.variants[0], "repeat": 0}

    class Process:
        pid = 123456
        returncode = -15

        def __init__(self):
            self.calls = 0

        def wait(self, timeout):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("fixture", timeout)
            return -15

    with (
        patch.object(runner.subprocess, "Popen", return_value=Process()),
        patch.object(runner.os, "killpg") as kill,
        patch.object(
            runner, "_cleanup_containers", side_effect=SandboxError("fixture cleanup")
        ) as cleanup,
    ):
        result = execute_job(job, cfg, tmp_path)
    assert result.status == "timeout"
    assert result.environment_valid and not result.resolved
    kill.assert_called_once()
    cleanup.assert_called_once_with(result.metadata["container_label"])
    assert result.metadata["container_label"] != job["key"]
    assert "任务墙钟期限到达" in result.error_message
    assert result.metadata["cleanup_error"] == "fixture cleanup"


def test_container_labels_are_scoped_and_validated(monkeypatch):
    monkeypatch.setenv("CODING_AGENT_EVAL_JOB_ID", "a" * 64)
    assert evaluation_labels() == ["--label", "org.agentic-coding-agent.eval-job=" + "a" * 64]
    monkeypatch.setenv("CODING_AGENT_EVAL_JOB_ID", "../../all")
    with pytest.raises(SandboxError):
        evaluation_labels()


def test_local_results_cannot_be_named_official_swebench():
    with pytest.raises(ValueError, match="SWE"):
        prepare_plan(config(benchmark="swebench"))


def test_resume_materializes_atomic_rows_after_last_index_update_was_interrupted(tmp_path):
    cfg = config()
    rows = run_experiment(cfg, tmp_path, executor=record, authorization="test_fixture")
    (tmp_path / "results.jsonl").write_text("")
    resumed = run_experiment(cfg, tmp_path, executor=record, authorization="test_fixture")
    assert len(resumed) == len(rows) == 6
    assert len((tmp_path / "results.jsonl").read_text().splitlines()) == 6


def test_declared_dev_split_cannot_run_holdout_tasks():
    from evaluation.catalog import select_tasks

    row = select_tasks("test")[0]
    with pytest.raises(ValueError, match="分区"):
        prepare_plan(config(tasks=[str(row.path)], split="dev"))


def test_real_trusted_worker_timeout_does_not_leave_client_process(tmp_path):
    import subprocess
    import sys

    from evaluation import runner

    cfg = config(task_timeout_seconds=1)
    task = prepare_plan(cfg)["tasks"][0]
    job = {"key": "b" * 64, "task": task, "variant": cfg.variants[0], "repeat": 0}
    original = subprocess.Popen
    children = []

    def trusted_sleeper(*args, **kwargs):
        child = original([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        children.append(child)
        return child

    with (
        patch.object(runner.subprocess, "Popen", side_effect=trusted_sleeper),
        patch.object(runner, "_cleanup_containers"),
    ):
        row = execute_job(job, cfg, tmp_path)
    assert row.status == "timeout"
    assert children[0].poll() is not None
    assert 1 <= row.elapsed_seconds < 5


def test_classification_ablation_changes_only_local_action_mapping(tmp_path):
    from langchain_core.messages import AIMessage
    from test_recovery_phase3 import context, edit, planned

    from agents.runtime import get_strategy

    ctx, trace, _ = context(
        tmp_path,
        "adaptive_replanning",
        settings_changes={"local_failure_rules_enabled": False},
        responses=[
            planned(),
            edit("bad"),
            AIMessage(content="done"),
            edit("good"),
            AIMessage(content="done"),
        ],
    )
    try:
        result = get_strategy("adaptive_replanning").run(ctx)
    finally:
        trace.close()
    assert result.status == "passed"
    assert any(row.get("rule_id") == "unknown_once" for row in result.observations)
    assert "reflection_start" not in trace.path.read_text()


def test_swe_metadata_uses_real_adapter_not_local_tasks(tmp_path):
    from evaluation.swebench_adapter import DATASET_REVISION

    row = {
        "instance_id": "example__repo-1",
        "repo": "example/repo",
        "base_commit": "a" * 40,
        "problem_statement": "fixture issue",
        "image": "fixture:swe",
        "patch": "GOLD_SECRET",
        "test_patch": "HIDDEN_TEST_SECRET",
    }
    dataset = tmp_path / "fixture.jsonl"
    dataset.write_text(json.dumps(row) + "\n")
    cfg = config(
        benchmark="swebench",
        split="external",
        tasks=[str(dataset)],
        swe_dataset_revision=DATASET_REVISION,
        swe_instance_ids=[row["instance_id"]],
        swe_repositories={"example/repo": "/fixture/repository"},
        swe_source_paths={row["instance_id"]: ["app.py"]},
        swe_visible_commands={row["instance_id"]: ["python", "-m", "pytest", "-q", "tests"]},
    )
    plan = prepare_plan(cfg)
    assert plan["tasks"][0]["base_commit"] == "a" * 40
    assert plan["tasks"][0]["task_id"] == "example__repo-1"
    assert "GOLD_SECRET" not in json.dumps(plan)
    assert "HIDDEN_TEST_SECRET" not in json.dumps(plan)


def test_swe_official_test_counts_and_actual_failed_run_cost_survive_normalization(tmp_path):
    from evaluation import runner

    cfg = config(benchmark="swebench")
    task = {
        "path": "/fixture/data",
        "task_id": "repo-1",
        "version": "v1",
        "task_hash": "h",
        "image": "fixture:image",
        "repo": "example/repo",
    }
    job = {"key": "c" * 64, "task": task, "variant": cfg.variants[0], "repeat": 0}

    def process(args, **kwargs):
        from pathlib import Path

        request = json.loads(Path(args[-2]).read_text())
        output = Path(request["output"])
        output.mkdir()
        (output / "result.json").write_text(
            json.dumps(
                {
                    "algorithm_result": {"status": "failed"},
                    "budget": {
                        "model_calls": 2,
                        "input_tokens": 10,
                        "output_tokens": 3,
                        "total_tokens": 13,
                    },
                    "official": {
                        "reports": {
                            "repo-1": {
                                "resolved": False,
                                "tests_status": {
                                    "FAIL_TO_PASS": {"success": ["fixed"], "failure": ["unfixed"]},
                                    "PASS_TO_PASS": {"success": ["regression_ok"], "failure": []},
                                },
                            }
                        }
                    },
                }
            )
        )
        (output / "trajectory.jsonl").write_text(
            "\n".join(
                json.dumps(event)
                for event in [
                    {"kind": "initial_verification", "exit_code": 1},
                    {"kind": "visible_verification", "exit_code": 1},
                    {"kind": "algorithm_phase", "phase": "replanning"},
                    {"kind": "reflection_start"},
                ]
            )
        )
        from unittest.mock import Mock

        child = Mock(returncode=0)
        child.wait.return_value = 0
        return child

    with (
        patch.object(runner.subprocess, "Popen", side_effect=process),
        patch.object(runner, "_cleanup_containers"),
    ):
        row = execute_job(job, cfg, tmp_path)
    assert not row.resolved and row.status == "failed"
    assert (row.passed_tests, row.total_tests) == (2, 3)
    assert row.total_tokens == 13 and row.model_calls == 2
    assert row.cost_usd is None
    assert row.replanning_count == row.reflection_count == 1
    assert row.recovery_eligible and row.recovered is False


def test_swe_worker_passes_frozen_digest_without_mutating_instance(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from evaluation import swebench_adapter, worker

    selected = SimpleNamespace(image="original:tag")
    output = tmp_path / "output"
    request = tmp_path / "job.json"
    digest = "sha256:" + "b" * 64
    request.write_text(
        json.dumps(
            {
                "benchmark": "swebench",
                "task_path": "data.jsonl",
                "instance_id": "repo-1",
                "repo": "example/repo",
                "image_digest": digest,
                "output": str(output),
                "settings": Settings(model="test").model_dump(),
                "swe": {
                    "swe_dataset_revision": "a" * 40,
                    "swe_repositories": {"example/repo": "/repo"},
                    "swe_source_paths": {"repo-1": ["app.py"]},
                    "swe_visible_commands": {"repo-1": ["python", "-m", "pytest", "-q", "tests"]},
                    "swe_official_checkout": "/official",
                    "swe_task_repo": None,
                    "swe_image_audit_path": "/audit.json",
                },
            }
        )
    )
    monkeypatch.setattr(worker.sys, "argv", ["worker", str(request), "d" * 64])
    # Restore process environment and signal handler through scoped patches.
    with (
        patch.dict(worker.os.environ),
        patch.object(worker.signal, "signal"),
        patch.object(swebench_adapter, "load_instances", return_value=[selected]),
        patch.object(swebench_adapter, "run_repair") as repair,
    ):
        worker.main()
    assert selected.image == "original:tag"
    assert repair.call_args.kwargs["expected_image_digest"] == digest
    assert repair.call_args.kwargs["paid_authorized"] is True
