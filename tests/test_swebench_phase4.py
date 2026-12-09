"""官方格式与安全边界的工程测试，不是SWE-bench任务成绩。"""

import json
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from configs.settings import Settings
from evaluation import swebench_adapter as adapter

PATCH = """diff --git a/app.py b/app.py
--- a/app.py
+++ b/app.py
@@ -1 +1 @@
-x = 1
+x = 2
"""


def row(index=1):
    return {
        "instance_id": f"example__repo-{index}",
        "repo": "example/repo",
        "base_commit": "a" * 40,
        "problem_statement": "Example issue",
        "image": "example/instance:1",
        "version": "1",
        "patch": "GOLD_SENTINEL",
        "test_patch": "HIDDEN_SENTINEL",
        "eval_script": "HIDDEN_EVAL_SCRIPT",
        "FAIL_TO_PASS": ["HIDDEN_ID"],
        "PASS_TO_PASS": [],
    }


def instance(index=1):
    return adapter.SWEInstance.from_row(row(index), adapter.DATASET_REVISION)


def test_instance_public_view_never_serializes_private_material():
    selected = instance()
    text = json.dumps(selected.public()) + selected.model_dump_json() + repr(selected)
    for marker in ["GOLD_SENTINEL", "HIDDEN_SENTINEL", "HIDDEN_EVAL_SCRIPT", "HIDDEN_ID"]:
        assert marker not in text
    assert selected.official_data["test_patch"] == "HIDDEN_SENTINEL"


def test_load_local_real_shape_and_fixed_subset(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(json.dumps(row(i)) for i in range(25)))
    selected = adapter.load_instances(path, adapter.DATASET_REVISION, ["example__repo-3"])
    assert [value.instance_id for value in selected] == ["example__repo-3"]
    all_instances = adapter.load_instances(path, adapter.DATASET_REVISION)
    frozen = adapter.freeze_subsets(all_instances, tmp_path / "subset.json")
    assert len(frozen["debug"]) == 5 and len(frozen["formal"]) == 20
    assert not set(frozen["debug"]) & set(frozen["formal"])
    assert "GOLD_SENTINEL" not in (tmp_path / "subset.json").read_text()
    assert frozen == adapter.freeze_subsets(list(reversed(all_instances)), tmp_path / "same.json")


@pytest.mark.parametrize(
    "change", [{"base_commit": "main"}, {"repo": "../../bad"}, {"instance_id": "--gold"}]
)
def test_invalid_core_instance_fields(change):
    with pytest.raises(ValidationError):
        adapter.SWEInstance.from_row(row() | change, adapter.DATASET_REVISION)


def test_missing_duplicate_and_unpinned_data_fail(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text(json.dumps(row()))
    with pytest.raises(adapter.SWEAdapterError, match="版本"):
        adapter.load_instances(path, "main")
    with pytest.raises(adapter.SWEAdapterError, match="缺失|不在"):
        adapter.load_instances(path, adapter.DATASET_REVISION, ["missing"])
    path.write_text(json.dumps(row()) + "\n" + json.dumps(row()))
    with pytest.raises(adapter.SWEAdapterError, match="重复"):
        adapter.load_instances(path, adapter.DATASET_REVISION)


def test_prediction_matches_official_schema_and_git_parse(tmp_path):
    path = tmp_path / "predictions.jsonl"
    adapter.write_prediction(
        path, instance_id="example__repo-1", model_name="test:model", patch=PATCH
    )
    data = json.loads(path.read_text())
    assert set(data) == {"instance_id", "model_name_or_path", "model_patch"}
    assert data["model_patch"] == PATCH


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "not a patch\n",
        "diff --git a/../bad b/../bad\n@@ -1 +1 @@\n-a\n+b\n",
        "diff --git a/.git/config b/.git/config\n@@ -1 +1 @@\n-a\n+b\n",
        "diff --git /wrong /wrong\n@@ -1 +1 @@\n-a\n+b\n",
        "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n-bad",
    ],
)
def test_reject_invalid_git_patch(bad):
    with pytest.raises(adapter.SWEAdapterError):
        adapter.validate_patch(bad)


def test_official_command_fixed_semantics_and_no_gold_cloud(tmp_path):
    argv = adapter.official_command(
        official_checkout=tmp_path / "official",
        dataset_path=tmp_path / "dataset.jsonl",
        predictions_path=tmp_path / "predictions.jsonl",
        run_id="run-fixed",
        instance_ids=["example__repo-1"],
        task_repo=tmp_path / "tasks",
    )
    assert "eval" in argv and "-i" in argv and "--task-repo" in argv
    assert "--gold" not in argv and "--modal" not in argv and "infer" not in argv
    assert argv[argv.index("-j") + 1] == "1"
    assert "swebench.cli.cli import main" in argv[2]


def test_preflight_reports_missing_environment_and_security_conflict(tmp_path):
    with (
        patch.object(adapter.shutil, "which", return_value=None),
        patch.object(adapter.importlib.util, "find_spec", return_value=None),
    ):
        value = adapter.preflight()
    assert not value["ready"]
    assert any("Docker" in item for item in value["blockers"])
    assert any("SYS_ADMIN" in item for item in value["blockers"])
    assert any("隐藏材料" in item for item in value["blockers"])


def test_preflight_rejects_dirty_official_source(tmp_path):
    outputs = [(0, "25.0"), (0, adapter.OFFICIAL_COMMIT), (1, ""), (0, " M swebench/cli/cli.py")]
    with (
        patch.object(adapter.shutil, "which", return_value="docker"),
        patch.object(adapter, "bounded_run", side_effect=outputs),
        patch.object(adapter.importlib.util, "find_spec", return_value=object()),
    ):
        value = adapter.preflight(tmp_path)
    assert not value["ready"] and any("未提交" in item for item in value["blockers"])


def test_dry_grading_does_not_launch_official_or_fabricate_result(tmp_path):
    predictions = tmp_path / "p.jsonl"
    predictions.write_text(json.dumps({"instance_id": "x", "model_patch": PATCH}))
    dataset = tmp_path / "d.jsonl"
    dataset.write_text(json.dumps(row()))
    args = dict(
        official_checkout=tmp_path,
        dataset_path=dataset,
        predictions_path=predictions,
        output=tmp_path / "out",
        instance_ids=["example__repo-1"],
    )
    with patch.object(adapter.subprocess, "Popen") as start:
        first = adapter.run_official(**args)
        second = adapter.run_official(**args)
    assert not first["executed"] and "reports" not in first
    assert first["run_id"] != second["run_id"]
    start.assert_not_called()


@pytest.mark.parametrize(
    "path", ["tests/test_a.py", "pkg/tests/test_a.py", "pkg/test_a.py", "conftest.py", "../a.py"]
)
def test_workspace_never_authorizes_test_or_unsafe_source(path, tmp_path):
    with pytest.raises((adapter.SWEAdapterError, ValueError)):
        adapter.SWEWorkspace(
            Settings(model="test"),
            instance(),
            repository=tmp_path,
            source_paths=[path],
            visible_command=["python", "-m", "pytest", "-q", "tests/test_a.py"],
        )


def test_workspace_missing_docker_never_runs_target_on_host(tmp_path):
    with patch("sandbox.docker.shutil.which", return_value=None):
        workspace = adapter.SWEWorkspace(
            Settings(model="test"),
            instance(),
            repository=tmp_path,
            source_paths=["pkg/app.py"],
            visible_command=["python", "-m", "pytest", "-q", "tests/test_a.py"],
        )
        with pytest.raises(adapter.SWEAdapterError, match="无Docker"):
            with workspace:
                pytest.fail("不能进入")


def test_workspace_preserves_isolation_flags_and_masks_testbed(tmp_path):
    workspace = adapter.SWEWorkspace(
        Settings(model="test"),
        instance(),
        repository=tmp_path,
        source_paths=["app.py"],
        visible_command=["python", "-m", "pytest", "-q", "tests/test_a.py"],
    )
    with patch.object(adapter.DockerSandbox, "_run", return_value=(0, "")) as run:
        workspace._run(["run", "--workdir=/workspace", "--cap-drop=ALL", workspace.settings.image])
    argv = run.call_args.args[0]
    assert "--workdir=/testbed" in argv
    assert "--cap-drop=ALL" in argv
    assert any("/testbed:rw,noexec,nosuid" in value for value in argv)
    assert 'Path("/testbed")' in workspace.helper


def test_paid_generation_is_never_implicitly_authorized(tmp_path):
    with pytest.raises(adapter.SWEAdapterError, match="费用授权"):
        adapter.run_repair(
            instance(),
            Settings(model="test"),
            repository=tmp_path,
            source_paths=["app.py"],
            visible_command=["python", "-m", "pytest", "-q", "tests/test_a.py"],
            dataset_path=tmp_path / "d.jsonl",
            official_checkout=tmp_path / "official",
            output=tmp_path / "out",
        )


def test_safe_final_preflight_does_not_require_sys_admin(tmp_path):
    with (
        patch.object(adapter.shutil, "which", return_value=None),
        patch.object(adapter.importlib.util, "find_spec", return_value=None),
    ):
        state = adapter.preflight(safe_final_only=True)
    assert not state["ready"]
    assert not any("SYS_ADMIN" in item for item in state["blockers"])


def test_safe_grading_missing_environment_fails_before_container(tmp_path):
    with (
        patch.object(
            adapter, "preflight", return_value={"ready": False, "blockers": ["no Docker"]}
        ),
        patch.object(adapter, "SWEWorkspace") as workspace,
    ):
        with pytest.raises(adapter.SWEAdapterError, match="no Docker"):
            adapter.safe_official_grade(
                instance(),
                Settings(model="test"),
                repository=tmp_path,
                source_paths=["app.py"],
                visible_command=["python", "-m", "pytest", "-q", "tests"],
                patch=PATCH,
                model_name="test",
                official_checkout=tmp_path,
                output=tmp_path / "out",
            )
    workspace.assert_not_called()


def test_safe_grading_rejects_patch_outside_allowlist(tmp_path):
    with patch.object(adapter, "preflight", return_value={"ready": True, "blockers": []}):
        with pytest.raises(adapter.SWEAdapterError, match="范围"):
            adapter.safe_official_grade(
                instance(),
                Settings(model="test"),
                repository=tmp_path,
                source_paths=["other.py"],
                visible_command=["python", "-m", "pytest", "-q", "tests"],
                patch=PATCH,
                model_name="test",
                official_checkout=tmp_path,
                output=tmp_path / "out",
            )


@pytest.mark.parametrize("resolved,exit_code", [(False, 0), (True, 1)])
def test_safe_grade_uses_official_parser_not_process_exit(tmp_path, resolved, exit_code):
    # 工程替身只验证接口，不能作为真实任务成绩。
    class Workspace:
        name = "mock-final-container"
        metadata = {"base_commit": "a" * 40}
        cleanup_errors = []
        active = True
        calls = []

        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.active = False

        def _run(self, args, payload=None):
            self.calls.append((args, payload))
            if "/bin/bash" in args:
                return exit_code, "mock test output"
            return 0, ""

    def helper(checkout, mode, data, prediction, log, destination):
        assert "HIDDEN_SENTINEL" in data.read_text()
        if mode == "script":
            destination.write_text("mock final-only eval script")
        else:
            assert log.read_text() == "mock test output"
            destination.write_text(json.dumps({instance().instance_id: {"resolved": resolved}}))

    with (
        patch.object(adapter, "preflight", return_value={"ready": True}),
        patch.object(adapter, "SWEWorkspace", Workspace),
        patch.object(adapter, "_official_helper", side_effect=helper),
    ):
        result = adapter.safe_official_grade(
            instance(),
            Settings(model="test"),
            repository=tmp_path,
            source_paths=["app.py"],
            visible_command=["python", "-m", "pytest", "-q", "tests"],
            patch=PATCH,
            model_name="test",
            official_checkout=tmp_path,
            output=tmp_path / "out",
        )
    assert result["reports"][instance().instance_id]["resolved"] is resolved
    assert result["process_exit_code"] == exit_code
    assert result["resource_cleanup_verified"]
    assert not result["hidden_feedback_returned_to_model"]
    assert any("--check" in args for args, _ in Workspace.calls)
    assert all(
        "--privileged" not in args and "SYS_ADMIN" not in args for args, _ in Workspace.calls
    )


def test_generation_stays_blocked_until_real_image_audit(tmp_path):
    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(row()))
    with (
        patch.object(adapter, "preflight", return_value={"ready": True, "blockers": []}),
        patch.object(adapter, "SWEWorkspace") as workspace,
    ):
        with pytest.raises(adapter.SWEAdapterError, match="隐藏材料"):
            adapter.run_repair(
                instance(),
                Settings(model="test"),
                repository=tmp_path,
                source_paths=["app.py"],
                visible_command=["python", "-m", "pytest", "-q", "tests"],
                dataset_path=data,
                official_checkout=tmp_path,
                output=tmp_path / "out",
                paid_authorized=True,
            )
    workspace.assert_not_called()


def audit_receipt():
    return {
        "schema_version": 1,
        "images": [
            {
                "image_digest": "sha256:" + "b" * 64,
                "official_commit": adapter.OFFICIAL_COMMIT,
                "recipe_commit": "c" * 40,
                "instance_ids": [instance().instance_id],
                "hidden_materials_absent": True,
                "provenance": "fixture review only",
                "auditor": "test fixture",
                "checked_at": "2026-12-09T12:00:00+08:00",
            }
        ],
    }


def test_valid_human_attestation_is_recorded_as_declaration(tmp_path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit_receipt()))
    result = adapter.validate_image_audit(path, instance(), "sha256:" + "b" * 64)
    assert result["type"] == "human_attestation_not_automatic_proof"
    assert len(result["manifest_sha256"]) == 64


@pytest.mark.parametrize(
    "changed",
    [
        {"hidden_materials_absent": False},
        {"official_commit": "d" * 40},
        {"recipe_commit": "main"},
        {"instance_ids": ["another"]},
        {"checked_at": "2026-12-09"},
        {"provenance": ""},
        {"auditor": ""},
    ],
)
def test_invalid_image_attestation_is_rejected(tmp_path, changed):
    value = audit_receipt()
    value["images"][0].update(changed)
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(value))
    with pytest.raises(adapter.SWEAdapterError, match="审计"):
        adapter.validate_image_audit(path, instance(), "sha256:" + "b" * 64)


def test_image_attestation_must_match_actual_digest(tmp_path):
    path = tmp_path / "audit.json"
    path.write_text(json.dumps(audit_receipt()))
    with pytest.raises(adapter.SWEAdapterError, match="审计"):
        adapter.validate_image_audit(path, instance(), "sha256:" + "d" * 64)


def test_base_pack_preserves_actual_commit_without_future_fix(tmp_path):
    # 只运行可信Git文本操作；不在宿主执行、导入或测试目标代码。
    repository, clean = tmp_path / "source", tmp_path / "clean"
    repository.mkdir()
    clean.mkdir()

    def git(directory, *args):
        code, output = adapter.bounded_run(
            ["git", "-c", "core.hooksPath=/dev/null", "-C", str(directory), *args], 10
        )
        assert code == 0, output
        return output.strip()

    git(repository, "init")
    (repository / "app.py").write_text("x = 1\n")
    git(repository, "add", "app.py")
    git(
        repository,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-m",
        "base",
    )
    base = git(repository, "rev-parse", "HEAD")
    (repository / "app.py").write_text("x = 2\n")
    git(repository, "add", "app.py")
    git(
        repository,
        "-c",
        "user.name=test",
        "-c",
        "user.email=test@localhost",
        "commit",
        "-m",
        "future fix",
    )
    future = git(repository, "rev-parse", "HEAD")
    destination = tmp_path / "base.pack"
    adapter.write_base_pack(repository, base, destination)
    git(clean, "init")
    import subprocess

    with destination.open("rb") as pack:
        result = subprocess.run(
            ["git", "-C", str(clean), "index-pack", "--stdin"],
            stdin=pack,
            capture_output=True,
            timeout=10,
        )
    assert result.returncode == 0
    assert git(clean, "cat-file", "-p", base)
    code, _ = adapter.bounded_run(["git", "-C", str(clean), "cat-file", "-e", future], 10)
    assert code != 0
    git(clean, "reset", "--hard", base)
    assert (clean / "app.py").read_text() == "x = 1\n"


@pytest.mark.parametrize("budget_failure", [False, True])
def test_failed_repair_preserves_actual_budget_and_original_failure(tmp_path, budget_failure):
    from algorithms.budget import ExecutionBudget
    from algorithms.react import BudgetExceeded

    data = tmp_path / "d.jsonl"
    data.write_text(json.dumps(row()))
    budget = ExecutionBudget(2, 4)
    budget.consume_model()
    budget.record_usage({"input_tokens": 5, "output_tokens": 2, "total_tokens": 7})
    original = (
        BudgetExceeded("fixture budget") if budget_failure else OSError("fixture environment")
    )
    output = tmp_path / "out"
    with (
        patch.object(adapter, "preflight", return_value={"ready": True, "blockers": []}),
        patch.object(adapter, "SWEWorkspace", side_effect=original),
        patch("algorithms.budget.ExecutionBudget", return_value=budget),
    ):
        with pytest.raises(type(original)) as caught:
            adapter.run_repair(
                instance(),
                Settings(model="test"),
                repository=tmp_path,
                source_paths=["app.py"],
                visible_command=["python", "-m", "pytest", "-q", "tests"],
                dataset_path=data,
                official_checkout=tmp_path,
                output=output,
                paid_authorized=True,
                image_audit_path=tmp_path / "audit.json",
            )
    assert caught.value is original
    result = json.loads((output / "result.json").read_text())
    assert result["budget"]["model_calls"] == 1
    assert result["budget"]["total_tokens"] == 7
    assert result["status"] == ("budget_exhausted" if budget_failure else "error")
