"""多层验证与回归证据的工程测试；目标语法检查只能在容器执行。"""

import json
import os
from unittest.mock import patch

import pytest

from algorithms.contracts import PlanStep, StepResult
from algorithms.verifier import Verifier, verify_feedback
from configs.settings import Settings
from sandbox.docker import DockerSandbox, SandboxError


def step():
    return PlanStep(
        step_id="repair",
        objective="修复",
        allowed_tools=["read_source"],
        success_criteria="得到授权工具观察",
    )


def test_visible_test_counts_names_and_unknown_confidence():
    result = verify_feedback(
        {
            "exit_code": 1,
            "output": (
                "FAILED test_visible.py::test_edge - AssertionError\n1 failed, 2 passed in 0.01s"
            ),
        }
    )
    assert not result.passed
    assert result.failure_type == "assertion_failure"
    assert result.failed_tests == ["test_visible.py::test_edge"]
    assert result.progress["passed_count"] == 2
    assert result.progress["failed_count"] == 1
    assert result.confidence is None
    assert result.for_agent()["scope"] == "visible"


def test_regression_preserves_evidence_and_missing_is_not_zero():
    first = verify_feedback(
        {
            "exit_code": 1,
            "passed_count": 3,
            "passed_tests": ["test_old"],
            "failed_tests": ["test_new"],
        }
    )
    second = verify_feedback(
        {"exit_code": 1, "output": "2 passed, 1 failed", "failed_tests": ["test_old"]}, first
    )
    assert second.progress["passed_delta"] == -1
    assert second.progress["regression"] is True
    assert second.progress["regressed_tests"] == ["test_old"]
    assert second.progress["resolved_failed_tests"] == ["test_new"]
    unknown = verify_feedback({"exit_code": 1, "output": "not enough data"}, second)
    assert unknown.progress["passed_count"] is None
    assert unknown.progress["passed_delta"] is None


def test_zero_exit_cannot_override_reported_error_or_failure():
    for feedback in (
        {"exit_code": 0, "error": "bad"},
        {"exit_code": 0, "failed_tests": ["test_a"]},
        {"exit_code": 0, "passed": False},
    ):
        assert not verify_feedback(feedback).passed
    assert not verify_feedback({"output": "all tests passed"}).passed


def test_layered_syntax_failure_stops_before_visible_success():
    result = Verifier().verify(
        syntax_result={
            "exit_code": 1,
            "checks": [
                {"passed": False, "error_type": "SyntaxError", "error_message": "invalid syntax"}
            ],
        },
        visible_result={"exit_code": 0, "output": "5 passed"},
    )
    assert not result.passed
    assert result.failure_type == "syntax_error"
    assert "layer=syntax_static" in result.evidence[0]
    assert result.progress["passed_count"] == 5


def test_step_must_have_only_successful_authorized_observations():
    verifier = Verifier()
    for observed in (
        [],
        [{"tool": "execute", "content": "ok"}],
        [{"tool": "read_source", "content": '{"error":"missing"}'}],
    ):
        result = verifier.verify(
            step_result=(
                step(),
                StepResult(step_id="repair", status="completed", observations=observed),
            )
        )
        assert not result.passed
    result = verifier.verify(
        step_result=(
            step(),
            StepResult(
                step_id="repair",
                status="completed",
                observations=[{"tool": "read_source", "content": '{"content":"x"}'}],
            ),
        ),
        visible_result={"exit_code": 0, "output": "2 passed"},
    )
    assert result.passed
    assert any("step_condition" in evidence for evidence in result.evidence)


def test_hidden_final_verdict_cannot_be_exposed_to_agent_or_compared_with_visible():
    final = Verifier().verify_final({"exit_code": 0, "output": "secret final detail"})
    assert final.passed and final.scope == "final"
    with pytest.raises(ValueError, match="隐藏"):
        final.for_agent()
    with pytest.raises(ValueError, match="混合"):
        verify_feedback({"exit_code": 0}, previous=final)
    with pytest.raises(ValueError, match="隐藏"):
        verify_feedback({"scope": "final", "exit_code": 0, "output": "secret"})


@pytest.mark.parametrize(
    "invalid", [{"passed_count": -1}, {"passed_count": True}, {"failed_tests": "not a list"}]
)
def test_invalid_metrics_rejected(invalid):
    with pytest.raises(ValueError):
        verify_feedback({"exit_code": 1, **invalid})


def test_static_check_uses_container_source_whitelist_only():
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"), isolated_tests=True)
        sandbox.active = True
        sandbox._source_paths = ["app.py", "pkg/helpers.py"]
        payload = {
            "checks": [
                {"path": "app.py", "passed": True},
                {
                    "path": "pkg/helpers.py",
                    "passed": False,
                    "error_type": "SyntaxError",
                    "error_message": "bad",
                },
            ]
        }
        with patch.object(sandbox, "_run", return_value=(1, json.dumps(payload))) as run:
            result = sandbox.check_syntax()
        argv, supplied = run.call_args.args
        assert argv[:4] == ["exec", "-i", sandbox.name, "python"]
        assert json.loads(supplied) == ["app.py", "pkg/helpers.py"]
        assert "ast.parse" in argv[-1] and "compile(source" in argv[-1]
        assert "exec(source" not in argv[-1]
        assert result["checks"] == payload["checks"]
        assert not verify_feedback(result).passed


def test_static_check_requires_container_and_valid_response():
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"), isolated_tests=True)
        with pytest.raises(SandboxError, match="运行容器"):
            sandbox.check_syntax()
        sandbox.active = True
        sandbox._source_paths = ["app.py"]
        with patch.object(sandbox, "_run", return_value=(0, "invalid-json")):
            with pytest.raises(SandboxError, match="无效证据"):
                sandbox.check_syntax()


def test_new_failure_name_preserved_when_total_pass_count_unchanged():
    before = verify_feedback(
        {"exit_code": 1, "output": "1 failed, 4 passed", "failed_tests": ["test_original"]}
    )
    after = verify_feedback(
        {"exit_code": 1, "output": "1 failed, 4 passed", "failed_tests": ["test_regression"]},
        before,
    )
    assert after.progress["passed_delta"] == 0
    assert after.progress["new_failed_tests"] == ["test_regression"]
    assert after.progress["regression_suspected"] is True
    assert any("可能回归" in evidence for evidence in after.evidence)


def test_edit_step_requires_visible_test_evidence():
    writable = step().model_copy(update={"allowed_tools": ["read_source", "replace_source"]})
    observed = StepResult(
        step_id="repair",
        status="completed",
        observations=[{"tool": "read_source", "content": '{"content":"unchanged"}'}],
    )
    result = Verifier().verify(step_result=(writable, observed))
    assert not result.passed
    assert "缺少固定可见测试证据" in result.error_message


@pytest.mark.docker
@pytest.mark.skipif(os.getenv("RUN_DOCKER_TESTS") != "1", reason="静态检查真实容器验收需显式启用")
def test_container_static_check_never_executes_source_and_reports_syntax_error():
    from algorithms.contracts import TaskSpec

    task = TaskSpec(
        task_id="static_only",
        issue="检查源码静态语法",
        sources={
            "app.py": "from pathlib import Path\nPath('/tmp/no_execute').write_text('bad')\nx = 1\n"
        },
        visible_tests={"test_visible.py": "def test_visible(): assert True\n"},
        final_tests={"test_final.py": "def test_final(): assert True\n"},
    )
    with DockerSandbox(Settings(model="test"), isolated_tests=True) as sandbox:
        sandbox.install_task(task)
        initial = sandbox.check_syntax()
        assert initial["exit_code"] == 0, initial
        code, output = sandbox._run(
            [
                "exec",
                sandbox.name,
                "python",
                "-I",
                "-c",
                "from pathlib import Path; print(Path('/tmp/no_execute').exists())",
            ]
        )
        assert code == 0 and output.strip() == "False"
        assert sandbox.operation("replace", path="app.py", old="x = 1", new="def broken(:") == {
            "replaced": True
        }
        invalid = sandbox.check_syntax()
        assert invalid["exit_code"] == 1, invalid
        assert invalid["checks"][0]["error_type"] == "SyntaxError"


def test_executor_exception_preserves_timeout_instead_of_fabricating_unauthorized_tool():
    observed = StepResult(
        step_id="repair",
        status="failed",
        error="容器命令超时",
        observations=[{"error_type": "SandboxError", "error": "容器命令超时"}],
    )
    result = Verifier().verify(
        step_result=(step(), observed), visible_result={"exit_code": 0, "output": "3 passed"}
    )
    assert result.failure_type == "tool_timeout"
    assert result.progress["passed_count"] == 3
    assert "未授权" not in "".join(result.evidence)


def test_earlier_layer_failure_retains_actual_visible_regression():
    before = verify_feedback(
        {"exit_code": 1, "output": "4 passed, 1 failed", "failed_tests": ["test_a"]}
    )
    result = Verifier().verify(
        syntax_result={"exit_code": 1, "output": "SyntaxError: invalid syntax"},
        visible_result={
            "exit_code": 1,
            "output": "3 passed, 2 failed",
            "failed_tests": ["test_b", "test_c"],
        },
        previous=before,
    )
    assert result.failure_type == "syntax_error"
    assert result.progress["passed_delta"] == -1
    assert result.progress["regression"] is True
    assert result.failed_tests == ["test_b", "test_c"]


def test_mismatched_step_identifier_cannot_pass():
    result = Verifier().verify(
        step_result=(
            step(),
            StepResult(
                step_id="other",
                status="completed",
                observations=[{"tool": "read_source", "content": '{"content":"x"}'}],
            ),
        )
    )
    assert not result.passed
    assert result.failure_type == "logic_error"


def test_inconsistent_static_checks_and_boolean_exit_code_do_not_pass():
    assert not verify_feedback(
        {
            "exit_code": 0,
            "checks": [
                {"passed": False, "error_type": "SyntaxError", "error_message": "invalid syntax"}
            ],
        }
    ).passed
    assert not verify_feedback({"exit_code": False, "output": "passed"}).passed


def test_unjustified_numeric_confidence_is_rejected():
    from pydantic import ValidationError

    from algorithms.verifier import VerificationResult

    with pytest.raises(ValidationError):
        VerificationResult(passed=False, confidence=0.9)
