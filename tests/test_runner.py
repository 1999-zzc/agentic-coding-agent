"""验证控制器不会采信模型自述；存根不执行目标源码。"""

import json
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from test_agent import ScriptedModel

from agents import cli
from configs.settings import Settings


class StubSandbox:
    """仅模拟工具传输和裁判结果，不是容器测试或修复性能结果。"""

    def __init__(self, settings, **kwargs):
        self.settings = settings
        self.source = ""
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def operation(self, op, **values):
        if op == "seed":
            self.source = values["content"]
            return {"written": True}
        if op == "read":
            return {"content": self.source}
        if op == "replace":
            self.source = self.source.replace(values["old"], values["new"])
            return {"replaced": True}
        raise AssertionError(op)

    def install_task(self, task):
        self.source = task.sources["calculator.py"]

    def export_sources(self):
        return {"calculator.py": self.source}

    def run_visible_tests(self):
        return self.run_tests()

    def run_tests(self):
        return {"exit_code": 0 if "range(1, n + 1)" in self.source else 1, "output": "stub verdict"}


@pytest.mark.parametrize("repair", [False, True])
def test_controller_verifies_instead_of_trusting_model(tmp_path, monkeypatch, repair):
    replies = []
    if repair:
        replies.append(
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "replace_source",
                        "id": "edit",
                        "args": {
                            "path": "calculator.py",
                            "old": "range(1, n)",
                            "new": "range(1, n + 1)",
                        },
                    }
                ],
            )
        )
    replies.append(AIMessage(content="我已经修复成功"))
    model = ScriptedModel(replies=replies)
    box = StubSandbox(Settings(model="test"))
    monkeypatch.setattr(cli, "DockerSandbox", lambda settings, **kwargs: box)
    monkeypatch.setattr(cli, "init_chat_model", lambda *a, **kw: model)
    monkeypatch.setattr(cli, "verify_patch", lambda *a, **kw: box.run_tests())
    output = tmp_path / "run"
    passed = cli.run(Settings(model="test"), Path("evaluation/tasks/off_by_one"), output)
    assert passed is repair
    assert box.closed
    events = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
    assert events[-1]["status"] == ("passed" if repair else "failed")
    assert any(event["kind"] == "initial_verification" for event in events)
    assert (output / "calculator.py").exists()


def test_missing_task_records_exception(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        cli.run(Settings(model="test"), tmp_path / "missing", output)
    event = json.loads((output / "trajectory.jsonl").read_text())
    assert event["kind"] == "run_error"


def test_primary_error_and_cleanup_notes_are_saved(tmp_path, monkeypatch):
    original = ValueError("原始模型错误")

    class CleanupFailureSandbox(StubSandbox):
        def __exit__(self, exc_type, exc_value, traceback):
            self.closed = True
            exc_value.add_note("容器清理失败：模拟诊断")

    def failing_model(*args, **kwargs):
        raise original

    monkeypatch.setattr(cli, "DockerSandbox", CleanupFailureSandbox)
    monkeypatch.setattr(cli, "init_chat_model", failing_model)
    output = tmp_path / "run"
    with pytest.raises(ValueError) as caught:
        cli.run(Settings(model="test"), Path("evaluation/tasks/off_by_one"), output)
    assert caught.value is original
    events = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
    assert events[-1]["error"] == "原始模型错误"
    assert events[-1]["notes"] == ["容器清理失败：模拟诊断"]


def test_cli_prints_cleanup_diagnostics(monkeypatch, capsys):
    original = ValueError("原始故障")
    original.add_note("清理失败，请检查 coding-agent-test")

    def failing_run(*args, **kwargs):
        raise original

    monkeypatch.setattr(cli, "run", failing_run)
    monkeypatch.setattr("sys.argv", ["coding-agent"])
    with pytest.raises(SystemExit) as caught:
        cli.main()
    assert caught.value.code == 2
    error_output = capsys.readouterr().err
    assert "原始故障" in error_output
    assert "清理失败，请检查 coding-agent-test" in error_output


def test_failed_algorithm_keeps_steps_when_export_fails(tmp_path, monkeypatch):
    from algorithms.contracts import RunResult, StepResult
    from sandbox.docker import SandboxError

    class ClosedSandbox(StubSandbox):
        def export_sources(self):
            raise SandboxError("执行故障后容器已关闭")

    class FailedStrategy:
        def run(self, context):
            return RunResult(
                task_id=context.task.task_id,
                strategy="plan_execute",
                status="failed",
                error="原始步骤失败",
                steps=[StepResult(step_id="repair", status="failed", error="测试失败")],
            )

    monkeypatch.setattr(cli, "DockerSandbox", ClosedSandbox)
    monkeypatch.setattr(
        cli,
        "init_chat_model",
        lambda *a, **kw: ScriptedModel(replies=[AIMessage(content="unused")]),
    )
    monkeypatch.setattr(cli, "get_strategy", lambda name: FailedStrategy())
    output = tmp_path / "run"
    assert not cli.run(
        Settings(model="test", strategy="plan_execute"), Path("evaluation/tasks/off_by_one"), output
    )
    result = json.loads((output / "result.json").read_text())
    assert result["error"] == "原始步骤失败"
    assert result["steps"][0]["step_id"] == "repair"
    assert not (output / "final.patch").exists()
    assert "artifact_skipped" in (output / "trajectory.jsonl").read_text()
