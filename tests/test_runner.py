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

    def __init__(self, settings):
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
    monkeypatch.setattr(cli, "DockerSandbox", lambda settings: box)
    monkeypatch.setattr(cli, "init_chat_model", lambda *a, **kw: model)
    output = tmp_path / "run"
    passed = cli.run(Settings(model="test"), Path("evaluation/tasks/off_by_one"), output)
    assert passed is repair
    assert box.closed
    events = [json.loads(line) for line in (output / "trajectory.jsonl").read_text().splitlines()]
    assert events[-1]["status"] == ("passed" if repair else "failed")
    assert events[1]["kind"] == "initial_verification"
    assert (output / "calculator.py").exists()


def test_missing_task_records_exception(tmp_path):
    output = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        cli.run(Settings(model="test"), tmp_path / "missing", output)
    event = json.loads((output / "trajectory.jsonl").read_text())
    assert event["kind"] == "run_error"
