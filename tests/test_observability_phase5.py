"""事件关联和默认外部跟踪关闭；不发出任何网络请求。"""

import json
from unittest.mock import patch

from langchain_core.messages import ToolMessage
from test_agent import ScriptedModel
from test_checkpoint_phase5 import DictionarySandbox, done, edit, settings, task

from harness.observability import LocalObserver
from harness.session import HarnessSession
from sandbox.manager import SandboxManager


def test_observer_correlates_step_and_tool_and_records_real_elapsed(tmp_path):
    observer = LocalObserver(tmp_path / "trace.jsonl", "run-example")
    observer.record("harness_step_start", step_id="repair", objective="fix")
    observer.on_tool_start({"name": "read_source"}, "{}", run_id="tool-run")
    observer.on_tool_end(
        ToolMessage(content="visible", tool_call_id="model-call"), run_id="tool-run"
    )
    observer.close()
    events = [json.loads(line) for line in (tmp_path / "trace.jsonl").read_text().splitlines()]
    span = next(row for row in events if row["kind"] == "tool_duration")
    assert span["run_id"] == "run-example" and span["step_id"] == "repair"
    assert span["tool_call_id"] == "model-call" and span["tool_run_id"] == "tool-run"
    assert span["duration_seconds"] >= 0


def test_default_session_disables_environment_enabled_third_party_tracing(tmp_path, monkeypatch):
    from langsmith.utils import tracing_is_enabled

    class PrivateModel(ScriptedModel):
        def _generate(self, *args, **kwargs):
            assert tracing_is_enabled() is False
            return super()._generate(*args, **kwargs)

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    manager = SandboxManager(factory=DictionarySandbox)
    with patch("httpx.Client.request", side_effect=AssertionError("外部HTTP被测试禁止")):
        with HarnessSession(
            tmp_path / "run", task(), settings(), manager=manager, image_digest="sha256:" + "a" * 64
        ) as session:
            result = session.run(model=PrivateModel(replies=[edit(), done()]))
    assert result.status == "passed"
