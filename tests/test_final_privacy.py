"""最终审查隐私回归：仅使用可信消息和沙箱替身，禁止任何外部请求。"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langsmith import tracing_context
from langsmith.utils import tracing_is_enabled
from test_agent import ScriptedModel
from test_runner import StubSandbox

from agents import cli
from configs.settings import Settings
from evaluation import swebench_adapter
from memory.trajectory import Trajectory


def test_model_callbacks_only_record_visible_fields_and_model_identity(tmp_path):
    message = AIMessage(
        content=[
            {"type": "thinking", "thinking": "PRIVATE_THINKING_FIXTURE"},
            {"type": "reasoning", "summary": [{"text": "PRIVATE_REASONING_FIXTURE"}]},
            {"type": "text", "text": "可见回答", "provider_extra": "PRIVATE_BLOCK_FIXTURE"},
        ],
        additional_kwargs={"reasoning_content": "PRIVATE_KWARGS_FIXTURE"},
        response_metadata={
            "model_name": "pinned-model",
            "model_version": "version-1",
            "headers": {"authorization": "PRIVATE_HEADER_FIXTURE"},
        },
        tool_calls=[
            {"name": "read_source", "id": "call-1", "args": {"path": "app.py"}, "type": "tool_call"}
        ],
        usage_metadata={"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
    )
    path = tmp_path / "trajectory.jsonl"
    trace = Trajectory(path)
    trace.on_chat_model_start({}, [[HumanMessage(content="公开Issue"), message]], run_id="start")
    trace.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=message)]],
            llm_output={"provider_private": "PRIVATE_PROVIDER_FIXTURE"},
        ),
        run_id="end",
    )
    trace.record("strategy_end", final_message=message.content)
    trace.close()
    content = path.read_text()
    assert "PRIVATE_" not in content
    rows = [json.loads(line) for line in content.splitlines()]
    visible = rows[1]["message"]
    assert visible["content"] == [{"type": "text", "text": "可见回答"}]
    assert visible["tool_calls"][0]["id"] == "call-1"
    assert visible["usage_metadata"]["total_tokens"] == rows[1]["usage"]["total_tokens"] == 10
    assert visible["response_metadata"] == {
        "model_name": "pinned-model",
        "model_version": "version-1",
    }
    assert "additional_kwargs" not in visible and "llm_output" not in rows[1]
    assert rows[0]["messages"][0][1]["content"] == visible["content"]
    assert rows[2]["final_message"] == visible["content"]
    assert path.stat().st_mode & 0o777 == 0o600


def test_raw_provider_usage_fallback_keeps_counts_without_private_response(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    trace = Trajectory(path)
    trace.on_llm_end(
        LLMResult(
            generations=[[ChatGeneration(message=AIMessage(content="visible"))]],
            llm_output={
                "token_usage": {"prompt_tokens": 4, "completion_tokens": 0, "total_tokens": 4},
                "reasoning_content": "PRIVATE_PROVIDER_FIXTURE",
            },
        ),
        run_id="call",
    )
    trace.close()
    row = json.loads(path.read_text())
    assert row["usage"] == {"input_tokens": 4, "output_tokens": 0, "total_tokens": 4}
    assert "PRIVATE_" not in path.read_text()


def test_generic_records_drop_reasoning_structure_and_entire_tagged_strings(tmp_path):
    path = tmp_path / "trajectory.jsonl"
    trace = Trajectory(path)
    trace.record(
        "algorithm_phase",
        reflection={"root_cause": "prefix<think>PRIVATE_TAGGED_FIXTURE</think>suffix"},
        nested={
            "reasoning_content": "PRIVATE_NESTED_FIXTURE",
            "api_key": "PRIVATE_CREDENTIAL_FIXTURE",
            "items": [{"type": "redacted_thinking", "data": "PRIVATE_REDACTED_FIXTURE"}],
            "response_metadata": {"model": "model-id", "cookie": "PRIVATE_COOKIE_FIXTURE"},
        },
        observations=[{"type": ["invalid-but-json"], "output": "公开测试证据"}],
        # 未带敏感结构/标记的正文保留；过滤器不是通用秘密识别器。
        visible_body="ORDINARY_BODY_FIXTURE",
    )
    trace.close()
    content = path.read_text()
    assert "PRIVATE_" not in content and "prefix" not in content and "suffix" not in content
    row = json.loads(content)
    assert "已省略" in row["reflection"]["root_cause"]
    assert row["nested"] == {"items": [], "response_metadata": {"model": "model-id"}}
    assert row["observations"][0]["output"] == "公开测试证据"
    assert row["visible_body"] == "ORDINARY_BODY_FIXTURE"


def test_original_cli_disables_environment_and_parent_tracing(tmp_path, monkeypatch):
    class PrivateModel(ScriptedModel):
        def _generate(self, *args, **kwargs):
            assert tracing_is_enabled() is False
            return super()._generate(*args, **kwargs)

    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    model = PrivateModel(replies=[AIMessage(content="仅作可见观察")])
    box = StubSandbox(Settings(model="test"))

    def initialize(*args, **kwargs):
        assert tracing_is_enabled() is False
        return model

    monkeypatch.setattr(cli, "DockerSandbox", lambda *a, **kw: box)
    monkeypatch.setattr(cli, "init_chat_model", initialize)
    monkeypatch.setattr(cli, "verify_patch", lambda *a, **kw: box.run_tests())
    with patch("httpx.Client.request", side_effect=AssertionError("禁止外部请求")):
        with tracing_context(enabled=True):
            assert not cli.run(
                Settings(model="test"), Path("evaluation/tasks/off_by_one"), tmp_path / "run"
            )
            assert tracing_is_enabled() is True  # 局部禁用没有改写调用方配置。


def test_swe_model_entry_disables_third_party_tracing_before_loading_data(tmp_path, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    sentinel = ValueError("trusted preflight stop")

    def inspect_local_context(*args, **kwargs):
        assert tracing_is_enabled() is False
        raise sentinel

    monkeypatch.setattr(swebench_adapter, "load_instances", inspect_local_context)
    instance = SimpleNamespace(dataset_revision="fixed", instance_id="fixture")
    with patch("httpx.Client.request", side_effect=AssertionError("禁止外部请求")):
        with tracing_context(enabled=True):
            with pytest.raises(ValueError) as caught:
                swebench_adapter.run_repair(
                    instance,
                    Settings(model="test"),
                    repository=tmp_path,
                    source_paths=["app.py"],
                    visible_command=["python", "-m", "pytest", "-q", "tests"],
                    dataset_path=tmp_path / "data.jsonl",
                    official_checkout=tmp_path / "official",
                    output=tmp_path / "output",
                    paid_authorized=True,
                )
            assert caught.value is sentinel and tracing_is_enabled() is True
    assert not (tmp_path / "output").exists()
