"""脚本化模型仅用于框架集成测试，不是算法评测结果。"""

import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from pydantic import PrivateAttr

from agents.react import build_agent
from algorithms.react import BudgetExceeded
from configs.settings import Settings
from memory.trajectory import Trajectory


class ScriptedModel(BaseChatModel):
    replies: list[AIMessage]
    _index: int = PrivateAttr(default=0)
    _seen: list[str] = PrivateAttr(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-offline-test"

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        self._seen = [t.name for t in tools]
        return self

    def _generate(
        self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        reply = self.replies[min(self._index, len(self.replies) - 1)]
        self._index += 1
        reply = reply.model_copy(deep=True)
        reply.id = f"reply-{self._index}"
        for tool_call in reply.tool_calls:
            tool_call["id"] = f"call-{self._index}"
        return ChatResult(generations=[ChatGeneration(message=reply)])


@tool
def observe() -> str:
    """返回一个确定的观察结果。"""
    return "observed"


def call(name: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[{"name": name, "args": {}, "id": "c1"}],
        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
    )


def test_real_framework_loop_and_trace(tmp_path: Path) -> None:
    model = ScriptedModel(replies=[call("observe"), AIMessage(content="完成")])
    recorder = Trajectory(tmp_path / "trace.jsonl")
    graph = build_agent(model, [observe], Settings(model="test"))
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "观察"}]}, config={"callbacks": [recorder]}
    )
    recorder.close()
    assert result["messages"][-1].content == "完成"
    assert model._seen == ["observe"]
    events = [json.loads(line) for line in recorder.path.read_text().splitlines()]
    assert {"model_start", "model_end", "tool_start", "tool_end"} <= {e["kind"] for e in events}
    assert any(e.get("usage", {}).get("total_tokens") == 12 for e in events if e.get("usage"))
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_model_budget() -> None:
    model = ScriptedModel(replies=[call("observe")])
    graph = build_agent(model, [observe], Settings(model="test", max_model_calls=1))
    with pytest.raises(BudgetExceeded, match="模型"):
        graph.invoke({"messages": [{"role": "user", "content": "循环"}]})


def test_tool_budget() -> None:
    model = ScriptedModel(replies=[call("observe")])
    graph = build_agent(model, [observe], Settings(model="test", max_tool_calls=1))
    with pytest.raises(BudgetExceeded, match="工具"):
        graph.invoke({"messages": [{"role": "user", "content": "循环"}]})


@pytest.mark.parametrize("name", ["task", "execute", "write_todos", "read_file"])
def test_hidden_tool_cannot_execute(name: str) -> None:
    model = ScriptedModel(replies=[call(name), AIMessage(content="结束")])
    graph = build_agent(model, [observe], Settings(model="test"))
    result = graph.invoke({"messages": [{"role": "user", "content": "尝试越权"}]})
    tools = [m for m in result["messages"] if m.type == "tool"]
    assert tools and tools[0].status == "error"
    assert model._seen == ["observe"]


def test_callback_budget_includes_calls_outside_agent_loop(tmp_path: Path) -> None:
    model = ScriptedModel(replies=[AIMessage(content="观察")])
    trace = Trajectory(tmp_path / "trace.jsonl", model_limit=1)
    try:
        model.invoke("框架内部调用", config={"callbacks": [trace]})
        with pytest.raises(BudgetExceeded, match="总预算"):
            model.invoke("另一次内部调用", config={"callbacks": [trace]})
        assert model._index == 1
    finally:
        trace.close()
