"""共享预算边界测试；脚本模型仅验证工程链路，不调用供应商。"""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from test_agent import ScriptedModel

from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.react import BudgetExceeded


def test_model_and_tool_boundaries_are_exact_and_latched() -> None:
    budget = ExecutionBudget(max_model_calls=2, max_tool_calls=2)
    budget.consume_model()
    budget.consume_model()
    budget.consume_tool()
    budget.consume_tool(kind="verification")
    snapshot = budget.snapshot()
    assert snapshot["model_calls"] == snapshot["tool_calls"] == 2
    assert snapshot["verification_calls"] == 1
    assert snapshot["remaining_model_calls"] == snapshot["remaining_tool_calls"] == 0
    with pytest.raises(BudgetExceeded, match="模型"):
        budget.consume_model()
    with pytest.raises(BudgetExceeded, match="模型"):
        budget.consume_tool()
    assert budget.snapshot()["model_calls"] == budget.snapshot()["tool_calls"] == 2


def test_tool_limit_stops_future_models_after_framework_catches_tool_exception() -> None:
    budget = ExecutionBudget(max_model_calls=4, max_tool_calls=1)
    budget.consume_tool()
    with pytest.raises(BudgetExceeded, match="工具"):
        budget.consume_tool()
    with pytest.raises(BudgetExceeded, match="工具"):
        budget.consume_model()
    assert budget.snapshot()["model_calls"] == 0
    assert budget.snapshot()["tool_calls"] == 1


def test_concurrent_tools_share_one_limit() -> None:
    budget = ExecutionBudget(max_model_calls=2, max_tool_calls=7)

    def request(_: int) -> bool:
        try:
            budget.consume_tool()
        except BudgetExceeded:
            return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        successes = list(pool.map(request, range(40)))
    assert sum(successes) == 7
    assert budget.snapshot()["tool_calls"] == 7


def test_wall_clock_budget_has_one_deadline(monkeypatch) -> None:
    now = [100.0]
    monkeypatch.setattr("algorithms.budget.time.monotonic", lambda: now[0])
    budget = ExecutionBudget(3, 3, total_timeout_seconds=2)
    budget.consume_model()
    now[0] = 101.5
    assert budget.remaining_seconds() == 0.5
    now[0] = 102.0
    with pytest.raises(BudgetExceeded, match="时间"):
        budget.consume_tool()
    assert budget.snapshot()["remaining_seconds"] == 0
    assert budget.snapshot()["tool_calls"] == 0


def test_actual_usage_aggregates_and_exact_token_limit_blocks_next_model() -> None:
    budget = ExecutionBudget(3, 3, max_total_tokens=10)
    budget.consume_model()
    budget.record_usage({"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})
    budget.consume_model()
    budget.record_usage({"input_tokens": 4, "output_tokens": 1, "total_tokens": 5})
    assert budget.snapshot()["total_tokens"] == 10
    budget.consume_tool(kind="verification")
    with pytest.raises(BudgetExceeded, match="词元"):
        budget.consume_model()
    assert budget.snapshot()["model_calls"] == 2


def test_response_usage_exceeding_limit_is_preserved_and_latches() -> None:
    budget = ExecutionBudget(3, 3, max_total_tokens=5)
    budget.consume_model()
    with pytest.raises(BudgetExceeded, match="超过"):
        budget.record_usage({"input_tokens": 4, "output_tokens": 3, "total_tokens": 7})
    assert budget.snapshot()["total_tokens"] == 7
    assert budget.snapshot()["remaining_total_tokens"] == 0
    with pytest.raises(BudgetExceeded):
        budget.consume_tool()


@pytest.mark.parametrize("usage", [None, {}, {"total_tokens": -1}, {"total_tokens": True}])
def test_missing_or_invalid_usage_is_not_fabricated(usage: dict | None) -> None:
    budget = ExecutionBudget(3, 3)
    budget.record_usage(usage)
    snapshot = budget.snapshot()
    assert snapshot["total_tokens"] is None
    assert snapshot["missing_usage_calls"] == 1
    assert snapshot["known_total_tokens"] == 0


def test_explicit_token_limit_fails_closed_when_usage_is_missing() -> None:
    budget = ExecutionBudget(3, 3, max_total_tokens=10)
    with pytest.raises(BudgetExceeded, match="无法执行"):
        budget.record_usage(None)
    with pytest.raises(BudgetExceeded):
        budget.check()
    assert budget.snapshot()["total_tokens"] is None


def test_callback_budget_survives_new_model_instances() -> None:
    budget = ExecutionBudget(1, 2)
    callback = BudgetCallback(budget)
    message = AIMessage(
        content="完成",
        usage_metadata={
            "input_tokens": 2,
            "output_tokens": 1,
            "total_tokens": 3,
        },
    )
    first = ScriptedModel(replies=[message])
    second = ScriptedModel(replies=[message])
    first.invoke("第一次模型", config={"callbacks": [callback]})
    with pytest.raises(BudgetExceeded, match="模型"):
        second.invoke("新建模型仍共用预算", config={"callbacks": [callback]})
    assert first._index == 1
    assert second._index == 0
    assert budget.snapshot()["model_calls"] == 1
    assert budget.snapshot()["total_tokens"] == 3


def test_callback_duplicate_registration_does_not_double_count() -> None:
    budget = ExecutionBudget(1, 2)
    callback = BudgetCallback(budget)
    call_id = uuid4()
    callback.on_chat_model_start({}, [], run_id=call_id)
    callback.on_chat_model_start({}, [], run_id=call_id)
    result = LLMResult(
        generations=[
            [
                ChatGeneration(
                    message=AIMessage(
                        content="",
                        usage_metadata={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
                    )
                )
            ]
        ]
    )
    callback.on_llm_end(result, run_id=call_id)
    callback.on_llm_end(result, run_id=call_id)
    assert budget.snapshot()["model_calls"] == 1
    assert budget.snapshot()["total_tokens"] == 2


def test_callback_missing_usage_prevents_another_real_framework_call() -> None:
    budget = ExecutionBudget(4, 4, max_total_tokens=10)
    callback = BudgetCallback(budget)
    model = ScriptedModel(replies=[AIMessage(content="没有供应商用量")])
    with pytest.raises(BudgetExceeded, match="未提供"):
        model.invoke("调用", config={"callbacks": [callback]})
    assert model._index == 1
    with pytest.raises(BudgetExceeded):
        model.invoke("不允许继续", config={"callbacks": [callback]})
    assert model._index == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"max_model_calls": 0},
        {"max_tool_calls": 0},
        {"max_total_tokens": 0},
        {"total_timeout_seconds": 0},
    ],
)
def test_invalid_execution_budget(changes: dict) -> None:
    with pytest.raises(ValueError):
        ExecutionBudget(**{"max_model_calls": 1, "max_tool_calls": 1, **changes})


@pytest.mark.parametrize("token_cap", [None, 10])
def test_failed_model_request_records_unknown_usage_and_preserves_original_error(token_cap) -> None:
    original = ValueError("模拟模型请求失败")

    class FailingModel(ScriptedModel):
        def _generate(self, *args, **kwargs):
            raise original

    budget = ExecutionBudget(2, 2, max_total_tokens=token_cap)
    callback = BudgetCallback(budget)
    model = FailingModel(replies=[])
    with pytest.raises(ValueError) as caught:
        model.invoke("测试", config={"callbacks": [callback]})
    assert caught.value is original
    snapshot = budget.snapshot()
    assert snapshot["model_calls"] == 1
    assert snapshot["total_tokens"] is None
    assert snapshot["missing_usage_calls"] == 1
    if token_cap is not None:
        with pytest.raises(BudgetExceeded, match="用量"):
            budget.check()
        assert "预算诊断" in "".join(original.__notes__)


def test_new_deep_agent_graph_cannot_reset_model_budget() -> None:
    from test_agent import observe

    from agents.react import build_agent
    from configs.settings import Settings

    budget = ExecutionBudget(1, 5)
    callback = BudgetCallback(budget)
    settings = Settings(model="test")
    first = ScriptedModel(replies=[AIMessage(content="完成")])
    second = ScriptedModel(replies=[AIMessage(content="完成")])
    graph = build_agent(first, [observe], settings, budget=budget)
    graph.invoke(
        {"messages": [{"role": "user", "content": "运行1"}]}, config={"callbacks": [callback]}
    )
    new_graph = build_agent(second, [observe], settings, budget=budget)
    with pytest.raises(BudgetExceeded, match="模型"):
        new_graph.invoke(
            {"messages": [{"role": "user", "content": "运行2"}]}, config={"callbacks": [callback]}
        )
    assert first._index == 1
    assert second._index == 0
    assert budget.snapshot()["model_calls"] == 1


def test_new_deep_agent_graph_cannot_reset_tool_budget() -> None:
    from test_agent import call, observe

    from agents.react import build_agent
    from configs.settings import Settings

    budget = ExecutionBudget(8, 1)
    callback = BudgetCallback(budget)
    settings = Settings(model="test")
    first = ScriptedModel(replies=[call("observe"), AIMessage(content="完成")])
    second = ScriptedModel(replies=[call("observe"), AIMessage(content="完成")])
    graph = build_agent(first, [observe], settings, budget=budget)
    graph.invoke(
        {"messages": [{"role": "user", "content": "运行1"}]}, config={"callbacks": [callback]}
    )
    new_graph = build_agent(second, [observe], settings, budget=budget)
    with pytest.raises(BudgetExceeded, match="工具"):
        new_graph.invoke(
            {"messages": [{"role": "user", "content": "运行2"}]}, config={"callbacks": [callback]}
        )
    assert budget.snapshot()["tool_calls"] == 1
    assert budget.snapshot()["model_calls"] == 3
    assert second._index == 1
