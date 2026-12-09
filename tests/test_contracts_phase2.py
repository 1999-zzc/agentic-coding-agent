"""任务契约、哈希与状态约束；本文件不执行目标项目代码。"""

import hashlib
import json
from typing import get_type_hints

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from algorithms.contracts import AgentState, Plan, PlanStep, RunResult, StepResult, TaskSpec
from configs.settings import Settings


def task_data() -> dict:
    return {
        "task_id": "bounds",
        "issue": "修复边界错误",
        "version": "dev1",
        "sources": {"pkg/calc.py": "def calc():\n    return 1\n"},
        "visible_tests": {"tests/test_calc.py": "assert True\n"},
        "final_tests": {"tests/test_calc.py": "assert 'hidden-final-marker'\n"},
    }


def test_task_hashes_and_model_view_exclude_final_tests() -> None:
    task = TaskSpec(**task_data())
    assert (
        task.hashes["sources/pkg/calc.py"]
        == hashlib.sha256(task.sources["pkg/calc.py"].encode()).hexdigest()
    )
    reloaded = TaskSpec.model_validate(task.model_dump())
    assert reloaded == task
    public = json.dumps(task.public_description(), ensure_ascii=False)
    assert "hidden-final-marker" not in public
    assert "final_tests" not in public
    assert "final_command" not in public
    assert "pkg/calc.py" in public


def test_corrupt_or_incomplete_hashes_are_rejected() -> None:
    task = TaskSpec(**task_data())
    data = task.model_dump()
    data["sources"]["pkg/calc.py"] = "changed\n"
    with pytest.raises(ValidationError, match="哈希"):
        TaskSpec.model_validate(data)
    data["hashes"] = {"sources/pkg/calc.py": "0" * 64}
    with pytest.raises(ValidationError, match="哈希"):
        TaskSpec.model_validate(data)


@pytest.mark.parametrize(
    "path",
    [
        "../escape.py",
        "/etc/escape.py",
        "a//b.py",
        "a/./b.py",
        "a/../b.py",
        ".git/config.py",
        "pkg\\file.py",
        "a.py\x00",
    ],
)
def test_unsafe_task_paths_are_rejected(path: str) -> None:
    data = task_data()
    data["sources"] = {path: "x = 1\n"}
    with pytest.raises(ValidationError, match="非法"):
        TaskSpec(**data)


@pytest.mark.parametrize(
    "field,command",
    [
        ("visible_command", ["sh", "-c", "pytest /visible"]),
        ("final_command", ["python", "-c", "print('bypass')"]),
        ("visible_command", ["python", "-I", "-m", "pytest", "/judge"]),
    ],
)
def test_task_command_cannot_expand_execution_authority(field: str, command: list[str]) -> None:
    data = task_data()
    data[field] = command
    with pytest.raises(ValidationError, match="固定"):
        TaskSpec(**data)


def test_empty_and_oversized_sources_are_rejected() -> None:
    data = task_data()
    data["sources"] = {}
    with pytest.raises(ValidationError):
        TaskSpec(**data)
    data["sources"] = {"long.py": "x" * 16001}
    with pytest.raises(ValidationError, match="单文件"):
        TaskSpec(**data)


def test_step_schema_and_run_result_are_explicit() -> None:
    step = PlanStep(
        step_id="fix",
        objective="修复",
        allowed_tools=["read_source"],
        success_criteria="可见测试通过",
    )
    assert Plan(steps=[step]).steps[0].status == "pending"
    result = StepResult(step_id="fix", status="completed", input="问题", output="修复说明")
    run = RunResult(task_id="task", strategy="plan_execute", status="passed", steps=[result])
    assert run.model_dump()["steps"][0]["input"] == "问题"
    with pytest.raises(ValidationError):
        Plan(steps=[])
    with pytest.raises(ValidationError):
        PlanStep(step_id="fix", objective=" ", success_criteria="ok")
    with pytest.raises(ValidationError):
        PlanStep(step_id="fix", objective="修复", dependencies=["a", "a"], success_criteria="ok")
    with pytest.raises(ValidationError):
        RunResult(task_id="task", strategy="reflection", status="passed")


def test_official_message_reducer_is_inherited_once() -> None:
    builder = StateGraph(AgentState)
    builder.add_node(
        "reply", lambda state: {"messages": [AIMessage(id="assistant", content="回复")]}
    )
    builder.add_edge(START, "reply")
    builder.add_edge("reply", END)
    state = builder.compile().invoke({"messages": [HumanMessage(id="user", content="请求")]})
    assert len(state["messages"]) == 2
    assert [message.id for message in state["messages"]] == ["user", "assistant"]
    assert list(get_type_hints(AgentState, include_extras=True)).count("messages") == 1


def test_strategy_config_and_phase_two_bounds() -> None:
    assert Settings(model="test").strategy == "react"
    assert Settings(model="test", strategy="plan_execute").max_plan_steps == 8
    for changes in [
        {"strategy": "reflection"},
        {"max_plan_steps": 0},
        {"plan_repair_attempts": 4},
        {"max_total_tokens": 0},
        {"total_timeout_seconds": 0},
    ]:
        with pytest.raises(ValidationError):
            Settings.model_validate({"model": "test", **changes})


@pytest.mark.parametrize("namespace", ["visible", "judge", "oracle"])
def test_source_paths_cannot_alias_test_namespaces(namespace: str) -> None:
    data = task_data()
    data["sources"] = {f"{namespace}/test_file.py": "assert True\n"}
    with pytest.raises(ValidationError, match="保留命名空间"):
        TaskSpec(**data)
