"""官方子智能体隔离、共享预算及写串行约束，均使用离线脚本模型。"""

import json
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import pytest
from deepagents import create_deep_agent
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool
from test_agent import ScriptedModel

from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.react import BudgetExceeded, ReActBoundary
from harness.subagents import (
    build_subagents,
)


@tool
def read_source(path: str) -> str:
    """可信测试内的只读观察，不执行目标代码。"""
    return "observed test data"


@tool
def replace_source(path: str, old: str, new: str) -> str:
    """可信测试内的写操作替身。"""
    return "replacement fixture"


def delegation(role="locator", **changes):
    return AIMessage(
        content="",
        tool_calls=[
            {
                "name": "task",
                "id": "delegate",
                "args": {
                    "subagent_type": role,
                    "description": json.dumps(
                        {
                            "objective": "locate",
                            "files": ["app.py"],
                            "success_criteria": "evidence",
                            **changes,
                        }
                    ),
                },
            }
        ],
        usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    )


def final_role(**changes):
    return AIMessage(
        content=json.dumps(
            {
                "status": "completed",
                "summary": "observed",
                "evidence": ["fixture observation"],
                "affected_files": ["app.py"],
                **changes,
            }
        ),
        usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    )


def setup(model, *, limit=8, allowed=None):
    budget = ExecutionBudget(limit, 12, total_timeout_seconds=5)
    tools = [read_source, replace_source]
    allowed = {tool.name for tool in tools} if allowed is None else allowed
    events = []
    bundle = build_subagents(
        model, tools, allowed, budget, lambda kind, **data: events.append((kind, data)), {"app.py"}
    )
    boundary = ReActBoundary(
        allowed | bundle.extra_tool_names, limit, 12, budget=budget, strict=True
    )
    graph = create_deep_agent(model=model, tools=tools, middleware=[*bundle.middleware, boundary])
    return graph, bundle, budget, events


def test_official_task_routes_to_isolated_role_and_inherits_one_budget_callback():
    model = ScriptedModel(
        replies=[
            delegation(),
            final_role(),
            AIMessage(
                content="done",
                usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
            ),
        ]
    )
    graph, bundle, budget, events = setup(model)
    result = graph.invoke(
        {"messages": [{"role": "user", "content": "PRIVATE_PARENT_CONTEXT"}]},
        config={"callbacks": [BudgetCallback(budget)]},
    )
    assert result["messages"][-1].content == "done"
    assert bundle.middleware[0].subagent_names == {"locator", "repair", "reviewer", "test"}
    assert "general-purpose" not in bundle.middleware[0].subagent_names
    assert budget.model_calls == 3 and budget.tool_calls == 1
    assert budget.snapshot()["total_tokens"] == 9
    assert {kind for kind, _ in events} >= {"subagent_start", "subagent_end"}
    task_result = next(message for message in result["messages"] if message.type == "tool")
    assert json.loads(task_result.content)["status"] == "completed"
    assert "PRIVATE_PARENT_CONTEXT" not in task_result.content


def test_child_model_call_counts_toward_parent_limit():
    model = ScriptedModel(replies=[delegation(), final_role(), AIMessage(content="done")])
    graph, _, budget, _ = setup(model, limit=1)
    with pytest.raises(BudgetExceeded):
        graph.invoke(
            {"messages": [{"role": "user", "content": "task"}]},
            config={"callbacks": [BudgetCallback(budget)]},
        )
    assert budget.model_calls == 1


def test_read_only_role_cannot_write_even_when_parent_can():
    mutation = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "replace_source",
                "id": "write",
                "args": {"path": "app.py", "old": "x", "new": "y"},
            }
        ],
    )
    model = ScriptedModel(replies=[delegation("reviewer"), mutation, final_role()])
    graph, _, budget, _ = setup(model)
    with pytest.raises(RuntimeError, match="越权"):
        graph.invoke(
            {"messages": [{"role": "user", "content": "review"}]},
            config={"callbacks": [BudgetCallback(budget)]},
        )
    assert budget.tool_calls == 2  # parent task and rejected child write


def test_repair_does_not_gain_write_permission_missing_from_parent():
    model = ScriptedModel(replies=[AIMessage(content="done")])
    _, bundle, budget, events = setup(model, allowed={"read_source"})
    # Inspect actual parent-controlled role configuration through recorded start event.
    spec = next(spec for spec in bundle.middleware[0]._subagents if spec["name"] == "repair")
    model.replies = [final_role()]
    result = spec["runnable"].invoke(
        {
            "messages": [
                HumanMessage(content=delegation("repair").tool_calls[0]["args"]["description"])
            ]
        },
        config={"callbacks": [BudgetCallback(budget)]},
    )
    assert result["structured_response"]["status"] == "completed"
    started = next(data for kind, data in events if kind == "subagent_start")
    assert started["tools"] == ["read_source"]


@pytest.mark.parametrize("change", [{"files": ["../secret.py"]}])
def test_invalid_delegation_is_rejected_before_child_model(change):
    model = ScriptedModel(replies=[delegation(**change), final_role()])
    graph, _, budget, _ = setup(model)
    with pytest.raises(ValueError):
        graph.invoke(
            {"messages": [{"role": "user", "content": "task"}]},
            config={"callbacks": [BudgetCallback(budget)]},
        )
    assert budget.model_calls == 1


def test_invalid_structured_role_output_fails_closed():
    model = ScriptedModel(replies=[delegation(), final_role(affected_files=["secret.py"])])
    graph, _, budget, events = setup(model)
    with pytest.raises(ValueError, match="未授权"):
        graph.invoke(
            {"messages": [{"role": "user", "content": "task"}]},
            config={"callbacks": [BudgetCallback(budget)]},
        )
    assert any(kind == "subagent_error" for kind, _ in events)


def test_parallel_tool_calls_are_rejected_before_any_tool_executes():
    call = delegation()
    call.tool_calls.append({"name": "read_source", "id": "second", "args": {"path": "app.py"}})
    model = ScriptedModel(replies=[call])
    graph, _, budget, _ = setup(model)
    with pytest.raises(RuntimeError, match="每轮只允许一个"):
        graph.invoke(
            {"messages": [{"role": "user", "content": "task"}]},
            config={"callbacks": [BudgetCallback(budget)]},
        )
    assert budget.tool_calls == 0


def test_direct_role_invocations_serialize_workspace_access():
    import threading
    import time

    active = peak = 0
    gate = threading.Lock()

    class Graph:
        def invoke(self, *args, **kwargs):
            nonlocal active, peak
            with gate:
                active += 1
                peak = max(peak, active)
            time.sleep(0.01)
            with gate:
                active -= 1
            return {"messages": [final_role()]}

    with patch("harness.subagents.create_agent", return_value=Graph()):
        _, bundle, budget, _ = setup(ScriptedModel(replies=[AIMessage(content="done")]))
    spec = next(spec for spec in bundle.middleware[0]._subagents if spec["name"] == "repair")

    state = {"messages": [HumanMessage(content=delegation().tool_calls[0]["args"]["description"])]}
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(
            pool.map(
                lambda _: spec["runnable"].invoke(
                    state, config={"callbacks": [BudgetCallback(budget)]}
                ),
                range(3),
            )
        )
    assert peak == 1


def test_direct_role_without_shared_budget_callback_is_rejected():
    model = ScriptedModel(replies=[final_role()])
    _, bundle, budget, _ = setup(model)
    spec = bundle.middleware[0]._subagents[0]
    state = {"messages": [HumanMessage(content=delegation().tool_calls[0]["args"]["description"])]}
    with pytest.raises(RuntimeError, match="共享预算回调"):
        spec["runnable"].invoke(state)
    assert model._index == budget.model_calls == 0


def test_malformed_delegation_json_returns_explicit_tool_validation_error():
    model = ScriptedModel(replies=[delegation(objective=""), AIMessage(content="stopped")])
    graph, _, budget, events = setup(model)
    result = graph.invoke(
        {"messages": [HumanMessage(content="task")]}, config={"callbacks": [BudgetCallback(budget)]}
    )
    rejected = next(message for message in result["messages"] if message.type == "tool")
    assert rejected.status == "error"
    assert "objective" in rejected.content
    assert not any(kind == "subagent_start" for kind, _ in events)
    assert budget.tool_calls == 1


@pytest.mark.parametrize("skill_mode", ["full", "on_demand"])
def test_project_builder_skills_subagents_and_persistent_checkpoint_compose(tmp_path, skill_mode):
    from agents.react import build_agent
    from configs.settings import Settings
    from harness.checkpoint import DurableSaver
    from harness.skills import CapabilityBundle, build_skills

    @tool
    def search_source(query: str) -> str:
        """只返回测试内确定数据，不读取或执行宿主目标。"""
        return "fixture match"

    tools = [read_source, replace_source, search_source]
    allowed = {item.name for item in tools}
    budget = ExecutionBudget(8, 12, total_timeout_seconds=10)
    read_skill = AIMessage(
        content="",
        tool_calls=[{"name": "read_skill", "args": {"name": "code-review"}, "id": "skill"}],
    )
    model = ScriptedModel(
        replies=[read_skill, delegation(), final_role(), AIMessage(content="done")]
    )
    events = []

    def recorder(kind, **data):
        events.append((kind, data))

    skills = build_skills("review", allowed, recorder, mode=skill_mode)
    subagents = build_subagents(model, tools, allowed, budget, recorder, {"app.py"})
    bundle = CapabilityBundle(
        middleware=[*skills.middleware, *subagents.middleware],
        extra_tool_names=skills.extra_tool_names | subagents.extra_tool_names,
    )
    saver = DurableSaver(tmp_path / "graph.sqlite")
    try:
        graph = build_agent(
            model,
            tools,
            Settings(model="test"),
            budget=budget,
            capability=bundle,
            checkpointer=saver,
        )
        config = {
            "configurable": {"thread_id": "combined-test"},
            "callbacks": [BudgetCallback(budget)],
        }
        result = graph.invoke({"messages": [HumanMessage(content="review task")]}, config=config)
        assert result["messages"][-1].content == "done"
        assert budget.model_calls == 4 and budget.tool_calls == 2
        assert "task" in model._seen and "read_skill" in model._seen
        assert "execute" not in model._seen and "read_file" not in model._seen
        assert saver.get({"configurable": {"thread_id": "combined-test"}})
        restored = graph.invoke(None, config=config)
        assert restored["messages"][-1].content == "done"
        assert budget.model_calls == 4  # 完成检查点不重复调用模型或委派。
        assert any(kind == "subagent_end" for kind, _ in events)
    finally:
        saver.close()


def test_readonly_step_factory_cannot_delegate_repair_to_expand_core_permissions():
    from agents.react import build_agent
    from configs.settings import Settings
    from harness.skills import CapabilityBundle, build_skills

    workspace = {"app.py": "VALUE = 0\n"}
    writes = []

    @tool
    def search_source(query: str) -> dict:
        """只返回字典夹具观察，不执行目标。"""
        return {"matches": []}

    @tool("replace_source")
    def mutation(path: str, old: str, new: str) -> dict:
        """记录任何实际写入，测试要求该函数完全不能到达。"""
        writes.append(path)
        workspace[path] = workspace[path].replace(old, new, 1)
        return {"replaced": True}

    read = AIMessage(
        content="",
        tool_calls=[{"id": "skill", "name": "read_skill", "args": {"name": "code-review"}}],
    )
    denied_write = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "forbidden-write",
                "name": "replace_source",
                "args": {"path": "app.py", "old": "0", "new": "10"},
            }
        ],
    )
    model = ScriptedModel(replies=[read, delegation("repair"), denied_write, final_role()])
    budget = ExecutionBudget(8, 16, total_timeout_seconds=10)
    tools = [read_source, search_source, mutation]
    effective_step_permissions = {"read_source", "search_source"}
    received_permissions = []
    events = []

    def record(kind, **data):
        events.append((kind, data))

    def capability_for_step(allowed):
        received_permissions.append(set(allowed))
        skills = build_skills("review", allowed, record)
        roles = build_subagents(model, tools, allowed, budget, record, {"app.py"})
        return CapabilityBundle(
            middleware=[*skills.middleware, *roles.middleware],
            extra_tool_names=skills.extra_tool_names | roles.extra_tool_names,
        )

    graph = build_agent(
        model,
        tools,
        Settings(model="test"),
        budget=budget,
        allowed_tools=effective_step_permissions,
        capability=capability_for_step,
    )
    with pytest.raises(RuntimeError, match="越权"):
        graph.invoke(
            {"messages": [HumanMessage(content="review read-only step")]},
            config={"callbacks": [BudgetCallback(budget)]},
        )
    assert received_permissions == [effective_step_permissions]
    started = next(data for kind, data in events if kind == "subagent_start")
    assert started["role"] == "repair"
    assert started["tools"] == sorted(effective_step_permissions)
    assert any(kind == "skill_loaded" for kind, _ in events)
    assert not writes and workspace == {"app.py": "VALUE = 0\n"}
    assert budget.tool_calls == 3  # read_skill、task以及拒绝的子工具均计费。


def test_harness_session_builds_subagent_permissions_from_actual_readonly_plan_step(tmp_path):
    from test_checkpoint_phase5 import (
        factory_for,
        settings,
        task,
    )

    from harness.session import HarnessOptions, HarnessSession
    from sandbox.manager import SandboxManager

    read_only_plan = AIMessage(
        content=json.dumps(
            {
                "steps": [
                    {
                        "step_id": "inspect",
                        "objective": "只读定位VALUE问题",
                        "dependencies": [],
                        "allowed_tools": ["read_source", "search_source"],
                        "success_criteria": "取得可见只读证据",
                    }
                ]
            }
        )
    )
    forbidden_write = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "forbidden",
                "name": "replace_source",
                "args": {"path": "app.py", "old": "0", "new": "10"},
            }
        ],
    )
    model = ScriptedModel(
        replies=[
            read_only_plan,
            delegation("repair"),
            forbidden_write,
            final_role(),
            AIMessage(content="done"),
        ]
    )
    boxes = []
    with HarnessSession(
        tmp_path / "session",
        task(),
        settings("plan_execute"),
        HarnessOptions(skills=True, multi_agent=True),
        manager=SandboxManager(factory=factory_for(boxes)),
        image_digest="sha256:" + "b" * 64,
    ) as run:
        result = run.run(model=model)
        assert result.status == "failed"
        assert run.store.read("workspace") == task().sources
    assert sum(box.replacements for box in boxes) == 0
    assert all(box.sources == task().sources for box in boxes)
