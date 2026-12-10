"""单次工具决策的真实环境奖励；每个候选都从干净容器开始。"""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

from algorithms.budget import ExecutionBudget
from algorithms.contracts import TaskSpec
from configs.settings import Settings
from evaluation.judge import verify_patch
from sandbox.docker import DockerSandbox
from training.contracts import (
    Action,
    DataError,
    Episode,
    PublicTask,
    Split,
    ToolResult,
    Transition,
    VisibleMessage,
    fingerprint,
    public_text,
)
from training.data import visible_evidence
from training.reward import RewardConfig, score_episode


def parse_action(text: str) -> Action:
    if len(text.encode()) > 16000:
        raise DataError("动作输出超长")
    public_text(text)
    try:
        value = json.loads(text)
        if not isinstance(value, dict) or set(value) != {"tool", "args"}:
            raise ValueError
        action = Action(**value, call_id=uuid4().hex)
        if not action.valid():
            raise ValueError
        return action
    except (ValueError, TypeError) as exc:
        raise DataError("非法动作JSON、工具或参数") from exc


def initial_observation(task: TaskSpec) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "公开初始源码：" + json.dumps(task.sources, ensure_ascii=False)}
    ]


def run_candidate(
    task: TaskSpec,
    settings: Settings,
    completion: str,
    *,
    split: Split = "train",
    family: str | None = None,
    reward_config: RewardConfig | None = None,
    final_judge: bool = False,
    factory: Any = None,
    total_tokens: int | None = None,
) -> dict[str, Any]:
    cfg = reward_config or RewardConfig()
    try:
        action = parse_action(completion)
    except DataError:
        return {
            "status": "invalid_action",
            "reward": -cfg.invalid_action_penalty,
            "resolved": False if final_judge else None,
            "tool_calls": 0,
            "error_type": "invalid_tool_call",
            "candidate_patch_sources": None,
        }
    if action.tool == "replace_source" and action.args["path"] not in task.sources:
        return {
            "status": "invalid_action",
            "reward": -cfg.invalid_action_penalty,
            "resolved": False if final_judge else None,
            "tool_calls": 0,
            "error_type": "invalid_tool_call",
            "candidate_patch_sources": None,
        }
    public = PublicTask(
        task_id=task.task_id,
        version=task.version,
        family=family or task.task_id,
        split=split,
        issue=task.issue,
        initial_sources_hash=fingerprint(task.sources),
    )
    budget = ExecutionBudget(1, 8, total_timeout_seconds=120)
    box_factory = factory or DockerSandbox
    try:
        with box_factory(
            settings.model_copy(update={"image": task.image}), isolated_tests=True
        ) as box:
            box.install_task(task)
            budget.consume_tool(kind="verification")
            initial = box.run_visible_tests()
            if initial.get("exit_code") != 1:
                raise DataError("Bug任务必须先由固定可见测试复现失败")
            budget.consume_tool()
            if action.tool == "run_tests":
                payload = box.run_visible_tests()
            else:
                mapping = {
                    "list_files": "list",
                    "read_source": "read",
                    "search_source": "search",
                    "replace_source": "replace",
                }
                payload = box.operation(mapping[action.tool], **action.args)
            budget.consume_tool(kind="verification")
            visible = box.run_visible_tests()
            budget.consume_tool(kind="export")
            sources = box.export_sources()
            budget.check()
        evidence = visible_evidence(visible, 3)
        transition = Transition(
            task=public,
            observation=[VisibleMessage.model_validate(m) for m in initial_observation(task)],
            action=action,
            tool_result=ToolResult(payload=payload, controller_event_seq=2),
            next_observation=[
                VisibleMessage(role="tool", content=json.dumps(payload, ensure_ascii=False))
            ],
            terminal_status="passed" if evidence.exit_code == 0 else "failed",
            test_evidence=evidence,
            invalid_action=bool(payload.get("error")),
            model_calls=None,
            total_tokens=total_tokens,
        )
        episode = Episode(
            run_id=uuid4().hex,
            task=public,
            transitions=[transition],
            status=transition.terminal_status,
            source_sha256=fingerprint(task.model_dump()),
            origin="real_agent" if factory is None else "engineering_fixture",
        )
        reward = score_episode(episode, cfg)
        if reward["reward"] is None:
            raise DataError("配置的奖励成本项缺少实际用量")
        resolved = None
        if final_judge:
            budget.consume_tool(kind="verification")
            resolved = verify_patch(settings, task, sources)["passed"]
            budget.check()
        return {
            "status": transition.terminal_status,
            "reward": reward["reward"],
            "reward_evidence": reward,
            "resolved": resolved,
            "tool_calls": budget.tool_calls,
            "error_type": None,
            "candidate_patch_sources": sources,
            "scope": "single_tool_decision",
            "environment_origin": episode.origin,
        }
    except Exception as exc:
        return {
            "status": "environment_error",
            "reward": None,
            "resolved": False if final_judge else None,
            "tool_calls": budget.tool_calls,
            "error_type": type(exc).__name__,
            "candidate_patch_sources": None,
        }
