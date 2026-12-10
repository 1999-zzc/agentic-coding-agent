"""从有授权摘要的控制器事件提取公开动作；绝不复制整段模型消息。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator

from evaluation.catalog import load_catalog
from evaluation.task_loader import load_task
from training.contracts import (
    Action,
    DataError,
    Episode,
    PublicTask,
    Split,
    Status,
    Strict,
    ToolResult,
    Transition,
    VisibleMessage,
    VisibleTestEvidence,
    fingerprint,
)
from training.reward import confirmed_visible_pass


class Source(Strict):
    trajectory: str
    task_path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    family: str = Field(min_length=1)
    split: Split
    origin: Literal["real_agent", "engineering_fixture"] = "real_agent"
    authorized: Literal[True]
    rights_reference: str = Field(min_length=1)

    @field_validator("authorized", mode="before")
    @classmethod
    def explicit_consent(cls, value: Any) -> bool:
        if value is not True:
            raise DataError("来源必须明确授权")
        return True


class DataManifest(Strict):
    schema_version: Literal[1] = 1
    sources: list[Source] = Field(default_factory=list, max_length=1000)


class DatasetResult(Strict):
    episodes: list[Episode]
    quality: dict[str, Any]


def safe_path(root: Path, relative: str) -> Path:
    candidate = Path(relative)
    if candidate.is_absolute() or ".." in candidate.parts or str(candidate) != relative:
        raise DataError("来源路径必须规范且位于已授权根目录")
    root = root.resolve()
    path = root / candidate
    if not path.resolve().is_relative_to(root):
        raise DataError("来源路径越界")
    for parent in [path, *path.parents]:
        if parent == root:
            break
        if parent.is_symlink():
            raise DataError("不接受符号链接来源")
    return path


def load_manifest(path: Path) -> DataManifest:
    return DataManifest.model_validate_json(path.read_text())


def visible_evidence(payload: dict[str, Any], seq: int) -> VisibleTestEvidence:
    code = payload.get("exit_code")
    if type(code) is not int:
        raise DataError("测试退出码缺失或不是整数")
    output = str(payload.get("output", ""))
    passed = re.search(r"(\d+) passed", output)
    failed = re.search(r"(\d+) failed", output)
    return VisibleTestEvidence(
        exit_code=code,
        source_event_seq=seq,
        passed_tests=int(passed[1]) if passed else None,
        total_tests=(int(passed[1]) if passed else 0) + (int(failed[1]) if failed else 0)
        if passed or failed
        else None,
    )


def _tool_payload(value: Any) -> dict[str, Any]:
    if isinstance(value, dict) and "tool_call_id" in value:
        content = value.get("content")
        if not isinstance(content, str):
            raise DataError("工具结果内容必须为字符串")
        try:
            return dict(json.loads(content))
        except (ValueError, TypeError):
            raise DataError("工具消息必须有结构化公开结果") from None
    if isinstance(value, str):
        try:
            return dict(json.loads(value))
        except (ValueError, TypeError):
            raise DataError("工具结果必须是JSON对象") from None
    if not isinstance(value, dict):
        raise DataError("无效工具结果")
    return value


def convert_events(
    events: list[dict[str, Any]],
    task: PublicTask,
    source_hash: str,
    origin: Literal["real_agent", "engineering_fixture"],
) -> Episode:
    if not events:
        raise DataError("空事件文件")
    if any(e.get("schema_version") != 1 for e in events):
        raise DataError("未经核查的轨迹schema版本")
    run_ids = {e.get("run_id") for e in events}
    if len(run_ids) != 1 or None in run_ids:
        raise DataError("来源文件必须是单一run_id")
    sequences = [e["seq"] for e in events]
    if any(type(n) is not int for n in sequences) or sequences != sorted(set(sequences)):
        raise DataError("事件顺序重复或损坏")
    if origin == "real_agent" and any(
        e.get("execution_kind") in {"test_fixture", "engineering_fixture"} for e in events
    ):
        raise DataError("工程夹具不能声明为真实运行")
    for e in events:
        if (
            e.get("kind") == "run_start"
            and isinstance(e.get("task"), str)
            and e["task"] != task.task_id
        ):
            raise DataError("控制器任务身份不匹配")
    status: Status = "incomplete"
    for event in events:
        if event.get("kind") == "run_end":
            status = event.get("status", "incomplete")
        elif event.get("kind") == "run_error":
            status = "budget_exhausted" if event.get("error_type") == "BudgetExceeded" else "error"
    if status not in {"passed", "failed", "error", "timeout", "budget_exhausted", "incomplete"}:
        raise DataError("未知控制器终局状态")
    pending: dict[str, Action] = {}
    bindings: dict[str, str] = {}
    completed: set[str] = set()
    observed = [VisibleMessage(role="user", content=task.issue)]
    transitions = []
    signatures = set()
    latest_test: VisibleTestEvidence | None = None
    for event in events:
        kind = event.get("kind")
        seq = event["seq"]
        if kind == "model_end":
            # 不读取content、reasoning_content、model_start.messages或llm_output。
            message = event.get("message")
            if not isinstance(message, dict):
                continue
            if message.get("invalid_tool_calls"):
                raise DataError("模型存在不可解析工具调用")
            for call in message.get("tool_calls", []):
                if len(pending) >= 64:
                    raise DataError("单轨迹超过64动作研究上限")
                if not isinstance(call, dict) or set(call) - {"id", "name", "args", "type"}:
                    raise DataError("工具调用模式异常")
                action = Action(tool=call["name"], args=call["args"], call_id=call["id"])
                if action.call_id in pending:
                    raise DataError("重复模型工具调用标识")
                pending[action.call_id] = action
        elif kind == "tool_start":
            try:
                args = json.loads(event.get("input", "{}"))
            except (ValueError, TypeError):
                raise DataError("工具输入不是JSON对象") from None
            matches = [
                key
                for key, a in pending.items()
                if key not in completed
                and key not in bindings.values()
                and a.tool == event.get("name")
                and a.args == args
            ]
            if len(matches) != 1:
                raise DataError("无法唯一关联模型动作与控制器工具执行")
            bindings[event["call_id"]] = matches[0]
        elif kind in {"tool_end", "tool_error"}:
            key = bindings.get(event["call_id"])
            if key is None:
                raise DataError("工具结果没有受审计的动作来源")
            if key in completed:
                raise DataError("同一工具重复结束事件")
            action = pending[key]
            raw_output = event.get("output")
            if (
                isinstance(raw_output, dict)
                and "tool_call_id" in raw_output
                and raw_output["tool_call_id"] != key
            ):
                raise DataError("工具响应标识与动作不一致")
            payload = (
                {"error": str(event.get("error", "工具失败"))}
                if kind == "tool_error"
                else _tool_payload(event.get("output"))
            )
            result = ToolResult(payload=payload, controller_event_seq=seq)
            if action.tool == "run_tests" and type(payload.get("exit_code")) is int:
                latest_test = visible_evidence(payload, seq)
            signature = action.wire()
            duplicate = signature in signatures
            signatures.add(signature)
            next_observed = [
                *observed,
                VisibleMessage(
                    role="tool",
                    content=json.dumps(
                        {"action": json.loads(signature), "result": result.payload},
                        ensure_ascii=False,
                    ),
                ),
            ]
            transitions.append(
                Transition(
                    task=task,
                    observation=list(observed),
                    action=action,
                    tool_result=result,
                    next_observation=next_observed,
                    terminal_status=status,
                    invalid_action=not action.valid(),
                    duplicate_action=duplicate,
                    test_evidence=latest_test,
                )
            )
            observed = next_observed
            completed.add(key)
        elif kind == "visible_verification":
            latest_test = visible_evidence(event, seq)
            # 控制器在最后动作之后进行的可见验证，作为该轨迹末端证据，绝不回灌先前输入。
            if transitions:
                transitions[-1] = transitions[-1].model_copy(update={"test_evidence": latest_test})
    if pending.keys() - completed:
        raise DataError("存在没有结果的在途动作，不能作监督样本")
    return Episode(
        run_id=str(next(iter(run_ids))),
        task=task,
        transitions=transitions,
        status=status,
        source_sha256=source_hash,
        origin=origin,
    )


def build_dataset(
    manifest: DataManifest,
    root: Path,
    *,
    selection: Literal["all", "success", "failure"] = "all",
    allow_fixtures: bool = False,
) -> DatasetResult:
    catalog = {row.task_id: row for row in load_catalog()}
    holdout = {
        fingerprint(
            sorted(re.sub(r"\s+", "", text) for text in load_task(row.path).sources.values())
        )
        for row in catalog.values()
        if row.split == "test"
    }
    family_split: dict[str, str] = {}
    source_split: dict[str, str] = {}
    content_split: dict[str, str] = {}
    seen = set()
    episodes = []
    quality: dict[str, Any] = {
        "sources": len(manifest.sources),
        "duplicate_episodes": 0,
        "empty_trajectories": 0,
        "invalid_actions": 0,
        "duplicate_actions": 0,
        "rejected": [],
    }
    raw_total = 0
    for entry in manifest.sources:
        spec = load_task(safe_path(root, entry.task_path))
        row = catalog.get(spec.task_id)
        normalized = fingerprint(sorted(re.sub(r"\s+", "", text) for text in spec.sources.values()))
        if entry.split != "test" and normalized in holdout:
            raise DataError("已知独立测试源码不能通过重命名或空白变体加入训练")
        if row and (entry.family != row.family or (entry.split == "test") != (row.split == "test")):
            raise DataError("本地固定开发/测试任务或家族被重新标记")
        for mapping, key in [(family_split, entry.family), (source_split, normalized)]:
            if key in mapping and mapping[key] != entry.split:
                raise DataError("任务家族/初始源码跨训练与测试分区")
            mapping[key] = entry.split
        path = safe_path(root, entry.trajectory)
        if path.stat().st_size > 16 * 1024 * 1024:
            raise DataError("轨迹超过16MiB")
        raw_total += path.stat().st_size
        if raw_total > 64 * 1024 * 1024:
            raise DataError("数据版本原始轨迹总量超过64MiB")
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry.sha256:
            raise DataError("授权来源摘要变化")
        task = PublicTask(
            task_id=spec.task_id,
            version=spec.version,
            family=entry.family,
            split=entry.split,
            issue=spec.issue,
            initial_sources_hash=fingerprint(spec.sources),
        )
        if entry.origin == "engineering_fixture" and not allow_fixtures:
            raise DataError("正式数据不接受工程夹具")
        try:
            lines = raw.decode().splitlines()
            if len(lines) > 10000 or any(len(line.encode()) > 256000 for line in lines):
                raise DataError("事件规模超过边界")
            events = [json.loads(line) for line in lines if line.strip()]
            episode = convert_events(events, task, entry.sha256, entry.origin)
            checked = []
            for transition in episode.transitions:
                action = transition.action
                allowed = (
                    set(spec.sources)
                    if action.tool == "replace_source"
                    else set(spec.sources) | set(spec.visible_tests)
                )
                invalid = transition.invalid_action or (
                    "path" in action.args and action.args["path"] not in allowed
                )
                checked.append(transition.model_copy(update={"invalid_action": invalid}))
            episode = episode.model_copy(update={"transitions": checked})
            if len(episode.model_dump_json().encode()) > 4 * 1024 * 1024:
                raise DataError("展开后单轨迹超过4MiB")
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            quality["rejected"].append(
                {
                    "source": entry.trajectory,
                    "reason": type(exc).__name__
                    + (": " + str(exc) if isinstance(exc, DataError) else ""),
                }
            )
            continue
        signature = fingerprint(
            [
                spec.sources,
                [t.action.wire() for t in episode.transitions],
                [t.tool_result.payload for t in episode.transitions],
                episode.status,
            ]
        )
        if signature in content_split and content_split[signature] != entry.split:
            raise DataError("重复轨迹跨分区")
        content_split[signature] = entry.split
        if signature in seen:
            quality["duplicate_episodes"] += 1
            continue
        seen.add(signature)
        if not episode.transitions:
            quality["empty_trajectories"] += 1
        quality["invalid_actions"] += sum(t.invalid_action for t in episode.transitions)
        quality["duplicate_actions"] += sum(t.duplicate_action for t in episode.transitions)
        success = episode.status == "passed" and confirmed_visible_pass(episode)
        if selection == "success" and not success or selection == "failure" and success:
            continue
        episodes.append(episode)
    quality["episodes"] = len(episodes)
    quality["transitions"] = sum(len(e.transitions) for e in episodes)
    quality["trainable"] = (
        any(
            e.origin == "real_agent"
            and e.task.split == "train"
            and e.status == "passed"
            and confirmed_visible_pass(e)
            for e in episodes
            if e.transitions
        )
        and not quality["rejected"]
    )
    return DatasetResult(episodes=episodes, quality=quality)


def write_dataset(result: DatasetResult, output: Path) -> None:
    if output.exists():
        raise DataError("不能覆盖已有数据版本")
    encoded = {
        split: "".join(e.model_dump_json() + "\n" for e in result.episodes if e.task.split == split)
        for split in ("train", "validation", "test")
    }
    if any(len(value.encode()) > 32 * 1024 * 1024 for value in encoded.values()):
        raise DataError("导出分区超过32MiB")
    output.mkdir(parents=True, mode=0o700)
    for split in ("train", "validation", "test"):
        path = output / (split + ".jsonl")
        path.write_text(encoded[split])
        path.chmod(0o600)
    (output / "quality.json").write_text(json.dumps(result.quality, ensure_ascii=False, indent=2))
    files = {
        name: hashlib.sha256((output / name).read_bytes()).hexdigest()
        for name in ("train.jsonl", "validation.jsonl", "test.jsonl")
    }
    (output / "dataset_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "files": files,
                "rejected_sources": len(result.quality["rejected"]),
                "origin": "authorized_visible_pipeline",
                "provenance_note": "调用者授权声明与哈希绑定，不是加密签名或真实性证明",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def read_episodes(path: Path, split: Split) -> list[Episode]:
    meta = path.parent / "dataset_manifest.json"
    if path.is_symlink() or not meta.is_file() or meta.is_symlink():
        raise DataError("缺少可信导出数据版本清单")
    receipt = json.loads(meta.read_text())
    if (
        path.name != split + ".jsonl"
        or receipt.get("rejected_sources") != 0
        or receipt.get("files", {}).get(path.name) != hashlib.sha256(path.read_bytes()).hexdigest()
    ):
        raise DataError("数据分区、摘要或质量记录不匹配")
    if path.stat().st_size > 32 * 1024 * 1024:
        raise DataError("数据文件超过32MiB")
    rows = [
        Episode.model_validate_json(line) for line in path.read_text().splitlines() if line.strip()
    ]
    if any(e.task.split != split or e.origin != "real_agent" for e in rows):
        raise DataError("训练/验证/测试文件或真实来源不匹配")
    return rows
