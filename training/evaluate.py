"""固定独立测试集的格式/动作评测；任务成功必须另经真实环境终局裁判。"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from training.contracts import DataError, fingerprint
from training.inference import LocalPolicy, validate_artifact
from training.sft import SFTConfig, SFTExample


def metrics(
    rows: list[SFTExample],
    predictions: list[dict[str, Any]],
    outcomes: dict[str, bool] | None = None,
) -> dict[str, Any]:
    if len(rows) != len(predictions) or any(
        row.task_id != p["task_id"] for row, p in zip(rows, predictions, strict=True)
    ):
        raise DataError("预测与固定样本身份不匹配")
    n = len(rows)
    valid = sum(p["valid_format"] is True for p in predictions)
    accurate = sum(
        p["action"] == json.loads(row.completion) for row, p in zip(rows, predictions, strict=True)
    )
    unique = {row.task_id for row in rows}
    if outcomes is not None and set(outcomes) != unique:
        raise DataError("终局结果不能删除失败或缺失任务")

    def observed(field: str) -> dict[str, Any]:
        values = [p[field] for p in predictions if p.get(field) is not None]
        return {
            "observed": len(values),
            "missing": n - len(values),
            "total": sum(values) if len(values) == n and n else None,
        }

    return {
        "examples": n,
        "tasks": len(unique),
        "format_valid_rate": valid / n if n else None,
        "tool_action_exact_match_rate": accurate / n if n else None,
        "task_success_rate": sum(outcomes.values()) / len(unique)
        if outcomes is not None and unique
        else None,
        "success_missing_reason": "未提供独立真实终局裁判" if outcomes is None else None,
        "input_tokens": observed("input_tokens"),
        "output_tokens": observed("output_tokens"),
        "failure_types": dict(Counter(p["error_type"] for p in predictions if p.get("error_type"))),
        "exact_match_is_demonstrator_agreement_not_unique_correctness": True,
    }


def compare(
    config: SFTConfig,
    rows: list[SFTExample],
    output: Path,
    *,
    sft_checkpoint: Path | None = None,
    grpo_checkpoint: Path | None = None,
) -> dict[str, Any]:
    if not rows or any(r.split != "test" for r in rows):
        raise DataError("比较必须使用非空独立测试集")
    if len(rows) > config.max_examples:
        raise DataError("测试子集超出预定上限")
    variants: dict[str, Path | None] = {"base": None}
    if sft_checkpoint:
        variants["sft"] = sft_checkpoint
    if grpo_checkpoint:
        variants["grpo"] = grpo_checkpoint
    for name, checkpoint in variants.items():
        if checkpoint is None:
            continue
        meta = validate_artifact(checkpoint, config, kind="grpo" if name == "grpo" else "sft")
        if {r.family for r in rows} & set(meta["trained_families"] + meta["validation_families"]):
            raise DataError("训练/验证家族与独立测试集交叉")
    if output.exists():
        raise DataError("不能覆盖历史对照实验")
    output.mkdir(parents=True, mode=0o700)
    report: dict[str, Any] = {
        "protocol": "offline_visible_action_prediction",
        "dataset_hash": fingerprint([r.model_dump() for r in rows]),
        "config": config.model_dump(),
        "models": {},
        "full_coding_agent_success_not_measured": True,
    }
    for name, checkpoint in variants.items():
        policy = LocalPolicy(
            config, checkpoint=checkpoint, kind="grpo" if name == "grpo" else "sft"
        )
        predictions = [policy.predict(row) for row in rows]
        del policy
        report["models"][name] = metrics(rows, predictions)
        p = output / (name + "_predictions.jsonl")
        p.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions))
        p.chmod(0o600)
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def compare_environments(
    config: SFTConfig,
    tasks: list[tuple[Any, str]],
    output: Path,
    *,
    sft_checkpoint: Path | None = None,
    grpo_checkpoint: Path | None = None,
) -> dict[str, Any]:
    """单工具决策修复任务成功率；独立隐藏裁判仅用于评测，从不进入训练输入。"""
    import re
    import shutil
    import time

    from configs.settings import Settings
    from evaluation.catalog import load_catalog
    from evaluation.task_loader import load_task
    from sandbox.docker import bounded_run
    from training.rollout import initial_observation, run_candidate
    from training.sft import action_prompt

    if not tasks or len(tasks) > config.max_examples:
        raise DataError("需固定小规模独立任务集")
    catalog = {r.task_id: r for r in load_catalog() if r.split == "test"}
    prepared = []
    docker = shutil.which("docker")
    if not docker:
        raise DataError("没有Docker，不能进行真实任务成功率评测")
    images = {}
    for task, family in tasks:
        if (
            task.task_id not in catalog
            or family != catalog[task.task_id].family
            or task != load_task(catalog[task.task_id].path)
        ):
            raise DataError("环境比较只接受目录中未修改的独立测试任务")
        if task.image not in images:
            code, value = bounded_run(
                [docker, "image", "inspect", "--format", "{{.Id}}", task.image], 10
            )
            if code or not re.fullmatch(r"sha256:[a-f0-9]{64}", value.strip()):
                raise DataError("评测镜像必须已构建并固定摘要")
            images[task.image] = value.strip()
        prepared.append((task.model_copy(update={"image": images[task.image]}), family))
    variants: dict[str, Path | None] = {"base": None}
    if sft_checkpoint:
        variants["sft"] = sft_checkpoint
    if grpo_checkpoint:
        variants["grpo"] = grpo_checkpoint
    for kind, path in variants.items():
        if path:
            meta = validate_artifact(path, config, kind="grpo" if kind == "grpo" else "sft")
            if {f for _, f in prepared} & set(
                meta["trained_families"] + meta["validation_families"]
            ):
                raise DataError("模型已用测试家族训练/调参")
    if output.exists():
        raise DataError("不能覆盖环境评测版本")
    output.mkdir(parents=True, mode=0o700)
    report: dict[str, Any] = {
        "protocol": "single_action_repair_with_fresh_hidden_judge",
        "task_hash": fingerprint([t.model_dump() for t, _ in prepared]),
        "image_digests": images,
        "generation": {"do_sample": False, "max_new_tokens": 128},
        "models": {},
        "full_multi_turn_agent_score": False,
    }
    for kind, path in variants.items():
        policy = LocalPolicy(config, checkpoint=path, kind="grpo" if kind == "grpo" else "sft")
        records = []
        for task, family in prepared:
            row = SFTExample(
                task_id=task.task_id,
                family=family,
                split="test",
                completion="{}",
                source_hash=fingerprint(task.model_dump()),
                initial_sources_hash=fingerprint(task.sources),
                prompt=action_prompt(task.issue, initial_observation(task)),
            )
            started = time.monotonic()
            prediction = policy.predict(row)
            outcome = run_candidate(
                task,
                Settings(model="local-evaluation", command_timeout_seconds=30),
                json.dumps(prediction["action"]) if prediction["action"] else "invalid",
                split="test",
                family=family,
                final_judge=True,
                total_tokens=(prediction["input_tokens"] + prediction["output_tokens"])
                if prediction["input_tokens"] is not None
                and prediction["output_tokens"] is not None
                else None,
            )
            records.append({**prediction, **outcome, "elapsed_seconds": time.monotonic() - started})
        del policy
        valid = [r for r in records if r["status"] != "environment_error"]
        report["models"][kind] = {
            "tasks": len(records),
            "resolved_rate": sum(r["resolved"] is True for r in records) / len(records),
            "valid_environment_tasks": len(valid),
            "valid_environment_resolved_rate": sum(r["resolved"] is True for r in valid)
            / len(valid)
            if valid
            else None,
            "format_valid_rate": sum(r["valid_format"] for r in records) / len(records),
            "tool_action_exact_match_rate": None,
            "failure_types": dict(Counter(r["error_type"] for r in records if r["error_type"])),
        }
        p = output / (kind + "_results.jsonl")
        p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        p.chmod(0o600)
    (output / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report
