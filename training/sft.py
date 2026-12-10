"""动作监督微调：只对assistant规范动作计损失，prompt与工具观察均mask。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from training.artifacts import write_json
from training.contracts import ARGS, DataError, Episode, Strict, fingerprint, public_text
from training.model_registry import ModelConfig, dependencies, file_hash, validate_snapshot
from training.reward import score_episode


class SFTConfig(Strict):
    model: ModelConfig = Field(default_factory=ModelConfig)
    device: Literal["cpu", "mps", "cuda"] = "cpu"
    seed: int = 42
    max_steps: int = Field(default=2, ge=1, le=100)
    max_length: int = Field(default=512, ge=64, le=2048)
    max_examples: int = Field(default=32, ge=1, le=256)
    learning_rate: float = Field(default=0.0001, gt=0, le=0.01, allow_inf_nan=False)
    lora_rank: int = Field(default=8, ge=1, le=64)
    lora_alpha: int = Field(default=16, ge=1, le=128)
    target_modules: list[str] = Field(default_factory=lambda: ["q_proj", "v_proj"])
    positive_only: bool = True


class SFTExample(Strict):
    task_id: str
    family: str
    split: Literal["train", "validation", "test"]
    prompt: str
    completion: str
    source_hash: str
    initial_sources_hash: str


def action_prompt(issue: str, observation: list[dict[str, Any]]) -> str:
    public_text(observation)
    public_text(issue)
    return (
        '你是受限Python编码助手。只返回一个JSON对象，格式为{"tool":"名称","args":{}}。'
        "不输出解释或推理。工具参数要求："
        + json.dumps({k: sorted(v) for k, v in ARGS.items()}, ensure_ascii=False)
        + "\n任务："
        + issue
        + "\n可见观察："
        + json.dumps(observation, ensure_ascii=False)
    )


def examples(episodes: list[Episode], *, positive_only: bool = True) -> list[SFTExample]:
    rows = []
    for episode in episodes:
        if episode.origin != "real_agent":
            raise DataError("工程夹具不能用于模型训练")
        if positive_only and (
            episode.status != "passed" or score_episode(episode)["components"]["test_pass"] == 0
        ):
            continue
        for t in episode.transitions:
            if (
                not t.action.valid()
                or t.invalid_action
                or t.duplicate_action
                or t.tool_result.payload.get("error")
            ):
                continue
            rows.append(
                SFTExample(
                    task_id=episode.task.task_id,
                    family=episode.task.family,
                    split=episode.task.split,
                    prompt=action_prompt(
                        episode.task.issue, [m.model_dump() for m in t.observation]
                    ),
                    completion=t.action.wire(),
                    source_hash=episode.source_sha256,
                    initial_sources_hash=episode.task.initial_sources_hash,
                )
            )
    return rows


def validate_splits(train: list[SFTExample], validation: list[SFTExample]) -> None:
    if not train:
        raise DataError("没有合格的真实训练动作，不能启动训练")
    if any(row.split != "train" for row in train) or any(
        row.split != "validation" for row in validation
    ):
        raise DataError("禁止把独立测试集用于训练或验证调参")
    for key in ("family", "source_hash", "task_id", "initial_sources_hash"):
        if {getattr(row, key) for row in train} & {getattr(row, key) for row in validation}:
            raise DataError("训练与验证任务/家族/轨迹交叉")


def tokenize_example(row: SFTExample, tokenizer: Any, max_length: int) -> dict[str, list[int]]:
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": row.prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer.encode(prefix, add_special_tokens=False)
    completion = tokenizer.encode(row.completion, add_special_tokens=False)
    if not completion or tokenizer.eos_token_id is None:
        raise DataError("缺少动作tokens或EOS")
    ids = inputs + completion + [tokenizer.eos_token_id]
    if len(ids) > max_length:
        raise DataError("样本超出长度，拒绝静默截断动作标签")
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": [-100] * len(inputs) + completion + [tokenizer.eos_token_id],
    }


def collate(rows: list[dict[str, list[int]]], pad_id: int) -> dict[str, Any]:
    import torch

    width = max(len(row["input_ids"]) for row in rows)
    return {
        name: torch.tensor(
            [
                row[name]
                + [(-100 if name == "labels" else pad_id if name == "input_ids" else 0)]
                * (width - len(row[name]))
                for row in rows
            ],
            dtype=torch.long,
        )
        for name in ("input_ids", "attention_mask", "labels")
    }


def preflight(
    config: SFTConfig, train: list[SFTExample], validation: list[SFTExample]
) -> dict[str, Any]:
    state = dependencies()
    blockers = list(state["blockers"])
    if os.environ.get("WORLD_SIZE", "1") != "1":
        blockers.append("本期只支持单进程训练")
    try:
        validate_splits(train, validation)
    except DataError as exc:
        blockers.append(str(exc))
    try:
        validate_snapshot(config.model)
    except (ValueError, OSError, KeyError, TypeError) as exc:
        blockers.append(type(exc).__name__ + ": " + str(exc))
    return {
        "stage": "sft",
        "ready": not blockers,
        "blockers": blockers,
        "dependencies": state,
        "train_actions": len(train),
        "validation_actions": len(validation),
        "max_steps": config.max_steps,
        "automatic_download": False,
        "paid_resources": False,
        "training_executed": False,
    }


def local_components(config: SFTConfig) -> tuple[Any, Any, dict[str, str]]:
    state = dependencies()
    if state["blockers"]:
        raise DataError("；".join(state["blockers"]))
    hashes = validate_snapshot(config.model)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if config.device == "cuda" and not torch.cuda.is_available():
        raise DataError("本地CUDA不可用，不启动远程GPU")
    if config.device == "cuda" and torch.cuda.device_count() != 1:
        raise DataError("请通过CUDA_VISIBLE_DEVICES显式选择单个本地GPU")
    if config.device == "mps" and not torch.backends.mps.is_available():
        raise DataError("当前PyTorch MPS后端不可用")
    tokenizer = AutoTokenizer.from_pretrained(
        config.model.snapshot, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model.snapshot,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.to(config.device)
    return model, tokenizer, hashes


def train_sft(
    config: SFTConfig, train: list[SFTExample], validation: list[SFTExample], output: Path
) -> dict[str, Any]:
    state = preflight(config, train, validation)
    if not state["ready"]:
        raise DataError("；".join(state["blockers"]))
    if len(train) > config.max_examples:
        raise DataError("训练样本超过小规模研究上限，需重新固定子集")
    if output.exists():
        raise DataError("不能覆盖已有训练版本")
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(config.seed)
    model, tokenizer, hashes = local_components(config)
    target = set(config.target_modules)
    if not target or not target <= {"q_proj", "v_proj", "k_proj", "o_proj"}:
        raise DataError("LoRA目标模块不在受支持集合")
    model = get_peft_model(
        model,
        LoraConfig(
            task_type="CAUSAL_LM",
            r=config.lora_rank,
            lora_alpha=config.lora_alpha,
            target_modules=config.target_modules,
            bias="none",
            lora_dropout=0.0,
        ),
    )
    training = [tokenize_example(row, tokenizer, config.max_length) for row in train]
    valid = [tokenize_example(row, tokenizer, config.max_length) for row in validation]
    output.mkdir(parents=True, mode=0o700)
    manifest = {
        "kind": "sft",
        "status": "started",
        "config": config.model_dump(),
        "data_hash": fingerprint([r.model_dump() for r in train]),
        "base_files": hashes,
        "trained_families": sorted({r.family for r in train}),
        "validation_families": sorted({r.family for r in validation}),
        "dependencies": dependencies(),
        "test_set_used": False,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "trained_source_hashes": sorted({r.initial_sources_hash for r in train}),
    }
    primary: BaseException | None = None
    try:
        args = TrainingArguments(
            output_dir=str(output / "checkpoints"),
            max_steps=config.max_steps,
            per_device_train_batch_size=1,
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=1,
            learning_rate=config.learning_rate,
            seed=config.seed,
            data_seed=config.seed,
            save_strategy="steps",
            save_steps=1,
            save_total_limit=2,
            logging_steps=1,
            report_to="none",
            push_to_hub=False,
            use_cpu=config.device == "cpu",
            fp16=False,
            bf16=False,
            remove_unused_columns=False,
            save_safetensors=True,
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=training,
            eval_dataset=valid or None,
            processing_class=tokenizer,
            data_collator=lambda rows: collate(rows, tokenizer.pad_token_id),
        )
        result = trainer.train()
        if trainer.state.global_step < 1 or not math.isfinite(float(result.training_loss)):
            raise DataError("未产生有效训练更新，不能标为训练成功")
        trainer.save_model(str(output / "adapter"))
        tokenizer.save_pretrained(output / "adapter")
        manifest.update(
            status="trained",
            global_step=trainer.state.global_step,
            metrics=result.metrics,
            log_history=trainer.state.log_history,
        )
        if valid:
            manifest["validation_metrics"] = trainer.evaluate()
        manifest["adapter_files"] = {
            p.name: file_hash(p) for p in (output / "adapter").iterdir() if p.is_file()
        }
        return manifest
    except BaseException as exc:
        primary = exc
        manifest.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        write_json(output / "training_manifest.json", manifest, primary)
