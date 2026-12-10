"""GRPO数值校验与官方TRL单轮决策入口；没有宣称完整多轮交互式RL。"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import statistics
from pathlib import Path
from typing import Any

from pydantic import Field

from algorithms.contracts import TaskSpec
from configs.settings import Settings
from sandbox.docker import bounded_run
from training.artifacts import write_json
from training.contracts import DataError, Strict, fingerprint
from training.model_registry import dependencies, file_hash
from training.rollout import initial_observation, run_candidate
from training.sft import SFTConfig, action_prompt, local_components


def group_advantages(rewards: list[float]) -> list[float]:
    if len(rewards) < 2 or any(not math.isfinite(x) for x in rewards):
        raise DataError("组需至少两个有限奖励")
    std = statistics.stdev(rewards)  # 与TRL 0.24的torch.std默认样本标准差对应。
    return (
        [0.0] * len(rewards)
        if std < 1e-12
        else [(x - statistics.mean(rewards)) / (std + 1e-4) for x in rewards]
    )


def clipped_objective(
    new_logp: list[float],
    old_logp: list[float],
    reference_logp: list[float],
    mask: list[int],
    advantage: float,
    *,
    epsilon: float = 0.2,
    beta: float = 0.04,
) -> float:
    if not 0 < epsilon < 1 or beta < 0 or not math.isfinite(advantage) or not math.isfinite(beta):
        raise DataError("损失参数非法")
    if (
        not new_logp
        or not len(new_logp) == len(old_logp) == len(reference_logp) == len(mask)
        or not sum(mask)
    ):
        raise DataError("token张量/掩码不一致或为空")
    if any(type(m) is not int or m not in (0, 1) for m in mask):
        raise DataError("仅动作token可参与损失")
    values = []
    for new, old, ref, m in zip(new_logp, old_logp, reference_logp, mask, strict=True):
        if not all(math.isfinite(x) for x in (new, old, ref)):
            raise DataError("概率不有限")
        if not m:
            continue
        try:
            ratio = math.exp(new - old)
            d = ref - new
            kl = math.expm1(d) - d
        except OverflowError as exc:
            raise DataError("概率比数值溢出") from exc
        values.append(
            -min(ratio * advantage, max(1 - epsilon, min(1 + epsilon, ratio)) * advantage)
            + beta * kl
        )
    return statistics.mean(values)


class GRPOConfig(Strict):
    sft: SFTConfig = Field(default_factory=lambda: SFTConfig(device="cuda"))
    group_size: int = Field(default=2, ge=2, le=8)
    max_completion_tokens: int = Field(default=128, ge=16, le=512)
    beta: float = Field(default=0.04, ge=0, le=1, allow_inf_nan=False)
    epsilon: float = Field(default=0.2, gt=0, lt=1, allow_inf_nan=False)
    temperature: float = Field(default=0.8, gt=0, le=2, allow_inf_nan=False)


def validate_rl_tasks(tasks: list[tuple[TaskSpec, str, str]], max_examples: int) -> None:
    from evaluation.catalog import load_catalog
    from evaluation.task_loader import load_task

    catalog = {row.task_id: row for row in load_catalog() if row.split == "dev"}
    if not tasks or len(tasks) > max_examples:
        raise DataError("需非空固定小规模训练子集")
    if len({task.task_id for task, _, _ in tasks}) != len(tasks):
        raise DataError("重复任务ID")
    for task, family, split in tasks:
        row = catalog.get(task.task_id)
        if split != "train" or row is None or family != row.family or task != load_task(row.path):
            raise DataError("RL只接受预注册未修改的开发任务；禁止测试任务或重命名变体")


def freeze_training_images(
    tasks: list[tuple[TaskSpec, str, str]],
) -> tuple[list[tuple[TaskSpec, str, str]], dict[str, str]]:
    """在加载模型前冻结奖励镜像；同组及后续候选直接使用摘要，拒绝可变标签漂移。"""
    docker = shutil.which("docker")
    if not docker:
        raise DataError("缺少Docker，禁止宿主执行目标代码")
    digests: dict[str, str] = {}
    for task, _, _ in tasks:
        if task.image in digests:
            continue
        code, value = bounded_run(
            [docker, "image", "inspect", "--format", "{{.Id}}", task.image], 10
        )
        digest = value.strip()
        if code or not re.fullmatch(r"sha256:[a-f0-9]{64}", digest):
            raise DataError("奖励环境镜像不可用或摘要缺失，不自动拉取镜像")
        digests[task.image] = digest
    return [
        (task.model_copy(update={"image": digests[task.image]}), family, split)
        for task, family, split in tasks
    ], digests


def train_single_step(
    config: GRPOConfig, tasks: list[tuple[TaskSpec, str, str]], output: Path
) -> dict[str, Any]:
    if os.environ.get("WORLD_SIZE", "1") != "1":
        raise DataError("本期只支持单进程GRPO")
    if dependencies(rl=True)["blockers"]:
        raise DataError("；".join(dependencies(rl=True)["blockers"]))
    if config.sft.device != "cuda":
        raise DataError("本期TRL训练入口限定已准备的本地NVIDIA CUDA环境")
    validate_rl_tasks(tasks, config.sft.max_examples)
    if output.exists():
        raise DataError("不能覆盖已有训练目录")
    tasks, image_digests = freeze_training_images(tasks)
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import set_seed
    from trl import GRPOConfig as OfficialConfig
    from trl import GRPOTrainer

    set_seed(config.sft.seed)
    model, tokenizer, hashes = local_components(config.sft)
    lookup = {t.task_id: (t, family) for t, family, _ in tasks}
    rows = []
    for task, _, _ in tasks:
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": action_prompt(task.issue, initial_observation(task))}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if len(tokenizer.encode(prompt, add_special_tokens=False)) > config.sft.max_length:
            raise DataError("RL prompt超长，不允许框架静默截断环境信息")
        rows.append({"prompt": prompt, "task_id": task.task_id})
    output.mkdir(parents=True, mode=0o700)
    rollout_file = output / "visible_rollouts.jsonl"
    rollout_file.touch(mode=0o600)

    def rewards(
        completions: list[str],
        task_id: list[str],
        completion_ids: list[list[int]] | None = None,
        prompts: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        if len(completions) != len(task_id):
            raise DataError("框架候选与任务身份不一致")
        scores = []
        for i, (text, key) in enumerate(zip(completions, task_id, strict=True)):
            if key not in lookup:
                raise DataError("未知奖励任务")
            task, family = lookup[key]
            result = run_candidate(
                task,
                Settings(model="local-grpo", command_timeout_seconds=30),
                text,
                family=family,
                total_tokens=(
                    len(completion_ids[i])
                    + len(tokenizer.encode(prompts[i], add_special_tokens=False))
                )
                if completion_ids is not None and prompts is not None
                else None,
            )
            with rollout_file.open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "task_id": key,
                            "output_tokens": len(completion_ids[i])
                            if completion_ids is not None
                            else None,
                            **result,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            if result["reward"] is None:
                raise DataError("环境异常，停止更新而不是删除失败样本")
            scores.append(result["reward"])
        return scores

    manifest = {
        "kind": "grpo_single_step",
        "status": "started",
        "base_files": hashes,
        "image_digests": image_digests,
        "config": config.model_dump(),
        "data_hash": fingerprint([t.model_dump() for t, _, _ in tasks]),
        "trained_families": sorted({f for _, f, _ in tasks}),
        "validation_families": [],
        "full_multi_turn_agentic_rl": False,
        "test_set_used": False,
    }
    primary: BaseException | None = None
    try:
        args = OfficialConfig(
            output_dir=str(output / "checkpoints"),
            max_steps=config.sft.max_steps,
            per_device_train_batch_size=config.group_size,
            gradient_accumulation_steps=1,
            num_generations=config.group_size,
            max_completion_length=config.max_completion_tokens,
            max_prompt_length=config.sft.max_length,
            temperature=config.temperature,
            beta=config.beta,
            epsilon=config.epsilon,
            loss_type="grpo",
            scale_rewards="group",
            learning_rate=config.sft.learning_rate,
            seed=config.sft.seed,
            save_steps=1,
            save_total_limit=2,
            logging_steps=1,
            report_to="none",
            push_to_hub=False,
            use_vllm=False,
            fp16=False,
            bf16=False,
            save_safetensors=True,
            remove_unused_columns=False,
        )
        trainer = GRPOTrainer(
            model=model,
            args=args,
            train_dataset=Dataset.from_list(rows),
            processing_class=tokenizer,
            reward_funcs=rewards,
            peft_config=LoraConfig(
                task_type="CAUSAL_LM",
                r=config.sft.lora_rank,
                lora_alpha=config.sft.lora_alpha,
                target_modules=config.sft.target_modules,
                bias="none",
            ),
        )
        trainer.train()
        if trainer.state.global_step < 1:
            raise DataError("没有实际策略更新")
        trainer.save_model(str(output / "adapter"))
        tokenizer.save_pretrained(output / "adapter")
        manifest.update(
            status="trained",
            global_step=trainer.state.global_step,
            log_history=trainer.state.log_history,
            adapter_files={
                p.name: file_hash(p) for p in (output / "adapter").iterdir() if p.is_file()
            },
        )
        return manifest
    except BaseException as exc:
        primary = exc
        manifest.update(status="failed", error_type=type(exc).__name__)
        raise
    finally:
        write_json(output / "training_manifest.json", manifest, primary)
