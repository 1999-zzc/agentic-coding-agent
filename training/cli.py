"""独立训练研究CLI；默认预检，只使用本地模型和授权数据。"""

import argparse
import json
from pathlib import Path

from training.contracts import DataError
from training.data import build_dataset, load_manifest, read_episodes, write_dataset
from training.hardware import memory_estimate, probe
from training.sft import SFTConfig, examples, preflight, train_sft


def main() -> None:
    p = argparse.ArgumentParser(description="小规模动作SFT/单轮GRPO研究；不调用付费服务")
    p.add_argument(
        "command", choices=["hardware", "prepare", "sft", "grpo", "evaluate", "env-evaluate"]
    )
    p.add_argument("--config", type=Path, default=Path("training/configs/sft_smoke.json"))
    p.add_argument("--manifest", type=Path)
    p.add_argument("--source-root", type=Path, default=Path.cwd())
    p.add_argument("--data", type=Path)
    p.add_argument("--validation", type=Path)
    p.add_argument("--selection", choices=["all", "success", "failure"], default="all")
    p.add_argument("--output", type=Path, default=Path("runs/training"))
    p.add_argument("--sft-checkpoint", type=Path)
    p.add_argument("--grpo-checkpoint", type=Path)
    p.add_argument("--task-ids", nargs="*")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true", help="明确运行本地计算；没有云服务或自动下载")
    a = p.parse_args()
    try:
        if a.execute and a.dry_run:
            raise DataError("预检与执行不能同时指定")
        if a.command == "hardware":
            print(
                json.dumps(
                    {"hardware": probe(), "estimate": memory_estimate()},
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if a.command == "prepare":
            if a.manifest is None:
                raise DataError("需要明确授权来源manifest，不自动扫描私有轨迹")
            result = build_dataset(load_manifest(a.manifest), a.source_root, selection=a.selection)
            print(json.dumps(result.quality, ensure_ascii=False, indent=2))
            if a.execute:
                from training.reward import score_episode

                rewarded = []
                for e in result.episodes:
                    transitions = [t.model_copy(update={"reward": 0.0}) for t in e.transitions]
                    if transitions:
                        transitions[-1] = transitions[-1].model_copy(
                            update={"reward": score_episode(e)["reward"]}
                        )
                    rewarded.append(e.model_copy(update={"transitions": transitions}))
                write_dataset(result.model_copy(update={"episodes": rewarded}), a.output)
            return
        if a.command == "grpo":
            from evaluation.catalog import select_tasks
            from evaluation.task_loader import load_task
            from training.grpo import GRPOConfig, train_single_step
            from training.model_registry import dependencies

            rl_cfg = GRPOConfig.model_validate_json(a.config.read_text())
            entries = select_tasks("dev", task_ids=a.task_ids) if a.task_ids else []
            state = {
                "mode": "single_tool_decision_grpo",
                "dependencies": dependencies(rl=True),
                "tasks": len(entries),
                "max_steps": rl_cfg.sft.max_steps,
                "group_size": rl_cfg.group_size,
                "generated_completions_cap": rl_cfg.sft.max_steps * rl_cfg.group_size,
                "generated_tokens_cap": rl_cfg.sft.max_steps
                * rl_cfg.group_size
                * rl_cfg.max_completion_tokens,
                "full_multi_turn_rl": False,
                "paid_resources": False,
                "training_executed": False,
            }
            print(json.dumps(state, ensure_ascii=False, indent=2))
            if a.execute:
                train_single_step(
                    rl_cfg, [(load_task(r.path), r.family, "train") for r in entries], a.output
                )
            return
        cfg = SFTConfig.model_validate_json(a.config.read_text())
        if a.command == "sft":
            train = (
                examples(read_episodes(a.data, "train"), positive_only=cfg.positive_only)
                if a.data
                else []
            )
            validation = (
                examples(read_episodes(a.validation, "validation"), positive_only=cfg.positive_only)
                if a.validation
                else []
            )
            print(json.dumps(preflight(cfg, train, validation), ensure_ascii=False, indent=2))
            if a.execute:
                train_sft(cfg, train, validation, a.output)
        elif a.command == "evaluate":
            from training.evaluate import compare

            if a.data is None:
                raise DataError("需要独立测试数据")
            rows = examples(read_episodes(a.data, "test"), positive_only=False)
            if a.execute:
                print(
                    json.dumps(
                        compare(
                            cfg,
                            rows,
                            a.output,
                            sft_checkpoint=a.sft_checkpoint,
                            grpo_checkpoint=a.grpo_checkpoint,
                        ),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(
                    json.dumps(
                        {
                            "test_actions": len(rows),
                            "metrics": None,
                            "training_results_fabricated": False,
                        },
                        ensure_ascii=False,
                    )
                )
        else:
            from evaluation.catalog import select_tasks
            from evaluation.task_loader import load_task
            from training.evaluate import compare_environments

            entries = select_tasks("test", task_ids=a.task_ids) if a.task_ids else []
            if a.execute:
                print(
                    json.dumps(
                        compare_environments(
                            cfg,
                            [(load_task(r.path), r.family) for r in entries],
                            a.output,
                            sft_checkpoint=a.sft_checkpoint,
                            grpo_checkpoint=a.grpo_checkpoint,
                        ),
                        ensure_ascii=False,
                        indent=2,
                    )
                )
            else:
                print(
                    json.dumps(
                        {
                            "protocol": "single_action_repair",
                            "fixed_test_ids": [r.task_id for r in entries],
                            "resolved_rate": None,
                            "model_evaluation_executed": False,
                        },
                        ensure_ascii=False,
                    )
                )
    except Exception as exc:
        # Pydantic错误可能含原始输入，默认不把未审阅内容打印到终端。
        print(
            json.dumps(
                {
                    "status": "blocked",
                    "error_type": type(exc).__name__,
                    "reason": str(exc)
                    if isinstance(exc, DataError)
                    else "配置/环境不可用，检查本地文件与依赖",
                },
                ensure_ascii=False,
            )
        )
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
