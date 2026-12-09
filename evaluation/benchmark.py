"""评测命令行：默认预检，付费执行需要针对冻结计划的显式授权。"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from evaluation.contracts import EvaluationRecord, ExperimentConfig
from evaluation.report import write_report
from evaluation.runner import prepare_plan, run_experiment
from evaluation.task_loader import load_task
from sandbox.docker import DockerSandbox


def probe_environment(config: ExperimentConfig, *, limit: int = 5) -> dict[str, Any]:
    if config.benchmark == "swebench":
        from evaluation.swebench_adapter import preflight

        check = preflight(
            Path(config.swe_official_checkout) if config.swe_official_checkout else None
        )
        return {
            "kind": "environment_probe",
            "provider_requests": 0,
            "not_model_evaluation": True,
            "official_preflight": check,
            "instance_ids": config.swe_instance_ids[:limit],
        }
    rows: list[dict[str, Any]] = []
    for path in config.tasks[:limit]:
        task = load_task(Path(path))
        if not shutil.which("docker"):
            rows.append({"task_id": task.task_id, "status": "blocked", "reason": "未找到Docker"})
            continue
        try:
            settings = config.settings.model_copy(update={"image": task.image})
            with DockerSandbox(settings, isolated_tests=True) as sandbox:
                sandbox.install_task(task)
                syntax = sandbox.check_syntax()
                visible = sandbox.run_visible_tests()
            rows.append(
                {
                    "task_id": task.task_id,
                    "status": "environment_checked",
                    "syntax": syntax,
                    "visible": visible,
                }
            )
        except Exception as exc:
            rows.append({"task_id": task.task_id, "status": "blocked", "reason": str(exc)})
    return {
        "kind": "environment_probe",
        "provider_requests": 0,
        "tasks": rows,
        "not_model_evaluation": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="可复现智能体评测：默认无密钥预检")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorize-paid-run", default=None)
    parser.add_argument("--probe-environment", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    config = ExperimentConfig.model_validate_json(args.config.read_text())
    plan = prepare_plan(config)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.execute and args.dry_run:
        parser.error("预检与正式执行不能同时选择")
    if args.report_only:
        records = [
            EvaluationRecord.model_validate_json(line)
            for line in (args.output / "results.jsonl").read_text().splitlines()
            if line.strip()
        ]
        saved_config = json.loads((args.output / "experiment_config.json").read_text())
        if saved_config["fingerprint"] != plan["fingerprint"]:
            raise ValueError("报告配置与已保存实验指纹不一致")
        kind = (
            "real_model"
            if saved_config.get("execution_kind") == "agent_run"
            else ("dry_run" if saved_config.get("dry_run") else "engineering_fixture")
        )
        write_report(
            records,
            args.output,
            metadata={"result_kind": kind, "fingerprint": plan["fingerprint"]},
        )
        return
    if args.execute:
        records = run_experiment(config, args.output, authorization=args.authorize_paid_run)
        write_report(
            records,
            args.output,
            metadata={"result_kind": "real_model", "fingerprint": plan["fingerprint"]},
        )
        return
    manifest = args.output / "experiment_config.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if not old.get("dry_run") or old["fingerprint"] != plan["fingerprint"]:
            raise ValueError("不能用预检覆盖已有正式实验或不同配置")
    manifest.write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    (args.output / "preflight.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2))
    if args.probe_environment:
        (args.output / "environment_probe.json").write_text(
            json.dumps(probe_environment(config), ensure_ascii=False, indent=2)
        )
    (args.output / "results.jsonl").touch(exist_ok=True)
    write_report(
        [],
        args.output,
        metadata={
            "result_kind": "dry_run",
            "fingerprint": plan["fingerprint"],
            "forecast": plan["forecast"],
            "paid_run_authorized": False,
        },
    )
    print(
        json.dumps(
            {"fingerprint": plan["fingerprint"], **plan["forecast"]}, ensure_ascii=False, indent=2
        )
    )
    print("仅预检；正式付费评测尚未获授权，不调用模型。")


if __name__ == "__main__":
    main()
