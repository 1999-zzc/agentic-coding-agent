"""稳定CLI演示：默认预检，展示可见事件、补丁和结果，不展示隐藏思维链。"""

import argparse
import json
from pathlib import Path

from configs.settings import Settings
from evaluation.task_loader import load_task
from harness.session import HarnessOptions, HarnessSession
from harness.tools import digest


def main() -> None:
    parser = argparse.ArgumentParser(description="可恢复编码助手；默认不调用模型")
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument("--task-dir", type=Path, default=Path("evaluation/tasks/off_by_one"))
    parser.add_argument("--bug", help="覆盖公开Bug描述，不改变测试或初始源码")
    parser.add_argument(
        "--strategy", choices=["react", "plan_execute", "plan_reflection", "adaptive_replanning"]
    )
    parser.add_argument("--output", type=Path, default=Path("runs/demo"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skills", action="store_true")
    parser.add_argument("--skill-mode", choices=["on_demand", "full"], default="on_demand")
    parser.add_argument("--multi-agent", action="store_true")
    parser.add_argument("--langsmith", action="store_true", help="显式允许第三方跟踪代码与轨迹")
    parser.add_argument("--approve", action="append", default=[], metavar="CALL_ID=DIGEST")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--authorize-model-use", help="预检显示的授权指纹；仅表示单次演示费用授权")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.config)
        if args.strategy:
            settings = settings.model_copy(update={"strategy": args.strategy})
        task = load_task(args.task_dir)
        if args.bug:
            from algorithms.contracts import TaskSpec

            task = TaskSpec.model_validate({**task.model_dump(), "issue": args.bug})
        options = HarnessOptions(
            skills=args.skills,
            skill_mode=args.skill_mode,
            multi_agent=args.multi_agent,
            console=True,
            external_tracing=args.langsmith,
        )
        key = digest(
            [task.model_dump(), settings.model_dump(), options.model_dump(exclude={"console"})]
        )
        if args.execute and args.dry_run:
            raise ValueError("预检与执行不能同时指定")
        if not args.execute:
            print(
                json.dumps(
                    {
                        "mode": "dry_run",
                        "task_id": task.task_id,
                        "strategy": settings.strategy,
                        "harness": options.model_dump(),
                        "model_calls_limit": settings.max_model_calls,
                        "tool_calls_limit": settings.max_tool_calls,
                        "configured_output_tokens_limit": settings.max_model_calls
                        * settings.max_output_tokens,
                        "total_tokens_target": settings.max_total_tokens,
                        "cost_usd_estimate": None,
                        "cost_missing_reason": "未提供供应商价格与输入长度；不是费用硬上限",
                        "authorization_fingerprint": key,
                        "provider_requests": 0,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.authorize_model_use != key:
            raise PermissionError("需明确授权当前预检指纹的模型费用；默认不会执行")
        approvals = []
        for value in args.approve:
            call_id, separator, request_hash = value.partition("=")
            if not call_id or not separator or len(request_hash) != 64:
                raise ValueError("审批参数须为CALL_ID=64位请求摘要")
            approvals.append((call_id, request_hash))
        with HarnessSession(args.output, task, settings, options, resume=args.resume) as session:
            result = session.run(paid_authorized=True, approvals=approvals)
        print("候选代码差异：\n" + (args.output / "final.patch").read_text())
        print(result.model_dump_json(indent=2))
        if result.status != "passed":
            raise SystemExit(1)
    except Exception as exc:
        print(f"运行失败：{type(exc).__name__}: {exc}")
        raise SystemExit(2) from None


if __name__ == "__main__":
    main()
