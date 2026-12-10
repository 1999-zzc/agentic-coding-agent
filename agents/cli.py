"""统一命令行：两种算法共用任务、沙箱、预算及独立最终裁判。"""

import argparse
import difflib
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
from uuid import uuid4

from langchain.chat_models import init_chat_model

from agents.runtime import StrategyContext, get_strategy
from agents.tools import make_tools
from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.contracts import RunResult
from algorithms.react import BudgetExceeded
from configs.settings import Settings
from evaluation.judge import verify_patch
from evaluation.task_loader import load_task
from memory.trajectory import Trajectory, local_tracing_only
from sandbox.docker import DockerSandbox


@local_tracing_only
def run(settings: Settings, task_dir: Path, output: Path) -> bool:
    output.mkdir(parents=True, exist_ok=False)
    trace = Trajectory(output / "trajectory.jsonl")
    budget = ExecutionBudget(
        settings.max_model_calls,
        settings.max_tool_calls,
        max_total_tokens=settings.max_total_tokens,
        total_timeout_seconds=settings.total_timeout_seconds,
    )
    result: RunResult | None = None
    primary: BaseException | None = None
    try:
        task = load_task(task_dir)
        frozen_image = os.environ.get("CODING_AGENT_EVAL_IMAGE_DIGEST")
        if frozen_image:
            if not re.fullmatch(r"sha256:[0-9a-f]{64}", frozen_image):
                raise ValueError("非法评测镜像摘要")
            task = task.model_copy(update={"image": frozen_image})
        effective = Settings.model_validate({**settings.model_dump(), "image": task.image})
        trace.record(
            "run_start",
            config=effective.model_dump(),
            task=task.task_id,
            version=task.version,
            hashes=task.hashes,
            task_spec_sha256=hashlib.sha256(
                json.dumps(task.model_dump(), sort_keys=True).encode()
            ).hexdigest(),
            resolved_image_digest=None,
            deepagents=importlib.metadata.version("deepagents"),
            langgraph=importlib.metadata.version("langgraph"),
        )
        patched: dict[str, str] = {}
        with DockerSandbox(effective, isolated_tests=True) as sandbox:
            sandbox.install_task(task)

            def visible() -> dict:
                budget.consume_tool(kind="verification")
                result = sandbox.run_visible_tests()
                budget.check()
                trace.record("visible_verification", **result)
                return result

            initial = visible()
            trace.record("initial_verification", **initial)
            if initial["exit_code"] not in (0, 1):
                raise RuntimeError("初始可见测试无法正常运行")
            model = init_chat_model(
                settings.model,
                temperature=0,
                max_tokens=settings.max_output_tokens,
                timeout=min(settings.model_timeout_seconds, budget.remaining_seconds()),
                max_retries=0,
            )

            def final() -> dict:
                nonlocal patched
                budget.consume_tool(kind="export")
                patched = sandbox.export_sources()
                budget.consume_tool(kind="verification")
                verdict = verify_patch(effective, task, patched)
                budget.check()
                trace.record("final_verification", **verdict)
                return verdict

            def static() -> dict:
                budget.consume_tool(kind="verification")
                feedback = sandbox.check_syntax()
                budget.check()
                trace.record("static_verification", **feedback)
                return feedback

            def capture() -> dict[str, str]:
                budget.consume_tool(kind="export")
                return sandbox.export_sources()

            context = StrategyContext(
                task=task,
                model=model,
                tools=make_tools(sandbox),
                settings=effective,
                budget=budget,
                callbacks=[trace, BudgetCallback(budget)],
                trace=trace,
                verify_visible=visible,
                verify_final=final,
                check_static=static,
                capture_sources=capture,
            )
            from memory.context_selector import ContextSelector
            from memory.episodic_memory import EpisodicMemory

            context.memory = EpisodicMemory(output / "memory.jsonl")
            if settings.memory_enabled:
                context.context_selector = ContextSelector(
                    settings.context_token_budget, mode=settings.memory_strategy
                )
            result = get_strategy(settings.strategy).run(context)
            if not patched:
                try:
                    budget.consume_tool(kind="export")
                    patched = sandbox.export_sources()
                except Exception as exc:
                    trace.record("artifact_skipped", reason=str(exc))
            for name, content in patched.items():
                # 路径已通过TaskSpec与沙箱白名单校验；导出文件仅保存不执行。
                destination = output / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_text(content)
            patch = "".join(
                "".join(
                    difflib.unified_diff(
                        task.sources[name].splitlines(True),
                        content.splitlines(True),
                        fromfile=f"a/{name}",
                        tofile=f"b/{name}",
                    )
                )
                for name, content in sorted(patched.items())
            )
            if patched:
                (output / "final.patch").write_text(patch)
        try:
            budget.check()
        except BudgetExceeded as exc:
            if result.status == "passed":
                result.status = "budget_exhausted"
                result.error = str(exc)
            result.observations.append({"kind": "post_cleanup_budget", "error": str(exc)})
        result.budget = budget.snapshot()
        (output / "result.json").write_text(result.model_dump_json(indent=2))
        trace.record(
            "run_end",
            status=result.status,
            budget=result.budget,
            final_message="最终状态由独立裁判决定",
        )
        return result.status == "passed"
    except BaseException as exc:
        primary = exc
        failure = {
            "status": "budget_exhausted" if isinstance(exc, BudgetExceeded) else "error",
            "error_type": type(exc).__name__,
            "error": str(exc),
            "notes": getattr(exc, "__notes__", []),
            "budget": budget.snapshot(),
            "algorithm_result": result.model_dump(mode="json") if result is not None else None,
        }
        try:
            trace.record("run_error", **failure)
        except BaseException as diagnostic:
            exc.add_note("原始运行错误记录失败：" + str(diagnostic))
        try:
            (output / "result.json").write_text(json.dumps(failure, ensure_ascii=False, indent=2))
        except BaseException as diagnostic:
            exc.add_note("失败结果保存失败：" + str(diagnostic))
        raise
    finally:
        try:
            trace.close()
        except BaseException as diagnostic:
            if primary is None:
                raise
            primary.add_note("轨迹关闭失败：" + str(diagnostic))


def main() -> None:
    parser = argparse.ArgumentParser(description="受限容器中的 ReAct / 规划后执行编码助手")
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument("--task-dir", type=Path, default=Path("evaluation/tasks/off_by_one"))
    parser.add_argument(
        "--strategy",
        choices=["react", "plan_execute", "plan_reflection", "adaptive_replanning"],
        default=None,
    )
    parser.add_argument("--memory", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--memory-strategy", choices=["recent", "relevance"], default=None)
    parser.add_argument("--output", type=Path, default=Path("runs") / uuid4().hex)
    args = parser.parse_args()
    try:
        settings = Settings.load(args.config)
        changes = settings.model_dump()
        if os.environ.get("CODING_AGENT_MODEL"):
            changes["model"] = os.environ["CODING_AGENT_MODEL"]
        if args.strategy is not None:
            changes["strategy"] = args.strategy
        if args.memory is not None:
            changes["memory_enabled"] = args.memory
        if args.memory_strategy is not None:
            changes["memory_strategy"] = args.memory_strategy
        settings = Settings.model_validate(changes)
        passed = run(settings, args.task_dir, args.output)
        print(f"验收{'通过' if passed else '失败'}；轨迹：{args.output / 'trajectory.jsonl'}")
        sys.exit(0 if passed else 1)
    except Exception as exc:
        print(f"运行失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        for note in getattr(exc, "__notes__", []):
            print(f"补充诊断：{note}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
