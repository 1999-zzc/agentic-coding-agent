"""命令行入口；只运行显式选择的本地示例，不自动获取远程仓库。"""

import argparse
import hashlib
import importlib.metadata
import os
import sys
from pathlib import Path
from uuid import uuid4

from langchain.chat_models import init_chat_model

from agents.react import build_agent
from agents.tools import make_tools
from configs.settings import Settings
from memory.trajectory import Trajectory
from sandbox.docker import DockerSandbox


def run(settings: Settings, task_dir: Path, output: Path) -> bool:
    output.mkdir(parents=True, exist_ok=False)
    trace = Trajectory(output / "trajectory.jsonl", model_limit=settings.max_model_calls)
    try:
        source = (task_dir / "calculator.py").read_text()
        issue = (task_dir / "issue.txt").read_text()
        trace.record(
            "run_start",
            config=settings.model_dump(),
            task="off_by_one",
            source_sha256=hashlib.sha256(source.encode()).hexdigest(),
            deepagents=importlib.metadata.version("deepagents"),
            langgraph=importlib.metadata.version("langgraph"),
        )
        with DockerSandbox(settings) as sandbox:
            seeded = sandbox.operation("seed", path="calculator.py", content=source)
            if "error" in seeded:
                raise RuntimeError(seeded["error"])
            initial = sandbox.run_tests()
            trace.record("initial_verification", **initial)
            if initial["exit_code"] != 1:
                raise RuntimeError("示例必须先复现断言失败（pytest 退出码 1）")
            model = init_chat_model(
                settings.model,
                temperature=0,
                max_tokens=settings.max_output_tokens,
                timeout=settings.model_timeout_seconds,
                max_retries=0,
            )
            graph = build_agent(model, make_tools(sandbox), settings)
            result = graph.invoke(
                {"messages": [{"role": "user", "content": issue}]},
                config={
                    "callbacks": [trace],
                    "recursion_limit": 4 * (settings.max_model_calls + settings.max_tool_calls),
                },
            )
            final = sandbox.run_tests()
            trace.record("final_verification", **final)
            patched = sandbox.operation("read", path="calculator.py")
            if "content" in patched:
                (output / "calculator.py").write_text(patched["content"])
            passed = final["exit_code"] == 0
        trace.record(
            "run_end",
            status="passed" if passed else "failed",
            final_message=result["messages"][-1].content,
        )
        return passed
    except Exception as exc:
        trace.record(
            "run_error",
            error_type=type(exc).__name__,
            error=str(exc),
            notes=getattr(exc, "__notes__", []),
        )
        raise
    finally:
        trace.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1：受限容器中的 ReAct 编码助手")
    parser.add_argument("--config", type=Path, default=Path("configs/default.toml"))
    parser.add_argument("--task-dir", type=Path, default=Path("evaluation/tasks/off_by_one"))
    parser.add_argument("--output", type=Path, default=Path("runs") / uuid4().hex)
    args = parser.parse_args()
    try:
        settings = Settings.load(args.config)
        if os.environ.get("CODING_AGENT_MODEL"):
            settings = Settings.model_validate(
                {**settings.model_dump(), "model": os.environ["CODING_AGENT_MODEL"]}
            )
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
