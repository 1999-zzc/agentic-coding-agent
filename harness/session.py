"""可选运行控制：真实图检查点、可信源码快照、工具日志及全局预算共同恢复。"""

from __future__ import annotations

import difflib
import fcntl
import importlib.metadata
import json
import shutil
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from agents.runtime import StrategyContext, get_strategy
from agents.tools import make_tools
from algorithms.budget import BudgetCallback
from algorithms.contracts import RunResult, TaskSpec
from algorithms.failure_classifier import classify_failure
from configs.settings import Settings
from harness.budget import DurableBudget
from harness.checkpoint import DurableSaver, RecoveryError
from harness.observability import LocalObserver
from harness.tools import ToolExecutor, digest
from sandbox.docker import bounded_run
from sandbox.manager import SandboxManager


class HarnessOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    skills: bool = False
    skill_mode: Literal["on_demand", "full"] = "on_demand"
    multi_agent: bool = False
    max_sandboxes: int = Field(default=1, ge=1, le=8)
    # 外部跟踪只允许显式选择；默认每次invoke配置局部回调，见cli关闭环境跟踪。
    console: bool = False
    external_tracing: bool = False


def implementation_hash() -> str:
    root = Path(__file__).resolve().parents[1]
    return digest(
        {
            str(p.relative_to(root)): p.read_text()
            for folder in ("agents", "algorithms", "harness", "sandbox", "memory", "skills")
            for p in (root / folder).rglob("*")
            if p.suffix in {".py", ".md", ".json"}
        }
    )


def cleanup_owned_containers(thread_id: str) -> None:
    """恢复前回收同一所有者的旧容器；包括上次在启动过程中被强杀的情况。"""
    import re

    if not re.fullmatch(r"[0-9a-f]{32}", thread_id):
        raise RecoveryError("非法容器所有者标识")
    docker = shutil.which("docker")
    if not docker:
        raise RecoveryError("无法核实旧容器回收：缺少Docker")
    code, output = bounded_run(
        [
            docker,
            "ps",
            "-aq",
            "--filter",
            "label=org.agentic-coding-agent.harness-owner=" + thread_id,
        ],
        10,
    )
    if code:
        raise RecoveryError("无法核实旧容器回收：" + output)
    ids = output.split()
    if len(ids) > 16 or any(not re.fullmatch(r"[a-f0-9]{12,64}", item) for item in ids):
        raise RecoveryError("旧容器列表异常，需要人工检查，禁止创建新容器")
    if ids:
        code, output = bounded_run([docker, "rm", "--force", *ids], 10)
        if code:
            raise RecoveryError("旧容器回收未确认，禁止恢复：" + output)


class HarnessSession:
    def __init__(
        self,
        directory: Path,
        task: TaskSpec,
        settings: Settings,
        options: HarnessOptions | None = None,
        *,
        resume: bool = False,
        manager: SandboxManager | None = None,
        image_digest: str | None = None,
    ) -> None:
        if directory.is_symlink():
            raise RecoveryError("运行目录不能是符号链接")
        directory.mkdir(parents=True, exist_ok=True)
        directory.chmod(0o700)
        self.directory, self.task, self.settings = directory, task, settings
        self.options = options or HarnessOptions()
        self._lock = (directory / ".session.lock").open("a")
        try:
            fcntl.flock(self._lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.store = DurableSaver(directory / "checkpoints.sqlite")
        except BaseException:
            self._lock.close()
            raise
        self.manager = manager
        self.image_digest = image_digest
        self.resume = resume
        self.trace: LocalObserver | None = None
        self.budget: DurableBudget | None = None

    def run(
        self,
        *,
        model: Any = None,
        paid_authorized: bool = False,
        approvals: list[tuple[str, str]] | None = None,
    ) -> RunResult:
        # 注入模型只作工程夹具；CLI不允许注入供应商对象绕过授权。
        if model is None and not paid_authorized:
            raise PermissionError("真实模型运行需明确费用授权；请先使用预检")
        external = model is None
        from langsmith import tracing_context

        with tracing_context(enabled=self.options.external_tracing):
            result = self._run(model, approvals or [], external)
        # _run的finally已完成全部清理后，才提交可跳过执行的完成标记。
        try:
            if self.store.read("completed") is None and self.budget is not None:
                self.budget.check()
                result.budget = self.budget.snapshot()
                (self.directory / "result.json").write_text(result.model_dump_json(indent=2))
            self.store.write("completed", result.model_dump(mode="json"))
        except BaseException as exc:
            from algorithms.react import BudgetExceeded

            failed = result.model_copy(
                update={
                    "status": "budget_exhausted" if isinstance(exc, BudgetExceeded) else "error",
                    "error": str(exc),
                }
            )
            try:
                (self.directory / "result.json").write_text(failed.model_dump_json(indent=2))
            except BaseException as record_error:
                exc.add_note("失败结果写入异常：" + str(record_error))
            if isinstance(exc, BudgetExceeded):
                raise
            raise RecoveryError("完成状态持久化失败") from exc
        return result

    def _run(self, model: Any, approvals: list[tuple[str, str]], external: bool) -> RunResult:
        image = self.image_digest
        if image is None:
            docker = shutil.which("docker")
            if not docker:
                raise RecoveryError("未找到Docker，禁止宿主执行目标代码")
            code, output = bounded_run(
                [docker, "image", "inspect", "--format", "{{.Id}}", self.task.image], 10
            )
            if code:
                raise RecoveryError("请先构建固定沙箱镜像：" + output)
            image = output.strip()
        import re

        if not re.fullmatch(r"sha256:[0-9a-f]{64}", image):
            raise RecoveryError("镜像摘要不合法")
        identity = {
            "task_hash": digest(self.task.model_dump()),
            "settings": self.settings.model_dump(),
            "options": self.options.model_dump(exclude={"console"}),
            "image": image,
            "implementation_hash": implementation_hash(),
            "framework": {
                name: importlib.metadata.version(name)
                for name in ("deepagents", "langgraph", "langchain")
            },
            "execution_kind": "agent_run" if external else "test_fixture",
        }
        existing = self.store.read("identity")
        if existing is not None and not self.resume:
            raise RecoveryError("已存在任务，请显式恢复或使用新的目录")
        if self.resume and existing is None:
            raise RecoveryError("不存在可恢复任务")
        if existing is not None and existing != identity:
            raise RecoveryError("任务、模型、功能、实现或镜像发生变化，拒绝恢复")
        thread_id = self.store.read("thread_id") or uuid4().hex
        self.store.write("identity", identity)
        self.store.write("thread_id", thread_id)
        if external:
            cleanup_owned_containers(thread_id)
        attempt = len(list(self.directory.glob("trajectory-*.jsonl")))
        trace = LocalObserver(
            self.directory / f"trajectory-{attempt:04d}.jsonl", thread_id, self.options.console
        )
        self.trace = trace
        manager = self.manager or SandboxManager(self.options.max_sandboxes, record=trace.record)
        original_factory = manager.factory

        def owned_factory(*args: Any, **kwargs: Any) -> Any:
            box = original_factory(*args, **kwargs)
            box.harness_owner = thread_id
            self.store.write("container", box.name)
            return box

        manager.factory = owned_factory
        try:
            budget = DurableBudget(self.settings, self.store)
        except BaseException as exc:
            for action in (lambda primary=exc: manager.close(primary_error=primary), trace.close):
                try:
                    action()
                except BaseException as cleanup_error:
                    exc.add_note("初始化回收失败：" + str(cleanup_error))
            raise
        self.budget = budget
        context: StrategyContext | None = None
        primary: BaseException | None = None
        try:
            completed = self.store.read("completed")
            if completed:
                trace.record(
                    "checkpoint_recovery", outcome="already_completed", thread_id=thread_id
                )
                return RunResult.model_validate(completed)
            budget.check()
            sources = self.store.read("workspace") or self.task.sources
            if set(sources) != set(self.task.sources):
                raise RecoveryError("恢复源码集合与初始授权不一致")
            restored = TaskSpec.model_validate(
                {**self.task.model_dump(), "sources": sources, "hashes": {}, "image": image}
            )
            with manager.task(restored, self.settings) as lease:
                sandbox = lease.sandbox
                assert sandbox is not None
                self.store.write("container", sandbox.name)
                budget.consume_tool(kind="export")
                if sandbox.export_sources() != sources:
                    raise RecoveryError("新容器源码与持久快照不一致")
                self.store.write("workspace", sources)
                trace.record(
                    "checkpoint_recovery",
                    outcome="workspace_rebuilt" if self.resume else "new",
                    thread_id=thread_id,
                    source_hash=digest(sources),
                    container=sandbox.name,
                )
                tools = make_tools(sandbox)
                executor = ToolExecutor(
                    tools,
                    {t.name for t in tools},
                    self.store,
                    sandbox.export_sources,
                    trace.record,
                    budget=budget,
                )
                for call_id, request_hash in approvals:
                    executor.approve(call_id, request_hash)

                def visible() -> dict[str, Any]:
                    budget.consume_tool(kind="verification")
                    result = sandbox.run_visible_tests()
                    budget.consume_tool(kind="export")
                    self.store.write("workspace", sandbox.export_sources())
                    trace.record("visible_verification", **result)
                    budget.check()
                    return result

                def static() -> dict[str, Any]:
                    budget.consume_tool(kind="verification")
                    result = sandbox.check_syntax()
                    trace.record("static_verification", **result)
                    return result

                def capture() -> dict[str, str]:
                    budget.consume_tool(kind="export")
                    return sandbox.export_sources()

                def final() -> dict[str, Any]:
                    cached = self.store.read("final_result")
                    if cached is not None:
                        return cached
                    budget.consume_tool(kind="export")
                    candidate = sandbox.export_sources()
                    self.store.write("workspace", candidate)
                    lease.close()  # 先释放运行槽，最终独立容器也受同一个管理器限制。
                    budget.consume_tool(kind="verification")
                    with manager.evaluation(
                        self.task.model_copy(update={"image": image}), candidate, self.settings
                    ) as judge:
                        assert judge.sandbox is not None
                        verdict = judge.sandbox.run_final_tests(self.task.final_command)
                    verdict["passed"] = verdict["exit_code"] == 0
                    self.store.write("final_result", verdict)
                    trace.record("final_verification", **verdict)
                    return verdict

                if not self.store.read("initial_verified"):
                    initial = visible()
                    trace.record("initial_verification", **initial)
                    if initial["exit_code"] not in {0, 1}:
                        raise RecoveryError("初始可见测试不能正常执行")
                    self.store.write("initial_verified", True)
                if model is None:
                    from langchain.chat_models import init_chat_model

                    model = init_chat_model(
                        self.settings.model,
                        temperature=0,
                        max_tokens=self.settings.max_output_tokens,
                        timeout=self.settings.model_timeout_seconds,
                        max_retries=0,
                    )
                capability = None
                if self.options.skills or self.options.multi_agent:

                    def capability_for_step(allowed: set[str]) -> Any:
                        from harness.skills import CapabilityBundle, build_skills

                        bundle = CapabilityBundle()
                        if self.options.skills:
                            selected = build_skills(
                                self.task.issue, allowed, trace.record, mode=self.options.skill_mode
                            )
                            bundle.middleware.extend(selected.middleware)
                            bundle.extra_tool_names.update(selected.extra_tool_names)
                        if self.options.multi_agent:
                            from harness.subagents import build_subagents

                            selected = build_subagents(
                                model,
                                executor.wrap(),
                                allowed,
                                budget,
                                trace.record,
                                set(self.task.sources),
                            )
                            bundle.middleware.extend(selected.middleware)
                            bundle.extra_tool_names.update(selected.extra_tool_names)
                        return bundle

                    capability = capability_for_step
                context = StrategyContext(
                    task=self.task,
                    model=model,
                    tools=executor.wrap(),
                    settings=self.settings,
                    budget=budget,
                    callbacks=[trace, BudgetCallback(budget)],
                    trace=trace,
                    verify_visible=visible,
                    verify_final=final,
                    check_static=static,
                    capture_sources=capture,
                    checkpointer=self.store,
                    thread_id=thread_id,
                    resume=self.resume
                    and self.store.get({"configurable": {"thread_id": thread_id}}) is not None,
                    capability=capability,
                )
                runtime = self.store.read("context_runtime") or {}
                for name in ("current_feedback", "completed_history", "memory_attempts"):
                    if name in runtime:
                        setattr(context, name, runtime[name])
                if self.settings.memory_enabled:
                    from memory.context_selector import ContextSelector
                    from memory.episodic_memory import EpisodicMemory

                    context.memory = EpisodicMemory(self.directory / "memory.jsonl")
                    context.context_selector = ContextSelector(
                        self.settings.context_token_budget, mode=self.settings.memory_strategy
                    )
                result = get_strategy(self.settings.strategy).run(context)
            budget.check()
            candidate = self.store.read("workspace")
            patch = "".join(
                "".join(
                    difflib.unified_diff(
                        self.task.sources[name].splitlines(True),
                        content.splitlines(True),
                        fromfile="a/" + name,
                        tofile="b/" + name,
                    )
                )
                for name, content in sorted(candidate.items())
            )
            (self.directory / "final.patch").write_text(patch)
            (self.directory / "result.json").write_text(result.model_dump_json(indent=2))
            trace.record(
                "run_end", status=result.status, budget=budget.snapshot(), thread_id=thread_id
            )
            return result
        except BaseException as exc:
            primary = exc
            try:
                trace.record(
                    "run_error",
                    error_type=type(exc).__name__,
                    failure_type=classify_failure({"exception": exc}).failure_type,
                    error=str(exc),
                    notes=getattr(exc, "__notes__", []),
                    budget=budget.snapshot(),
                )
            except BaseException as record_error:
                exc.add_note("原始运行错误记录失败：" + str(record_error))
            raise
        finally:
            cleanup_errors: list[tuple[str, BaseException]] = []

            def cleanup(label: str, action: Any) -> None:
                try:
                    action()
                except BaseException as cleanup_error:
                    cleanup_errors.append((label, cleanup_error))
                    if primary is not None:
                        primary.add_note(f"{label}失败：{cleanup_error}")

            if context is not None:
                cleanup(
                    "运行状态持久化",
                    lambda: self.store.write(
                        "context_runtime",
                        {
                            k: getattr(context, k)
                            for k in ("current_feedback", "completed_history", "memory_attempts")
                        },
                    ),
                )
            cleanup("沙箱资源回收", lambda: manager.close(primary_error=primary))
            cleanup("轨迹关闭", trace.close)
            cleanup("预算持久化", budget.persist)
            if primary is not None or cleanup_errors:
                # 正常返回值已准备好，也不能在清理失败后留下passed供恢复直接跳过。
                cleanup("撤销完成标记", lambda: self.store.write("completed", None))
                result_path = self.directory / "result.json"
                if result_path.is_file():

                    def invalidate_result() -> None:
                        payload = json.loads(result_path.read_text())
                        payload["status"] = "error"
                        payload["error"] = (
                            str(primary) if primary is not None else "运行结束清理失败"
                        )
                        payload.setdefault("observations", []).append(
                            {
                                "kind": "cleanup_error",
                                "errors": [f"{label}：{error}" for label, error in cleanup_errors],
                            }
                        )
                        result_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))

                    cleanup("更新失败结果", invalidate_result)
            if cleanup_errors and primary is None:
                message = "；".join(f"{label}失败：{error}" for label, error in cleanup_errors)
                raise RecoveryError(message) from cleanup_errors[0][1]

    def close(self, primary_error: BaseException | None = None) -> None:
        if getattr(self, "_resources_closed", False):
            return
        errors: list[tuple[str, BaseException]] = []
        for label, action in (
            ("检查点连接关闭", self.store.close),
            ("会话锁关闭", self._lock.close),
        ):
            try:
                action()
            except BaseException as exc:
                errors.append((label, exc))
                if primary_error is not None:
                    primary_error.add_note(f"{label}失败：{exc}")
        self._resources_closed = not errors
        if errors and primary_error is None:
            raise RecoveryError(
                "；".join(f"{label}失败：{error}" for label, error in errors)
            ) from errors[0][1]

    def __enter__(self) -> HarnessSession:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close(primary_error=exc_value)
