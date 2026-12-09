"""进程内有界沙箱租约；清理未确认的容器继续占用并发槽。"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any
from uuid import uuid4

from algorithms.contracts import TaskSpec
from configs.settings import Settings
from sandbox.docker import DockerSandbox, SandboxError, bounded_run


class LeaseStatus(StrEnum):
    CREATED = "created"
    STARTING = "starting"
    RUNNING = "running"
    CRASHED = "crashed"
    UNREACHABLE = "unreachable"
    CLOSING = "closing"
    QUARANTINED = "quarantined"
    CLOSED = "closed"


@dataclass(frozen=True)
class SandboxState:
    lease_id: str
    task_id: str
    container_name: str
    status: LeaseStatus
    slot_held: bool
    running: bool | None
    oom_killed: bool | None
    exit_code: int | None
    startup_seconds: float | None
    error: str | None


class SandboxLease:
    """单次任务使用一个独立容器；不允许重复进入或复用工作区。"""

    def __init__(
        self,
        manager: SandboxManager,
        task: TaskSpec,
        settings: Settings,
        acquire_timeout: float,
        final_sources: dict[str, str] | None = None,
    ) -> None:
        self.manager = manager
        self.task_spec = task.model_copy(deep=True)
        self.final_sources = dict(final_sources) if final_sources is not None else None
        self.settings = settings.model_copy(update={"image": task.image})
        self.acquire_timeout = acquire_timeout
        self.lease_id = uuid4().hex
        self.sandbox: DockerSandbox | None = None
        self.status = LeaseStatus.CREATED
        self.slot_held = False
        self.running: bool | None = None
        self.oom_killed: bool | None = None
        self.exit_code: int | None = None
        self.startup_seconds: float | None = None
        self.error: str | None = None
        self._lock = threading.RLock()

    def __enter__(self) -> SandboxLease:
        with self._lock:
            if self.status != LeaseStatus.CREATED:
                raise SandboxError("同一沙箱租约不能重复进入")
            if not self.manager._slots.acquire(timeout=self.acquire_timeout):
                raise SandboxError("沙箱并发槽等待超时")
            self.slot_held = True
            self.status = LeaseStatus.STARTING
            started = time.monotonic()
            try:
                if self.manager._closed:
                    raise SandboxError("沙箱管理器已关闭")
                self.sandbox = self.manager.factory(self.settings, isolated_tests=True)
                self.sandbox.__enter__()
                if self.final_sources is None:
                    self.sandbox.install_task(self.task_spec)
                else:
                    self.sandbox.install_evaluation(self.task_spec, self.final_sources)
                self.running = True
                self.status = LeaseStatus.RUNNING
                self.startup_seconds = time.monotonic() - started
                self.manager._event("sandbox_start", **asdict(self.snapshot()))
                return self
            except BaseException as exc:
                self.startup_seconds = time.monotonic() - started
                self.error = f"{type(exc).__name__}: {exc}"
                self.close(primary_error=exc)
                raise

    def snapshot(self) -> SandboxState:
        with self._lock:
            return SandboxState(
                lease_id=self.lease_id,
                task_id=self.task_spec.task_id,
                container_name=self.sandbox.name if self.sandbox else "",
                status=self.status,
                slot_held=self.slot_held,
                running=self.running,
                oom_killed=self.oom_killed,
                exit_code=self.exit_code,
                startup_seconds=self.startup_seconds,
                error=self.error,
            )

    def inspect(self) -> SandboxState:
        """Docker状态由控制器定期显式查询；不启动无限后台轮询线程。"""
        with self._lock:
            if self.status in {LeaseStatus.CREATED, LeaseStatus.CLOSED} or self.sandbox is None:
                return self.snapshot()
            box = self.sandbox
            if not box.docker:
                raise SandboxError("沙箱状态不可查询：没有Docker客户端")
            try:
                code, output = bounded_run(
                    [box.docker, "inspect", "--format", "{{json .State}}", box.name],
                    box.settings.command_timeout_seconds,
                )
                if code and "No such" in output:
                    self.running = False
                    self.status = LeaseStatus.CRASHED
                    self.error = "容器已消失"
                    # close仍核实不存在/清理，成功后才释放并发槽。
                    self.close()
                    return self.snapshot()
                if code:
                    raise SandboxError("查询容器状态失败：" + output)
                state = json.loads(output)
                if not isinstance(state, dict) or not isinstance(state.get("Running"), bool):
                    raise ValueError("容器状态字段不完整")
                self.running = state["Running"]
                self.oom_killed = (
                    state.get("OOMKilled") if isinstance(state.get("OOMKilled"), bool) else None
                )
                self.exit_code = (
                    state.get("ExitCode") if type(state.get("ExitCode")) is int else None
                )
                if not self.running:
                    self.status = LeaseStatus.CRASHED
                    self.error = "容器已退出" + ("（内存耗尽）" if self.oom_killed else "")
                    self.close()
            except Exception as exc:
                self.status = LeaseStatus.UNREACHABLE
                self.running = None
                self.error = str(exc)
                self.close(primary_error=exc)
                raise SandboxError("容器状态监控失败：" + str(exc)) from exc
            self.manager._event("sandbox_status", **asdict(self.snapshot()))
            return self.snapshot()

    def close(self, primary_error: BaseException | None = None) -> None:
        with self._lock:
            if self.status == LeaseStatus.CLOSED:
                return
            self.status = LeaseStatus.CLOSING
            try:
                if self.sandbox is not None:
                    self.sandbox.close(primary_error=primary_error)
                    if self.sandbox._cleanup_pending:
                        raise SandboxError("容器删除未确认：" + self.sandbox.name)
            except BaseException as exc:
                self.status = LeaseStatus.QUARANTINED
                self.running = None  # 删除未确认，不能声称底层容器已停止。
                self.error = str(exc)
                if primary_error is not None:
                    primary_error.add_note(str(exc))
                    return
                raise
            self.status = LeaseStatus.CLOSED
            self.running = False
            if self.slot_held:
                self.slot_held = False
                self.manager._slots.release()
            try:
                self.manager._event("sandbox_close", **asdict(self.snapshot()))
            except Exception as exc:
                if primary_error is not None:
                    primary_error.add_note("沙箱关闭事件写入失败：" + str(exc))
                else:
                    raise

    def __exit__(self, exc_type: Any, exc_value: BaseException | None, traceback: Any) -> None:
        self.close(primary_error=exc_value)


class SandboxManager:
    """一个控制器内的租约并发限制，不声称跨进程/分布式容器配额。"""

    def __init__(
        self,
        max_concurrent: int = 1,
        *,
        factory: Callable[..., DockerSandbox] = DockerSandbox,
        record: Callable[..., None] | None = None,
    ) -> None:
        if type(max_concurrent) is not int or not 1 <= max_concurrent <= 8:
            raise ValueError("沙箱并发数量必须为1至8")
        self.max_concurrent = max_concurrent
        self.factory = factory
        self.record = record
        self._slots = threading.BoundedSemaphore(max_concurrent)
        self._leases: dict[str, SandboxLease] = {}
        self._lock = threading.RLock()
        self._closed = False

    def _event(self, kind: str, **values: Any) -> None:
        if self.record is not None:
            self.record(kind, **values)

    def task(
        self, task: TaskSpec, settings: Settings, *, acquire_timeout: float = 10
    ) -> SandboxLease:
        if not math.isfinite(acquire_timeout) or acquire_timeout < 0 or acquire_timeout > 60:
            raise ValueError("等待并发槽的期限必须为0至60秒")
        with self._lock:
            if self._closed:
                raise SandboxError("沙箱管理器已关闭")
            lease = SandboxLease(self, task, settings, acquire_timeout)
            self._leases[lease.lease_id] = lease
            return lease

    def evaluation(
        self,
        task: TaskSpec,
        sources: dict[str, str],
        settings: Settings,
        *,
        acquire_timeout: float = 10,
    ) -> SandboxLease:
        """控制器独立最终裁判租约；不向其注入可见测试或旧工作区产物。"""
        if set(sources) != set(task.sources) or any(
            not isinstance(content, str) or len(content.encode()) > 16000
            for content in sources.values()
        ):
            raise SandboxError("评测源码集合或大小不符合初始任务契约")
        if not math.isfinite(acquire_timeout) or not 0 <= acquire_timeout <= 60:
            raise ValueError("等待并发槽的期限必须为0至60秒")
        with self._lock:
            if self._closed:
                raise SandboxError("沙箱管理器已关闭")
            lease = SandboxLease(self, task, settings, acquire_timeout, final_sources=sources)
            self._leases[lease.lease_id] = lease
            return lease

    def inspect(self, lease_id: str) -> SandboxState:
        with self._lock:
            lease = self._leases.get(lease_id)
        if lease is None:
            raise SandboxError("未知沙箱租约")
        return lease.inspect()

    def states(self) -> list[SandboxState]:
        with self._lock:
            return [lease.snapshot() for lease in self._leases.values()]

    def retry_cleanup(self, lease_id: str) -> SandboxState:
        with self._lock:
            lease = self._leases.get(lease_id)
        if lease is None:
            raise SandboxError("未知沙箱租约")
        lease.close()
        return lease.snapshot()

    def close(self, primary_error: BaseException | None = None) -> None:
        with self._lock:
            self._closed = True
            leases = list(self._leases.values())
        errors = []
        for lease in leases:
            try:
                lease.close(primary_error=primary_error)
            except Exception as exc:
                errors.append(str(exc))
        if errors:
            if primary_error is not None:
                primary_error.add_note("；".join(errors))
            else:
                raise SandboxError("；".join(errors))

    def __enter__(self) -> SandboxManager:
        return self

    def __exit__(self, exc_type: Any, exc_value: BaseException | None, traceback: Any) -> None:
        self.close(primary_error=exc_value)
