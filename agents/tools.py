"""受限容器工具；同一工作区的读取、修改和测试均限时串行执行。"""

import math
import threading
from _thread import LockType
from collections.abc import Callable
from typing import Any, cast

from langchain_core.tools import BaseTool, tool

from sandbox.docker import DockerSandbox, SandboxError

_LOCK_CREATION = threading.Lock()


def _workspace_lock(sandbox: DockerSandbox, timeout: float) -> LockType:
    """工具集合重复构造时仍复用同一工作区锁；创建锁的等待也有边界。"""
    if not _LOCK_CREATION.acquire(timeout=timeout):
        raise SandboxError("工具串行锁初始化等待超时")
    try:
        lock = getattr(sandbox, "_agentic_tool_serial_lock", None)
        if lock is None:
            lock = threading.Lock()
            cast(Any, sandbox)._agentic_tool_serial_lock = lock
        return cast(LockType, lock)
    finally:
        _LOCK_CREATION.release()


def make_tools(
    sandbox: DockerSandbox, *, lock_timeout_seconds: float | None = None
) -> list[BaseTool]:
    """避免官方工具节点并行调度造成读改写丢失或测试观察到修改中间态。

    锁等待与容器命令各有超时。调用计数仍由现有共享预算边界负责，
    此处既不创建预算，也不重试状态不确定的修改。
    """
    timeout = (
        float(sandbox.settings.command_timeout_seconds)
        if lock_timeout_seconds is None
        else lock_timeout_seconds
    )
    if (
        isinstance(timeout, bool)
        or not math.isfinite(timeout)
        or not 0 < timeout <= threading.TIMEOUT_MAX
    ):
        raise ValueError("工具串行锁等待上限必须为有限正数")
    lock = _workspace_lock(sandbox, timeout)

    def execute(operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        if not lock.acquire(timeout=timeout):
            return {
                "error": "工具串行锁等待超时；本次操作未执行",
                "error_type": "TimeoutError",
                "timed_out": True,
            }
        try:
            return operation()
        except SandboxError as exc:
            return {"error": str(exc)}
        finally:
            lock.release()

    def operation(op: str, **values: str) -> dict[str, Any]:
        return execute(lambda: sandbox.operation(op, **values))

    @tool
    def list_files() -> dict:
        """列出容器工作区中的 Python 源文件。"""
        return operation("list")

    @tool
    def read_source(path: str) -> dict:
        """读取容器工作区内的 Python 源文件，使用相对路径。"""
        return operation("read", path=path)

    @tool
    def search_source(query: str) -> dict:
        """在容器工作区的 Python 源码中搜索字面字符串。"""
        return operation("search", query=query)

    @tool
    def replace_source(path: str, old: str, new: str) -> dict:
        """将源码中唯一的 old 替换为 new；拒绝空或不唯一的 old。"""
        return operation("replace", path=path, old=old, new=new)

    @tool
    def run_tests() -> dict:
        """在受限容器中执行固定且只读的 pytest 验收测试。"""
        return execute(sandbox.run_tests)

    return [list_files, read_source, search_source, replace_source, run_tests]
