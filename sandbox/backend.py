"""Deep Agents官方协议的受限适配；不继承会生成自由Shell的BaseSandbox。"""

from __future__ import annotations

import fnmatch
import threading
from pathlib import PurePosixPath
from typing import Any

from deepagents.backends.protocol import (
    DeleteResult,
    EditResult,
    ExecuteResponse,
    FileDownloadResponse,
    FileInfo,
    FileUploadResponse,
    GlobResult,
    GrepMatch,
    GrepResult,
    LsResult,
    ReadResult,
    SandboxBackendProtocol,
    WriteResult,
)

from sandbox.docker import DockerSandbox, SandboxError

READ_TOOLS = frozenset({"list_files", "read_source", "search_source"})
SUPPORTED_TOOLS = READ_TOOLS | {"replace_source", "run_tests", "check_syntax"}


class RestrictedSandboxBackend(SandboxBackendProtocol):
    """文件仅在/workspace虚拟命名空间内，修改仅走授权的唯一替换。

    官方execute协议在这里仅支持run_tests/check_syntax命令标识；自由命令返回126。
    文件增加、删除、批量上传与全量覆写明确拒绝，不把协议适配当作任意Shell支持。
    同步方法及官方继承的异步代理使用相同锁/底层边界；不连接宿主文件系统。
    """

    def __init__(
        self, sandbox: DockerSandbox, *, allowed_tools: frozenset[str] = READ_TOOLS
    ) -> None:
        if not allowed_tools <= SUPPORTED_TOOLS:
            raise ValueError("后端包含未支持的工具授权")
        self.sandbox = sandbox
        self.allowed_tools = frozenset(allowed_tools)
        self._lock = threading.RLock()

    @property
    def id(self) -> str:
        return self.sandbox.name

    def _require(self, tool: str) -> None:
        if tool not in self.allowed_tools:
            raise SandboxError(f"后端未授权工具：{tool}")

    @staticmethod
    def _relative(path: str, *, directory: bool = False) -> str:
        if not isinstance(path, str) or "\x00" in path or "\\" in path:
            raise SandboxError("非法后端路径")
        if ".." in path.split("/") or "." in path.split("/"):
            raise SandboxError("拒绝路径穿越")
        if path in {"/workspace", "/workspace/"} and directory:
            return ""
        if not path.startswith("/workspace/"):
            raise SandboxError("后端只允许/workspace虚拟路径")
        relative = path[len("/workspace/") :].rstrip("/")
        if not relative or (not directory and not relative.endswith(".py")):
            raise SandboxError("仅允许授权Python源码或可见测试")
        return relative

    def _operation(self, op: str, **values: Any) -> dict[str, Any]:
        with self._lock:
            result = self.sandbox.operation(op, **values)
        if result.get("error"):
            raise SandboxError(str(result["error"]))
        return result

    def _names(self) -> list[str]:
        self._require("list_files")
        return list(self._operation("list")["files"])

    def ls(self, path: str) -> LsResult:
        try:
            prefix = self._relative(path, directory=True)
            prefix = prefix + "/" if prefix else ""
            entries: dict[str, FileInfo] = {}
            for name in self._names():
                if not name.startswith(prefix):
                    continue
                suffix = name[len(prefix) :]
                first = suffix.split("/", 1)[0]
                child = "/workspace/" + prefix + first
                entries[child] = {"path": child, "is_dir": "/" in suffix}
            return LsResult(entries=[entries[key] for key in sorted(entries)])
        except (SandboxError, KeyError, TypeError) as exc:
            return LsResult(error=str(exc))

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        try:
            self._require("read_source")
            relative = self._relative(file_path)
            if type(offset) is not int or type(limit) is not int:
                raise SandboxError("分页参数必须为整数")
            if limit <= 0:
                return ReadResult(
                    file_data={"content": "", "encoding": "utf-8"}, no_lines_requested=True
                )
            content = self._operation("read", path=relative)["content"]
            lines = content.splitlines(keepends=True)
            start = max(0, offset)
            selected = lines[start : start + max(0, limit)]
            end = start + len(selected)
            if not selected:
                return ReadResult(file_data={"content": "", "encoding": "utf-8"})
            return ReadResult(
                file_data={"content": "".join(selected), "encoding": "utf-8"},
                total_lines=len(lines),
                start_line=start + 1,
                end_line=end,
                next_offset=end if end < len(lines) and limit > 0 else None,
                no_lines_requested=limit <= 0,
            )
        except (SandboxError, KeyError, TypeError, ValueError) as exc:
            return ReadResult(error=str(exc))

    def write(self, file_path: str, content: str) -> WriteResult:
        return WriteResult(error="禁止增加文件或盲目覆写；只允许授权edit唯一替换")

    def edit(
        self, file_path: str, old_string: str, new_string: str, replace_all: bool = False
    ) -> EditResult:
        try:
            self._require("replace_source")
            if replace_all:
                raise SandboxError("禁止批量替换，仅允许唯一匹配")
            path = self._relative(file_path)
            self._operation("replace", path=path, old=old_string, new=new_string)
            return EditResult(path=file_path, occurrences=1)
        except (SandboxError, KeyError, TypeError, ValueError) as exc:
            return EditResult(error=str(exc))

    def delete(self, file_path: str) -> DeleteResult:
        return DeleteResult(error="禁止删除任务源码、测试或裁判")

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        try:
            self._require("search_source")
            prefix = self._relative(path or "/workspace", directory=True)
            if max_count is not None and (type(max_count) is not int or max_count < 1):
                raise SandboxError("max_count必须为正整数或缺失")
            candidates = self._operation("search", query=pattern)["matches"]
            matches: list[GrepMatch] = []
            for entry in candidates:
                name = entry["path"]
                if prefix and name != prefix and not name.startswith(prefix + "/"):
                    continue
                if glob and not fnmatch.fnmatchcase(name, glob):
                    continue
                matches.append(
                    {"path": "/workspace/" + name, "line": entry["line"], "text": entry["text"]}
                )
            cap = max_count or 30
            # 原帮助程序有30项上限，满额时保守报告可能截断。
            return GrepResult(
                matches=matches[:cap], truncated=len(candidates) >= 30 or len(matches) > cap
            )
        except (SandboxError, KeyError, TypeError, ValueError) as exc:
            return GrepResult(error=str(exc))

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        try:
            prefix = self._relative(path or "/workspace", directory=True)
            if (
                len(pattern) > 256
                or ".." in PurePosixPath(pattern).parts
                or pattern.startswith("/")
            ):
                raise SandboxError("非法匹配表达式")
            matches: list[FileInfo] = [
                {"path": "/workspace/" + name, "is_dir": False}
                for name in self._names()
                if (not prefix or name.startswith(prefix + "/"))
                and fnmatch.fnmatchcase(name[len(prefix) + 1 :] if prefix else name, pattern)
            ]
            return GlobResult(matches=matches)
        except (SandboxError, KeyError, TypeError) as exc:
            return GlobResult(error=str(exc))

    def execute(self, command: str, *, timeout: int | None = None) -> ExecuteResponse:
        if timeout is not None and (
            type(timeout) is not int or timeout != self.sandbox.settings.command_timeout_seconds
        ):
            return ExecuteResponse(
                output="仅支持已配置的固定命令期限，不能关闭或改变期限", exit_code=126
            )
        try:
            if command not in {"run_tests", "check_syntax"}:
                raise SandboxError("禁止任意命令；仅支持run_tests/check_syntax固定操作")
            self._require(command)
            with self._lock:
                result = (
                    self.sandbox.run_tests()
                    if command == "run_tests"
                    else self.sandbox.check_syntax()
                )
            return ExecuteResponse(
                output=str(result.get("output", "")), exit_code=result["exit_code"]
            )
        except (SandboxError, KeyError, TypeError) as exc:
            return ExecuteResponse(output=str(exc), exit_code=126)

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return [FileUploadResponse(path=name, error="permission_denied") for name, _ in files]

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        responses = []
        for name in paths:
            result = self.read(name)
            if result.error or result.file_data is None:
                responses.append(
                    FileDownloadResponse(path=name, error=result.error or "file_not_found")
                )
            elif result.next_offset is not None:
                responses.append(
                    FileDownloadResponse(path=name, error="下载结果不完整，拒绝静默截断")
                )
            else:
                responses.append(
                    FileDownloadResponse(path=name, content=result.file_data["content"].encode())
                )
        return responses
