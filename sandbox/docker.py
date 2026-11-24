"""Docker 命令只由可信代码组装，无 shell、无挂载、无网络、无宿主执行回退。"""

import json
import os
import selectors
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from configs.settings import Settings


class SandboxError(RuntimeError):
    """容器不可用、执行超时或违反运行限制。"""


# 故障后的客户端进程回收另外预留 2 秒，不使用无期限 wait()。
REAP_TIMEOUT_SECONDS = 2
MAX_OUTPUT_BYTES = 32000


def bounded_run(argv: list[str], timeout: int, payload: str | None = None) -> tuple[int, str]:
    """POSIX（类 Unix）非阻塞管道：输入、输出和退出共享单调时钟期限。

    不使用后台读写线程或带缓冲的管道关闭，避免取消后的隐藏等待。
    独立进程组让客户端及其同组子进程一起终止；容器本身由 close() 删除。
    """
    if timeout <= 0:
        raise ValueError("命令超时必须大于零")
    if os.name != "posix":
        raise SandboxError("当前受限执行器仅支持 macOS/Linux")
    deadline = time.monotonic() + timeout
    pending = memoryview(payload.encode() if payload else b"")
    try:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )
    except OSError as exc:
        raise SandboxError(f"无法启动命令客户端：{exc}") from exc
    output = bytearray()
    primary_error: BaseException | None = None
    try:
        assert process.stdin is not None and process.stdout is not None
        with selectors.DefaultSelector() as selector:
            os.set_blocking(process.stdin.fileno(), False)
            os.set_blocking(process.stdout.fileno(), False)
            selector.register(process.stdout, selectors.EVENT_READ)
            if pending:
                selector.register(process.stdin, selectors.EVENT_WRITE)
            else:
                process.stdin.close()
            # 即使客户端退出，后代仍可能持有输出管道；同样受期限约束。
            while selector.get_map() or process.poll() is None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise SandboxError("容器命令超时（包含输入、输出和进程退出）")
                for key, _ in selector.select(timeout=min(remaining, 0.05)):
                    if key.events == selectors.EVENT_WRITE:
                        try:
                            written = os.write(key.fd, pending[:65536])
                        except BlockingIOError:
                            continue
                        except BrokenPipeError as exc:
                            raise SandboxError("容器命令输入通道关闭") from exc
                        pending = pending[written:]
                        if not pending:
                            selector.unregister(key.fileobj)
                            process.stdin.close()
                    else:
                        try:
                            chunk = os.read(key.fd, 4096)
                        except BlockingIOError:
                            continue
                        if not chunk:
                            selector.unregister(key.fileobj)
                        elif len(output) + len(chunk) > MAX_OUTPUT_BYTES:
                            raise SandboxError("容器输出超过 32000 字节限制")
                        else:
                            output.extend(chunk)
        return process.returncode, output.decode(errors="replace")
    except OSError as exc:
        primary_error = SandboxError(f"命令客户端管道操作失败：{exc}")
        raise primary_error from exc
    except BaseException as exc:
        primary_error = exc
        raise
    finally:
        cleanup_errors = []
        try:
            # 正常完成时也清除留在本进程组的后代。
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except OSError as exc:
            cleanup_errors.append(f"终止客户端进程组 {process.pid} 失败：{exc}")
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                try:
                    stream.close()  # 无缓冲且无后台读写，不会等待管道排空。
                except OSError as exc:
                    cleanup_errors.append(f"关闭客户端管道失败：{exc}")
        try:
            process.wait(timeout=REAP_TIMEOUT_SECONDS)
        except (subprocess.TimeoutExpired, OSError) as exc:
            cleanup_errors.append(f"客户端进程 {process.pid} 未在回收期限内退出：{exc}")
        if cleanup_errors:
            message = "；".join(cleanup_errors)
            if primary_error is not None:
                primary_error.add_note(message)
            else:
                raise SandboxError(message)


class DockerSandbox:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.name = "coding-agent-" + uuid4().hex
        self.docker = shutil.which("docker")
        self.active = False
        self._cleanup_pending = False
        self.cleanup_errors: list[str] = []
        self.helper = Path(__file__).with_name("helper.py").read_text()

    def _run(self, args: list[str], payload: str | None = None) -> tuple[int, str]:
        if not self.docker:
            raise SandboxError("未找到 Docker；请安装并启动 Docker Desktop")
        try:
            return bounded_run([self.docker, *args], self.settings.command_timeout_seconds, payload)
        except SandboxError as exc:
            self.close(primary_error=exc)
            raise

    def __enter__(self) -> "DockerSandbox":
        if not self.docker:
            raise SandboxError("未找到 Docker；禁止回退到宿主机执行")
        s = self.settings
        self.active = True  # 即使 run 客户端超时也按名称清理。
        self._cleanup_pending = True
        try:
            code, output = self._run(
                [
                    "run",
                    "--detach",
                    "--rm",
                    "--pull=never",
                    "--name",
                    self.name,
                    "--network=none",
                    "--read-only",
                    "--cap-drop=ALL",
                    "--security-opt=no-new-privileges",
                    "--user=1000:1000",
                    f"--cpus={s.cpus}",
                    f"--memory={s.memory_mb}m",
                    f"--memory-swap={s.memory_mb}m",
                    f"--pids-limit={s.pids_limit}",
                    "--ulimit",
                    "nofile=128:128",
                    "--log-driver=none",
                    "--tmpfs",
                    "/workspace:rw,noexec,nosuid,size=16m,uid=1000,gid=1000,mode=700",
                    "--tmpfs",
                    "/tmp:rw,noexec,nosuid,size=16m,uid=1000,gid=1000,mode=700",
                    "--workdir=/workspace",
                    "--entrypoint=python",
                    s.image,
                    "-I",
                    "-c",
                    "import time; time.sleep(1800)",
                ]
            )
            if code:
                raise SandboxError(f"容器启动失败：{output}")
            return self
        except BaseException as exc:
            if self.active:
                self.close(primary_error=exc)
            raise

    def operation(self, op: str, **values: Any) -> dict[str, Any]:
        if not self.active:
            raise SandboxError("容器未启动或已终止")
        payload = json.dumps({"op": op, **values})
        if len(payload.encode()) > 64000:
            raise SandboxError("输入过大")
        code, output = self._run(
            ["exec", "-i", self.name, "python", "-I", "-c", self.helper], payload
        )
        if code:
            raise SandboxError(f"文件操作失败：{output}")
        try:
            return dict(json.loads(output))
        except (ValueError, TypeError) as exc:
            raise SandboxError("容器返回了无效 JSON") from exc

    def run_tests(self) -> dict[str, Any]:
        if not self.active:
            raise SandboxError("容器未启动或已终止")
        code, output = self._run(
            [
                "exec",
                self.name,
                "python",
                "-I",
                "-m",
                "pytest",
                "-q",
                "-p",
                "no:cacheprovider",
                "--override-ini=addopts=",
                "--rootdir=/oracle",
                "/oracle/test_oracle.py",
            ]
        )
        return {"exit_code": code, "output": output}

    def close(self, primary_error: BaseException | None = None) -> None:
        """关闭执行权限，再尝试删除；失败时保留待清理状态以允许显式重试。"""
        if not (self.active or self._cleanup_pending) or not self.docker:
            return
        self.active = False
        self._cleanup_pending = True
        try:
            code, output = bounded_run([self.docker, "rm", "--force", self.name], 10)
            if code and "No such container" not in output:
                raise SandboxError(output)
        except Exception as exc:
            message = f"容器清理失败，请检查 {self.name}：{exc}"
            # 下层进程回收诊断也必须保留。
            for note in getattr(exc, "__notes__", []):
                message += f"；{note}"
            self.cleanup_errors.append(message)
            if primary_error is not None:
                primary_error.add_note(message)
                return
            raise SandboxError(message) from exc
        self._cleanup_pending = False

    def __exit__(self, exc_type: Any, exc_value: BaseException | None, traceback: Any) -> None:
        self.close(primary_error=exc_value)
