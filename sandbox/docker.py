"""Docker 命令只由可信代码组装，无 shell、无挂载、无网络、无宿主执行回退。"""

import json
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any
from uuid import uuid4

from configs.settings import Settings


class SandboxError(RuntimeError):
    """容器不可用、执行超时或违反运行限制。"""


def bounded_run(argv: list[str], timeout: int, payload: str | None = None) -> tuple[int, str]:
    """持续排空输出但限制保存量，超过限制立即结束客户端。"""
    process = subprocess.Popen(
        argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    output = bytearray()
    overflow = threading.Event()

    def drain() -> None:
        assert process.stdout is not None
        while chunk := process.stdout.read(4096):
            remaining = 32000 - len(output)
            output.extend(chunk[:remaining])
            if len(chunk) > remaining:
                overflow.set()
                process.kill()
                break

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()
    try:
        assert process.stdin is not None
        if payload:
            process.stdin.write(payload.encode())
        process.stdin.close()
        process.wait(timeout=timeout)
    except (subprocess.TimeoutExpired, BrokenPipeError) as exc:
        process.kill()
        process.wait()
        raise SandboxError("容器命令超时或输入通道关闭") from exc
    finally:
        reader.join(timeout=2)
        if process.stdout:
            process.stdout.close()
    if overflow.is_set():
        raise SandboxError("容器输出超过 32000 字节限制")
    return process.returncode, output.decode(errors="replace")


class DockerSandbox:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.name = "coding-agent-" + uuid4().hex
        self.docker = shutil.which("docker")
        self.active = False
        self.helper = Path(__file__).with_name("helper.py").read_text()

    def _run(self, args: list[str], payload: str | None = None) -> tuple[int, str]:
        if not self.docker:
            raise SandboxError("未找到 Docker；请安装并启动 Docker Desktop")
        try:
            return bounded_run([self.docker, *args], self.settings.command_timeout_seconds, payload)
        except SandboxError:
            self.close()
            raise

    def __enter__(self) -> "DockerSandbox":
        if not self.docker:
            raise SandboxError("未找到 Docker；禁止回退到宿主机执行")
        s = self.settings
        self.active = True  # 即使 run 客户端超时也按名称清理。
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
        except BaseException:
            self.close()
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

    def close(self) -> None:
        if self.active and self.docker:
            self.active = False
            code, output = bounded_run([self.docker, "rm", "--force", self.name], 10)
            if code and "No such container" not in output:
                raise SandboxError(f"容器清理失败，请检查 {self.name}：{output}")

    def __exit__(self, *args: Any) -> None:
        self.close()
