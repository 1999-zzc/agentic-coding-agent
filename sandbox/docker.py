"""Docker 命令只由可信代码组装，无 shell、无挂载、无网络、无宿主执行回退。"""

import json
import os
import re
import selectors
import shutil
import signal
import subprocess
import time
from pathlib import Path
from typing import Any, BinaryIO
from uuid import uuid4

from algorithms.contracts import TaskSpec
from configs.settings import Settings


class SandboxError(RuntimeError):
    """容器不可用、执行超时或违反运行限制。"""


# 故障后的客户端进程回收另外预留 2 秒，不使用无期限 wait()。
REAP_TIMEOUT_SECONDS = 2
MAX_OUTPUT_BYTES = 32000


def bounded_run(argv: list[str], timeout: int, payload: str | None = None) -> tuple[int, str]:
    """输入、输出和退出共享期限；普通命令保留32000字节内存输出上限。"""
    return _bounded_run(argv, timeout, payload, None, MAX_OUTPUT_BYTES)


def bounded_run_to_file(
    argv: list[str], timeout: int, destination: Path, *, payload: str, max_output_bytes: int
) -> int:
    """复用有界双向管道，逐块校验后落盘；失败删除不完整文件，不缓冲完整对象包。"""
    if max_output_bytes < 1:
        raise ValueError("文件输出上限必须大于零")
    # 独占创建，避免覆盖已有可信产物；调用者负责提供可信目录。
    with destination.open("xb", buffering=0) as stream:
        try:
            destination.chmod(0o600)
            code, _ = _bounded_run(argv, timeout, payload, stream, max_output_bytes)
            if code:
                raise SandboxError("文件输出命令退出非零")
            return code
        except BaseException as exc:
            try:
                destination.unlink(missing_ok=True)
            except OSError as cleanup:
                exc.add_note("删除未完成输出失败：" + str(cleanup))
            raise


def _bounded_run(
    argv: list[str],
    timeout: int,
    payload: str | None,
    output_stream: BinaryIO | None,
    output_limit: int,
) -> tuple[int, str]:
    """POSIX非阻塞输入/输出与进程组回收；可流式写可信文件，限制写入前生效。"""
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
            stderr=subprocess.DEVNULL if output_stream is not None else subprocess.STDOUT,
            bufsize=0,
            start_new_session=True,
        )
    except OSError as exc:
        raise SandboxError(f"无法启动命令客户端：{exc}") from exc
    output = bytearray()
    output_bytes = 0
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
                        elif output_bytes + len(chunk) > output_limit:
                            raise SandboxError(f"容器输出超过 {output_limit} 字节限制")
                        else:
                            output_bytes += len(chunk)
                            if output_stream is None:
                                output.extend(chunk)
                            elif output_stream.write(chunk) != len(chunk):
                                raise SandboxError("命令输出文件未完整写入")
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


def evaluation_labels() -> list[str]:
    label = os.environ.get("CODING_AGENT_EVAL_JOB_ID")
    if not label:
        return []
    if not re.fullmatch(r"[0-9a-f]{64}", label):
        raise SandboxError("非法评测容器标签")
    return ["--label", "org.agentic-coding-agent.eval-job=" + label]


def harness_labels(owner: str | None) -> list[str]:
    if owner is None:
        return []
    if not re.fullmatch(r"[0-9a-f]{32}", owner):
        raise SandboxError("非法运行控制容器所有者标识")
    return ["--label", "org.agentic-coding-agent.harness-owner=" + owner]


class DockerSandbox:
    def __init__(self, settings: Settings, *, isolated_tests: bool = False) -> None:
        self.settings = settings
        self.harness_owner: str | None = None
        self.isolated_tests = isolated_tests
        self._source_paths: list[str] | None = None
        self._visible_paths: list[str] = []
        self._visible_command: list[str] | None = None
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
                    *evaluation_labels(),
                    *harness_labels(self.harness_owner),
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
                    "--tmpfs",
                    "/visible:rw,noexec,nosuid,size=16m,uid=0,gid=0,mode=755",
                    "--tmpfs",
                    "/judge:rw,noexec,nosuid,size=16m,uid=0,gid=0,mode=755",
                    *(
                        ["--tmpfs", "/oracle:rw,noexec,nosuid,size=1m,mode=555"]
                        if self.isolated_tests
                        else []
                    ),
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
        if self._source_paths is not None:
            # 参数来自可信控制器，模型不能覆盖授权文件集合。
            values = {
                **values,
                "source_paths": self._source_paths,
                "visible_paths": self._visible_paths,
            }
        payload = json.dumps({"op": op, **values}, ensure_ascii=False)
        if len(payload.encode()) > 128000:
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
        if self._visible_command is not None:
            return self.run_visible_tests()
        if not self.active:
            raise SandboxError("容器未启动或已终止")
        return self._run_pytest(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                "--override-ini=addopts=",
                "--rootdir=/oracle",
                "/oracle/test_oracle.py",
            ]
        )

    def _install_readonly_tests(self, root: str, files: dict[str, str]) -> None:
        """仅可信初始化使用 root（管理员）写入独立测试目录。"""
        if root not in {"/visible", "/judge"}:
            raise SandboxError("非法测试根目录")
        # 根目录为 root 所有且测试后不再可写；运行目标代码仍为 UID 1000。
        script = """import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name, content in json.load(sys.stdin).items():
    relative = Path(name)
    if relative.is_absolute() or '..' in relative.parts or not name.endswith('.py'):
        raise ValueError('invalid test path')
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(0o444)
for directory in sorted((p for p in root.rglob('*') if p.is_dir()),
                        key=lambda p: len(p.parts), reverse=True):
    directory.chmod(0o555)
root.chmod(0o555)
"""
        payload = json.dumps(files, ensure_ascii=False)
        if len(payload.encode()) > 3_200_000:
            raise SandboxError("测试文件输入过大")
        code, output = self._run(
            ["exec", "-i", "--user=0:0", self.name, "python", "-I", "-c", script, root],
            payload,
        )
        if code:
            raise SandboxError(f"安装只读测试失败：{output}")

    def _seed_sources(self, files: dict[str, str]) -> None:
        self._source_paths = sorted(files)
        for path, content in files.items():
            result = self.operation("seed", path=path, content=content)
            if result != {"written": True}:
                raise SandboxError(f"初始化源码失败：{result}")

    def install_task(self, task: TaskSpec) -> None:
        """只注入源码与可见测试；最终裁判不进入智能体容器。"""
        if not self.active or not self.isolated_tests:
            raise SandboxError("多文件任务要求启动已隔离旧裁判的容器")
        if self._source_paths is not None:
            raise SandboxError("同一容器不能重新安装任务")
        self._seed_sources(task.sources)
        self._visible_paths = sorted(task.visible_tests)
        self._visible_command = task.visible_command
        self._install_readonly_tests("/visible", task.visible_tests)

    def install_evaluation(self, task: TaskSpec, sources: dict[str, str]) -> None:
        """只由新建评测容器调用，不注入可见测试或运行中产物。"""
        if not self.active or not self.isolated_tests or self._source_paths is not None:
            raise SandboxError("最终验收必须在空白隔离容器中初始化")
        if set(sources) != set(task.sources):
            raise SandboxError("补丁源码集合必须与初始任务完全一致")
        self._seed_sources(sources)
        self._install_readonly_tests("/judge", task.final_tests)

    def _run_fixed_tests(self, command: list[str], root: str) -> dict[str, Any]:
        if not self.active:
            raise SandboxError("容器未启动或已终止")
        expected = ["python", "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", root]
        if command != expected or root not in {"/visible", "/judge"}:
            raise SandboxError("测试命令必须使用任务契约中的固定安全模板")
        return self._run_pytest(command[4:])

    def _run_pytest(self, arguments: list[str]) -> dict[str, Any]:
        """容器内每次测试均使用新字节码命名空间，不复用同秒等长修改的旧缓存。

        -B只禁止写入，仍会读已有pyc；-I又会忽略PYTHON*环境设置。
        因此在导入pytest/目标之前显式设置全新pycache_prefix，同时禁写，
        隔离普通导入和pytest断言重写缓存；临时目录由上下文有界生命周期清理。
        """
        if not self.active:
            raise SandboxError("容器未启动或已终止")
        runner = """import sys
import tempfile
with tempfile.TemporaryDirectory(prefix='coding-agent-pycache-', dir='/tmp') as cache:
    sys.pycache_prefix = cache
    sys.dont_write_bytecode = True
    import pytest
    sys.path.insert(0, '/workspace')
    exit_code = pytest.main(sys.argv[1:])
raise SystemExit(exit_code)
"""
        code, output = self._run(
            ["exec", self.name, "python", "-I", "-B", "-c", runner, *arguments]
        )
        return {"exit_code": code, "output": output}

    def run_visible_tests(self) -> dict[str, Any]:
        if self._visible_command is None:
            raise SandboxError("尚未安装可见测试")
        return self._run_fixed_tests(self._visible_command, "/visible")

    def run_final_tests(self, command: list[str]) -> dict[str, Any]:
        return self._run_fixed_tests(command, "/judge")

    def check_syntax(self) -> dict[str, Any]:
        """仅在容器内对源码白名单做 AST/编译检查，不导入或执行目标代码。"""
        if not self.active or self._source_paths is None:
            raise SandboxError("语法检查要求已安装任务的运行容器")
        script = """import ast, json, sys
from pathlib import Path
root = Path('/workspace')
checks = []
for name in json.load(sys.stdin):
    path = root / name
    try:
        if any(p.is_symlink() for p in [path, *path.parents]):
            raise ValueError('source symlink is forbidden')
        if not path.resolve().is_relative_to(root):
            raise ValueError('source path escapes workspace')
        if path.stat().st_size > 16000:
            raise ValueError('source exceeds size limit')
        source = path.read_text()
        ast.parse(source, filename=name)
        compile(source, name, 'exec', dont_inherit=True)
        checks.append({'path': name, 'passed': True})
    except (SyntaxError, ValueError, OSError, UnicodeError, RecursionError) as exc:
        checks.append({'path': name, 'passed': False, 'error_type': type(exc).__name__,
                       'error_message': str(exc), 'line': getattr(exc, 'lineno', None)})
print(json.dumps({'checks': checks}))
raise SystemExit(0 if all(check['passed'] for check in checks) else 1)
"""
        code, output = self._run(
            ["exec", "-i", self.name, "python", "-I", "-c", script],
            json.dumps(self._source_paths),
        )
        try:
            result = json.loads(output)
            checks = result["checks"]
            if not isinstance(checks, list) or len(checks) != len(self._source_paths):
                raise ValueError("静态检查结果数量不匹配")
        except (ValueError, KeyError, TypeError) as exc:
            raise SandboxError("容器静态检查返回无效证据") from exc
        return {"exit_code": code, "output": output, "checks": checks}

    def export_sources(self) -> dict[str, str]:
        """仅导出最初授权的源码；忽略缓存、可见测试和额外运行产物。"""
        if self._source_paths is None:
            raise SandboxError("尚未安装多文件任务")
        files = {}
        for path in self._source_paths:
            result = self.operation("read", path=path)
            if not isinstance(result.get("content"), str):
                raise SandboxError(f"导出源码失败：{result}")
            files[path] = result["content"]
        return files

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
