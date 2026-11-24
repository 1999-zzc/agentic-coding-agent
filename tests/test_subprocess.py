"""仅启动测试自写的可信进程，覆盖管道阻塞和故障后回收。"""

import os
import signal
import subprocess
import sys
import time

import pytest

from sandbox import docker
from sandbox.docker import REAP_TIMEOUT_SECONDS, SandboxError, bounded_run


@pytest.fixture
def children(monkeypatch):
    processes = []
    original = subprocess.Popen

    def capture(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(docker.subprocess, "Popen", capture)
    yield processes
    for process in processes:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=2)


def assert_reclaimed(processes):
    assert len(processes) == 1
    process = processes[0]
    assert process.poll() is not None
    assert process.stdin.closed
    assert process.stdout.closed


@pytest.mark.timeout(8)
def test_nonreading_child_cannot_block_stdin_forever(children):
    started = time.monotonic()
    with pytest.raises(SandboxError, match="超时"):
        bounded_run([sys.executable, "-c", "import time; time.sleep(30)"], 1, "x" * 2_000_000)
    assert time.monotonic() - started < 1 + REAP_TIMEOUT_SECONDS + 1
    assert_reclaimed(children)


def test_duplex_io_and_eof_deliver_complete_input(children):
    script = (
        "import sys; sys.stdout.write('x' * 20000); sys.stdout.flush(); "
        "data = sys.stdin.buffer.read(); print(len(data))"
    )
    code, output = bounded_run([sys.executable, "-c", script], 3, "中" * 100_000)
    assert code == 0
    assert output == "x" * 20000 + "300000\n"
    assert_reclaimed(children)


def test_child_closing_stdin_early_is_reclaimed(children):
    script = "import os, time; os.close(0); time.sleep(30)"
    with pytest.raises(SandboxError, match="输入通道"):
        bounded_run([sys.executable, "-c", script], 3, "x" * 2_000_000)
    assert_reclaimed(children)


def test_wait_after_output_eof_has_deadline(children):
    script = "import os, time; os.close(1); os.close(2); time.sleep(30)"
    with pytest.raises(SandboxError, match="超时"):
        bounded_run([sys.executable, "-c", script], 1)
    assert_reclaimed(children)


def test_descendant_holding_stdout_has_deadline(children, monkeypatch):
    groups = []
    killpg = os.killpg

    def capture_kill(group, sig):
        groups.append((group, sig))
        killpg(group, sig)

    monkeypatch.setattr(docker.os, "killpg", capture_kill)
    script = (
        "import subprocess, sys; "
        "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])"
    )
    with pytest.raises(SandboxError, match="超时"):
        bounded_run([sys.executable, "-c", script], 1)
    assert (children[0].pid, signal.SIGKILL) in groups
    assert_reclaimed(children)


def test_output_overflow_reclaims_process_and_pipes(children):
    with pytest.raises(SandboxError, match="输出"):
        bounded_run([sys.executable, "-c", "print('x' * 40000)"], 3)
    assert_reclaimed(children)


@pytest.mark.parametrize("execution_times_out", [False, True])
def test_reap_failure_is_bounded_and_preserves_primary_error(monkeypatch, execution_times_out):
    original = subprocess.Popen
    processes = []
    waits = []

    def capture(*args, **kwargs):
        process = original(*args, **kwargs)
        processes.append(process)

        def failed_wait(timeout):
            waits.append(timeout)
            raise subprocess.TimeoutExpired("simulated-reap-failure", timeout)

        monkeypatch.setattr(process, "wait", failed_wait)
        return process

    monkeypatch.setattr(docker.subprocess, "Popen", capture)
    script = "import time; time.sleep(30)" if execution_times_out else "print('ok')"
    try:
        with pytest.raises(SandboxError) as caught:
            bounded_run([sys.executable, "-c", script], 1)
        if execution_times_out:
            assert "超时" in str(caught.value)
            assert "回收期限" in "".join(caught.value.__notes__)
        else:
            assert "回收期限" in str(caught.value)
        assert waits == [REAP_TIMEOUT_SECONDS]
    finally:
        for process in processes:
            # 不使用注入失败的 wait 方法；确保测试本身也真实回收。
            original.wait(process, timeout=2)


def test_invalid_timeout_and_spawn_error():
    with pytest.raises(ValueError, match="大于零"):
        bounded_run([sys.executable], 0)
    with pytest.raises(SandboxError, match="无法启动"):
        bounded_run(["/nonexistent/coding-agent-test-executable"], 1)
