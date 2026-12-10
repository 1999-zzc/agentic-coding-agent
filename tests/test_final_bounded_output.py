"""只启动可信测试脚本/Git，覆盖流式落盘上限与超时，不执行目标代码。"""

import os
import subprocess
import sys

import pytest

from evaluation import swebench_adapter as swe
from sandbox import docker
from sandbox.docker import SandboxError, bounded_run_to_file


def test_binary_output_is_exact_and_not_text_decoded(tmp_path):
    path = tmp_path / "pack"
    assert (
        bounded_run_to_file(
            [sys.executable, "-c", "import sys;sys.stdout.buffer.write(bytes(range(256))*50)"],
            3,
            path,
            payload="",
            max_output_bytes=12800,
        )
        == 0
    )
    assert path.read_bytes() == bytes(range(256)) * 50
    assert path.stat().st_mode & 0o777 == 0o600


def test_stream_limit_reclaims_child_and_removes_partial_file(tmp_path, monkeypatch):
    original = subprocess.Popen
    processes = []

    def capture(*args, **kwargs):
        child = original(*args, **kwargs)
        processes.append(child)
        return child

    monkeypatch.setattr(docker.subprocess, "Popen", capture)
    path = tmp_path / "pack"
    with pytest.raises(SandboxError, match="4096"):
        bounded_run_to_file(
            [sys.executable, "-c", "import os,time;os.write(1,b'x'*20000);time.sleep(30)"],
            3,
            path,
            payload="",
            max_output_bytes=4096,
        )
    assert not path.exists()
    assert processes[0].poll() is not None
    assert processes[0].stdin.closed and processes[0].stdout.closed


def test_stream_input_timeout_and_existing_file_preserved(tmp_path):
    path = tmp_path / "pack"
    with pytest.raises(SandboxError, match="超时"):
        bounded_run_to_file(
            [sys.executable, "-c", "import time;time.sleep(30)"],
            1,
            path,
            payload="x" * 2_000_000,
            max_output_bytes=4096,
        )
    assert not path.exists()
    path.write_bytes(b"trusted")
    with pytest.raises(FileExistsError):
        bounded_run_to_file([sys.executable], 1, path, payload="", max_output_bytes=2)
    assert path.read_bytes() == b"trusted"


def test_swe_pack_enforces_limit_before_large_file_is_accepted(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args], timeout=10).decode().strip()

    git("init", "-q")
    # 可信随机字节仅作为Git对象，不是项目/裁判代码，不会被执行。
    (repo / "blob.dat").write_bytes(os.urandom(16000))
    git("add", "blob.dat")
    git("-c", "user.name=test", "-c", "user.email=test@localhost", "commit", "-qm", "base")
    monkeypatch.setattr(swe, "MAX_BASE_PACK_BYTES", 1024)
    dest = tmp_path / "base.pack"
    with pytest.raises(swe.SWEAdapterError, match="限额"):
        swe.write_base_pack(repo, git("rev-parse", "HEAD"), dest)
    assert not dest.exists()
