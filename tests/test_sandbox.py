import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from configs.settings import Settings
from sandbox import helper
from sandbox.docker import DockerSandbox, SandboxError, bounded_run


def test_docker_security_arguments() -> None:
    calls = []

    def fake_run(argv, timeout, payload=None):
        calls.append(argv)
        return 0, "container-id"

    with (
        patch("sandbox.docker.shutil.which", return_value="/usr/bin/docker"),
        patch("sandbox.docker.bounded_run", side_effect=fake_run),
    ):
        with DockerSandbox(Settings(model="test")):
            pass
    args = calls[0]
    for expected in [
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--memory=256m",
        "--cpus=1.0",
        "--user=1000:1000",
    ]:
        assert expected in args
    assert not {"--privileged", "-v", "--volume", "--mount"} & set(args)
    assert calls[-1][1:3] == ["rm", "--force"]


def test_missing_docker_never_falls_back() -> None:
    with patch("sandbox.docker.shutil.which", return_value=None):
        with pytest.raises(SandboxError, match="宿主机"):
            with DockerSandbox(Settings(model="test")):
                pytest.fail("不能进入")


def test_timeout_removes_container() -> None:
    calls = []

    def fake_run(argv, timeout, payload=None):
        calls.append(argv)
        if "exec" in argv:
            raise SandboxError("超时")
        return 0, "ok"

    with (
        patch("sandbox.docker.shutil.which", return_value="docker"),
        patch("sandbox.docker.bounded_run", side_effect=fake_run),
    ):
        with DockerSandbox(Settings(model="test")) as box:
            with pytest.raises(SandboxError):
                box.run_tests()
            assert not box.active
    assert calls[-1][1:3] == ["rm", "--force"]


@pytest.mark.parametrize("name", ["../bad.py", "/etc/passwd", "a/../../bad.py", "file.txt"])
def test_path_rejected(tmp_path: Path, monkeypatch, name: str) -> None:
    monkeypatch.setattr(helper, "ROOT", tmp_path)
    with pytest.raises(ValueError):
        helper.safe_path(name)


def test_helper_edit_search_and_symlink(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(helper, "ROOT", tmp_path)
    assert helper.perform({"op": "seed", "path": "demo.py", "content": "x = 1"})["written"]
    assert helper.perform({"op": "search", "query": "x"})["matches"][0]["line"] == 1
    assert helper.perform({"op": "replace", "path": "demo.py", "old": "1", "new": "2"})
    assert helper.perform({"op": "read", "path": "demo.py"})["content"] == "x = 2"
    (tmp_path / "link.py").symlink_to(tmp_path / "demo.py")
    with pytest.raises(ValueError, match="符号链接"):
        helper.safe_path("link.py")
    with pytest.raises(ValueError, match="唯一"):
        helper.perform({"op": "replace", "path": "demo.py", "old": "missing", "new": ""})


def test_trusted_child_output_limit() -> None:
    # 仅执行本测试中编写的可信代码，不执行目标仓库代码。
    with pytest.raises(SandboxError, match="输出"):
        bounded_run([sys.executable, "-c", "print('x' * 40000)"], 3)


def test_trusted_child_timeout() -> None:
    with pytest.raises(SandboxError, match="超时"):
        bounded_run([sys.executable, "-c", "import time; time.sleep(3)"], 1)


@pytest.mark.parametrize("failure_site", ["start", "exec", "body"])
def test_cleanup_failure_preserves_original_exception(failure_site: str) -> None:
    original = SandboxError("原始执行故障") if failure_site != "body" else ValueError("业务故障")
    cleanup = SandboxError("模拟 Docker 服务不可达")
    box = None

    def fake_run(argv, timeout, payload=None):
        if "rm" in argv:
            raise cleanup
        if (failure_site == "start" and "run" in argv) or (
            failure_site == "exec" and "exec" in argv
        ):
            raise original
        return 0, "container-id"

    with (
        patch("sandbox.docker.shutil.which", return_value="docker"),
        patch("sandbox.docker.bounded_run", side_effect=fake_run),
    ):
        box = DockerSandbox(Settings(model="test"))
        with pytest.raises(type(original)) as caught:
            with box:
                if failure_site == "body":
                    raise original
                box.run_tests()
        assert caught.value is original
        assert box.name in "".join(original.__notes__)
        assert "模拟 Docker 服务不可达" in "".join(original.__notes__)
        assert box.cleanup_errors
        assert not box.active
        with pytest.raises(SandboxError, match="未启动"):
            box.run_tests()


@pytest.mark.parametrize("failure", [SandboxError("清理命令超时"), (1, "daemon unavailable")])
def test_close_failure_is_visible_and_can_retry(failure) -> None:
    calls = []

    def fake_run(argv, timeout, payload=None):
        calls.append(argv)
        if len(calls) == 1:
            if isinstance(failure, Exception):
                raise failure
            return failure
        return 0, "removed"

    with (
        patch("sandbox.docker.shutil.which", return_value="docker"),
        patch("sandbox.docker.bounded_run", side_effect=fake_run),
    ):
        box = DockerSandbox(Settings(model="test"))
        box.active = True
        with pytest.raises(SandboxError, match=box.name):
            box.close()
        assert not box.active
        box.close()  # 清理失败后仍可重试，成功后幂等。
        box.close()
        assert len(calls) == 2


def test_cleanup_failure_without_body_error_fails_context() -> None:
    def fake_run(argv, timeout, payload=None):
        return (1, "cleanup failed") if "rm" in argv else (0, "container-id")

    with (
        patch("sandbox.docker.shutil.which", return_value="docker"),
        patch("sandbox.docker.bounded_run", side_effect=fake_run),
    ):
        with pytest.raises(SandboxError, match="容器清理失败"):
            with DockerSandbox(Settings(model="test")):
                pass


def test_already_removed_container_is_successful_cleanup() -> None:
    with (
        patch("sandbox.docker.shutil.which", return_value="docker"),
        patch("sandbox.docker.bounded_run", return_value=(1, "No such container")) as run,
    ):
        box = DockerSandbox(Settings(model="test"))
        box.active = True
        box.close()
        box.close()
        assert run.call_count == 1
        assert not box.cleanup_errors
