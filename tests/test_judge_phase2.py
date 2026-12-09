"""断言可信边界与新容器裁判调用，不把存根结果当作真实验收。"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from configs.settings import Settings
from evaluation import judge
from evaluation.task_loader import load_task
from sandbox.docker import DockerSandbox, SandboxError


def task():
    return load_task(Path("evaluation/dev_tasks/pricing_tax"))


def test_agent_install_does_not_send_final_tests_and_masks_legacy_oracle() -> None:
    calls = []

    def run(argv, timeout, payload=None):
        calls.append((argv, payload))
        return (0, '{"written": true}') if "-i" in argv and "--user=0:0" not in argv else (0, "ok")

    with (
        patch("sandbox.docker.shutil.which", return_value="docker"),
        patch("sandbox.docker.bounded_run", side_effect=run),
    ):
        with DockerSandbox(Settings(model="test"), isolated_tests=True) as sandbox:
            sandbox.install_task(task())
            with pytest.raises(SandboxError, match="重新安装"):
                sandbox.install_task(task())
    serialized = json.dumps(calls)
    assert "/oracle:rw,noexec,nosuid,size=1m,mode=555" in calls[0][0]
    installs = [call for call in calls if "--user=0:0" in call[0]]
    assert len(installs) == 1
    assert installs[0][0][-1] == "/visible"
    assert "chmod(0o444)" in installs[0][0][-2]
    assert "chmod(0o555)" in installs[0][0][-2]
    for content in task().final_tests.values():
        assert content not in serialized
    for _, payload in calls:
        if payload and '"op"' in payload:
            data = json.loads(payload)
            assert set(data["source_paths"]) == set(task().sources)


def test_install_requires_isolated_and_fresh_container() -> None:
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"))
        sandbox.active = True
        with pytest.raises(SandboxError, match="隔离"):
            sandbox.install_task(task())


def test_export_only_original_source_names() -> None:
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"), isolated_tests=True)
        sandbox._source_paths = ["a.py", "pkg/b.py"]
        with patch.object(
            sandbox, "operation", side_effect=[{"content": "a=1"}, {"content": "b=2"}]
        ) as operation:
            assert sandbox.export_sources() == {"a.py": "a=1", "pkg/b.py": "b=2"}
            assert [call.kwargs["path"] for call in operation.call_args_list] == [
                "a.py",
                "pkg/b.py",
            ]


def test_judge_always_creates_fresh_isolated_container(monkeypatch) -> None:
    created = []

    class JudgeSandbox:
        def __init__(self, settings, *, isolated_tests):
            assert isolated_tests
            self.settings = settings
            self.sources = None
            created.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def install_evaluation(self, supplied_task, sources):
            assert supplied_task is selected
            self.sources = sources

        def run_final_tests(self, command):
            assert command == selected.final_command
            return {"exit_code": 0, "output": "stub-only"}

    selected = task()
    monkeypatch.setattr(judge, "DockerSandbox", JudgeSandbox)
    settings = Settings(model="test")
    for _ in range(2):
        result = judge.verify_patch(settings, selected, selected.sources)
        assert result["passed"]
    assert len(created) == 2 and created[0] is not created[1]
    assert settings.image == "coding-agent-sandbox:phase1"


def test_final_install_rejects_unexpected_patch_files() -> None:
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"), isolated_tests=True)
        sandbox.active = True
        with pytest.raises(SandboxError, match="集合"):
            sandbox.install_evaluation(task(), {"unexpected.py": "x=1"})


def test_only_fixed_test_commands_run() -> None:
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"), isolated_tests=True)
        sandbox.active = True
        with pytest.raises(SandboxError, match="固定"):
            sandbox.run_final_tests(["sh", "-c", "pytest"])


def test_existing_run_tests_tool_uses_visible_suite_for_installed_task() -> None:
    with patch("sandbox.docker.shutil.which", return_value="docker"):
        sandbox = DockerSandbox(Settings(model="test"), isolated_tests=True)
        sandbox.active = True
        sandbox._visible_command = task().visible_command
        with patch.object(sandbox, "_run", return_value=(0, "visible passed")) as run:
            assert sandbox.run_tests()["exit_code"] == 0
        argv = run.call_args.args[0]
        assert "/visible" in argv
        assert "/oracle/test_oracle.py" not in argv
