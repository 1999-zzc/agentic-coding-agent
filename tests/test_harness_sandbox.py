"""沙箱租约和官方后端协议测试；替身不执行不可信目标。"""

import asyncio
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from uuid import uuid4

import pytest
from deepagents.backends.protocol import SandboxBackendProtocol

from algorithms.contracts import TaskSpec
from configs.settings import Settings
from sandbox import helper
from sandbox.backend import READ_TOOLS, RestrictedSandboxBackend
from sandbox.docker import DockerSandbox, SandboxError
from sandbox.manager import LeaseStatus, SandboxManager


def task():
    return TaskSpec(
        task_id="harness_fixture",
        issue="fixture",
        sources={"app.py": "x = 1\n"},
        visible_tests={"test_visible.py": "def test_visible(): assert True\n"},
        final_tests={"test_final.py": "def test_final(): assert True\n"},
    )


class FakeBox:
    """纯字典替身，验证控制器；不是Docker验收。"""

    startup_failure = False
    cleanup_failure = False

    def __init__(self, settings, *, isolated_tests=True):
        self.settings = settings
        self.isolated_tests = isolated_tests
        self.name = "fixture-" + uuid4().hex
        self.docker = "fixture-docker"
        self.active = False
        self._cleanup_pending = False
        self.sources = {"app.py": "x = 1\n", "nested/other.py": "x = 2\n"}
        self.calls = []

    def __enter__(self):
        self.active = self._cleanup_pending = True
        if self.startup_failure:
            raise SandboxError("fixture startup failure")
        return self

    def install_task(self, value):
        self.sources = dict(value.sources)
        self.calls.append(("install_visible", {}))

    def install_evaluation(self, value, sources):
        self.sources = dict(sources)
        self.calls.append(("install_hidden", {}))

    def close(self, primary_error=None):
        self.active = False
        if self._cleanup_pending and self.cleanup_failure:
            if primary_error:
                primary_error.add_note("fixture cleanup failure")
                return
            raise SandboxError("fixture cleanup failure")
        self._cleanup_pending = False

    def operation(self, op, **values):
        self.calls.append((op, values))
        if op == "list":
            return {"files": list(self.sources)}
        if op == "search":
            return {
                "matches": [
                    {"path": p, "line": 1, "text": s.strip()}
                    for p, s in self.sources.items()
                    if values["query"] in s
                ]
            }
        name = values["path"]
        if name not in self.sources:
            return {"error": "outside source allowlist"}
        if op == "read":
            return {"content": self.sources[name]}
        if op == "replace":
            if not values["old"] or self.sources[name].count(values["old"]) != 1:
                return {"error": "unique replacement required"}
            self.sources[name] = self.sources[name].replace(values["old"], values["new"], 1)
            return {"replaced": True}
        return {"error": "unsupported"}

    def run_tests(self):
        return {"exit_code": 0, "output": "fixture test evidence"}

    def check_syntax(self):
        return {"exit_code": 0, "output": "fixture syntax evidence"}


def test_manager_creates_independent_workspaces_and_reclaims_slots():
    events = []
    with SandboxManager(
        2, factory=FakeBox, record=lambda kind, **values: events.append((kind, values))
    ) as manager:
        with (
            manager.task(task(), Settings(model="test")) as first,
            manager.task(task(), Settings(model="test")) as second,
        ):
            assert first.sandbox.name != second.sandbox.name
            first.sandbox.sources["app.py"] = "changed"
            assert second.sandbox.sources["app.py"] == "x = 1\n"
            assert first.snapshot().slot_held
        assert all(row.status == LeaseStatus.CLOSED for row in manager.states())
    assert [kind for kind, _ in events].count("sandbox_start") == 2
    assert [kind for kind, _ in events].count("sandbox_close") == 2


def test_lease_cannot_reenter_or_start_after_manager_closed():
    manager = SandboxManager(factory=FakeBox)
    lease = manager.task(task(), Settings(model="test"))
    with lease:
        with pytest.raises(SandboxError, match="重复进入"):
            lease.__enter__()
    manager.close()
    with pytest.raises(SandboxError, match="关闭"):
        manager.task(task(), Settings(model="test"))
    with pytest.raises(SandboxError):
        lease.__enter__()


def test_capacity_deadline_and_cleanup_quarantine_preserve_original_exception():
    manager = SandboxManager(1, factory=FakeBox)
    lease = manager.task(task(), Settings(model="test"))
    original = ValueError("primary body failure")
    with pytest.raises(ValueError) as caught:
        with lease:
            lease.sandbox.cleanup_failure = True
            raise original
    assert caught.value is original
    assert lease.status == LeaseStatus.QUARANTINED and lease.slot_held
    assert "fixture cleanup failure" in " ".join(original.__notes__)
    with pytest.raises(SandboxError, match="等待超时"):
        with manager.task(task(), Settings(model="test"), acquire_timeout=0.01):
            pytest.fail("quarantined container must still occupy capacity")
    lease.sandbox.cleanup_failure = False
    assert manager.retry_cleanup(lease.lease_id).status == LeaseStatus.CLOSED
    with manager.task(task(), Settings(model="test"), acquire_timeout=0):
        pass
    manager.close()


def test_startup_failure_releases_verified_slot_and_preserves_error():
    class Broken(FakeBox):
        startup_failure = True

    manager = SandboxManager(factory=Broken)
    with pytest.raises(SandboxError, match="startup failure"):
        with manager.task(task(), Settings(model="test")):
            pass
    assert not manager.states()[0].slot_held
    assert manager.states()[0].startup_seconds is not None
    manager.close()


def test_monitor_detects_oom_crash_and_closes_container():
    manager = SandboxManager(factory=FakeBox)
    with manager.task(task(), Settings(model="test")) as lease:
        with patch(
            "sandbox.manager.bounded_run",
            return_value=(0, json.dumps({"Running": False, "OOMKilled": True, "ExitCode": 137})),
        ):
            state = manager.inspect(lease.lease_id)
        assert state.oom_killed and state.exit_code == 137
        assert state.status == LeaseStatus.CLOSED and not state.slot_held
        assert "内存耗尽" in state.error
    manager.close()


def test_monitor_unreachable_fails_closed_and_retains_cleanup_diagnostic():
    manager = SandboxManager(factory=FakeBox)
    with manager.task(task(), Settings(model="test")) as lease:
        with patch(
            "sandbox.manager.bounded_run", side_effect=SandboxError("fixture daemon timeout")
        ):
            with pytest.raises(SandboxError, match="监控失败"):
                manager.inspect(lease.lease_id)
        assert not lease.sandbox.active
    manager.close()


def test_monitor_missing_container_releases_verified_slot():
    manager = SandboxManager(factory=FakeBox)
    with manager.task(task(), Settings(model="test")) as lease:
        with patch("sandbox.manager.bounded_run", return_value=(1, "No such object")):
            state = manager.inspect(lease.lease_id)
        assert state.status == LeaseStatus.CLOSED and state.error == "容器已消失"
    manager.close()


def test_finite_concurrency_never_exceeds_capacity():
    manager = SandboxManager(2, factory=FakeBox)
    lock = threading.Lock()
    active = 0
    peak = 0

    def work(index):
        nonlocal active, peak
        with manager.task(task(), Settings(model="test"), acquire_timeout=1):
            with lock:
                active += 1
                peak = max(peak, active)
            time.sleep(0.01)
            with lock:
                active -= 1

    with ThreadPoolExecutor(max_workers=6) as executor:
        list(executor.map(work, range(8)))
    assert peak == 2
    manager.close()


@pytest.mark.parametrize("capacity", [0, -1, 9, True])
def test_invalid_capacity(capacity):
    with pytest.raises(ValueError):
        SandboxManager(capacity)


@pytest.mark.parametrize("deadline", [-1, float("inf"), float("nan"), 61])
def test_invalid_acquisition_deadline(deadline):
    with pytest.raises(ValueError):
        SandboxManager(factory=FakeBox).task(
            task(), Settings(model="test"), acquire_timeout=deadline
        )


def test_backend_official_protocol_read_edit_and_async_share_boundary():
    box = FakeBox(Settings(model="test"))
    backend = RestrictedSandboxBackend(
        box, allowed_tools=READ_TOOLS | {"replace_source", "run_tests"}
    )
    assert isinstance(backend, SandboxBackendProtocol)
    assert backend.id == box.name
    assert backend.read("/workspace/app.py").file_data["content"] == "x = 1\n"
    assert backend.ls("/workspace").entries[1]["is_dir"]
    assert len(backend.grep("x").matches) == 2
    assert len(backend.glob("*.py").matches) == 2
    assert backend.edit("/workspace/app.py", "1", "3").occurrences == 1
    assert backend.edit("/workspace/app.py", "1", "3").error
    assert backend.execute("run_tests").exit_code == 0
    assert asyncio.run(backend.aread("/workspace/app.py")).file_data["content"] == "x = 3\n"
    assert asyncio.run(backend.aexecute("run_tests")).exit_code == 0


@pytest.mark.parametrize(
    "name",
    [
        "/etc/passwd",
        "/workspace/../secret.py",
        "/workspace/foo/../../escape.py",
        "/workspace/file.txt",
        "/workspace/a\\b.py",
        "/workspace/./app.py",
    ],
)
def test_backend_path_escape_rejected_before_container_call(name):
    box = FakeBox(Settings(model="test"))
    result = RestrictedSandboxBackend(box).read(name)
    assert result.error and not box.calls


@pytest.mark.parametrize(
    "command",
    ["ls", "bash", "python -c 'print(1)'", "run_tests; cat /etc/passwd", "$(id)", "rm -rf /"],
)
def test_backend_never_executes_free_shell(command):
    box = FakeBox(Settings(model="test"))
    assert RestrictedSandboxBackend(box).execute(command).exit_code == 126
    assert not box.calls


def test_backend_denies_permissions_upload_delete_and_timeout_changes():
    box = FakeBox(Settings(model="test"))
    backend = RestrictedSandboxBackend(box)
    assert backend.edit("/workspace/app.py", "1", "2").error
    assert backend.execute("run_tests").exit_code == 126
    assert backend.execute("run_tests", timeout=0).exit_code == 126
    assert backend.write("/workspace/app.py", "overwrite").error
    assert backend.delete("/workspace/app.py").error
    assert backend.upload_files([("/workspace/new.py", b"bad")])[0].error
    assert [
        row.error is None for row in backend.download_files(["/workspace/app.py", "/judge/test.py"])
    ] == [True, False]
    assert not any(op == "replace" for op, _ in box.calls)


def test_backend_download_does_not_silently_truncate():
    box = FakeBox(Settings(model="test"))
    box.sources["app.py"] = "\n" * 2001
    assert RestrictedSandboxBackend(box).download_files(["/workspace/app.py"])[0].error


def test_backend_read_pagination_obeys_real_official_result_invariants():
    box = FakeBox(Settings(model="test"))
    box.sources["app.py"] = "first\nsecond\nthird\n"
    backend = RestrictedSandboxBackend(box)
    first = backend.read("/workspace/app.py", offset=0, limit=1)
    assert (first.start_line, first.end_line, first.next_offset, first.total_lines) == (1, 1, 1, 3)
    assert first.file_data["content"] == "first\n"
    final = backend.read("/workspace/app.py", offset=first.next_offset, limit=2)
    assert (final.start_line, final.end_line, final.next_offset) == (2, 3, None)
    assert backend.read("/workspace/app.py", offset=100).file_data["content"] == ""
    before = len(box.calls)
    assert backend.read("/workspace/app.py", limit=0).no_lines_requested
    assert len(box.calls) == before


def test_evaluation_lease_has_same_capacity_but_new_workspace_and_no_visible_tests():
    manager = SandboxManager(1, factory=FakeBox)
    with manager.task(task(), Settings(model="test")) as working:
        with pytest.raises(SandboxError, match="等待超时"):
            with manager.evaluation(
                task(), {"app.py": "x = 2\n"}, Settings(model="test"), acquire_timeout=0
            ):
                pass
        name = working.sandbox.name
    with manager.evaluation(task(), {"app.py": "x = 2\n"}, Settings(model="test")) as judge:
        assert judge.sandbox.name != name
        assert judge.sandbox.sources == {"app.py": "x = 2\n"}
        assert judge.sandbox.calls == [("install_hidden", {})]
    manager.close()


def test_evaluation_sources_are_snapshotted_and_validate_whitelist():
    manager = SandboxManager(factory=FakeBox)
    sources = {"app.py": "x = 2\n"}
    lease = manager.evaluation(task(), sources, Settings(model="test"))
    sources["app.py"] = "caller mutation"
    with lease:
        assert lease.sandbox.sources["app.py"] == "x = 2\n"
    for invalid in [{"outside.py": "bad"}, {"app.py": "x" * 16001}]:
        with pytest.raises(SandboxError, match="契约"):
            manager.evaluation(task(), invalid, Settings(model="test"))
    manager.close()


def test_helper_refuses_parent_symlink_and_oversized_source(tmp_path, monkeypatch):
    monkeypatch.setattr(helper, "ROOT", tmp_path)
    (tmp_path / "real").mkdir()
    (tmp_path / "linked").symlink_to(tmp_path / "real", target_is_directory=True)
    with pytest.raises(ValueError, match="符号链接"):
        helper.perform({"op": "seed", "path": "linked/app.py", "content": "safe"})
    (tmp_path / "big.py").write_text("x" * 16001)
    with pytest.raises(ValueError, match="文件过大"):
        helper.perform({"op": "read", "path": "big.py"})


@pytest.mark.docker
@pytest.mark.skipif(os.getenv("RUN_DOCKER_TESTS") != "1", reason="需要显式真实Docker沙箱验收")
def test_real_manager_monitor_and_isolation_with_no_model():
    with SandboxManager(1) as manager:
        with manager.task(task(), Settings(model="test")) as lease:
            assert isinstance(lease.sandbox, DockerSandbox)
            state = manager.inspect(lease.lease_id)
            assert state.running and state.exit_code == 0
            backend = RestrictedSandboxBackend(
                lease.sandbox, allowed_tools=READ_TOOLS | {"run_tests"}
            )
            assert backend.execute("run_tests").exit_code == 0
            assert backend.read("/workspace/../judge/test_final.py").error
            assert backend.edit("/workspace/visible/test_visible.py", "True", "False").error
        assert not lease.snapshot().slot_held
