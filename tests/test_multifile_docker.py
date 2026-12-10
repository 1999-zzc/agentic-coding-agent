"""真实容器验收：已知补丁只验证开发任务契约，不代表模型修复性能。"""

import json
import os
from pathlib import Path

import pytest

from configs.settings import Settings
from evaluation.judge import verify_patch
from evaluation.task_loader import list_dev_tasks, load_task
from sandbox.docker import DockerSandbox

pytestmark = [
    pytest.mark.docker,
    pytest.mark.skipif(os.getenv("RUN_DOCKER_TESTS") != "1", reason="显式启用真实 Docker 验收"),
]

# 不作为模型输入；这是可重复验收任务定义的参考补丁。
FIXES: dict[str, dict[str, tuple[str, str]]] = {
    "inclusive_sum": {"calculator.py": ("range(1, n)", "range(1, n + 1)")},
    "median_even": {
        "statistics_utils.py": (
            "    return ordered[middle]",
            "    if len(ordered) % 2 == 0:\n"
            "        return (ordered[middle - 1] + ordered[middle]) / 2\n"
            "    return ordered[middle]",
        )
    },
    "clamp_bounds": {"bounds.py": ("min(low, max(value, high))", "max(low, min(value, high))")},
    "safe_divide": {"arithmetic.py": ("except Exception:", "except ZeroDivisionError:")},
    "parse_port": {"networking.py": ("value < 0", "value <= 0")},
    "pricing_tax": {"pricing.py": ("(1 - rate)", "(1 + rate)")},
    "slug_service": {
        "normalization.py": ("text.lower()", "text.strip().lower()"),
        "slug_service.py": (".split(' ')", ".split()"),
    },
    "unique_stable": {
        "collections_utils.py": ("sorted(set(values))", "list(dict.fromkeys(values))")
    },
    "cache_none": {"cache.py": ("not self.values.get(key)", "key not in self.values")},
    "pagination": {"pagination.py": ("start + size - 1", "start + size")},
}


@pytest.mark.parametrize("manifest", list_dev_tasks(), ids=lambda path: path.parent.name)
def test_task_bug_then_known_patch_in_fresh_judge(manifest: Path) -> None:
    selected = load_task(manifest)
    settings = Settings(model="test", image=selected.image)
    with DockerSandbox(settings, isolated_tests=True) as sandbox:
        sandbox.install_task(selected)
        initial = sandbox.run_visible_tests()
        assert initial["exit_code"] == 1, initial
        for path, (old, new) in FIXES[selected.task_id].items():
            assert sandbox.operation("replace", path=path, old=old, new=new) == {"replaced": True}
        visible = sandbox.run_visible_tests()
        assert visible["exit_code"] == 0, visible
        sources = sandbox.export_sources()
        agent_name = sandbox.name
    final = verify_patch(settings, selected, sources)
    assert final["passed"], final
    # verify_patch 创建自己的新 DockerSandbox，不接收 agent_name 或运行产物。
    assert agent_name.startswith("coding-agent-")


def test_testfiles_are_root_owned_and_final_tests_absent() -> None:
    selected = load_task(Path("evaluation/dev_tasks/pricing_tax"))
    script = """import json, os
from pathlib import Path
file = next(Path('/visible').rglob('test_*.py'))
blocked = False
try:
    file.chmod(0o666)
except PermissionError:
    blocked = True
print(json.dumps({'uid': os.getuid(), 'test_owner': file.stat().st_uid,
                  'file_mode': oct(file.stat().st_mode & 0o777),
                  'root_mode': oct(Path('/visible').stat().st_mode & 0o777),
                  'chmod_blocked': blocked, 'judge': os.listdir('/judge'),
                  'legacy_oracle': os.listdir('/oracle')}))
"""
    with DockerSandbox(Settings(model="test"), isolated_tests=True) as sandbox:
        sandbox.install_task(selected)
        code, output = sandbox._run(["exec", sandbox.name, "python", "-I", "-c", script])
        assert code == 0, output
        details = json.loads(output)
        assert details == {
            "uid": 1000,
            "test_owner": 0,
            "file_mode": "0o444",
            "root_mode": "0o555",
            "chmod_blocked": True,
            "judge": [],
            "legacy_oracle": [],
        }
        assert "error" in sandbox.operation("read", path="../judge/test_final.py")
        assert "error" in sandbox.operation(
            "replace", path="visible/test_visible.py", old="assert", new="pass #"
        )


@pytest.mark.parametrize("task_id", ["clamp_bounds", "pricing_tax"])
def test_same_second_equal_size_patch_ignores_stale_bytecode(task_id: str) -> None:
    """预置旧pyc并冻结mtime；修改后必须读取新源码，不能靠跨秒碰巧通过。"""
    selected = load_task(Path("evaluation/dev_tasks") / task_id)
    path, (old, new) = next(iter(FIXES[task_id].items()))
    assert len(old.encode()) == len(new.encode())
    stamp = 1_600_000_000
    with DockerSandbox(Settings(model="test"), isolated_tests=True) as sandbox:
        sandbox.install_task(selected)
        compile_old = """import os, py_compile, sys
path, stamp = sys.argv[1], int(sys.argv[2])
os.utime(path, (stamp, stamp))
py_compile.compile(path, doraise=True,
                   invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
"""
        code, output = sandbox._run(
            [
                "exec",
                sandbox.name,
                "python",
                "-I",
                "-c",
                compile_old,
                "/workspace/" + path,
                str(stamp),
            ]
        )
        assert code == 0, output
        assert sandbox.run_visible_tests()["exit_code"] == 1
        assert sandbox.operation("replace", path=path, old=old, new=new) == {"replaced": True}
        # 有意恢复源文件时间，强制仍匹配旧pyc头；只在容器中读取/操作任务代码。
        freeze_and_inspect = """import importlib.util, json, os, struct, sys
from pathlib import Path
source = Path(sys.argv[1])
stamp = int(sys.argv[2])
os.utime(source, (stamp, stamp))
cache = Path(importlib.util.cache_from_source(str(source)))
header = struct.unpack('<4I', cache.read_bytes()[:16])
print(json.dumps({'source': source.read_text(), 'size': source.stat().st_size,
                  'mtime': int(source.stat().st_mtime),
                  'cache_mtime': header[2], 'cache_size': header[3]}))
"""
        code, output = sandbox._run(
            [
                "exec",
                sandbox.name,
                "python",
                "-I",
                "-c",
                freeze_and_inspect,
                "/workspace/" + path,
                str(stamp),
            ]
        )
        assert code == 0, output
        facts = json.loads(output)
        assert facts["source"] == selected.sources[path].replace(old, new, 1)
        assert facts["size"] == facts["cache_size"] == len(selected.sources[path].encode())
        assert facts["mtime"] == facts["cache_mtime"] == stamp
        for _ in range(2):
            visible = sandbox.run_visible_tests()
            assert visible["exit_code"] == 0, visible
        sources = sandbox.export_sources()
    verdict = verify_patch(Settings(model="test"), selected, sources)
    assert verdict["passed"], verdict
