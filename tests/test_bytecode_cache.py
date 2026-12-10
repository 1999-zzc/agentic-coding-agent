"""仅运行本测试自写的可信模块，确定性重现同秒等长改写的旧字节码问题。"""

import json
import os
import py_compile
import struct
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from configs.settings import Settings
from sandbox import helper
from sandbox.docker import DockerSandbox

STAMP = 1_600_000_000


def stale_fixture(root: Path, monkeypatch) -> tuple[Path, Path]:
    root.mkdir()
    source = root / "cache_fixture.py"
    source.write_text("value = 1\n")
    os.utime(source, (STAMP, STAMP))
    cached = Path(
        py_compile.compile(str(source), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP)
    )
    original_cache = cached.read_bytes()
    monkeypatch.setattr(helper, "ROOT", root)
    assert helper.perform({"op": "replace", "path": source.name, "old": "1", "new": "2"}) == {
        "replaced": True
    }
    os.utime(source, (STAMP, STAMP))
    assert source.read_text() == "value = 2\n"
    assert struct.unpack("<4I", cached.read_bytes()[:16])[2:] == (STAMP, source.stat().st_size)
    assert cached.read_bytes() == original_cache
    return source, cached


@pytest.mark.parametrize("flags", [[], ["-B"]], ids=["default", "B_still_reads"])
def test_timestamp_cache_reproduction_even_when_writes_disabled(tmp_path, monkeypatch, flags):
    source, cached = stale_fixture(tmp_path / "trusted", monkeypatch)
    program = (
        f"import sys;sys.path.insert(0,{str(source.parent)!r});"
        "import cache_fixture;print(cache_fixture.value)"
    )
    result = subprocess.run(
        [sys.executable, "-I", *flags, "-c", program], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "1"  # 对照：旧实现读取旧值，并非文件替换失败。
    assert cached.exists() and source.read_text() == "value = 2\n"


def captured_command(root: str, legacy: bool = False) -> list[str]:
    box = DockerSandbox(Settings(model="test"), isolated_tests=not legacy)
    box.active = True
    with patch.object(box, "_run", return_value=(0, "captured")) as run:
        if legacy:
            box.run_tests()
        else:
            box._run_fixed_tests(
                ["python", "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", root], root
            )
    argv = run.call_args.args[0]
    assert "-I" in argv and "--user=0:0" not in argv
    return argv[argv.index("python") + 1 :]


@pytest.mark.parametrize("root", ["/visible", "/judge"])
def test_fixed_runner_ignores_preexisting_same_second_equal_length_cache(
    tmp_path, monkeypatch, root
):
    source, cached = stale_fixture(tmp_path / "trusted", monkeypatch)
    tests = tmp_path / "suite"
    tests.mkdir()
    (tests / "test_fixture.py").write_text(
        "from cache_fixture import value\ndef test_current_source():\n    assert value == 2\n"
    )
    argv = captured_command(root)
    argv = [
        part.replace("/workspace", str(source.parent)).replace(root, str(tests)) for part in argv
    ]
    result = subprocess.run([sys.executable, *argv], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "1 passed" in result.stdout
    assert cached.exists()  # 不依赖删除旧缓存或改变时间戳。


@pytest.mark.parametrize("fails", [False, True], ids=["pass_cleanup", "failure_cleanup"])
def test_each_runner_has_fresh_cache_namespace_and_does_not_write(tmp_path, fails):
    workspace = tmp_path / "trusted"
    workspace.mkdir()
    tests = tmp_path / "suite"
    tests.mkdir()
    output = tmp_path / "prefix.json"
    (tests / "test_fixture.py").write_text(
        "import sys,json\nfrom pathlib import Path\n"
        "def test_cache_policy():\n"
        "    assert sys.pycache_prefix is not None\n"
        "    assert sys.dont_write_bytecode is True\n"
        f"    Path({str(output)!r}).write_text(json.dumps(sys.pycache_prefix))\n"
        f"    assert {not fails!r}\n"
    )
    prefixes = []
    for _ in range(2):
        argv = [
            part.replace("/workspace", str(workspace)).replace("/visible", str(tests))
            for part in captured_command("/visible")
        ]
        result = subprocess.run([sys.executable, *argv], capture_output=True, text=True, timeout=15)
        assert result.returncode == int(fails), result.stdout + result.stderr
        prefixes.append(json.loads(output.read_text()))
        assert not Path(prefixes[-1]).exists()
    assert prefixes[0] != prefixes[1]
    assert not list(workspace.rglob("*.pyc")) and not list(tests.rglob("*.pyc"))


def test_legacy_runner_uses_same_cache_isolation(tmp_path, monkeypatch):
    source, _ = stale_fixture(tmp_path / "trusted", monkeypatch)
    oracle = tmp_path / "oracle"
    oracle.mkdir()
    (oracle / "test_oracle.py").write_text(
        f"import sys;sys.path.insert(0,{str(source.parent)!r})\n"
        "from cache_fixture import value\ndef test_latest():\n    assert value == 2\n"
    )
    argv = [
        part.replace("/workspace", str(source.parent)).replace("/oracle", str(oracle))
        for part in captured_command("/oracle", legacy=True)
    ]
    result = subprocess.run([sys.executable, *argv], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stdout + result.stderr
