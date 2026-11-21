"""显式启用的真实容器验收，无密钥、不调用外部模型。"""

import os
from pathlib import Path

import pytest

from configs.settings import Settings
from sandbox.docker import DockerSandbox


@pytest.mark.docker
@pytest.mark.skipif(
    os.getenv("RUN_DOCKER_TESTS") != "1", reason="设置 RUN_DOCKER_TESTS=1 启用真实容器验收"
)
def test_bug_reproduce_fix_and_pass() -> None:
    source = Path("evaluation/tasks/off_by_one/calculator.py").read_text()
    with DockerSandbox(Settings(model="test")) as sandbox:
        assert sandbox.operation("seed", path="calculator.py", content=source) == {"written": True}
        initial = sandbox.run_tests()
        assert initial["exit_code"] == 1, initial
        assert sandbox.operation(
            "replace", path="calculator.py", old="range(1, n)", new="range(1, n + 1)"
        ) == {"replaced": True}
        final = sandbox.run_tests()
        assert final["exit_code"] == 0, final
        assert "5 passed" in final["output"]
        assert "error" in sandbox.operation("read", path="/oracle/test_oracle.py")
