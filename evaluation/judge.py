"""最终裁判：仅在新建隔离容器中验证纯源码补丁。"""

from typing import Any

from algorithms.contracts import TaskSpec
from configs.settings import Settings
from sandbox.docker import DockerSandbox


def verify_patch(settings: Settings, task: TaskSpec, sources: dict[str, str]) -> dict[str, Any]:
    """调用方计入全局验证预算；这里绝不复用智能体运行容器。"""
    configured = settings.model_copy(update={"image": task.image})
    with DockerSandbox(configured, isolated_tests=True) as sandbox:
        sandbox.install_evaluation(task, sources)
        result = sandbox.run_final_tests(task.final_command)
    return {**result, "passed": result["exit_code"] == 0}
