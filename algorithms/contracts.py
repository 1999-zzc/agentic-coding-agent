"""算法、任务及结果契约；消息状态复用官方定义，不维护第二份全量历史。"""

import hashlib
from pathlib import PurePosixPath
from typing import Any, Literal, NotRequired

from langchain.agents import AgentState as FrameworkAgentState
from langchain_core.messages import AnyMessage
from pydantic import BaseModel, ConfigDict, Field, model_validator


def validate_python_path(name: str) -> str:
    """只接受规范的相对 Python 源路径，拒绝跨命名空间与特殊目录。"""
    path = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or "\x00" in name
        or path.is_absolute()
        or str(path) != name
        or any(part in {".", ".."} or part.startswith(".") for part in path.parts)
        or path.suffix != ".py"
    ):
        raise ValueError(f"非法 Python 文件路径：{name!r}")
    return name


def fixed_test_command(root: Literal["/visible", "/judge"]) -> list[str]:
    """固定命令模板，不能将任务配置升级为任意命令执行权限。"""
    return ["python", "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", root]


class TaskSpec(BaseModel):
    """可信控制器加载的完整任务；final_tests 只交给独立裁判环境。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")
    issue: str = Field(min_length=1, max_length=32000)
    version: str = Field(default="1", min_length=1, max_length=100)
    image: str = Field(
        default="coding-agent-sandbox:phase1", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/:@-]+$"
    )
    sources: dict[str, str] = Field(min_length=1, max_length=100)
    visible_tests: dict[str, str] = Field(min_length=1, max_length=100)
    final_tests: dict[str, str] = Field(min_length=1, max_length=100, repr=False)
    visible_command: list[str] = Field(default_factory=lambda: fixed_test_command("/visible"))
    final_command: list[str] = Field(default_factory=lambda: fixed_test_command("/judge"))
    hashes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_files_and_commands(self) -> "TaskSpec":
        expected_hashes = {}
        total_bytes = 0
        for namespace in ("sources", "visible_tests", "final_tests"):
            for name, content in getattr(self, namespace).items():
                validate_python_path(name)
                if namespace == "sources" and PurePosixPath(name).parts[0] in {
                    "visible",
                    "judge",
                    "oracle",
                }:
                    raise ValueError("源码路径不能占用测试保留命名空间")
                data = content.encode("utf-8")
                if len(data) > 16000:
                    raise ValueError("单文件大小不得超过 16000 字节")
                total_bytes += len(data)
                expected_hashes[f"{namespace}/{name}"] = hashlib.sha256(data).hexdigest()
        if total_bytes > 512000:
            raise ValueError("任务源码和测试总大小不得超过 512000 字节")
        if self.visible_command != fixed_test_command("/visible"):
            raise ValueError("可见测试必须使用固定 pytest 命令与 /visible 路径")
        if self.final_command != fixed_test_command("/judge"):
            raise ValueError("最终裁判必须使用固定 pytest 命令与 /judge 路径")
        if self.hashes and self.hashes != expected_hashes:
            raise ValueError("任务文件哈希不匹配，必须提供全部文件的正确 SHA256")
        object.__setattr__(self, "hashes", expected_hashes)
        return self

    def public_description(self) -> dict[str, Any]:
        """模型只获可见信息，最终测试内容和命令不进入模型上下文。"""
        return self.model_dump(exclude={"final_tests", "final_command", "hashes"}) | {
            "hashes": {k: v for k, v in self.hashes.items() if not k.startswith("final_tests/")}
        }


StepStatus = Literal["pending", "running", "completed", "failed"]


class PlanStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    step_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    objective: str = Field(min_length=1, max_length=4000)
    dependencies: list[str] = Field(default_factory=list, max_length=100)
    allowed_tools: list[str] = Field(default_factory=list, max_length=100)
    success_criteria: str = Field(min_length=1, max_length=4000)
    status: StepStatus = "pending"

    @model_validator(mode="after")
    def validate_nonblank(self) -> "PlanStep":
        if not self.objective.strip() or not self.success_criteria.strip():
            raise ValueError("步骤目标与成功标准不得为空白")
        if len(self.dependencies) != len(set(self.dependencies)):
            raise ValueError("步骤依赖不得重复")
        if len(self.allowed_tools) != len(set(self.allowed_tools)):
            raise ValueError("授权工具不得重复")
        return self


class Plan(BaseModel):
    model_config = ConfigDict(extra="forbid")
    steps: list[PlanStep] = Field(min_length=1, max_length=100)


class StepResult(BaseModel):
    """一步的输入、结果和新增消息；外层图吸收消息后不再复制全历史。"""

    model_config = ConfigDict(extra="forbid")
    step_id: str
    status: Literal["completed", "failed"]
    input: str = ""
    output: str = ""
    observations: list[dict[str, Any]] = Field(default_factory=list)
    error: str | None = None
    messages: list[AnyMessage] = Field(default_factory=list)


class RunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_id: str
    strategy: Literal["react", "plan_execute", "plan_reflection", "adaptive_replanning"]
    status: Literal["passed", "failed", "budget_exhausted", "error"]
    steps: list[StepResult] = Field(default_factory=list)
    observations: list[dict[str, Any]] = Field(default_factory=list)
    budget: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
    final_verification: dict[str, Any] | None = None


class AgentState(FrameworkAgentState):
    """messages 继承官方 add_messages（追加并按消息标识合并）规则。"""

    task_id: NotRequired[str]
    plan: NotRequired[list[PlanStep]]
    current_step: NotRequired[str | None]
    completed_steps: NotRequired[list[str]]
    observations: NotRequired[list[dict[str, Any]]]
    remaining_budget: NotRequired[dict[str, Any]]
    status: NotRequired[str]
    step_results: NotRequired[list[StepResult]]
    error: NotRequired[str | None]
    final_verification: NotRequired[dict[str, Any] | None]
