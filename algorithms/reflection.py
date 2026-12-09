"""独立反思模块：以已知失败证据提出假设，不能生成无依据的已证实根因。"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from algorithms.adaptive_replanning import Action
from algorithms.budget import BudgetCallback, ExecutionBudget
from algorithms.contracts import PlanStep, TaskSpec


class ReflectionError(ValueError):
    """反思结果缺乏证据、格式非法或越过任务范围。"""


class ReflectionLimitError(RuntimeError):
    """已达到本运行反思次数上限。"""


class ReflectionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    root_cause: str = Field(min_length=1, max_length=4000)
    supporting_evidence: list[str] = Field(min_length=1, max_length=30)
    previous_attempts: list[str] = Field(default_factory=list, max_length=100)
    proposed_fix: str = Field(min_length=1, max_length=4000)
    affected_files: list[str] = Field(min_length=1, max_length=100)
    suggested_action: Action

    @field_validator("root_cause", "proposed_fix")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("反思假设和修复建议不能为空白")
        return value.strip()


class ReflectionEngine:
    """每次反思至多一个请求；失败也消耗次数，所有请求经过同一个全局预算。"""

    def __init__(
        self,
        model: BaseChatModel,
        budget: ExecutionBudget,
        callbacks: Sequence[Any],
        *,
        max_reflections: int = 2,
        record: Callable[..., None] | None = None,
    ) -> None:
        if max_reflections < 0:
            raise ValueError("反思次数上限不能为负")
        self.model = model
        self.budget = budget
        self.max_reflections = max_reflections
        self.calls = 0
        self._lock = threading.Lock()
        self.record = record or (lambda *args, **kwargs: None)
        self.callbacks: list[Any] = []
        budget_callback_found = False
        for callback in callbacks:
            if isinstance(callback, BudgetCallback):
                if callback.budget is not budget:
                    raise ValueError("反思回调必须绑定相同的全局预算")
                if budget_callback_found:
                    continue
                budget_callback_found = True
            self.callbacks.append(callback)
        if not budget_callback_found:
            self.callbacks.append(BudgetCallback(budget))

    def reflect(
        self,
        *,
        task: TaskSpec,
        feedback: dict[str, Any],
        plan: list[PlanStep],
        previous_attempts: list[dict[str, Any]],
    ) -> ReflectionResult:
        """feedback仅来自可见失败；不接收完整任务清单或最终裁判结果。"""
        if feedback.get("scope", "visible") != "visible":
            raise ReflectionError("最终隐藏裁判不可用于反思")
        forbidden = {"final_tests", "final_verification", "standard_answer", "reference_patch"}

        def require_visible(value: Any) -> None:
            if isinstance(value, dict):
                if forbidden & value.keys() or value.get("scope") in ("final", "hidden"):
                    raise ReflectionError("反思输入包含禁止读取的裁判或标准答案字段")
                for item in value.values():
                    require_visible(item)
            elif isinstance(value, (list, tuple)):
                for item in value:
                    require_visible(item)

        require_visible(feedback)
        require_visible(previous_attempts)
        evidence = feedback.get("evidence")
        if (
            not isinstance(evidence, list)
            or not evidence
            or any(not isinstance(item, str) or not item.strip() for item in evidence)
        ):
            raise ReflectionError("反思必须引用非空的实际失败证据")
        attempt_ids = [
            str(item.get("attempt_id", item.get("step_id", f"attempt_{index + 1}")))
            for index, item in enumerate(previous_attempts)
        ]
        self.budget.check()
        with self._lock:
            if self.calls >= self.max_reflections:
                raise ReflectionLimitError("反思次数额度耗尽")
            self.calls += 1
            call_number = self.calls
        payload = {
            "task_id": task.task_id,
            "issue": task.issue,
            "source_files": sorted(task.sources),
            "feedback": feedback,
            "plan": [step.model_dump() for step in plan],
            "previous_attempts": [
                {"attempt_id": identifier, **attempt}
                for identifier, attempt in zip(attempt_ids, previous_attempts, strict=True)
            ],
        }
        prompt = (
            "根据可见失败证据生成结构化反思，只输出JSON。root_cause只是待验证假设，"
            "不能宣称已证明原因。supporting_evidence必须逐条原样引用feedback.evidence。"
            "previous_attempts只能引用提供的attempt_id；affected_files只能来自source_files。"
            "proposed_fix是建议，不表示已应用或通过；不得检索隐藏裁判或标准答案。"
            f"模式：{json.dumps(ReflectionResult.model_json_schema(), ensure_ascii=False)}"
        )
        before = self.budget.snapshot()
        self.record("reflection_start", reflection_number=call_number, budget=before)
        try:
            response = self.model.invoke(
                [
                    SystemMessage(content=prompt),
                    HumanMessage(content=json.dumps(payload, ensure_ascii=False, default=str)),
                ],
                config={"callbacks": self.callbacks},
            )
            self.budget.check()
            if response.tool_calls or not isinstance(response.content, str):
                raise ReflectionError("反思必须是JSON文本，不能调用工具")
            try:
                result = ReflectionResult.model_validate(json.loads(response.content))
            except (ValueError, TypeError, ValidationError) as exc:
                raise ReflectionError(f"结构化反思校验失败：{exc}") from exc
            if not set(result.supporting_evidence) <= set(evidence):
                raise ReflectionError("反思引用了输入中不存在的证据")
            if not set(result.affected_files) <= set(task.sources):
                raise ReflectionError("反思涉及未授权文件")
            if not set(result.previous_attempts) <= set(attempt_ids):
                raise ReflectionError("反思引用了不存在的历史尝试")
            result.root_cause = "假设：" + result.root_cause.removeprefix("假设：")
            self.record(
                "reflection_end",
                reflection_number=call_number,
                result=result.model_dump(mode="json"),
                budget=self.budget.snapshot(),
            )
            return result
        except Exception as exc:
            self.record(
                "reflection_error",
                reflection_number=call_number,
                error_type=type(exc).__name__,
                error=str(exc),
                budget=self.budget.snapshot(),
            )
            raise
