"""优先使用退出码、异常与测试输出的失败分类；不把模型猜测当作事实。"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from algorithms.budget import ExecutionBudget

FailureType = Literal[
    "syntax_error",
    "assertion_failure",
    "logic_error",
    "missing_dependency",
    "invalid_tool_call",
    "tool_timeout",
    "environment_error",
    "repeated_failure",
    "budget_exhausted",
    "unknown",
]


class FailureClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")
    failure_type: FailureType
    evidence: list[str] = Field(default_factory=list)
    error_message: str | None = None
    source: Literal["rule", "llm_hypothesis"] = "rule"
    underlying_type: FailureType | None = None


def _text(feedback: dict[str, Any]) -> str:
    parts = []
    for name in ("exception_type", "error_type", "error_message", "error", "output", "reason"):
        value = feedback.get(name)
        if value is not None:
            parts.append(str(value))
    evidence = feedback.get("evidence", [])
    if isinstance(evidence, list):
        parts.extend(item for item in evidence if isinstance(item, str))
    for name in ("expected", "actual"):
        if name in feedback:
            parts.append(f"{name}={feedback[name]!r}")
    exception = feedback.get("exception")
    if isinstance(exception, BaseException):
        parts.extend((type(exception).__name__, str(exception)))
    for check in feedback.get("checks", []):
        if isinstance(check, dict) and not check.get("passed", False):
            parts.extend(str(check.get(key, "")) for key in ("error_type", "error_message"))
    return "\n".join(parts)[:32000]


def classify_failure(feedback: dict[str, Any], repeat_count: int = 0) -> FailureClassification:
    """只给可观察的错误类别；repeated_failure需调用方提供相同签名次数。"""
    if repeat_count < 0:
        raise ValueError("重复次数不能为负")
    text = _text(feedback)
    lower = text.lower()
    code = feedback.get("exit_code")
    kind: FailureType = "unknown"
    basis = "证据不足，无法确定失败类型"
    # 预算、环境与权限失败不能被重复错误覆盖，防止恢复策略无限要求修改代码。
    if (
        feedback.get("budget_exhausted") is True
        or "budgetexceeded" in lower
        or re.search(r"(?:预算|budget).*(?:耗尽|exhaust|超限)", lower)
    ):
        kind, basis = "budget_exhausted", "预算标记或预算异常"
    elif (
        "未找到 docker" in lower
        or "容器未启动" in text
        or "容器已终止" in text
        or "cannot connect to the docker daemon" in lower
        or "docker daemon is not running" in lower
        or "no space left on device" in lower
        or feedback.get("environment_error") is True
        or "permission denied" in lower
        and ("docker" in lower or "daemon" in lower)
    ):
        kind, basis = "environment_error", "执行环境不可用或环境配置错误"
    elif (
        feedback.get("timed_out") is True
        or "timeoutexpired" in lower
        or "timeout" in lower
        or "超时" in text
    ):
        kind, basis = "tool_timeout", "执行反馈包含明确超时证据"
    elif (
        "越权" in text
        or "未授权工具" in text
        or "禁止调用此工具" in text
        or "tool not found" in lower
        or "invalid tool" in lower
        or feedback.get("invalid_tool_call") is True
    ):
        kind, basis = "invalid_tool_call", "工具分发或授权拒绝"
    elif "modulenotfounderror" in lower or "no module named" in lower or "importerror" in lower:
        kind, basis = "missing_dependency", "导入错误或缺失模块；未推断安装方式"
    elif any(word in lower for word in ("syntaxerror", "indentationerror", "taberror")):
        kind, basis = "syntax_error", "解释器报告语法或缩进错误"
    elif (
        "assertionerror" in lower
        or re.search(r"(?:^|\n)\s*[>e]?\s*assert\s", lower)
        or feedback.get("assertion_failed") is True
    ):
        kind, basis = "assertion_failure", "测试断言明确失败"
    elif (
        "expected" in feedback
        and "actual" in feedback
        and feedback["expected"] != feedback["actual"]
    ):
        kind, basis = "logic_error", "反馈提供的实际结果与期望结果不一致"
    elif code in (2, 3, 4, 5):
        kind, basis = (
            "environment_error",
            "pytest未完成正常测试执行（中断、内部错误、用法或未收集测试）",
        )
    elif feedback.get("failed_tests") or code == 1:
        # 非零退出/FAILED名称不能单独证明AssertionError或具体代码根因。
        basis = "已有失败退出码或测试标识，但缺少明确异常证据"
    evidence = [basis]
    if code is not None:
        evidence.append(f"exit_code={code}")
    if text:
        evidence.append(text[:8000])
    underlying = None
    if repeat_count >= 2 and kind not in {
        "budget_exhausted",
        "environment_error",
        "invalid_tool_call",
    }:
        underlying, kind = kind, "repeated_failure"
        evidence.append(f"调用方记录相同失败签名连续出现 {repeat_count} 次")
    return FailureClassification(
        failure_type=kind,
        evidence=evidence,
        error_message=text[:8000] or None,
        underlying_type=underlying,
    )


class FailureClassifier:
    """可选模型辅助只作用于unknown（未知）；返回有证据引用的分类假设。"""

    def __init__(
        self,
        model: BaseChatModel | None = None,
        *,
        callbacks: list[Any] | None = None,
        budget: ExecutionBudget | None = None,
    ) -> None:
        self.model = model
        self.callbacks = callbacks or []
        self.budget = budget

    def classify(self, feedback: dict[str, Any], repeat_count: int = 0) -> FailureClassification:
        def require_visible(value: Any) -> None:
            if isinstance(value, dict):
                forbidden = {
                    "final_tests",
                    "final_verification",
                    "standard_answer",
                    "reference_patch",
                }
                if value.get("scope") in {"final", "hidden"} or forbidden & value.keys():
                    raise ValueError("最终隐藏裁判禁止进入模型辅助分类")
                for child in value.values():
                    require_visible(child)
            elif isinstance(value, (list, tuple)):
                for child in value:
                    require_visible(child)

        require_visible(feedback)
        result = classify_failure(feedback, repeat_count)
        if result.failure_type != "unknown" or self.model is None:
            return result
        if self.budget is None:
            raise ValueError("模型辅助分类必须提供共享预算")
        # 强制同一预算回调参与，不能依赖调用方漏传导致免费模型请求。
        from algorithms.budget import BudgetCallback

        callbacks = []
        budget_callback_found = False
        for callback in self.callbacks:
            if isinstance(callback, BudgetCallback):
                if callback.budget is not self.budget:
                    raise ValueError("分类回调必须绑定同一个全局预算")
                if budget_callback_found:
                    continue
                budget_callback_found = True
            callbacks.append(callback)
        if not budget_callback_found:
            callbacks.append(BudgetCallback(self.budget))
        self.budget.check()
        text = _text(feedback)
        response = self.model.invoke(
            [
                SystemMessage(
                    content=(
                        "仅依据提供的可见执行证据，输出JSON分类假设。"
                        "字段failure_type为syntax_error/assertion_failure/logic_error/"
                        "missing_dependency/invalid_tool_call/tool_timeout/environment_error/unknown之一，"
                        "evidence是原始证据中的逐字片段列表。不能编造原因；不充分时返回unknown。"
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        {"exit_code": feedback.get("exit_code"), "evidence": text},
                        ensure_ascii=False,
                    )
                ),
            ],
            config={"callbacks": callbacks},
        )
        self.budget.check()
        try:
            if not isinstance(response.content, str) or response.tool_calls:
                raise ValueError("模型辅助分类必须返回纯JSON文本")
            hypothesis = FailureClassification.model_validate_json(response.content)
            if hypothesis.failure_type in {"repeated_failure", "budget_exhausted"}:
                raise ValueError("模型不能裁定预算或重复次数")
            if not hypothesis.evidence or any(
                not item.strip() or item not in text for item in hypothesis.evidence
            ):
                raise ValueError("分类假设必须逐字引用实际证据")
            return hypothesis.model_copy(update={"source": "llm_hypothesis", "error_message": None})
        except (ValueError, ValidationError) as exc:
            return result.model_copy(
                update={"evidence": [*result.evidence, f"模型辅助输出未通过校验：{exc}"]}
            )
