"""可见执行反馈的多层确定性验证；最终裁判结果单独标记且禁止回流模型。"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from algorithms.contracts import PlanStep, StepResult
from algorithms.failure_classifier import FailureType, classify_failure


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passed: bool
    failure_type: FailureType | None = None
    evidence: list[str] = Field(default_factory=list)
    failed_tests: list[str] = Field(default_factory=list)
    error_message: str | None = None
    progress: dict[str, Any] = Field(default_factory=dict)
    # 无校准概率模型，不输出貌似精确的置信度。
    confidence: None = None
    scope: Literal["visible", "final"] = "visible"

    def for_agent(self) -> dict[str, Any]:
        if self.scope != "visible":
            raise ValueError("最终隐藏裁判结果禁止进入模型、反思和记忆")
        return self.model_dump(mode="json")


def _count(output: str, name: str) -> int | None:
    values = re.findall(rf"(?<!\w)(\d+)\s+{name}\b", output)
    return int(values[-1]) if values else None


def verify_feedback(
    feedback: dict[str, Any],
    previous: VerificationResult | None = None,
    *,
    repeat_count: int = 0,
    scope: Literal["visible", "final"] = "visible",
) -> VerificationResult:
    """不推测缺失测试数量；通过退出码需为0且没有显式错误或失败标识。"""
    if previous is not None and previous.scope != scope:
        raise ValueError("可见验证不能与隐藏裁判历史混合")
    if feedback.get("scope") in {"final", "hidden"} and scope == "visible":
        raise ValueError("隐藏裁判反馈不能作为可见执行证据")
    output = str(feedback.get("output", ""))
    passed_count = feedback.get("passed_count", _count(output, "passed"))
    failed_count = feedback.get("failed_count", _count(output, "failed"))
    for value in (passed_count, failed_count):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 0
        ):
            raise ValueError("测试计数必须为非负整数或缺失")
    failed_tests = feedback.get("failed_tests")
    if failed_tests is None:
        failed_tests = re.findall(r"^FAILED\s+([^\s]+)", output, re.MULTILINE)
    if not isinstance(failed_tests, list) or any(
        not isinstance(test, str) for test in failed_tests
    ):
        raise ValueError("失败测试必须为字符串列表")
    failed_tests = sorted(set(failed_tests))
    passed_tests = feedback.get("passed_tests", [])
    if not isinstance(passed_tests, list) or any(
        not isinstance(test, str) for test in passed_tests
    ):
        raise ValueError("通过测试必须为字符串列表")
    previous_count = previous.progress.get("passed_count") if previous else None
    delta = (
        passed_count - previous_count
        if passed_count is not None and previous_count is not None
        else None
    )
    known_previous = set(previous.progress.get("passed_tests", [])) if previous else set()
    regressed_tests = sorted(known_previous & set(failed_tests))
    new_failed_tests = sorted(set(failed_tests) - set(previous.failed_tests)) if previous else None
    regression = bool(regressed_tests or delta is not None and delta < 0) if previous else None
    evidence = []
    if feedback.get("exit_code") is not None:
        evidence.append(f"exit_code={feedback['exit_code']}")
    if output:
        evidence.append(output[:12000])
    if regressed_tests:
        evidence.append(f"此前通过的测试现在失败：{regressed_tests}")
    elif new_failed_tests:
        evidence.append(f"新增失败测试 {new_failed_tests}；可能回归，需确认测试集合保持一致")
    elif delta is not None and delta < 0:
        evidence.append(f"通过测试数减少 {abs(delta)}；需要检查是否回归或测试集合变化")
    static_checks = feedback.get("checks")
    checks_ok = static_checks is None or (
        isinstance(static_checks, list)
        and bool(static_checks)
        and all(isinstance(check, dict) and check.get("passed") is True for check in static_checks)
    )
    passed = (
        type(feedback.get("exit_code")) is int
        and feedback.get("exit_code") == 0
        and checks_ok
        and "error" not in feedback
        and "error_message" not in feedback
        and not failed_tests
        and not failed_count
        and feedback.get("passed") is not False
    )
    classification = classify_failure(feedback, repeat_count) if not passed else None
    if classification:
        evidence.extend(item for item in classification.evidence if item not in evidence)
    progress = {
        "passed_count": passed_count,
        "failed_count": failed_count,
        "passed_delta": delta,
        "passed_tests": sorted(set(passed_tests)),
        "new_failed_tests": sorted(set(failed_tests) - set(previous.failed_tests))
        if previous
        else None,
        "resolved_failed_tests": sorted(set(previous.failed_tests) - set(failed_tests))
        if previous
        else None,
        "regressed_tests": regressed_tests,
        "regression": regression,
        "regression_suspected": bool(new_failed_tests) if previous else None,
    }
    return VerificationResult(
        passed=passed,
        failure_type=classification.failure_type if classification else None,
        evidence=evidence,
        failed_tests=failed_tests,
        error_message=classification.error_message if classification else None,
        progress=progress,
        confidence=None,
        scope=scope,
    )


class Verifier:
    """语法/静态、子任务、可见测试、回归与独立最终判定的固定门槛。"""

    def verify(
        self,
        *,
        syntax_result: dict[str, Any] | None = None,
        step_result: tuple[PlanStep, StepResult] | None = None,
        visible_result: dict[str, Any] | None = None,
        previous: VerificationResult | None = None,
        repeat_count: int = 0,
    ) -> VerificationResult:
        layers: list[tuple[str, dict[str, Any]]] = []
        if syntax_result is not None:
            layers.append(("syntax_static", syntax_result))
        if step_result is not None:
            step, result = step_result
            feedback: dict[str, Any] = {"exit_code": 0, "output": "步骤有授权工具观察"}
            if result.step_id != step.step_id:
                feedback = {
                    "exit_code": 1,
                    "error": "步骤结果标识与当前子任务不匹配",
                    "expected": step.step_id,
                    "actual": result.step_id,
                }
            elif result.status != "completed" or not result.observations:
                feedback = {"exit_code": 1, "error": result.error or "步骤缺少成功工具观察"}
            seen_tool = False
            for item in result.observations:
                if "tool" in item:
                    seen_tool = True
                if "tool" in item and item["tool"] not in step.allowed_tools:
                    feedback = {
                        "exit_code": 1,
                        "invalid_tool_call": True,
                        "error": "步骤包含未授权工具观察",
                    }
                    break
                if "error" in item:
                    feedback = {
                        "exit_code": 1,
                        **{
                            key: item[key]
                            for key in (
                                "error",
                                "error_type",
                                "exception_type",
                                "output",
                                "timed_out",
                            )
                            if key in item
                        },
                    }
                    break
                content = item.get("content")
                try:
                    payload = json.loads(content) if isinstance(content, str) else content
                except ValueError:
                    payload = {}
                if (
                    item.get("status") == "error"
                    or isinstance(payload, dict)
                    and "error" in payload
                ):
                    feedback = {"exit_code": 1, "error": str(payload)}
                    break
            if result.status == "completed" and not seen_tool and feedback["exit_code"] == 0:
                feedback = {"exit_code": 1, "error": "步骤缺少授权工具成功观察"}
            layers.append(("step_condition", feedback))
        if step_result is not None and visible_result is None:
            step, _ = step_result
            if set(step.allowed_tools) & {"replace_source", "run_tests"}:
                layers.append(
                    (
                        "visible_tests",
                        {"exit_code": 1, "error": "修改或测试授权步骤缺少固定可见测试证据"},
                    )
                )
        if visible_result is not None:
            layers.append(("visible_tests", visible_result))
        if not layers:
            return verify_feedback({"exit_code": 1, "error": "没有可供验证的执行证据"})
        evidence = []
        latest = None
        first_failure = None
        visible_verification = None
        for name, feedback in layers:
            latest = verify_feedback(
                feedback, previous if name == "visible_tests" else None, repeat_count=repeat_count
            )
            evidence.append(f"layer={name}, passed={latest.passed}")
            evidence.extend(latest.evidence)
            if not latest.passed and first_failure is None:
                first_failure = latest
            if name == "visible_tests":
                visible_verification = latest
        assert latest is not None
        combined = first_failure or latest
        updates: dict[str, Any] = {"evidence": evidence}
        # 保留优先级最高的失败归因，同时不丢掉已经实际取得的可见测试进展。
        if visible_verification is not None:
            updates.update(
                progress=visible_verification.progress,
                failed_tests=visible_verification.failed_tests,
            )
        return combined.model_copy(update=updates)

    def verify_final(self, feedback: dict[str, Any]) -> VerificationResult:
        """仅控制器终局调用；其结果绝不回到反思、重规划或记忆。"""
        return verify_feedback(feedback, scope="final")
