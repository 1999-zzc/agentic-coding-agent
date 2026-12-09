"""可解释自适应重规划规则；阈值属于待实验验证的启发式策略。"""

from __future__ import annotations

import hashlib
import math
import re
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from algorithms.contracts import PlanStep


class Action(StrEnum):
    LOCAL_REPAIR = "LOCAL_REPAIR"
    RETRY_STEP = "RETRY_STEP"
    REPLAN = "REPLAN"
    ABORT = "ABORT"


class PolicyConfig(BaseModel):
    """限制次数及安全余量；不声称这些默认阈值带来性能提升。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_attempts: int = Field(default=8, ge=1, le=100)
    max_replans: int = Field(default=2, ge=0, le=20)
    max_reflections: int = Field(default=2, ge=0, le=50)
    repeated_failure_threshold: int = Field(default=2, ge=2, le=20)
    max_transient_retries: int = Field(default=1, ge=0, le=10)
    min_remaining_model_calls: int = Field(default=2, ge=1, le=20)
    min_remaining_tool_calls: int = Field(default=2, ge=1, le=50)
    min_remaining_total_tokens: int = Field(default=1, ge=1)
    min_remaining_seconds: float = Field(default=1.0, gt=0, le=300)


class DecisionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    failure_type: str
    current_step: str | None = None
    consecutive_failures: int = Field(default=1, ge=0)
    signature: str = ""
    signature_count: int = Field(default=1, ge=1)
    passed_tests_delta: int | None = None
    completed_steps: list[str] = Field(default_factory=list)
    plan: list[PlanStep] = Field(default_factory=list)
    budget: dict[str, Any] = Field(default_factory=dict)
    attempt_count: int = Field(default=1, ge=0)
    replan_count: int = Field(default=0, ge=0)
    reflection_count: int = Field(default=0, ge=0)
    history: list[dict[str, Any]] = Field(default_factory=list)
    affected_step_ids: list[str] = Field(default_factory=list)
    regression_detected: bool = False


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    action: Action
    rule_id: str
    reason: str
    evidence: list[str]
    invalidated_steps: list[str] = Field(default_factory=list)
    retained_completed_steps: list[str] = Field(default_factory=list)
    should_reflect: bool = False


def failure_signature(failure_type: str, evidence: list[str] | str) -> str:
    """规范化非语义抖动后散列；保留测试标识、异常类型和断言关键文本。"""
    text = "\n".join(evidence) if isinstance(evidence, list) else evidence
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    text = re.sub(r"(\bat\s+)0x[0-9a-fA-F]+\b", r"\1<address>", text)
    text = re.sub(
        r"(\b(?:in|after|elapsed)[ =:]+)\d+(?:\.\d+)?\s*(?:ms|seconds?|s)\b",
        r"\1<duration>",
        text,
    )
    text = re.sub(
        r"(?:/private)?/(?:tmp|var/folders)/[^\s\"']+",
        lambda match: "<temporary-path>/" + match.group().rsplit("/", 1)[-1],
        text,
    )
    text = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    return hashlib.sha256(f"{failure_type}\n{text}".encode()).hexdigest()


def invalidate_dependents(
    plan: list[PlanStep], completed_steps: list[str], affected_step_ids: list[str]
) -> list[str]:
    """传递失效闭包；只返回原完成集合中的失效项，不清空无关历史。"""
    ids = [step.step_id for step in plan]
    known = set(ids)
    if len(ids) != len(known) or len(completed_steps) != len(set(completed_steps)):
        raise ValueError("计划或完成集合包含重复标识")
    if not set(completed_steps) <= known or not set(affected_step_ids) <= known:
        raise ValueError("依赖失效输入包含未知步骤")
    if any(not set(step.dependencies) <= known for step in plan):
        raise ValueError("计划包含不存在的依赖")
    visited: set[str] = set()
    while len(visited) < len(plan):
        ready = {
            step.step_id
            for step in plan
            if step.step_id not in visited and set(step.dependencies) <= visited
        }
        if not ready:
            raise ValueError("计划包含循环依赖")
        visited.update(ready)
    impacted = set(affected_step_ids)
    while True:
        propagated = impacted | {step.step_id for step in plan if set(step.dependencies) & impacted}
        if propagated == impacted:
            break
        impacted = propagated
    return [
        step.step_id
        for step in plan
        if step.step_id in impacted and step.step_id in completed_steps
    ]


def retain_valid_completed(
    plan: list[PlanStep], completed_steps: list[str], affected_step_ids: list[str]
) -> list[str]:
    invalid = set(invalidate_dependents(plan, completed_steps, affected_step_ids))
    return [step_id for step_id in completed_steps if step_id not in invalid]


class AdaptivePolicy:
    """纯规则决策，不调用模型；返回规则编号及原始事实依据便于审查。"""

    def __init__(self, config: PolicyConfig | None = None) -> None:
        self.config = config or PolicyConfig()

    def decide(self, data: DecisionInput) -> Decision:
        config = self.config
        invalidated = invalidate_dependents(data.plan, data.completed_steps, data.affected_step_ids)
        retained = [step for step in data.completed_steps if step not in invalidated]
        facts = [
            f"failure_type={data.failure_type}",
            f"signature={data.signature}; occurrences={data.signature_count}",
            f"consecutive_failures={data.consecutive_failures}",
            f"passed_tests_delta={data.passed_tests_delta}",
            f"attempts={data.attempt_count}; replans={data.replan_count}; "
            f"reflections={data.reflection_count}",
            f"consumed_models={data.budget.get('model_calls')}; "
            f"consumed_tools={data.budget.get('tool_calls')}",
        ]
        models = data.budget.get("remaining_model_calls")
        tools = data.budget.get("remaining_tool_calls")
        seconds = data.budget.get("remaining_seconds")
        facts.extend(
            [
                f"remaining_models={models}; remaining_tools={tools}; remaining_seconds={seconds}",
                f"completed_steps={data.completed_steps}; "
                f"affected_step_ids={data.affected_step_ids}",
                f"history_records={len(data.history)}",
            ]
        )

        def decision(action: Action, rule: str, reason: str) -> Decision:
            reflect = (
                action in {Action.LOCAL_REPAIR, Action.REPLAN}
                and data.reflection_count < config.max_reflections
                and isinstance(models, (int, float))
                and models >= config.min_remaining_model_calls + 1
            )
            return Decision(
                action=action,
                rule_id=rule,
                reason=reason,
                evidence=facts,
                invalidated_steps=invalidated,
                retained_completed_steps=retained,
                should_reflect=reflect,
            )

        if data.failure_type == "budget_exhausted" or data.budget.get("exhausted_reason"):
            return decision(Action.ABORT, "budget_exhausted", "全局预算已锁止")
        if (
            not isinstance(models, int)
            or isinstance(models, bool)
            or not isinstance(tools, int)
            or isinstance(tools, bool)
            or not isinstance(seconds, (int, float))
            or isinstance(seconds, bool)
            or not math.isfinite(seconds)
        ):
            return decision(Action.ABORT, "budget_unknown", "预算证据缺失，不能安全安排额外调用")
        token_remaining = data.budget.get("remaining_total_tokens")
        if data.budget.get("max_total_tokens") is not None:
            if not isinstance(token_remaining, int) or isinstance(token_remaining, bool):
                return decision(Action.ABORT, "token_budget_unknown", "启用词元限制但剩余用量未知")
            if token_remaining < config.min_remaining_total_tokens:
                return decision(Action.ABORT, "token_budget_reserve", "剩余词元不足以安排额外步骤")
        if (
            models < config.min_remaining_model_calls
            or tools < config.min_remaining_tool_calls
            or seconds < config.min_remaining_seconds
        ):
            return decision(Action.ABORT, "budget_reserve", "剩余额度不足以保留修复与验证余量")
        if data.attempt_count >= config.max_attempts:
            return decision(Action.ABORT, "attempt_limit", "达到最大尝试次数，终止循环")
        if data.failure_type in {"environment_error", "missing_dependency", "invalid_tool_call"}:
            return decision(
                Action.ABORT,
                "nonrepairable_environment",
                "配置、依赖或权限故障不能通过无限模型修复绕过",
            )

        def replan(rule: str, reason: str) -> Decision:
            if data.replan_count >= config.max_replans:
                return decision(Action.ABORT, "replan_limit", "重规划额度耗尽：" + reason)
            return decision(Action.REPLAN, rule, reason)

        if (
            data.regression_detected
            or (data.passed_tests_delta is not None and data.passed_tests_delta < 0)
            or invalidated
        ):
            return replan("dependency_or_regression", "已有结果或其依赖失效，需保留有效步骤重规划")
        no_progress = data.passed_tests_delta is None or data.passed_tests_delta <= 0
        if data.signature_count >= config.repeated_failure_threshold and no_progress:
            return replan("repeated_without_progress", "同一失败反复出现且没有已知进展")
        if data.failure_type == "tool_timeout":
            retries = sum(
                1
                for item in data.history
                if item.get("action") == Action.RETRY_STEP.value
                and item.get("failure_type") == "tool_timeout"
            )
            if retries < config.max_transient_retries:
                return decision(Action.RETRY_STEP, "transient_retry", "临时执行异常允许有限重试")
            return replan("transient_retry_limit", "临时异常重试额度已耗尽")
        if data.failure_type in {"syntax_error", "assertion_failure", "logic_error"}:
            return decision(
                Action.LOCAL_REPAIR, "local_failure", "局部语法、断言或逻辑错误优先局部修复"
            )
        if data.failure_type == "repeated_failure":
            if data.passed_tests_delta is not None and data.passed_tests_delta > 0:
                return decision(
                    Action.LOCAL_REPAIR,
                    "repeated_with_progress",
                    "重复失败仍有测试进展，继续局部修复",
                )
            return replan("repeated_classification", "重复失败分类要求重新审视未完成任务")
        if data.consecutive_failures > config.max_transient_retries:
            return replan("unknown_retry_limit", "证据不明的失败已超过有限重试次数")
        return decision(Action.RETRY_STEP, "unknown_once", "证据不足，仅允许有限步骤重试")
