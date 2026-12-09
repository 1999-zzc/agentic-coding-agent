"""选择结构化经验，不再调用模型摘要，也不改写官方会话消息通道。"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from memory.episodic_memory import AttemptRecord


class ContextBudgetExceeded(RuntimeError):
    """关键证据已超预算，必须显式中止，不能静默截断。"""


class ContextSelection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    selected_records: list[AttemptRecord] = Field(default_factory=list)
    before_tokens: int
    after_tokens: int
    count_kind: Literal["estimated", "actual"]
    mode: Literal["recent", "relevance"]
    dropped_records: int


class ContextSelector:
    """按最近性或规则相关性选择记忆，计数包括JSON包装与关键证据。"""

    def __init__(
        self,
        token_budget: int,
        mode: Literal["recent", "relevance"] = "recent",
        counter: Callable[[str], int] | None = None,
        *,
        count_kind: Literal["estimated", "actual"] = "estimated",
    ) -> None:
        if token_budget < 1 or mode not in {"recent", "relevance"}:
            raise ValueError("上下文预算须为正数，策略须为recent或relevance")
        if count_kind not in {"estimated", "actual"}:
            raise ValueError("无效词元计数类型")
        if counter is None and count_kind == "actual":
            raise ValueError("实际词元计数必须提供对应模型的计数器")
        self.token_budget = token_budget
        self.mode = mode
        # 默认仅估算，不下载模型分词器，不冒充实际供应商用量。
        self.counter = counter or (lambda text: math.ceil(len(text.encode("utf-8")) / 3))
        self.count_kind = count_kind

    def _count(self, text: str) -> int:
        value = self.counter(text)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError("词元计数器必须返回非负整数")
        return value

    def select(
        self,
        records: Sequence[AttemptRecord],
        *,
        query: str = "",
        failure_type: str = "unknown",
        critical_evidence: Sequence[str] = (),
        critical_files: Sequence[str] = (),
        completed_steps: Sequence[str] = (),
        cross_task_experiment: bool = False,
    ) -> ContextSelection:
        # 防止直接传入绕过存储边界的伪来源模型；只接受可见执行经验。
        validated = [AttemptRecord.model_validate(record.model_dump()) for record in records]
        if not isinstance(cross_task_experiment, bool):
            raise ValueError("跨任务实验开关必须为明确布尔值")
        scopes = {(record.task_id, record.task_version, record.scope_hash) for record in validated}
        if len(scopes) > 1 and not cross_task_experiment:
            raise ValueError("上下文选择默认禁止混合不同任务、版本或源码域")
        critical = {
            "failure_type": failure_type,
            "evidence": list(dict.fromkeys(critical_evidence)),
            "affected_files": list(dict.fromkeys(critical_files)),
            "completed_steps": list(dict.fromkeys(completed_steps)),
        }

        def render(selected: Sequence[AttemptRecord]) -> str:
            return json.dumps(
                {
                    "critical": critical,
                    "episodes": [record.model_dump(mode="json") for record in selected],
                },
                ensure_ascii=False,
                sort_keys=True,
            )

        if self._count(render([])) > self.token_budget:
            raise ContextBudgetExceeded("关键失败证据、路径和完成步骤超出上下文预算")
        terms = set(re.findall(r"\w+", query.lower()))
        files = set(critical_files)

        def relevance(record: AttemptRecord) -> tuple[int, float, str]:
            searchable = " ".join(
                [
                    record.step_id,
                    record.root_cause or "",
                    record.proposed_fix or "",
                    *record.evidence,
                    *record.affected_files,
                ]
            ).lower()
            score = (
                4 * int(failure_type != "unknown" and record.failure_type == failure_type)
                + 3 * len(files.intersection(record.affected_files))
                + sum(term in searchable for term in terms)
            )
            return score, record.created_at.timestamp(), record.record_id

        if self.mode == "recent":
            ranked = sorted(
                validated, key=lambda record: (record.created_at, record.record_id), reverse=True
            )
        else:
            ranked = sorted(validated, key=relevance, reverse=True)
        before = self._count(render(validated))
        selected: list[AttemptRecord] = []
        for record in ranked:
            candidate = [*selected, record]
            if self._count(render(candidate)) <= self.token_budget:
                selected.append(record)
        text = render(selected)
        after = self._count(text)
        if after > self.token_budget:
            raise ContextBudgetExceeded("上下文计数器结果不稳定，最终内容超过预算")
        return ContextSelection(
            text=text,
            selected_records=selected,
            before_tokens=before,
            after_tokens=after,
            count_kind=self.count_kind,
            mode=self.mode,
            dropped_records=len(validated) - len(selected),
        )
