"""仅存可见执行经验的任务隔离记忆；完整尝试留痕，重复经验聚合。"""

from __future__ import annotations

import hashlib
import json
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, field_validator

from algorithms.contracts import validate_python_path


class AttemptRecord(BaseModel):
    """由控制器提供来源的可见证据；不接受最终裁判或标准答案来源。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str = Field(min_length=1, max_length=100)
    task_version: str = Field(min_length=1, max_length=100)
    scope_hash: str = Field(min_length=1, max_length=128)
    attempt_id: int = Field(ge=1)
    step_id: str = Field(min_length=1, max_length=100)
    failure_type: str = Field(default="unknown", max_length=100)
    failure_signature: str = Field(default="", max_length=256)
    passed: bool = False
    evidence: list[str] = Field(default_factory=list, max_length=100)
    affected_files: list[str] = Field(default_factory=list, max_length=100)
    completed_steps: list[str] = Field(default_factory=list, max_length=100)
    root_cause: str | None = None
    proposed_fix: str | None = None
    source: Literal["visible_execution"] = "visible_execution"
    record_id: str = Field(default_factory=lambda: uuid4().hex)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    occurrences: int = Field(default=1, ge=1)

    @field_validator("task_id", "task_version", "scope_hash", "step_id")
    @classmethod
    def nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("任务和步骤标识不得为空白")
        return value

    @field_validator("affected_files")
    @classmethod
    def source_paths(cls, values: list[str]) -> list[str]:
        for value in values:
            validate_python_path(value)
            if value.split("/", 1)[0] in {"judge", "oracle", "visible"}:
                raise ValueError("记忆不能引用裁判或测试保留命名空间")
        return list(dict.fromkeys(values))

    @field_validator("created_at")
    @classmethod
    def timezone_required(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("记忆时间必须带时区")
        return value.astimezone(UTC)

    def experience_key(self) -> str:
        """相同错误但修复、结果或证据不同不合并，避免抹去冲突。"""
        data = self.model_dump(
            mode="json",
            exclude={
                "attempt_id",
                "record_id",
                "created_at",
                "occurrences",
            },
        )
        return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


class EpisodicMemory:
    """单进程线程安全JSONL（逐行JSON）存储；默认按任务/版本/源码域隔离。"""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self._attempts: list[AttemptRecord] = []
        self._entries: dict[str, AttemptRecord] = {}
        self._lock = threading.Lock()
        if path is not None:
            if path.is_symlink():
                raise ValueError("记忆文件不能是符号链接")
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                for number, line in enumerate(path.read_text().splitlines(), 1):
                    try:
                        record = AttemptRecord.model_validate_json(line)
                    except ValueError as exc:
                        raise ValueError(f"记忆文件第{number}行无效") from exc
                    self._store(record)
            else:
                path.touch(exist_ok=False)
            path.chmod(0o600)

    def _store(self, record: AttemptRecord) -> AttemptRecord:
        self._attempts.append(record)
        key = record.experience_key()
        previous = self._entries.get(key)
        if previous is None:
            aggregate = record.model_copy(deep=True, update={"occurrences": 1})
        else:
            aggregate = record.model_copy(
                deep=True,
                update={
                    "record_id": previous.record_id,
                    "occurrences": previous.occurrences + 1,
                },
            )
        self._entries[key] = aggregate
        return aggregate.model_copy(deep=True)

    def add(self, record: AttemptRecord) -> AttemptRecord:
        """每次真实尝试都持久化；聚合仅影响检索，不删原始尝试。"""
        # 在边界重验，避免 model_construct 或可变列表绕过来源/字段校验。
        validated = AttemptRecord.model_validate(record.model_dump())
        with self._lock:
            if self.path is not None:
                with self.path.open("a", encoding="utf-8") as stream:
                    stream.write(validated.model_dump_json() + "\n")
                    stream.flush()
            return self._store(validated)

    def retrieve(
        self,
        task_id: str,
        task_version: str,
        scope_hash: str,
        *,
        cross_task_experiment: bool = False,
    ) -> list[AttemptRecord]:
        """跨任务实验须显式开启；普通检索不泄漏其他任务或版本。"""
        if not isinstance(cross_task_experiment, bool):
            raise ValueError("跨任务实验开关必须为明确布尔值")
        with self._lock:
            records = [
                record.model_copy(deep=True)
                for record in self._entries.values()
                if cross_task_experiment
                or (
                    record.task_id == task_id
                    and record.task_version == task_version
                    and record.scope_hash == scope_hash
                )
            ]
        return sorted(records, key=lambda record: (record.created_at, record.record_id))

    def records(
        self,
        task_id: str,
        task_version: str,
        scope_hash: str,
        *,
        cross_task_experiment: bool = False,
    ) -> list[AttemptRecord]:
        return self.retrieve(
            task_id, task_version, scope_hash, cross_task_experiment=cross_task_experiment
        )

    def attempts(self, task_id: str, task_version: str, scope_hash: str) -> list[AttemptRecord]:
        with self._lock:
            return [
                record.model_copy(deep=True)
                for record in self._attempts
                if record.task_id == task_id
                and record.task_version == task_version
                and record.scope_hash == scope_hash
            ]

    def signature_count(
        self,
        task_id: str,
        task_version: str,
        scope_hash: str,
        signature: str,
    ) -> int:
        return sum(
            record.failure_signature == signature
            for record in self.attempts(task_id, task_version, scope_hash)
        )
