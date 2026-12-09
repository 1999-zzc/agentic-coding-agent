"""评测配置与逐次结果；共同执行条件和算法变量分开验证。"""

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from configs.settings import Settings


class Variant(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(pattern=r"^[A-Za-z0-9_-]+$", max_length=60)
    strategy: Literal["react", "plan_execute", "plan_reflection", "adaptive_replanning"]
    overrides: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""

    @model_validator(mode="after")
    def controlled_variables(self) -> "Variant":
        allowed = {
            "memory_enabled",
            "memory_strategy",
            "max_reflections",
            "local_failure_rules_enabled",
        }
        if not set(self.overrides) <= allowed:
            raise ValueError("算法变体不得更改共享模型、预算、工具或环境")
        return self

    def settings(self, base: Settings) -> Settings:
        return Settings.model_validate(
            {**base.model_dump(), **self.overrides, "strategy": self.strategy}
        )


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    experiment_id: str = Field(pattern=r"^[A-Za-z0-9_-]+$", max_length=80)
    tasks: list[str] = Field(min_length=1)
    variants: list[Variant] = Field(min_length=1)
    settings: Settings
    swe_instance_ids: list[str] = Field(default_factory=list)
    swe_dataset_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{40}$")
    swe_official_checkout: str | None = None
    swe_repositories: dict[str, str] = Field(default_factory=dict)
    swe_source_paths: dict[str, list[str]] = Field(default_factory=dict)
    swe_visible_commands: dict[str, list[str]] = Field(default_factory=dict)
    swe_task_repo: str | None = None
    swe_image_audit_path: str | None = None
    model_version: str | None = Field(default=None, min_length=1)
    repeats: int = Field(default=3, ge=1, le=100)
    workers: int = Field(default=1, ge=1, le=8)
    task_timeout_seconds: int = Field(default=300, ge=1, le=7200)
    seed: int = 0
    split: Literal["dev", "test", "external"] = "dev"
    benchmark: Literal["local", "swebench"] = "local"
    recovery_rule: Literal["post_initial_visible_test_failure"] = (
        "post_initial_visible_test_failure"
    )
    valid_sample_rule: Literal["exclude_setup_environment_faults"] = (
        "exclude_setup_environment_faults"
    )
    input_tokens_per_call_estimate: int | None = Field(default=None, ge=1)
    input_usd_per_million_estimate: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    output_usd_per_million_estimate: float | None = Field(default=None, ge=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def distinct(self) -> "ExperimentConfig":
        if len(set(self.tasks)) != len(self.tasks):
            raise ValueError("任务路径不得重复")
        if len({v.name for v in self.variants}) != len(self.variants):
            raise ValueError("变体名称必须唯一")
        for variant in self.variants:
            variant.settings(self.settings)
        if self.settings.cross_task_memory:
            raise ValueError("正式默认矩阵禁止跨任务记忆；须另建明确实验协议")
        return self


class EvaluationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str
    task_id: str
    task_version: str
    strategy: str
    repeat: int
    status: str
    resolved: bool = False
    environment_valid: bool = True
    elapsed_seconds: float | None = Field(default=None, ge=0)
    model_calls: int | None = None
    tool_calls: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    reflection_count: int | None = None
    replanning_count: int | None = None
    recovery_eligible: bool | None = None
    recovered: bool | None = None
    passed_tests: int | None = None
    total_tests: int | None = None
    cost_usd: float | None = None
    error_type: str | None = None
    error_message: str | None = None
    benchmark: str = "local"
    artifact_dir: str

    @model_validator(mode="after")
    def consistent_outcome(self) -> "EvaluationRecord":
        if self.resolved != (self.status == "passed"):
            raise ValueError("resolved与终局状态不一致")
        return self

    variant: str = ""
    failure_type: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def fingerprint(data: Any) -> str:
    return hashlib.sha256(
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
