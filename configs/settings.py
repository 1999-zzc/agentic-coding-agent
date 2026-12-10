"""经过验证的运行预算与容器配置。"""

import tomllib
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = Field(min_length=1)
    strategy: str = Field(
        default="react", pattern="^(react|plan_execute|plan_reflection|adaptive_replanning)$"
    )
    max_reflections: int = Field(default=2, ge=0, le=10)
    max_replans: int = Field(default=2, ge=0, le=10)
    max_attempts: int = Field(default=8, ge=1, le=40)
    max_step_retries: int = Field(default=1, ge=0, le=5)
    repeated_failure_threshold: int = Field(default=2, ge=2, le=10)
    min_remaining_model_calls: int = Field(default=2, ge=1, le=10)
    min_remaining_tool_calls: int = Field(default=2, ge=1, le=10)
    min_remaining_seconds: float = Field(default=1.0, gt=0, le=300)
    min_remaining_total_tokens: int = Field(default=1, ge=1)
    memory_enabled: bool = False
    memory_strategy: Literal["recent", "relevance"] = "recent"
    context_token_budget: int = Field(default=2048, ge=64, le=32000)
    cross_task_memory: bool = False
    failure_llm_enabled: bool = False
    local_failure_rules_enabled: bool = True
    max_plan_steps: int = Field(default=8, ge=1, le=30)
    plan_repair_attempts: int = Field(default=1, ge=0, le=3)
    max_total_tokens: int | None = Field(default=None, ge=1)
    total_timeout_seconds: int = Field(default=300, ge=1, le=1800)
    max_model_calls: int = Field(default=12, ge=1, le=100)
    max_tool_calls: int = Field(default=24, ge=1, le=200)
    max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    model_timeout_seconds: int = Field(default=60, ge=1, le=120)
    command_timeout_seconds: int = Field(default=15, ge=1, le=60)
    image: str = Field(
        default="coding-agent-sandbox:phase1", pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._/:@-]+$"
    )
    cpus: float = Field(default=1.0, gt=0, le=2)
    memory_mb: int = Field(default=256, ge=128, le=1024)
    pids_limit: int = Field(default=64, ge=16, le=128)

    @model_validator(mode="after")
    def validate_memory_strategy(self) -> "Settings":
        if self.strategy == "react" and self.memory_enabled:
            raise ValueError(
                "ReAct 尚未接入可见经验写回，不能启用 memory_enabled；"
                "请使用规划策略的记忆功能或关闭记忆"
            )
        return self

    @classmethod
    def load(cls, path: Path) -> "Settings":
        with path.open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))
