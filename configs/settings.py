"""经过验证的运行预算与容器配置。"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    model: str = Field(min_length=1)
    strategy: str = Field(default="react", pattern="^react$")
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

    @classmethod
    def load(cls, path: Path) -> "Settings":
        with path.open("rb") as stream:
            return cls.model_validate(tomllib.load(stream))
