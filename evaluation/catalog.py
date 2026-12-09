"""本地任务目录：版本/摘要验证、家族分区与固定子集选择。"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from evaluation.task_loader import load_task

CATALOG_PATH = Path(__file__).with_name("local_tasks") / "catalog.json"
CATEGORIES = frozenset(
    {
        "边界问题",
        "逻辑错误",
        "数据结构错误",
        "异常处理",
        "API 使用错误",
        "多文件依赖",
        "长程修复任务",
        "回归问题",
    }
)


class CatalogTask(BaseModel):
    """可信控制器元信息；path是解析后的任务清单，不提供给模型。"""

    model_config = ConfigDict(extra="forbid", frozen=True)
    task_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    path: Path
    family: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    split: Literal["dev", "test"]
    category: str
    difficulty: Literal["easy", "medium", "hard"]
    source: str = Field(min_length=1)
    author: str = Field(min_length=1)
    version: str = Field(min_length=1)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    test_rule: str = Field(min_length=1)


def _manifest_path(catalog: Path, value: object) -> Path:
    if not isinstance(value, str) or not value or "\\" in value or "\x00" in value:
        raise ValueError("任务清单路径必须是相对路径")
    relative = PurePosixPath(value)
    if relative.is_absolute() or str(relative) != value:
        raise ValueError("任务清单路径必须规范且相对目录")
    unresolved = catalog.parent / value
    allowed_root = catalog.parent.parent.resolve()
    resolved = unresolved.resolve()
    if not resolved.is_relative_to(allowed_root) or resolved.suffix != ".json":
        raise ValueError("任务清单路径越界")
    if unresolved.is_symlink():
        raise ValueError("拒绝符号链接任务清单")
    return resolved


def load_catalog(path: Path = CATALOG_PATH) -> list[CatalogTask]:
    """只读取元数据和文本；不导入、执行或测试目标模块。"""
    raw = json.loads(path.read_text())
    if not isinstance(raw, dict) or set(raw) != {"catalog_version", "tasks"}:
        raise ValueError("目录必须包含catalog_version与tasks")
    if raw["catalog_version"] != "1.0.0":
        raise ValueError("不支持的本地任务目录版本")
    if not isinstance(raw["tasks"], list) or not raw["tasks"]:
        raise ValueError("本地任务目录不能为空")
    rows: list[CatalogTask] = []
    seen_ids: set[str] = set()
    seen_paths: set[Path] = set()
    family_splits: dict[str, str] = {}
    source_fingerprints: dict[str, str] = {}
    for item in raw["tasks"]:
        if not isinstance(item, dict):
            raise ValueError("任务元信息必须是对象")
        manifest = _manifest_path(path, item.get("path"))
        row = CatalogTask.model_validate({**item, "path": manifest})
        if row.category not in CATEGORIES:
            raise ValueError(f"未知任务类型：{row.category}")
        if row.task_id in seen_ids or row.path in seen_paths:
            raise ValueError("任务标识或清单路径重复")
        if hashlib.sha256(manifest.read_bytes()).hexdigest() != row.manifest_sha256:
            raise ValueError(f"任务清单摘要不匹配：{row.task_id}")
        spec = load_task(manifest)
        if spec.task_id != row.task_id or spec.version != row.version:
            raise ValueError("目录中的任务标识/版本与清单不一致")
        existing = family_splits.get(row.family)
        if existing is not None and existing != row.split:
            raise ValueError("同一任务家族不能跨开发集和独立测试集")
        # 额外防止简单的空白格式变体以不同家族名跨分区。
        normalized = json.dumps(
            sorted(re.sub(r"\s+", "", content) for content in spec.sources.values()),
            sort_keys=True,
            ensure_ascii=False,
        )
        fingerprint = hashlib.sha256(normalized.encode()).hexdigest()
        if fingerprint in source_fingerprints and source_fingerprints[fingerprint] != row.split:
            raise ValueError("相同初始源码或空白变体不能跨评测分区")
        family_splits[row.family] = row.split
        source_fingerprints[fingerprint] = row.split
        seen_ids.add(row.task_id)
        seen_paths.add(row.path)
        rows.append(row)
    return rows


def select_tasks(
    split: Literal["dev", "test"] = "dev",
    *,
    task_ids: list[str] | None = None,
    catalog_path: Path = CATALOG_PATH,
) -> list[CatalogTask]:
    """先固定分区，再按明确任务标识选择；未知或跨区标识报错。"""
    if split not in {"dev", "test"}:
        raise ValueError("分区只能是dev（开发）或test（独立测试）")
    rows = [row for row in load_catalog(catalog_path) if row.split == split]
    if task_ids is None:
        return rows
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise ValueError("固定任务子集不能空或重复")
    by_id = {row.task_id: row for row in rows}
    if any(task_id not in by_id for task_id in task_ids):
        raise ValueError("固定子集包含未知任务或其他分区的任务")
    return [by_id[task_id] for task_id in task_ids]
