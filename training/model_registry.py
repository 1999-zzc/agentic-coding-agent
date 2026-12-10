"""固定公开小模型与本地快照；绝不自动下载或信任仓库自定义代码。"""

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from typing import Any

from pydantic import Field

from training.contracts import DataError, Strict

MODEL_ID = "Qwen/Qwen3-0.6B"
REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEPENDENCIES = {
    "torch": "2.9.0",
    "transformers": "4.57.1",
    "peft": "0.17.1",
    "accelerate": "1.10.1",
    "datasets": "4.3.0",
}


class ModelConfig(Strict):
    model_id: str = Field(default=MODEL_ID, pattern=r"^Qwen/Qwen3-0\.6B$")
    revision: str = Field(default=REVISION, pattern=r"^[0-9a-f]{40}$")
    snapshot: str = "models/qwen3-0.6b"


def dependencies(*, rl: bool = False) -> dict[str, Any]:
    wanted = {**DEPENDENCIES, **({"trl": "0.24.0"} if rl else {})}
    found: dict[str, str | None] = {}
    blockers = []
    for name, expected in wanted.items():
        if importlib.util.find_spec(name) is None:
            found[name] = None
            blockers.append(f"缺少训练依赖{name}=={expected}")
        else:
            installed = importlib.metadata.version(name)
            found[name] = installed
            if installed.split("+")[0] != expected:
                blockers.append(f"{name}版本不等于已核查版本{expected}")
    return {"installed": found, "required": wanted, "blockers": blockers}


def file_hash(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def validate_snapshot(config: ModelConfig) -> dict[str, str]:
    root = Path(config.snapshot)
    if root.is_symlink() or not root.is_dir():
        raise DataError("缺少可信本地模型快照，不自动下载")
    receipt = root / "snapshot_manifest.json"
    if not receipt.is_file() or receipt.is_symlink():
        raise DataError("缺少本地快照来源/文件摘要清单")
    raw = json.loads(receipt.read_text())
    if (
        set(raw) != {"model_id", "revision", "files"}
        or raw["model_id"] != config.model_id
        or raw["revision"] != config.revision
    ):
        raise DataError("快照模型身份不匹配")
    required = {"config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"}
    if not isinstance(raw["files"], dict) or not required <= raw["files"].keys():
        raise DataError("本期要求单个safetensors权重及完整分词配置")
    # from_pretrained 还会自动发现生成配置、特殊词元及聊天模板；未绑定摘要的
    # 可选文件同样会改变行为，不能只验证四个必需文件。下载缓存与文档不会加载。
    ignored_documents = {"README.md", "LICENSE", "LICENSE.txt", ".gitattributes"}
    for candidate in root.rglob("*"):
        relative = candidate.relative_to(root)
        if relative.parts[:2] == (".cache", "huggingface"):
            continue
        if candidate.is_symlink():
            raise DataError("模型快照不能包含符号链接")
        if (
            candidate.is_file()
            and str(relative)
            not in {
                "snapshot_manifest.json",
                *ignored_documents,
            }
            and str(relative) not in raw["files"]
        ):
            raise DataError("模型快照包含未声明摘要的文件")
    for name, digest in raw["files"].items():
        p = root / name
        if (
            Path(name).is_absolute()
            or ".." in Path(name).parts
            or p.is_symlink()
            or not p.resolve().is_relative_to(root.resolve())
        ):
            raise DataError("模型快照路径不合法")
        if not p.is_file() or file_hash(p) != digest:
            raise DataError("模型快照摘要变化")
    if list(root.rglob("*.py")) or list(root.rglob("*.bin")):
        raise DataError("不接受自定义模型代码或pickle权重")
    if json.loads((root / "config.json").read_text()).get("model_type") != "qwen3":
        raise DataError("本期只支持官方内置Qwen3架构")
    return raw["files"]
