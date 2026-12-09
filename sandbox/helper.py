"""此可信脚本只在容器执行；开发者测试可直接校验纯文件操作。"""

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path("/workspace")
VISIBLE_ROOT = Path("/visible")
LIMIT = 16000


def safe_path(name: str, root: Path | None = None) -> Path:
    base = ROOT if root is None else root
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not name.endswith(".py") or "\\" in name:
        raise ValueError("仅允许工作区内相对路径的 Python 源文件")
    path = base / relative
    if any(p.is_symlink() for p in [path, *path.parents]):
        raise ValueError("拒绝符号链接")
    if not path.resolve().is_relative_to(base):
        raise ValueError("路径越界")
    return path


def perform(data: dict[str, Any]) -> dict[str, Any]:
    op = data["op"]
    sources: list[str] | None = data.get("source_paths")
    visible: list[str] = data.get("visible_paths", [])
    names = (
        sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py"))[:100]
        if sources is None
        else sorted(sources) + ["visible/" + name for name in sorted(visible)]
    )

    def resolve(name: str, write: bool = False) -> Path:
        if sources is None:
            return safe_path(name)
        if name in sources:
            return safe_path(name)
        if not write and name.startswith("visible/") and name[8:] in visible:
            return safe_path(name[8:], VISIBLE_ROOT)
        raise ValueError("文件不在授权源码集合内，测试与裁判不可修改")

    if op == "list":
        return {"files": names}
    if op == "search":
        query = data["query"]
        if not query or len(query) > 200:
            raise ValueError("搜索词长度应为 1 至 200")
        matches = []
        for name in names:
            path = resolve(name)
            if path.stat().st_size > LIMIT:
                continue
            for line, value in enumerate(path.read_text().splitlines(), 1):
                if query in value:
                    matches.append({"path": name, "line": line, "text": value[:300]})
                if len(matches) >= 30:
                    return {"matches": matches}
        return {"matches": matches}
    path = resolve(data["path"], write=op != "read")
    if op == "seed":
        content = data["content"]
        if len(content.encode()) > LIMIT:
            raise ValueError("文件过大")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        return {"written": True}
    if path.stat().st_size > LIMIT:
        raise ValueError("文件过大")
    content = path.read_text()
    if op == "read":
        return {"content": content}
    if op != "replace":
        raise ValueError("未知操作")
    old, new = data["old"], data["new"]
    if not old or content.count(old) != 1:
        raise ValueError("替换内容必须唯一且非空")
    content = content.replace(old, new, 1)
    if len(content.encode()) > LIMIT:
        raise ValueError("文件过大")
    path.write_text(content)
    return {"replaced": True}


if __name__ == "__main__":
    try:
        print(json.dumps(perform(json.load(sys.stdin))))
    except (ValueError, OSError, KeyError) as exc:
        print(json.dumps({"error": str(exc)}))
