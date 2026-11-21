"""此文件作为可信脚本传入容器；绝不在宿主机执行目标项目代码。"""

# 仅标准库；源码由 docker exec python -I -c 执行。
import json
import sys
from pathlib import Path

ROOT = Path("/workspace")
LIMIT = 16000


def safe_path(name: str) -> Path:
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts or not name.endswith(".py"):
        raise ValueError("仅允许工作区内相对路径的 Python 源文件")
    path = ROOT / relative
    # 拒绝所有符号链接和目录穿越，容器写入仍受非 root 与只读根文件系统约束。
    if any(p.is_symlink() for p in [path, *path.parents]):
        raise ValueError("拒绝符号链接")
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError("路径越界")
    return path


def perform(data: dict) -> dict:
    op = data["op"]
    if op == "list":
        return {"files": sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob("*.py"))[:100]}
    if op == "search":
        query = data["query"]
        if not query or len(query) > 200:
            raise ValueError("搜索词长度应为 1 至 200")
        matches = []
        for path in sorted(ROOT.rglob("*.py"))[:100]:
            path = safe_path(str(path.relative_to(ROOT)))
            if path.stat().st_size > LIMIT:
                continue
            for line, value in enumerate(path.read_text().splitlines(), 1):
                if query in value:
                    matches.append(
                        {"path": str(path.relative_to(ROOT)), "line": line, "text": value[:300]}
                    )
                if len(matches) >= 30:
                    return {"matches": matches}
        return {"matches": matches}
    path = safe_path(data["path"])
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
