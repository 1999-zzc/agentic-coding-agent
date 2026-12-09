"""本地待提交材料检查，只报告路径和规则；不输出匹配到的密钥值。"""

import json
import re
import subprocess
from pathlib import Path


def audit(root: Path) -> dict:
    raw = subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    )
    files = sorted(set(raw.decode().rstrip("\0").split("\0")))
    findings = []
    for name in files:
        path = root / name
        if not path.is_file():
            continue
        if path.suffix in {".key", ".pem", ".p12", ".sqlite"} or path.name == ".env":
            findings.append({"path": name, "rule": "sensitive_filename"})
        if path.stat().st_size > 2_000_000:
            findings.append({"path": name, "rule": "oversize_not_scanned"})
            continue
        content = path.read_text(errors="replace")
        rules = {
            "private_key": r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
            "provider_token": r"\bsk-(?:proj-)?[A-Za-z0-9_-]{28,}",
            "github_token": r"\bgh[pousr]_[A-Za-z0-9]{30,}",
        }
        for rule, pattern in rules.items():
            if re.search(pattern, content):
                findings.append({"path": name, "rule": rule})
    return {
        "scope": "git可提交文本；不读取被忽略的依赖/私有运行目录",
        "files_scanned": len(files),
        "findings": findings,
        "limitation": "模式检查不能证明完全无敏感数据，发布前仍需人工审阅轨迹和数据许可。",
    }


if __name__ == "__main__":
    print(json.dumps(audit(Path.cwd()), ensure_ascii=False, indent=2))
