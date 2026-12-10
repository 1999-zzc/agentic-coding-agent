"""原子保存研究元数据；写入失败不覆盖原始训练异常。"""

import json
import os
from pathlib import Path
from typing import Any


def write_json(path: Path, value: Any, primary: BaseException | None = None) -> None:
    try:
        temporary = path.with_name(path.name + ".tmp")
        with temporary.open("w") as stream:
            stream.write(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
            stream.flush()
            os.fsync(stream.fileno())
        temporary.chmod(0o600)
        temporary.replace(path)
    except BaseException as exc:
        if primary is None:
            raise
        primary.add_note("研究记录保存失败：" + type(exc).__name__)
