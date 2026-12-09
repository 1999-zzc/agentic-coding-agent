"""加载经过哈希验证的受控任务；只读取文本，不导入或执行目标源码。"""

import json
from pathlib import Path

from algorithms.contracts import TaskSpec

DEV_TASKS = Path(__file__).with_name("dev_tasks")


def load_task(path: Path) -> TaskSpec:
    """支持 task.json 清单，以及第一阶段 off_by_one 目录兼容格式。"""
    manifest = path / "task.json" if path.is_dir() else path
    if manifest.is_file():
        return TaskSpec.model_validate(json.loads(manifest.read_text()))
    if not path.is_dir():
        raise FileNotFoundError(f"未找到任务清单：{manifest}")
    source = (path / "calculator.py").read_text()
    issue = (path / "issue.txt").read_text()
    oracle = (path / "test_oracle.py").read_text()
    visible = (
        "from calculator import sum_to\n\ndef test_issue_example():\n    assert sum_to(5) == 15\n"
    )
    return TaskSpec(
        task_id="off_by_one",
        version="legacy-phase1-v1",
        issue=issue,
        sources={"calculator.py": source},
        visible_tests={"test_visible.py": visible},
        final_tests={"test_final.py": oracle},
    )


def list_dev_tasks() -> list[Path]:
    return sorted(DEV_TASKS.glob("*/task.json"))
