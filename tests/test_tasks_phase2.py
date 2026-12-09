"""任务测试只校验文本与契约，不在宿主执行目标项目。"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from algorithms.contracts import TaskSpec
from evaluation.task_loader import DEV_TASKS, list_dev_tasks, load_task
from sandbox import helper


def test_ten_versioned_development_tasks() -> None:
    paths = list_dev_tasks()
    assert len(paths) >= 10
    tasks = [load_task(path) for path in paths]
    assert len({task.task_id for task in tasks}) == len(tasks)
    assert all(task.hashes and task.version == "1.0.0" for task in tasks)
    assert sum(len(task.sources) > 1 for task in tasks) >= 2
    index = json.loads((DEV_TASKS / "index.json").read_text())
    assert {row["category"] for row in index} >= {
        "边界错误",
        "逻辑错误",
        "异常处理",
        "多文件依赖",
        "回归问题",
    }
    for task in tasks:
        public = task.public_description()
        assert "final_tests" not in public
        assert "final_command" not in public
        assert not any(key.startswith("final_tests/") for key in public["hashes"])


def test_legacy_task_compatibility() -> None:
    task = load_task(Path("evaluation/tasks/off_by_one"))
    assert task.task_id == "off_by_one"
    assert (
        task.sources["calculator.py"]
        == Path("evaluation/tasks/off_by_one/calculator.py").read_text()
    )
    assert (
        task.final_tests["test_final.py"]
        == Path("evaluation/tasks/off_by_one/test_oracle.py").read_text()
    )
    assert task.visible_tests != task.final_tests


def test_corrupted_task_manifest_is_rejected(tmp_path: Path) -> None:
    data = json.loads(list_dev_tasks()[0].read_text())
    first_source = next(iter(data["sources"]))
    data["sources"][first_source] += "# tampered\n"
    manifest = tmp_path / "task.json"
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValidationError, match="哈希"):
        load_task(tmp_path)


def test_missing_task_is_explicit_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_task(tmp_path / "missing")


def test_source_allowlist_and_readonly_visible_tests(tmp_path: Path, monkeypatch) -> None:
    workspace = tmp_path / "workspace"
    visible = tmp_path / "visible"
    workspace.mkdir()
    visible.mkdir()
    (workspace / "a.py").write_text("x = 1\n")
    (workspace / "unexpected.py").write_text("secret = 1\n")
    (visible / "test_a.py").write_text("def test_a(): pass\n")
    monkeypatch.setattr(helper, "ROOT", workspace)
    monkeypatch.setattr(helper, "VISIBLE_ROOT", visible)
    auth = {"source_paths": ["a.py"], "visible_paths": ["test_a.py"]}
    assert helper.perform({"op": "list", **auth}) == {"files": ["a.py", "visible/test_a.py"]}
    assert (
        "def test_a"
        in helper.perform({"op": "read", "path": "visible/test_a.py", **auth})["content"]
    )
    for path in ("unexpected.py", "../judge/test_final.py", "visible/test_a.py"):
        with pytest.raises(ValueError):
            helper.perform({"op": "replace", "path": path, "old": "x", "new": "y", **auth})
    with pytest.raises(ValueError):
        helper.perform({"op": "read", "path": "unexpected.py", **auth})
    assert helper.perform({"op": "replace", "path": "a.py", "old": "1", "new": "2", **auth}) == {
        "replaced": True
    }


def test_unsafe_test_command_and_paths_rejected() -> None:
    data = json.loads(list_dev_tasks()[0].read_text())
    data["final_command"] = ["sh", "-c", "pytest"]
    with pytest.raises(ValidationError, match="固定"):
        TaskSpec.model_validate(data)
    data = json.loads(list_dev_tasks()[0].read_text())
    data["sources"] = {"../escape.py": "x=1"}
    with pytest.raises(ValidationError, match="非法"):
        TaskSpec.model_validate(data)
