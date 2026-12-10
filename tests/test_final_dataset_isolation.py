"""分区防绕过回归：仅处理受控文本，不在宿主执行任何目标代码。"""

from pathlib import Path

import pytest

from algorithms.contracts import TaskSpec
from configs.settings import Settings
from evaluation.catalog import select_tasks
from evaluation.contracts import ExperimentConfig, Variant
from evaluation.runner import prepare_plan
from evaluation.task_loader import load_task


def config(path: Path, split: str) -> ExperimentConfig:
    return ExperimentConfig.model_validate(
        {
            "experiment_id": "isolation_review",
            "tasks": [str(path)],
            "split": split,
            "settings": Settings(model="test"),
            "variants": [Variant(name="A", strategy="react")],
            "repeats": 1,
        }
    )


def write_task(path: Path, task: TaskSpec, **changes) -> Path:
    payload = {**task.model_dump(exclude={"hashes"}), **changes}
    path.write_text(TaskSpec.model_validate(payload).model_dump_json())
    return path


@pytest.mark.parametrize("split", ["dev", "external"])
def test_copied_holdout_cannot_escape_registered_split(tmp_path, split):
    original = select_tasks("test")[0]
    copied = tmp_path / "copied-task.json"
    copied.write_bytes(original.path.read_bytes())
    with pytest.raises(ValueError, match="分区"):
        prepare_plan(config(copied, split))


@pytest.mark.parametrize("split", ["dev", "external"])
def test_renamed_and_whitespace_changed_holdout_keeps_split_identity(tmp_path, split):
    original = load_task(select_tasks("test")[0].path)
    copied = write_task(
        tmp_path / "renamed-task.json",
        original,
        task_id="renamed_holdout",
        sources={f"file_{i}.py": text + "\n\n" for i, text in enumerate(original.sources.values())},
        issue="复制任务后更改描述也不能变更分区",
    )
    with pytest.raises(ValueError, match="分区"):
        prepare_plan(config(copied, split))


def test_exact_task_copy_retains_original_catalog_metadata(tmp_path):
    original = select_tasks("test")[0]
    copied = tmp_path / "copy.json"
    copied.write_bytes(original.path.read_bytes())
    plan = prepare_plan(config(copied, "test"))
    assert plan["tasks"][0]["catalog"]["family"] == original.family
    assert plan["tasks"][0]["catalog"]["split"] == "test"


def test_known_identity_cannot_replace_tests_even_in_correct_split(tmp_path):
    original = load_task(select_tasks("dev")[0].path)
    copied = write_task(
        tmp_path / "changed-test-rule.json",
        original,
        final_tests={"test_final.py": "# changed judge must not receive original identity"},
    )
    with pytest.raises(ValueError, match="契约"):
        prepare_plan(config(copied, "dev"))


@pytest.mark.parametrize("split", ["dev", "test"])
def test_unknown_tasks_require_explicit_external_split(tmp_path, split):
    unknown = TaskSpec(
        task_id="external_review_case",
        issue="独立外部任务",
        sources={"external.py": "VALUE = 314159"},
        visible_tests={"test_v.py": "# visible text fixture"},
        final_tests={"test_f.py": "# hidden text fixture"},
    )
    path = write_task(tmp_path / "external-task.json", unknown)
    with pytest.raises(ValueError, match="external"):
        prepare_plan(config(path, split))
    external = prepare_plan(config(path, "external"))
    assert external["tasks"][0]["catalog"] is None


def test_legacy_development_protocol_requires_exact_trusted_contract(tmp_path):
    legacy = load_task(Path("evaluation/tasks/off_by_one"))
    original = prepare_plan(config(Path("evaluation/tasks/off_by_one"), "dev"))
    copied = write_task(tmp_path / "legacy-copy.json", legacy)
    assert (
        prepare_plan(config(copied, "dev"))["tasks"][0]["task_hash"]
        == original["tasks"][0]["task_hash"]
    )
    changed = write_task(copied, legacy, issue="changed legacy contract")
    with pytest.raises(ValueError, match="可信完整契约"):
        prepare_plan(config(changed, "dev"))


@pytest.mark.parametrize("split", ["test", "external"])
def test_legacy_task_cannot_be_relabelled(tmp_path, split):
    path = write_task(tmp_path / "legacy.json", load_task(Path("evaluation/tasks/off_by_one")))
    with pytest.raises(ValueError, match="分区"):
        prepare_plan(config(path, split))


def test_legacy_path_is_not_an_allowlist_for_arbitrary_content(tmp_path, monkeypatch):
    from evaluation import runner

    monkeypatch.setattr(runner, "_LEGACY_TASK_PATH", tmp_path)
    fake = TaskSpec(
        task_id="arbitrary_content",
        issue="不能通过原目录绕过身份校验",
        sources={"arbitrary.py": "CHANGED = True"},
        visible_tests={"test_v.py": "# fixture"},
        final_tests={"test_f.py": "# fixture"},
    )
    path = write_task(tmp_path / "task.json", fake)
    for split in ("dev", "external"):
        with pytest.raises(ValueError, match="契约|分区"):
            prepare_plan(config(path, split))
