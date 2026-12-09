"""任务目录测试仅读取文本与摘要，禁止在宿主执行目标项目。"""

import hashlib
import json

import pytest

from evaluation.catalog import CATALOG_PATH, CATEGORIES, load_catalog, select_tasks
from evaluation.task_loader import load_task


def test_forty_tasks_two_disjoint_family_splits():
    rows = load_catalog()
    assert len(rows) == 40
    assert len({row.task_id for row in rows}) == 40
    dev, heldout = select_tasks("dev"), select_tasks("test")
    assert len(dev) == len(heldout) == 20
    assert not {row.family for row in dev} & {row.family for row in heldout}
    assert {row.category for row in rows} == CATEGORIES
    assert {row.difficulty for row in rows} == {"easy", "medium", "hard"}
    assert all(row.source and row.author and row.test_rule for row in rows)
    assert sum(row.category == "长程修复任务" for row in rows) >= 4
    for row in rows:
        task = load_task(row.path)
        assert task.hashes
        if row.category == "长程修复任务":
            assert len(task.sources) >= 3
        public = task.public_description()
        assert "final_tests" not in public
        assert "reference_patch" not in public


def test_existing_phase2_manifests_remain_original():
    old = {row.task_id: row for row in load_catalog() if row.source == "self_authored_phase2"}
    assert len(old) == 10
    assert all("dev_tasks" in row.path.parts for row in old.values())
    assert all(row.split == "dev" for row in old.values())


def test_fixed_selection_keeps_requested_order_and_rejects_cross_split():
    ids = ["stack_min", "bfs_shortest"]
    assert [row.task_id for row in select_tasks("test", task_ids=ids)] == ids
    for invalid in ([], ["stack_min", "stack_min"], ["unknown"], ["inclusive_sum"]):
        with pytest.raises(ValueError):
            select_tasks("test", task_ids=invalid)
    with pytest.raises(ValueError):
        select_tasks("all")


def modified_catalog(tmp_path, transform):
    # 自定义清单仍明确引用本地任务文本；不执行其中任何代码。
    root = tmp_path / "evaluation"
    directory = root / "local_tasks"
    directory.mkdir(parents=True)
    data = json.loads(CATALOG_PATH.read_text())
    data["tasks"] = data["tasks"][:2]
    for row in data["tasks"]:
        original = next(item for item in load_catalog() if item.task_id == row["task_id"])
        copied = directory / row["task_id"] / "task.json"
        copied.parent.mkdir()
        copied.write_bytes(original.path.read_bytes())
        row["path"] = row["task_id"] + "/task.json"
    transform(data)
    catalog = directory / "catalog.json"
    catalog.write_text(json.dumps(data))
    return catalog


def test_family_leakage_is_rejected(tmp_path):
    def leak(data):
        data["tasks"][1]["family"] = data["tasks"][0]["family"]
        data["tasks"][0]["split"] = "dev"
        data["tasks"][1]["split"] = "test"

    with pytest.raises(ValueError, match="家族"):
        load_catalog(modified_catalog(tmp_path, leak))


@pytest.mark.parametrize(
    "field,value", [("manifest_sha256", "0" * 64), ("task_id", "wrong_id"), ("version", "9")]
)
def test_hash_identity_and_version_are_verified(tmp_path, field, value):
    def change(data):
        data["tasks"][0][field] = value

    with pytest.raises(ValueError):
        load_catalog(modified_catalog(tmp_path, change))


def test_duplicate_and_escape_paths_rejected(tmp_path):
    def escape(data):
        data["tasks"][0]["path"] = "../../../outside.json"

    with pytest.raises(ValueError, match="越界"):
        load_catalog(modified_catalog(tmp_path, escape))


def test_source_variant_cannot_be_relabelled_to_another_split(tmp_path):
    def copy_source(data):
        first, second = data["tasks"]
        directory = tmp_path / "evaluation/local_tasks"
        first_data = json.loads((directory / first["path"]).read_text())
        source = load_task(directory / second["path"]).model_dump(exclude={"hashes"})
        source["sources"] = first_data["sources"]
        # TaskSpec只负责单任务哈希，家族/跨分区约束由目录验证。
        from algorithms.contracts import TaskSpec

        target = directory / second["path"]
        target.write_text(TaskSpec.model_validate(source).model_dump_json(indent=2) + "\n")
        second["manifest_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
        first["split"], second["split"] = "dev", "test"

    with pytest.raises(ValueError, match="源码"):
        load_catalog(modified_catalog(tmp_path, copy_source))
