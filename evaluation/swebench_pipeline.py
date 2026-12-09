"""把官方实例的公开身份接入统一调度；答案仍只属于官方最终裁判。"""

from pathlib import Path
from typing import Any

from evaluation.contracts import ExperimentConfig, fingerprint
from evaluation.swebench_adapter import OFFICIAL_COMMIT, load_instances


def prepare_swe_tasks(config: ExperimentConfig) -> list[dict[str, Any]]:
    if len(config.tasks) != 1 or not config.swe_instance_ids or not config.swe_dataset_revision:
        raise ValueError("SWE矩阵必须指定一个真实数据文件、版本和固定实例ID")
    dataset = Path(config.tasks[0]).resolve()
    selected = load_instances(dataset, config.swe_dataset_revision, config.swe_instance_ids)
    tasks = []
    for instance in selected:
        if instance.repo not in config.swe_repositories:
            raise ValueError("缺少实例所属仓库的本地只读Git来源")
        if not config.swe_source_paths.get(
            instance.instance_id
        ) or not config.swe_visible_commands.get(instance.instance_id):
            raise ValueError("需预先固定每个实例的工具源码范围和可见测试命令")
        tasks.append(
            {
                "path": str(dataset),
                "task_id": instance.instance_id,
                "version": config.swe_dataset_revision,
                "task_hash": fingerprint(instance.official_data),
                "image": instance.image,
                "repo": instance.repo,
                "base_commit": instance.base_commit,
                "official_commit": OFFICIAL_COMMIT,
                "catalog": None,
            }
        )
    return tasks
