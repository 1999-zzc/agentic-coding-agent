import math

import pytest

from training.contracts import DataError
from training.grpo import GRPOConfig, clipped_objective, group_advantages, train_single_step


def test_group_normalization_and_zero_variance():
    a = group_advantages([0, 1])
    assert sum(a) == pytest.approx(0) and a[1] > 0 and a[0] < 0
    assert a[1] == pytest.approx(0.5 / (math.sqrt(0.5) + 0.0001))
    assert group_advantages([1, 1]) == [0, 0]


@pytest.mark.parametrize("values", [[1], [float("nan"), 0], [float("inf"), 1]])
def test_bad_group(values):
    with pytest.raises(DataError):
        group_advantages(values)


def test_clipping_kl_and_action_only_mask():
    assert clipped_objective([math.log(2)], [0], [math.log(2)], [1], 1, beta=0) == pytest.approx(
        -1.2
    )
    assert clipped_objective(
        [math.log(0.5)], [0], [math.log(0.5)], [1], -1, beta=0
    ) == pytest.approx(0.8)
    assert clipped_objective([0, 100], [0, 0], [0, 0], [1, 0], 1) == pytest.approx(-1)
    assert clipped_objective([0], [0], [0], [1], 0) == 0
    assert clipped_objective([0], [0], [math.log(2)], [1], 0, beta=1) > 0


@pytest.mark.parametrize("mask", [[0], [2], []])
def test_empty_or_invalid_action_mask(mask):
    with pytest.raises(DataError):
        clipped_objective([0], [0], [0], mask, 1)


def test_real_rl_guard_does_not_create_fake_model(tmp_path):
    with pytest.raises(DataError):
        train_single_step(GRPOConfig(), [], tmp_path / "model")
    assert not (tmp_path / "model").exists()


def test_online_rl_never_uses_holdout_or_renamed_tasks():
    from evaluation.catalog import select_tasks
    from evaluation.task_loader import load_task
    from training.grpo import validate_rl_tasks

    row = select_tasks("test")[0]
    with pytest.raises(DataError):
        validate_rl_tasks([(load_task(row.path), row.family, "train")], 2)
    row = select_tasks("dev")[0]
    spec = load_task(row.path)
    validate_rl_tasks([(spec, row.family, "train")], 2)
    with pytest.raises(DataError):
        validate_rl_tasks(
            [(spec.model_copy(update={"task_id": "renamed"}), row.family, "train")], 2
        )


def test_training_freezes_one_image_digest_for_all_candidates(monkeypatch):
    import training.grpo as module
    from evaluation.catalog import select_tasks
    from evaluation.task_loader import load_task

    tasks = [(load_task(row.path), row.family, "train") for row in select_tasks("dev")[:2]]
    calls = []
    digest = "sha256:" + "a" * 64
    monkeypatch.setattr(module.shutil, "which", lambda _: "/trusted/docker")

    def inspect(command, timeout):
        calls.append((command, timeout))
        return 0, digest + "\n"

    monkeypatch.setattr(module, "bounded_run", inspect)
    frozen, images = module.freeze_training_images(tasks)
    assert images == {tasks[0][0].image: digest}
    assert len(calls) == 1 and calls[0][1] == 10
    assert all(task.image == digest for task, _, _ in frozen)
    assert tasks[0][0].image != digest  # 原任务与评测版本不被训练改写。


@pytest.mark.parametrize("code,output", [(1, "daemon unavailable"), (0, "mutable-tag")])
def test_missing_training_image_digest_stops_before_model_loading(monkeypatch, code, output):
    import training.grpo as module
    from evaluation.catalog import select_tasks
    from evaluation.task_loader import load_task

    row = select_tasks("dev")[0]
    monkeypatch.setattr(module.shutil, "which", lambda _: "/trusted/docker")
    monkeypatch.setattr(module, "bounded_run", lambda *args: (code, output))
    with pytest.raises(DataError, match="摘要"):
        module.freeze_training_images([(load_task(row.path), row.family, "train")])
