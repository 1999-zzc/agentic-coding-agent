import json
from unittest.mock import patch

import pytest
from test_training_sft import row

from training.contracts import DataError
from training.evaluate import compare, metrics
from training.inference import validate_artifact
from training.sft import SFTConfig


def test_invalid_predictions_stay_in_denominator_and_cost_missing():
    rows = [row(split="test"), row(split="test", task_id="other")]
    pred = [
        {
            "task_id": "t",
            "action": json.loads(rows[0].completion),
            "valid_format": True,
            "error_type": None,
            "input_tokens": 2,
            "output_tokens": 3,
        },
        {
            "task_id": "other",
            "action": None,
            "valid_format": False,
            "error_type": "timeout",
            "input_tokens": None,
            "output_tokens": None,
        },
    ]
    result = metrics(rows, pred)
    assert result["format_valid_rate"] == result["tool_action_exact_match_rate"] == 0.5
    assert result["task_success_rate"] is None and result["input_tokens"]["total"] is None
    with pytest.raises(DataError):
        metrics(rows, pred, {"t": True})


def test_untrained_artifact_not_compared_and_test_families_cannot_be_train(tmp_path):
    (tmp_path / "training_manifest.json").write_text(
        json.dumps({"status": "not_run", "kind": "sft", "global_step": 0})
    )
    with pytest.raises(DataError):
        validate_artifact(tmp_path, SFTConfig(), kind="sft")
    with pytest.raises(DataError):
        compare(SFTConfig(), [row()], tmp_path / "out")


def test_compare_pipeline_uses_fixed_test_and_labels_only_fixture_metrics(tmp_path):
    class Policy:
        def __init__(self, *a, **k):
            pass

        def predict(self, r):
            return {
                "task_id": r.task_id,
                "action": json.loads(r.completion),
                "valid_format": True,
                "error_type": None,
                "input_tokens": 5,
                "output_tokens": 3,
            }

    with patch("training.evaluate.LocalPolicy", Policy):
        report = compare(SFTConfig(), [row(split="test")], tmp_path / "report")
    assert report["models"]["base"]["task_success_rate"] is None
    assert report["full_coding_agent_success_not_measured"]
