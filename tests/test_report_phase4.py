"""输出夹具均明确标为工程测试，不是正式实验。"""

import csv
import json
import xml.etree.ElementTree as ET

from evaluation.contracts import EvaluationRecord
from evaluation.report import write_report


def record(**changes):
    return EvaluationRecord(
        key="a",
        task_id="toy",
        task_version="1",
        strategy="react",
        repeat=0,
        status="error",
        resolved=False,
        environment_valid=False,
        elapsed_seconds=1.5,
        variant="A_react",
        artifact_dir="fixture/a",
        **changes,
    )


def test_empty_report_has_no_fake_success_rate_or_chart(tmp_path):
    result = write_report([], tmp_path, {"result_kind": "dry_run"})
    assert result["record_count"] == 0
    assert result["charts"] == []
    assert not list((tmp_path / "charts").glob("*.svg"))
    text = (tmp_path / "report.md").read_text()
    assert "没有任务结果" in text
    assert "未执行模型任务" in text
    assert list(csv.DictReader((tmp_path / "metrics.csv").open())) == []


def test_environment_report_keeps_all_and_empty_valid_scope(tmp_path):
    result = write_report(
        [record(failure_type="environment_error", error_message="Docker unavailable")],
        tmp_path,
        {"result_kind": "environment_probe"},
    )
    rows = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert rows[0]["n"] == "1" and rows[0]["resolved_rate"] == "0.0"
    assert rows[1]["n"] == "0" and rows[1]["resolved_rate"] == ""
    assert rows[0]["total_tokens_mean"] == ""
    assert not (tmp_path / "charts/tokens.svg").exists()
    failures = json.loads((tmp_path / "failure_analysis.json").read_text())
    assert failures["groups"]["local/A_react"]["environment_error"] == 1
    assert len(failures["environment_faults"]) == 1
    assert "不代表模型修复效果" in (tmp_path / "report.md").read_text()
    for path in result["charts"]:
        ET.parse(path)


def test_known_metrics_are_plotted_and_fixture_label_is_preserved(tmp_path):
    result = write_report(
        [record(total_tokens=5, input_tokens=3, output_tokens=2, cost_usd=0.01)],
        tmp_path,
        {"result_kind": "engineering_fixture", "cost_estimate": 999},
    )
    text = (tmp_path / "report.md").read_text()
    assert "工程测试夹具" in text
    assert "不代表真实模型输出" in text
    assert (tmp_path / "charts/tokens.svg").exists()
    tokens = (tmp_path / "charts/tokens.svg").read_text()
    assert "5" in tokens and "工程测试夹具" in tokens
    rows = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert rows[0]["cost_per_resolved_task"] == ""
    assert rows[0]["cost_usd_total"] == "0.01"
    assert len(result["charts"]) == 4


def test_missing_usage_does_not_take_estimates_from_metadata(tmp_path):
    write_report(
        [record(metadata={"execution_kind": "agent_run"})],
        tmp_path,
        {"result_kind": "real_model", "estimated_tokens": 20000, "estimated_cost_usd": 1.0},
    )
    rows = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert rows[0]["total_tokens_total"] == ""
    assert rows[0]["cost_usd_total"] == ""


def test_regenerating_no_data_removes_stale_charts(tmp_path):
    write_report([record(total_tokens=10)], tmp_path, {"result_kind": "engineering_fixture"})
    assert list((tmp_path / "charts").glob("*.svg"))
    write_report([], tmp_path, {"result_kind": "dry_run"})
    assert list((tmp_path / "charts").glob("*.svg")) == []


def test_unspecified_origin_and_subsets_cannot_be_called_official_score(tmp_path):
    write_report([record(benchmark="swebench")], tmp_path)
    text = (tmp_path / "report.md").read_text()
    assert "结果来源未声明" in text
    assert "不能称为完整基准成绩" in text


def test_fixture_cannot_be_relabelled_as_real_model_result(tmp_path):
    import pytest

    with pytest.raises(ValueError, match="工程夹具"):
        write_report(
            [record(metadata={"execution_kind": "test_fixture"})],
            tmp_path,
            {"result_kind": "real_model"},
        )
    assert not (tmp_path / "report.md").exists()


def test_mixed_execution_provenance_is_rejected(tmp_path):
    import pytest

    a = record(metadata={"execution_kind": "test_fixture"})
    b = record(metadata={"execution_kind": "agent_run"}).model_copy(update={"key": "b"})
    with pytest.raises(ValueError, match="混入"):
        write_report([a, b], tmp_path, {"result_kind": "engineering_fixture"})


def test_record_fixture_origin_overrides_unspecified_header(tmp_path):
    write_report([record(metadata={"execution_kind": "test_fixture"})], tmp_path)
    assert "工程测试夹具" in (tmp_path / "report.md").read_text()


def test_latency_missing_not_a_zero_duration_observation(tmp_path):
    item = record().model_copy(update={"elapsed_seconds": None})
    write_report([item], tmp_path, {"result_kind": "environment_probe"})
    rows = list(csv.DictReader((tmp_path / "metrics.csv").open()))
    assert rows[0]["p50_latency_seconds"] == ""
    assert rows[0]["elapsed_seconds_missing_n"] == "1"
    assert not (tmp_path / "charts/latency.svg").exists()


def test_empty_report_still_emits_complete_csv_schema(tmp_path):
    write_report([], tmp_path, {"result_kind": "dry_run"})
    columns = next(csv.reader((tmp_path / "metrics.csv").open()))
    assert {
        "model_calls_mean",
        "input_tokens_mean",
        "output_tokens_mean",
        "reflection_count_mean",
        "replanning_count_mean",
        "cost_per_resolved_task",
        "resolved_rate_ci95_wilson_low",
    } <= set(columns)
    text = (tmp_path / "report.md").read_text()
    assert "没有真实模型配对证据" in text


def test_report_contains_real_metadata_groups_without_causal_claim(tmp_path):
    item = record(
        metadata={"difficulty": "hard", "category": "regression", "execution_kind": "test_fixture"}
    )
    result = write_report([item], tmp_path, {"result_kind": "engineering_fixture"})
    subgroups = json.loads((tmp_path / "subgroup_metrics.json").read_text())
    assert len(subgroups) == 2
    assert "hard" in (tmp_path / "report.md").read_text()
    assert "subgroup_metrics" in result
    assert "不能判断哪个模块提高成功率" in (tmp_path / "report.md").read_text()
