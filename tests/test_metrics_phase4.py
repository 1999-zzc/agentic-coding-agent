"""纯统计夹具，不冒充真实模型实验。"""

import math

import pytest

from evaluation.metrics import (
    compute_metrics,
    paired_analysis,
    percentile,
    summarize_by_variant,
    wilson_interval,
)


def row(key, **changes):
    return {
        "key": key,
        "task_id": key,
        "task_version": "1",
        "variant": "A_react",
        "strategy": "react",
        "benchmark": "local",
        "repeat": 0,
        "status": "failed",
        "resolved": False,
        "environment_valid": True,
        "elapsed_seconds": 1.0,
        **changes,
    }


def test_failures_timeouts_budget_and_environment_stay_in_denominator():
    rows = [
        row("ok", status="passed", resolved=True, elapsed_seconds=1),
        row("fail", elapsed_seconds=2),
        row("time", status="timeout", elapsed_seconds=4),
        row("budget", status="budget_exhausted", elapsed_seconds=6),
        row("env", status="error", environment_valid=False, elapsed_seconds=10),
    ]
    result = compute_metrics(rows)
    assert result["n"] == 5 and result["resolved_rate"] == 0.2
    assert result["budget_exhaustion_rate"] == 0.2
    assert result["p50_latency_seconds"] == 4
    assert result["p95_latency_seconds"] == pytest.approx(9.2)
    summary = summarize_by_variant(rows)[0]
    assert summary["valid"]["n"] == 4
    assert summary["valid"]["resolved_rate"] == 0.25


def test_missing_tokens_and_cost_are_not_imputed():
    result = compute_metrics(
        [
            row("a", resolved=True, input_tokens=2, total_tokens=5, cost_usd=1),
            row("b", input_tokens=None, total_tokens=None, cost_usd=None),
        ]
    )
    assert result["total_tokens_mean"] == 5
    assert result["total_tokens_total"] is None
    assert result["total_tokens_observed_total"] == 5
    assert result["total_tokens_coverage"] == 0.5
    assert result["cost_per_resolved_task"] is None
    assert result["output_tokens_mean"] is None


def test_cost_includes_failed_attempts_and_undefined_when_no_success():
    records = [row("a", resolved=True, cost_usd=1), row("b", cost_usd=2)]
    assert compute_metrics(records)["cost_per_resolved_task"] == 3
    records[0]["resolved"] = False
    assert compute_metrics(records)["cost_per_resolved_task"] is None


def test_micro_pass_rate_reports_partial_test_coverage():
    result = compute_metrics(
        [
            row("a", passed_tests=1, total_tests=2),
            row("b", passed_tests=3, total_tests=3),
            row("missing", passed_tests=None, total_tests=None),
        ]
    )
    assert result["pass_rate"] == 0.8
    assert result["test_counts_missing_n"] == 1
    assert result["test_counts_coverage"] == pytest.approx(2 / 3)


def test_zero_sample_is_missing_not_zero_rate():
    result = compute_metrics([])
    assert result["n"] == 0
    for name in (
        "resolved_rate",
        "pass_rate",
        "p50_latency_seconds",
        "cost_per_resolved_task",
        "total_tokens_total",
        "resolved_rate_ci95_wilson",
        "recovery_rate",
    ):
        assert result[name] is None


def test_recovery_has_prespecified_conditional_denominator_and_missing_outcomes():
    records = [
        row("a", recovery_eligible=True, recovered=True),
        row("b", recovery_eligible=True, recovered=False),
        row("c", recovery_eligible=False, recovered=False),
        row("d"),
    ]
    result = compute_metrics(records)
    assert result["recovery_rate"] == 0.5
    assert result["recovery_eligibility_unknown_n"] == 1
    records.append(row("unknown", recovery_eligible=True, recovered=None))
    result = compute_metrics(records)
    assert result["recovery_rate"] is None
    assert result["recovery_eligible_n"] == 3
    assert result["confirmed_recovery_rate_lower_bound"] == pytest.approx(1 / 3)


def test_quantiles_and_wilson_known_values():
    assert percentile([10, 0, 20, 30], 0.5) == 15
    assert percentile([3], 0.95) == 3
    assert percentile([], 0.5) is None
    low, high = wilson_interval(1, 1)
    assert low == pytest.approx(0.20654931437723745)
    assert high == pytest.approx(1)
    assert wilson_interval(0, 0) is None
    with pytest.raises(ValueError):
        percentile([1], 1.1)
    with pytest.raises(ValueError):
        wilson_interval(2, 1)


def test_variants_not_strategy_and_benchmarks_are_separate():
    records = [
        row("a", variant="D", strategy="adaptive_replanning"),
        row("b", variant="E", strategy="adaptive_replanning", resolved=True),
        row("c", variant="D", benchmark="swebench"),
    ]
    summaries = summarize_by_variant(records)
    assert len(summaries) == 3
    assert {s["variant"] for s in summaries} == {"D", "E"}


def paired_rows(repeats):
    records = []
    for task in ("a", "b"):
        for repeat in range(repeats):
            for variant in ("A", "B"):
                resolved = (task == "a") == (variant == "B")
                records.append(
                    row(
                        f"{task}-{repeat}-{variant}",
                        task_id=task,
                        repeat=repeat,
                        variant=variant,
                        resolved=resolved,
                    )
                )
    return records


def test_paired_bootstrap_clusters_by_task_not_individual_repeats():
    small = paired_analysis(paired_rows(3), bootstrap_samples=500, seed=7)[0]
    large = paired_analysis(paired_rows(30), bootstrap_samples=500, seed=7)[0]
    assert small["paired_tasks"] == 2
    assert small["paired_runs"] == 6
    assert small["resolved_rate_delta_task_mean"] == 0
    assert small["delta_ci95_task_cluster"] == [-1, 1]
    assert small["delta_ci95_task_cluster"] == large["delta_ci95_task_cluster"]
    assert small["significance_claim"] is None


def test_single_cluster_cannot_claim_stable_paired_interval():
    records = [
        row("a", variant="A", task_id="same"),
        row("b", variant="B", task_id="same", resolved=True),
    ]
    paired = paired_analysis(records)[0]
    assert paired["paired_tasks"] == 1
    assert paired["delta_ci95_task_cluster"] is None


def test_unpaired_runs_and_environment_failures_are_visible():
    records = [
        row("a", variant="A", task_id="shared", environment_valid=False),
        row("b", variant="B", task_id="shared", resolved=True),
        row("extra", variant="B"),
    ]
    pair = paired_analysis(records)[0]
    assert pair["paired_runs"] == 1 and pair["variant_unpaired_runs"] == 1
    assert pair["complete_valid_paired_runs"] == 0
    assert pair["resolved_rate_delta_task_mean"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"total_tokens": -1},
        {"model_calls": True},
        {"cost_usd": math.nan},
        {"elapsed_seconds": math.inf},
        {"passed_tests": 3, "total_tests": 1},
        {"resolved": "false"},
        {"total_tokens": 1.2},
    ],
)
def test_invalid_metrics_rejected(changes):
    with pytest.raises(ValueError):
        compute_metrics([row("a", **changes)])


def test_duplicate_observations_cannot_inflate_denominator():
    with pytest.raises(ValueError, match="key"):
        compute_metrics([row("duplicate"), row("duplicate")])
    with pytest.raises(ValueError, match="出现多次"):
        paired_analysis([row("a", task_id="shared"), row("b", task_id="shared")])


def test_paired_numeric_cost_and_token_differences_preserve_missing_coverage():
    records = [
        row("a0", task_id="a", variant="A", total_tokens=10, cost_usd=1, elapsed_seconds=2),
        row("b0", task_id="a", variant="B", total_tokens=15, cost_usd=2, elapsed_seconds=4),
        row("a1", task_id="b", variant="A", total_tokens=20, cost_usd=None),
        row("b1", task_id="b", variant="B", total_tokens=None, cost_usd=3),
    ]
    result = paired_analysis(records)[0]
    tokens = result["metric_deltas"]["total_tokens"]
    assert tokens["delta_task_mean"] == 5
    assert tokens["coverage"] == 0.5
    assert tokens["missing_paired_runs"] == 1
    assert tokens["delta_ci95_task_cluster"] is None
    assert result["metric_deltas"]["cost_usd"]["delta_task_mean"] == 1
    assert result["metric_deltas"]["elapsed_seconds"]["delta_task_mean"] == 1


def test_subgroups_use_metadata_and_keep_environment_failures():
    from evaluation.metrics import summarize_subgroups

    rows = [
        row("a", resolved=True, metadata={"difficulty": "hard", "category": "long_horizon"}),
        row(
            "b",
            environment_valid=False,
            metadata={"difficulty": "hard", "category": "long_horizon"},
        ),
        row("c"),
    ]
    groups = summarize_subgroups(rows)
    assert len(groups) == 2
    assert all(group["all"]["n"] == 2 and group["valid"]["n"] == 1 for group in groups)
    assert {group["dimension"] for group in groups} == {"difficulty", "category"}


def test_same_id_version_but_different_content_cannot_pair():
    rows = [
        row("a", variant="A", task_id="shared", metadata={"task_hash": "old"}),
        row("b", variant="B", task_id="shared", metadata={"task_hash": "new"}),
    ]
    with pytest.raises(ValueError, match="内容哈希不同"):
        paired_analysis(rows)
