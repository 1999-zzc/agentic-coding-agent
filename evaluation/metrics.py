"""评测指标与配对统计：任务失败不从分母删除，缺失用量不补零。"""

from __future__ import annotations

import math
import random
import statistics
from collections import defaultdict
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import BaseModel

Record = dict[str, Any]
COUNT_FIELDS = (
    "model_calls",
    "tool_calls",
    "input_tokens",
    "output_tokens",
    "total_tokens",
    "reflection_count",
    "replanning_count",
)
METRIC_DEFINITIONS = {
    "resolved_rate": (
        "已确认resolved=True次数/全部已记录任务次数；失败、超时、预算耗尽和环境故障均保留。"
    ),
    "pass_rate": (
        "实际已返回且合法的passed_tests总和/对应total_tests总和；缺失不填零，单列测试用量覆盖率。"
    ),
    "call_token_means": (
        "只对真实已知字段计算均值，同时报告已知数、缺失数和覆盖率；完整总和只在无缺失时提供。"
    ),
    "latency": (
        "所有已知任务elapsed_seconds（包含失败和超时）的线性插值P50/P95；不是仅成功任务延迟。"
    ),
    "recovery_rate": (
        "recovery_eligible=True且recovered=True次数/预先指定恢复条件成立次数；"
        "任一成立样本结局缺失则主指标缺失。"
    ),
    "budget_exhaustion_rate": "status=budget_exhausted次数/全部已记录任务次数。",
    "cost_per_resolved_task": (
        "全部任务真实cost_usd总和/已解决次数；任一费用缺失或无成功时缺失，不只计算成功任务费用。"
    ),
    "valid_samples": (
        "预先定义environment_valid=True的样本；另同时提供全任务统计，不能按结果好坏过滤。"
    ),
    "wilson_ci": (
        "逐次成功率95% Wilson（威尔逊）区间是独立伯努利近似；同任务重复相关时不得当显著性证明。"
    ),
    "paired_ci": (
        "同benchmark/task_id/task_version/repeat配对；同一任务跨重复的差先平均，"
        "再按任务簇重采样，95%百分位区间。"
    ),
}


def as_records(records: Iterable[Mapping[str, Any] | BaseModel]) -> list[Record]:
    rows = [r.model_dump(mode="json") if isinstance(r, BaseModel) else dict(r) for r in records]
    seen = [str(row["key"]) for row in rows if row.get("key") is not None]
    if len(seen) != len(set(seen)):
        raise ValueError("存在重复结果key，不能重复计入任务分母")
    for row in rows:
        for name in ("resolved", "environment_valid", "recovery_eligible", "recovered"):
            value = row.get(name)
            if value is not None and not isinstance(value, bool):
                raise ValueError(f"{name}必须为布尔值或缺失")
        for name in (*COUNT_FIELDS, "passed_tests", "total_tests"):
            value = row.get(name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 0
            ):
                raise ValueError(f"{name}必须为非负整数或缺失")
        for name in ("elapsed_seconds", "cost_usd"):
            value = row.get(name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name}必须为有限非负数或缺失")
        passed, total = row.get("passed_tests"), row.get("total_tests")
        if passed is not None and total is not None and passed > total:
            raise ValueError("通过测试数不能大于测试总数")
    return rows


def percentile(values: Iterable[float], quantile: float) -> float | None:
    """排序后线性插值，与常用统计软件的(n-1)q口径一致。"""
    if not 0 <= quantile <= 1:
        raise ValueError("分位数必须位于0与1之间")
    ordered = sorted(values)
    if not ordered:
        return None
    index = (len(ordered) - 1) * quantile
    low = math.floor(index)
    high = math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def wilson_interval(
    successes: int, trials: int, z: float = 1.959963984540054
) -> list[float] | None:
    if trials < 0 or not 0 <= successes <= trials:
        raise ValueError("成功次数和样本数不合法")
    if not trials:
        return None
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return [max(0.0, center - half), min(1.0, center + half)]


def _numeric_summary(rows: list[Record], name: str) -> dict[str, Any]:
    values = [float(row[name]) for row in rows if row.get(name) is not None]
    count = len(values)
    return {
        f"{name}_mean": statistics.mean(values) if values else None,
        f"{name}_sd": statistics.stdev(values) if count > 1 else None,
        f"{name}_total": sum(values) if rows and count == len(rows) else None,
        f"{name}_observed_total": sum(values) if values else None,
        f"{name}_observed_n": count,
        f"{name}_missing_n": len(rows) - count,
        f"{name}_coverage": count / len(rows) if rows else None,
    }


def _bootstrap_mean(values: list[float], samples: int, seed: int) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    draws = [statistics.mean(rng.choices(values, k=len(values))) for _ in range(samples)]
    return [percentile(draws, 0.025), percentile(draws, 0.975)]  # type: ignore[list-item]


def compute_metrics(records: Iterable[Mapping[str, Any] | BaseModel]) -> dict[str, Any]:
    """返回一个同质结果组的统计；跨benchmark或算法分组由summarize_by_variant负责。"""
    rows = as_records(records)
    n = len(rows)
    resolved = sum(row.get("resolved") is True for row in rows)
    tests = [
        row
        for row in rows
        if row.get("passed_tests") is not None and row.get("total_tests") is not None
    ]
    passed_tests = sum(row["passed_tests"] for row in tests)
    total_tests = sum(row["total_tests"] for row in tests)
    eligible = [row for row in rows if row.get("recovery_eligible") is True]
    recovered = sum(row.get("recovered") is True for row in eligible)
    missing_recovered = sum(row.get("recovered") is None for row in eligible)
    delays = [
        float(row["elapsed_seconds"]) for row in rows if row.get("elapsed_seconds") is not None
    ]
    budget_n = sum(row.get("status") == "budget_exhausted" for row in rows)
    result: dict[str, Any] = {
        "n": n,
        "resolved": resolved,
        "resolved_rate": resolved / n if n else None,
        "resolved_rate_ci95_wilson": wilson_interval(resolved, n),
        "resolution_unknown_n": sum(row.get("resolved") is None for row in rows),
        "pass_rate": passed_tests / total_tests if total_tests else None,
        "passed_tests_observed": passed_tests if tests else None,
        "total_tests_observed": total_tests if tests else None,
        "test_counts_observed_n": len(tests),
        "test_counts_missing_n": n - len(tests),
        "test_counts_coverage": len(tests) / n if n else None,
        "p50_latency_seconds": percentile(delays, 0.5),
        "p95_latency_seconds": percentile(delays, 0.95),
        "recovery_eligible_n": len(eligible),
        "recovered_n": recovered,
        "recovery_outcome_missing_n": missing_recovered,
        "recovery_eligibility_unknown_n": sum(row.get("recovery_eligible") is None for row in rows),
        "recovery_rate": recovered / len(eligible) if eligible and not missing_recovered else None,
        "confirmed_recovery_rate_lower_bound": recovered / len(eligible) if eligible else None,
        "budget_exhausted_n": budget_n,
        "budget_exhaustion_rate": budget_n / n if n else None,
        "environment_invalid_n": sum(row.get("environment_valid") is False for row in rows),
        "environment_validity_unknown_n": sum(row.get("environment_valid") is None for row in rows),
    }
    for name in (*COUNT_FIELDS, "elapsed_seconds", "cost_usd"):
        result.update(_numeric_summary(rows, name))
    cost = result["cost_usd_total"]
    result["cost_per_resolved_task"] = cost / resolved if cost is not None and resolved else None
    repeats: dict[Any, list[Record]] = defaultdict(list)
    tasks: dict[tuple[str, str, str], list[Record]] = defaultdict(list)
    for row in rows:
        repeats[row.get("repeat", 0)].append(row)
        tasks[
            (
                str(row.get("benchmark", "local")),
                str(row.get("task_id")),
                str(row.get("task_version", "")),
            )
        ].append(row)
    repeat_rates = [
        sum(r.get("resolved") is True for r in group) / len(group) for group in repeats.values()
    ]
    task_rates = [
        sum(r.get("resolved") is True for r in group) / len(group) for group in tasks.values()
    ]
    result.update(
        {
            "repeat_count": len(repeats),
            "distinct_task_count": len(tasks),
            "repeat_resolved_rate_mean": statistics.mean(repeat_rates) if repeat_rates else None,
            "repeat_resolved_rate_sd": statistics.stdev(repeat_rates)
            if len(repeat_rates) > 1
            else None,
            "task_mean_resolved_rate": statistics.mean(task_rates) if task_rates else None,
            "task_mean_resolved_ci95_cluster": _bootstrap_mean(task_rates, 1000, 0),
        }
    )
    return result


def variant_name(row: Mapping[str, Any]) -> str:
    return str(row.get("variant") or row.get("strategy") or "unknown")


def summarize_by_variant(records: Iterable[Mapping[str, Any] | BaseModel]) -> list[Record]:
    grouped: dict[tuple[str, str], list[Record]] = defaultdict(list)
    for row in as_records(records):
        grouped[(str(row.get("benchmark", "local")), variant_name(row))].append(row)
    return [
        {
            "benchmark": benchmark,
            "variant": variant,
            "all": compute_metrics(rows),
            "valid": compute_metrics([row for row in rows if row.get("environment_valid") is True]),
        }
        for (benchmark, variant), rows in sorted(grouped.items())
    ]


def summarize_subgroups(records: Iterable[Mapping[str, Any] | BaseModel]) -> list[Record]:
    """只使用任务清单已有难度/类型，不依据修复结果重新划分难度。"""
    groups: dict[tuple[str, str, str, str], list[Record]] = defaultdict(list)
    for row in as_records(records):
        metadata = row.get("metadata") or {}
        for dimension in ("difficulty", "category"):
            value = metadata.get(dimension)
            if value is not None:
                groups[
                    (str(row.get("benchmark", "local")), variant_name(row), dimension, str(value))
                ].append(row)
    return [
        {
            "benchmark": benchmark,
            "variant": variant,
            "dimension": dimension,
            "value": value,
            "all": compute_metrics(rows),
            "valid": compute_metrics([row for row in rows if row.get("environment_valid") is True]),
        }
        for (benchmark, variant, dimension, value), rows in sorted(groups.items())
    ]


def _numeric_pair_differences(
    baseline: dict[tuple[str, str, Any], Record],
    variant: dict[tuple[str, str, Any], Record],
    keys: list[tuple[str, str, Any]],
    field: str,
    samples: int,
    seed: int,
) -> Record:
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    observed = 0
    for key in keys:
        a, b = baseline[key].get(field), variant[key].get(field)
        if a is not None and b is not None:
            grouped[key[:2]].append(float(b) - float(a))
            observed += 1
    differences = [statistics.mean(values) for values in grouped.values()]
    return {
        "observed_paired_runs": observed,
        "missing_paired_runs": len(keys) - observed,
        "paired_task_count": len(differences),
        "coverage": observed / len(keys) if keys else None,
        "delta_task_mean": statistics.mean(differences) if differences else None,
        "delta_ci95_task_cluster": _bootstrap_mean(differences, samples, seed),
        "coverage_rule": "仅对两侧实际数值均已知的配对计算；缺失不填零",
    }


def paired_analysis(
    records: Iterable[Mapping[str, Any] | BaseModel],
    baseline_variant: str | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 0,
) -> list[Record]:
    """完全匹配任务和重复编号后比较，按任务簇重采样，不把重复当独立任务。"""
    if bootstrap_samples < 100:
        raise ValueError("重采样次数至少100")
    rows = as_records(records)
    benchmarks = sorted({str(row.get("benchmark", "local")) for row in rows})
    output = []
    for benchmark in benchmarks:
        group = [row for row in rows if str(row.get("benchmark", "local")) == benchmark]
        variants = sorted({variant_name(row) for row in group})
        baseline = baseline_variant or (variants[0] if variants else "")
        if baseline not in variants:
            continue
        index: dict[str, dict[tuple[str, str, Any], Record]] = defaultdict(dict)
        for row in group:
            key = (str(row.get("task_id")), str(row.get("task_version", "")), row.get("repeat", 0))
            variant = variant_name(row)
            if key in index[variant]:
                raise ValueError("相同benchmark/variant/task/version/repeat出现多次结果")
            index[variant][key] = row
        for variant in variants:
            if variant == baseline:
                continue
            keys = sorted(set(index[baseline]) & set(index[variant]), key=str)
            task_differences: dict[tuple[str, str], list[float]] = defaultdict(list)
            for key in keys:
                a, b = index[baseline][key], index[variant][key]
                a_hash = (a.get("metadata") or {}).get("task_hash")
                b_hash = (b.get("metadata") or {}).get("task_hash")
                if a_hash is not None and b_hash is not None and a_hash != b_hash:
                    raise ValueError("相同任务标识的内容哈希不同，不能进行控制变量配对")
                task_differences[key[:2]].append(
                    float(b.get("resolved") is True) - float(a.get("resolved") is True)
                )
            differences = [statistics.mean(d) for d in task_differences.values()]
            valid_keys = [
                k
                for k in keys
                if index[baseline][k].get("environment_valid") is True
                and index[variant][k].get("environment_valid") is True
            ]
            valid_tasks: dict[tuple[str, str], list[float]] = defaultdict(list)
            for key in valid_keys:
                valid_tasks[key[:2]].append(
                    float(index[variant][key].get("resolved") is True)
                    - float(index[baseline][key].get("resolved") is True)
                )
            valid_differences = [statistics.mean(values) for values in valid_tasks.values()]
            metric_deltas = {
                field: _numeric_pair_differences(
                    index[baseline], index[variant], keys, field, bootstrap_samples, seed
                )
                for field in (*COUNT_FIELDS, "elapsed_seconds", "cost_usd")
            }
            output.append(
                {
                    "benchmark": benchmark,
                    "baseline": baseline,
                    "variant": variant,
                    "paired_runs": len(keys),
                    "paired_tasks": len(differences),
                    "complete_valid_paired_runs": len(valid_keys),
                    "valid_paired_tasks": len(valid_differences),
                    "valid_resolved_rate_delta_task_mean": statistics.mean(valid_differences)
                    if valid_differences
                    else None,
                    "valid_delta_ci95_task_cluster": _bootstrap_mean(
                        valid_differences, bootstrap_samples, seed
                    ),
                    "metric_deltas": metric_deltas,
                    "baseline_unpaired_runs": len(index[baseline]) - len(keys),
                    "variant_unpaired_runs": len(index[variant]) - len(keys),
                    "resolved_rate_delta_task_mean": statistics.mean(differences)
                    if differences
                    else None,
                    "delta_ci95_task_cluster": _bootstrap_mean(
                        differences, bootstrap_samples, seed
                    ),
                    "ci_method": "task-cluster percentile bootstrap; all outcomes retained",
                    "significance_claim": None,
                }
            )
    return output
