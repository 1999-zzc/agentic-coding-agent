"""从已持久化的真实记录导出报告；来源标签不明时禁止宣称正式模型成绩。"""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from html import escape
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from evaluation.metrics import (
    METRIC_DEFINITIONS,
    as_records,
    compute_metrics,
    paired_analysis,
    summarize_by_variant,
    summarize_subgroups,
    variant_name,
)

ORIGIN_LABELS = {
    "real_model": "实际模型运行记录；样本与基准范围以本报告元数据为准",
    "environment_probe": "环境调试记录；不代表模型修复效果或算法成绩",
    "dry_run": "预检模式；未执行模型任务，不构成正式实验结果",
    "engineering_fixture": "工程测试夹具；不代表真实模型输出、修复率或官方基准成绩",
}


def _cell(value: Any) -> str:
    if value is None:
        return "缺失"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _flatten(values: Mapping[str, Any]) -> dict[str, Any]:
    flat = {}
    for name, value in values.items():
        if "ci95" in name and (value is None or isinstance(value, list)):
            flat[name + "_low"], flat[name + "_high"] = value if value is not None else [None, None]
        elif not isinstance(value, (dict, list)):
            flat[name] = value
    return flat


def _svg_bars(
    path: Path,
    title: str,
    values: list[tuple[str, float]],
    source: str,
    *,
    upper: float | None = None,
) -> None:
    """简单工程图表，不从缺失值制造零柱；XML文本全部转义。"""
    width = 920
    height = 140 + len(values) * 40
    maximum = upper if upper is not None else max((value for _, value in values), default=0)
    maximum = maximum if maximum > 0 else 1.0
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" role="img">',
        f"<title>{escape(title)}</title>",
        '<rect width="100%" height="100%" fill="white"/>',
        '<g font-family="sans-serif" font-size="13" fill="#172b4d">',
        f'<text x="20" y="28" font-size="19">{escape(title)}</text>',
        f'<text x="20" y="52">{escape(source)}</text>',
        '<text x="20" y="73" font-size="11">仅显示观测值；未返回的指标不绘制为零。</text>',
    ]
    for index, (label, value) in enumerate(values):
        y = 100 + index * 40
        length = 475 * min(value / maximum, 1)
        parts.extend(
            [
                f'<text x="20" y="{y + 16}">{escape(label)}</text>',
                f'<rect x="350" y="{y}" width="{length:.4f}" height="23" fill="#2563eb"/>',
                f'<text x="{max(356, 356 + length):.4f}" y="{y + 16}">{value:.6g}</text>',
            ]
        )
    parts.append("</g></svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def _failure_analysis(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row.get("resolved") is True:
            continue
        label = str(
            row.get("failure_type") or row.get("error_type") or row.get("status") or "unknown"
        )
        key = f"{row.get('benchmark', 'local')}/{variant_name(row)}"
        groups[key][label] += 1
    return {
        "failure_denominator": "全部未确认解决的任务记录，环境故障也保留；缺失原因单列unknown",
        "groups": {key: dict(sorted(values.items())) for key, values in sorted(groups.items())},
        "environment_faults": [
            {
                key: row.get(key)
                for key in ("key", "task_id", "variant", "status", "error_type", "error_message")
            }
            for row in rows
            if row.get("environment_valid") is False
        ],
    }


def write_report(
    records: Iterable[Mapping[str, Any] | BaseModel],
    output: Path,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """报告不执行任务，不修改结果；调用方负责results.jsonl和配置的原始持久化。"""
    rows = as_records(records)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    details = dict(metadata or {})
    kind = str(details.get("result_kind", "unspecified"))
    execution_kinds = {str(row.get("metadata", {}).get("execution_kind")) for row in rows}
    if "test_fixture" in execution_kinds:
        if kind == "real_model" or execution_kinds - {"test_fixture"}:
            raise ValueError("工程夹具不能混入或标记为正式模型结果")
        kind = "engineering_fixture"
    if kind == "real_model" and rows and execution_kinds != {"agent_run"}:
        raise ValueError("正式模型报告要求全部记录有agent_run执行来源")
    origin = ORIGIN_LABELS.get(kind, "结果来源未声明：不能视作正式模型实验或官方成绩")
    summaries = summarize_by_variant(rows)
    pairs = paired_analysis(rows, details.get("baseline_variant"))
    subgroups = summarize_subgroups(rows)
    (output / "subgroup_metrics.json").write_text(
        json.dumps(subgroups, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    failures = _failure_analysis(rows)
    (output / "failure_analysis.json").write_text(
        json.dumps(failures, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "paired_analysis.json").write_text(
        json.dumps(pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "metrics.json").write_text(
        json.dumps(summaries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    flat_rows = [
        {
            "benchmark": summary["benchmark"],
            "variant": summary["variant"],
            "scope": scope,
            **_flatten(summary[scope]),
        }
        for summary in summaries
        for scope in ("all", "valid")
    ]
    columns = ["benchmark", "variant", "scope"]
    columns += (
        sorted(set().union(*(set(row) for row in flat_rows)) - set(columns))
        if flat_rows
        else sorted(_flatten(compute_metrics([])))
    )
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(flat_rows)
    chart_dir = output / "charts"
    chart_dir.mkdir(exist_ok=True)
    chart_definitions = [
        ("resolved_rate", "任务解决率（全部任务）", "resolved_rate", 1.0),
        ("tokens", "实际已知总词元均值（见覆盖率）", "total_tokens_mean", None),
        ("latency", "任务延迟P95（秒，包含失败）", "p95_latency_seconds", None),
    ]
    charts = []
    for name, title, field, upper in chart_definitions:
        points = [
            (f"{s['benchmark']}/{s['variant']}", float(s["all"][field]))
            for s in summaries
            if s["all"].get(field) is not None
        ]
        path = chart_dir / (name + ".svg")
        if points:
            _svg_bars(path, title, points, origin, upper=upper)
            charts.append(str(path.relative_to(output)))
        elif path.exists():
            path.unlink()  # 重新生成报告时不能残留上一次不再有效的图。
    distribution: Counter[str] = Counter()
    for group in failures["groups"].values():
        distribution.update(group)
    path = chart_dir / "failure_types.svg"
    if distribution:
        _svg_bars(
            path,
            "失败类型分布（实际记录次数）",
            [(key, float(value)) for key, value in sorted(distribution.items())],
            origin,
        )
        charts.append(str(path.relative_to(output)))
    elif path.exists():
        path.unlink()
    lines = [
        "# 评测实验报告",
        "",
        origin,
        "",
        f"已记录执行次数：{len(rows)}。尚未执行或中断后未落盘的计划任务不在观测统计中，"
        "应与experiment_config.json（实验配置）的计划数量对照。",
        "",
        "全任务统计包含失败、超时、预算耗尽和环境故障；有效样本只按预先定义的"
        "environment_valid=True（环境可用）规则筛选，同时报告两套分母。",
        "",
    ]
    if not rows:
        lines.extend(["**没有任务结果；成功率、用量、费用、置信区间均缺失。未绘制虚构数据。**", ""])
    elif kind != "real_model":
        lines.extend(
            ["本报告不能用于宣称算法成功率提升、显著性或SWE-bench（软件修复基准）成绩。", ""]
        )
    lines.extend(
        [
            "## 指标汇总",
            "",
            "|基准/变体|范围|次数|解决率|测试通过率|总词元均值|P95秒|恢复率|每成功任务美元|",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for summary in summaries:
        for scope, label in (("all", "全任务"), ("valid", "有效环境")):
            metric = summary[scope]
            values = [
                f"{summary['benchmark']}/{summary['variant']}",
                label,
                metric["n"],
                metric["resolved_rate"],
                metric["pass_rate"],
                metric["total_tokens_mean"],
                metric["p95_latency_seconds"],
                metric["recovery_rate"],
                metric["cost_per_resolved_task"],
            ]
            lines.append("|" + "|".join(_cell(value) for value in values) + "|")
    lines.extend(
        [
            "",
            "调用、输入/输出词元、反思、重规划、时间与费用的均值、波动、总和及缺失覆盖率见"
            "metrics.csv（汇总指标）。均值只对已知值计算，完整总和有缺失即为空。"
            "不能将缺失费用下的已知费用小计当作完整成本。",
            "",
            "## 配对与不确定性",
            "",
            "同基准、任务、版本与重复编号配对后，先对每个任务的重复差取均值，再按任务簇重采样。"
            "不把同一任务的多次重复当作独立任务；少于两个任务簇时不输出配对区间。"
            "逐次Wilson（威尔逊）区间仅为独立伯努利近似，不能忽略重复相关性。",
            "",
            "|基准|对照|变体|配对任务数|配对次数|任务均值差|95%任务簇区间|",
            "|---|---|---|---:|---:|---:|---|",
        ]
    )
    for pair in pairs:
        values = [
            pair["benchmark"],
            pair["baseline"],
            pair["variant"],
            pair["paired_tasks"],
            pair["paired_runs"],
            pair["resolved_rate_delta_task_mean"],
            pair["delta_ci95_task_cluster"],
        ]
        lines.append("|" + "|".join(_cell(value) for value in values) + "|")
    lines.extend(
        [
            "",
            "已知词元、时间、调用和费用的任务级配对差，以及有效环境配对统计见"
            "paired_analysis.json（配对分析）；每项单列完整配对覆盖率，缺失费用不推算。",
            "",
            "## 难度与类型分层",
            "",
            "仅使用评测前任务清单已有difficulty（难度）与category（类型），不按结果重新划分。",
            "",
            "|基准/变体|维度|任务组|范围|次数|解决率|总词元均值|",
            "|---|---|---|---|---:|---:|---:|",
        ]
    )
    for subgroup in subgroups:
        for scope, label in (("all", "全任务"), ("valid", "有效环境")):
            values = [
                f"{subgroup['benchmark']}/{subgroup['variant']}",
                subgroup["dimension"],
                subgroup["value"],
                label,
                subgroup[scope]["n"],
                subgroup[scope]["resolved_rate"],
                subgroup[scope]["total_tokens_mean"],
            ]
            lines.append("|" + "|".join(_cell(value) for value in values) + "|")
    if not subgroups:
        lines.append("缺少预定义难度/类型元数据；不能判断复杂任务的模块收益。")
    if not rows or kind != "real_model":
        lines.append("没有真实模型配对证据；不能判断哪个模块提高成功率、增加词元或造成预算浪费。")
    lines.extend(
        [
            "",
            "置信区间描述该固定任务样本上的不确定性，不保证推广到其他仓库、模型或完整基准。"
            "多次消融比较未做多重比较校正，不自动给出显著性结论。",
            "",
            "## 分母与缺失值定义",
            "",
        ]
    )
    lines.extend(f"- `{name}`：{definition}" for name, definition in METRIC_DEFINITIONS.items())
    lines.extend(
        [
            "",
            "## 失败分析与图表",
            "",
            "逐组失败分布和环境故障详见failure_analysis.json（失败归因）；"
            "没有证据的原因标记unknown（未知），不推断代码根因。",
            "",
        ]
    )
    lines.extend(f"![实际结果图]({chart})" for chart in charts)
    if not charts:
        lines.append("没有足够观测数据生成图表。")
    lines.extend(
        [
            "",
            "## 结论边界",
            "",
            "本地自建任务与官方SWE-bench分开汇总。即使是官方裁判通过的固定子集，也不能称为完整基准成绩。"
            "模块效果、复杂任务收益、过度规划和预算浪费需要真实配对结果与轨迹证据，"
            "不能从工程夹具或环境失败推导。",
            "",
            "实验元数据：",
            "",
            "```json",
            json.dumps(details, ensure_ascii=False, indent=2),
            "```",
            "",
        ]
    )
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return {
        "metrics": str(output / "metrics.csv"),
        "failure_analysis": str(output / "failure_analysis.json"),
        "paired_analysis": str(output / "paired_analysis.json"),
        "subgroup_metrics": str(output / "subgroup_metrics.json"),
        "report": str(output / "report.md"),
        "charts": [str(output / chart) for chart in charts],
        "record_count": len(rows),
    }
