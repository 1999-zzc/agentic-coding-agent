"""只验证预注册矩阵与控制变量，不验证模块性能。"""

import pytest
from pydantic import ValidationError

from configs.settings import Settings
from evaluation.ablation import ablation_variants, comparison_variants
from evaluation.contracts import Variant


def test_five_main_variants_and_independent_context():
    variants = comparison_variants()
    assert len(variants) == 5
    assert len({v.name for v in variants}) == 5
    assert [v.strategy for v in variants] == [
        "react",
        "plan_execute",
        "plan_reflection",
        "adaptive_replanning",
        "adaptive_replanning",
    ]
    assert variants[-2].overrides["memory_enabled"] is False
    assert variants[-1].overrides == {"memory_enabled": True, "memory_strategy": "relevance"}


def test_ablation_dependencies_have_explicit_alternatives():
    by_name = {variant.name: variant for variant in ablation_variants(False)}
    assert len(by_name) == 5
    assert by_name["without_planning"].strategy == "react"
    assert "联合替代" in by_name["without_planning"].rationale
    assert by_name["without_reflection"].overrides["max_reflections"] == 0
    assert by_name["without_adaptive"].strategy == "plan_reflection"
    assert by_name["without_local_classification"].overrides["local_failure_rules_enabled"] is False
    assert by_name["without_context"].overrides["memory_enabled"] is False


def test_variant_settings_preserve_all_shared_experiment_limits():
    base = Settings(model="test", max_model_calls=10, max_tool_calls=20, max_total_tokens=5000)
    for variant in comparison_variants():
        settings = variant.settings(base)
        for name in (
            "model",
            "max_model_calls",
            "max_tool_calls",
            "max_total_tokens",
            "total_timeout_seconds",
            "image",
            "cpus",
            "memory_mb",
            "pids_limit",
        ):
            assert getattr(settings, name) == getattr(base, name)


def test_variant_cannot_smuggle_budget_or_model_changes():
    for override in ({"max_model_calls": 200}, {"model": "different"}, {"image": "other"}):
        with pytest.raises(ValidationError):
            Variant(name="invalid", strategy="react", overrides=override)
