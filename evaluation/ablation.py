"""预注册对照与消融矩阵；模块依赖的替代策略必须明确说明。"""

from evaluation.contracts import Variant


def comparison_variants() -> list[Variant]:
    return [
        Variant(
            name="A_react",
            strategy="react",
            overrides={"memory_enabled": False},
            rationale="ReAct（推理与行动）基线，无独立规划或反思。",
        ),
        Variant(
            name="B_plan_execute",
            strategy="plan_execute",
            overrides={"memory_enabled": False},
            rationale="显式规划后执行，步骤失败停止。",
        ),
        Variant(
            name="C_plan_reflection",
            strategy="plan_reflection",
            overrides={"memory_enabled": False},
            rationale="规划与固定失败后独立反思。",
        ),
        Variant(
            name="D_adaptive_replanning",
            strategy="adaptive_replanning",
            overrides={"memory_enabled": False},
            rationale="规划、反思及自适应动作规则。",
        ),
        Variant(
            name="E_context_optimized",
            strategy="adaptive_replanning",
            overrides={"memory_enabled": True, "memory_strategy": "relevance"},
            rationale="完整策略，相关性经验选择开启。",
        ),
    ]


def ablation_variants(include_full: bool = True) -> list[Variant]:
    variants = [
        Variant(
            name="without_planning",
            strategy="react",
            overrides={"memory_enabled": False},
            rationale="联合替代：无任务DAG（有向无环图）时步骤反思、重规划与步骤经验回写"
            "无适用状态，退回ReAct（推理与行动）基线；不能单独归因于规划模块。",
        ),
        Variant(
            name="without_reflection",
            strategy="adaptive_replanning",
            overrides={
                "memory_enabled": True,
                "memory_strategy": "relevance",
                "max_reflections": 0,
            },
            rationale="保留规划、规则恢复和上下文，关闭独立反思调用。",
        ),
        Variant(
            name="without_adaptive",
            strategy="plan_reflection",
            overrides={"memory_enabled": True, "memory_strategy": "relevance"},
            rationale="以固定失败后反思/重试替代自适应规则；不进行动态重规划。",
        ),
        Variant(
            name="without_local_classification",
            strategy="adaptive_replanning",
            overrides={
                "memory_enabled": True,
                "memory_strategy": "relevance",
                "local_failure_rules_enabled": False,
            },
            rationale="仅关闭局部语法/断言/逻辑类型的专属动作映射，"
            "环境、权限、预算、重复失败与依赖失效安全规则保留。",
        ),
        Variant(
            name="without_context",
            strategy="adaptive_replanning",
            overrides={"memory_enabled": False},
            rationale="保留完整纠错，关闭经验上下文检索选择。",
        ),
    ]
    return ([comparison_variants()[-1]] if include_full else []) + variants
