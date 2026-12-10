"""奖励只来自控制器可见测试；不根据模型完成声明奖励，不累计刷通过次数。"""

from typing import Any

from pydantic import Field

from training.contracts import Episode, Strict


class RewardConfig(Strict):
    test_pass: float = Field(default=1, ge=0, allow_inf_nan=False)
    completion: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    legal_action: float = Field(default=0, ge=0, le=0.01, allow_inf_nan=False)
    invalid_action_penalty: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    duplicate_penalty: float = Field(default=0.1, ge=0, allow_inf_nan=False)
    budget_penalty: float = Field(default=0.2, ge=0, allow_inf_nan=False)
    token_cost: float = Field(default=0, ge=0, allow_inf_nan=False)


def confirmed_visible_pass(episode: Episode) -> bool:
    """正奖励要求完整一致的测试计数与合法动作，退出码本身不足以确认通过。"""
    steps = episode.transitions
    latest = steps[-1].test_evidence if steps else None
    return (
        latest is not None
        and latest.exit_code == 0
        and latest.total_tests is not None
        and latest.total_tests > 0
        and latest.passed_tests == latest.total_tests
        and all(not t.invalid_action and t.action.valid() for t in steps)
        and all(
            t.action.tool != "replace_source"
            or latest.source_event_seq > t.tool_result.controller_event_seq
            for t in steps
        )
    )


def score_episode(episode: Episode, config: RewardConfig | None = None) -> dict[str, Any]:
    cfg = config or RewardConfig()
    steps = episode.transitions
    latest = steps[-1].test_evidence if steps else None
    # 非空测试计数用于防止收集不到测试或直接退出0被误算；同进程伪造仍是明确局限。
    passed = confirmed_visible_pass(episode)
    components = {
        "test_pass": cfg.test_pass if passed else 0.0,
        "completion": cfg.completion if passed and episode.status == "passed" else 0.0,
        "legal": cfg.legal_action
        * sum(not t.invalid_action and not t.duplicate_action for t in steps),
        "invalid": -cfg.invalid_action_penalty * sum(t.invalid_action for t in steps),
        "duplicate": -cfg.duplicate_penalty * sum(t.duplicate_action for t in steps),
        "budget": -cfg.budget_penalty if episode.status == "budget_exhausted" else 0.0,
    }
    missing = []
    if cfg.token_cost:
        if not steps or steps[-1].total_tokens is None:
            missing.append("total_tokens")
        else:
            components["tokens"] = -cfg.token_cost * steps[-1].total_tokens
    return {
        "reward": None if missing else sum(components.values()),
        "components": components,
        "missing": missing,
        "evidence_seq": latest.source_event_seq if latest else None,
        "scope": "visible_controller_tests_only",
        "not_hidden_oracle_reward": True,
    }
