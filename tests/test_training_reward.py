import pytest
from test_training_data import episode

from training.contracts import VisibleTestEvidence
from training.reward import RewardConfig, score_episode


def test_real_test_evidence_is_required_not_done_claim():
    e = episode()
    t = e.transitions[0].model_copy(update={"test_evidence": None})
    e = e.model_copy(update={"transitions": [t]})
    assert score_episode(e)["reward"] == 0


def test_passing_reward_not_farmed_by_repeating_tests():
    e = episode()
    base = score_episode(e)["reward"]
    repeated = e.transitions[0].model_copy(update={"duplicate_action": True})
    assert (
        score_episode(e.model_copy(update={"transitions": [e.transitions[0], repeated]}))["reward"]
        < base
    )


def test_regression_and_zero_tests_do_not_get_pass_reward():
    e = episode()
    for code, total in [(1, 2), (0, 0)]:
        t = e.transitions[0].model_copy(
            update={
                "test_evidence": VisibleTestEvidence(
                    exit_code=code, source_event_seq=4, total_tests=total
                )
            }
        )
        assert (
            score_episode(e.model_copy(update={"transitions": [t]}))["components"]["test_pass"] == 0
        )


def test_budget_invalid_and_missing_cost_are_explicit():
    e = episode()
    t = e.transitions[0].model_copy(update={"invalid_action": True})
    assert (
        score_episode(e.model_copy(update={"transitions": [t], "status": "budget_exhausted"}))[
            "reward"
        ]
        < 0
    )
    result = score_episode(e, RewardConfig(token_cost=0.01))
    assert result["reward"] is None and result["missing"] == ["total_tokens"]


@pytest.mark.parametrize("passed,total", [(1, 2), (None, 2), (0, 1), (None, None)])
def test_exit_zero_requires_complete_consistent_test_counts(passed, total):
    e = episode()
    t = e.transitions[0].model_copy(
        update={
            "test_evidence": VisibleTestEvidence(
                exit_code=0, source_event_seq=5, passed_tests=passed, total_tests=total
            )
        }
    )
    score = score_episode(e.model_copy(update={"transitions": [t]}))
    assert score["components"]["test_pass"] == 0
    assert score["components"]["completion"] == 0


def test_tests_before_the_last_edit_are_not_success_evidence():
    from training.contracts import Action

    e = episode()
    t = e.transitions[0].model_copy(
        update={
            "action": Action(
                tool="replace_source",
                args={"path": "app.py", "old": "0", "new": "1"},
                call_id="edit",
            ),
            "test_evidence": VisibleTestEvidence(
                exit_code=0, source_event_seq=3, passed_tests=2, total_tests=2
            ),
        }
    )
    assert score_episode(e.model_copy(update={"transitions": [t]}))["components"]["test_pass"] == 0
