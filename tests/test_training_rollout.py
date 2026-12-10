import json

import pytest

from algorithms.contracts import TaskSpec
from configs.settings import Settings
from training.rollout import run_candidate


class Box:
    created = 0

    def __init__(self, *a, **k):
        Box.created += 1
        self.values = None
        self.calls = 0

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return None

    def install_task(self, t):
        self.values = dict(t.sources)

    def run_visible_tests(self):
        return {
            "exit_code": 0 if self.values["app.py"] == "fixed" else 1,
            "output": "1 passed" if self.values["app.py"] == "fixed" else "1 failed",
        }

    def operation(self, op, **args):
        assert op == "replace"
        self.values[args["path"]] = self.values[args["path"]].replace(args["old"], args["new"])
        return {"replaced": True}

    def export_sources(self):
        return dict(self.values)


def task():
    return TaskSpec(
        task_id="fixture",
        issue="fix",
        sources={"app.py": "bug"},
        visible_tests={"test_v.py": "# never run"},
        final_tests={"test_h.py": "# SECRET_HIDDEN never run"},
    )


def test_candidates_have_fresh_workspaces_and_test_rewards():
    action = json.dumps(
        {"tool": "replace_source", "args": {"path": "app.py", "old": "bug", "new": "fixed"}}
    )
    before = Box.created
    results = [
        run_candidate(task(), Settings(model="fixture"), action, factory=Box) for _ in range(2)
    ]
    assert Box.created - before == 2
    assert all(
        r["reward"] > 0
        and r["resolved"] is None
        and r["environment_origin"] == "engineering_fixture"
        for r in results
    )
    assert all(r["candidate_patch_sources"] == {"app.py": "fixed"} for r in results)


@pytest.mark.parametrize(
    "text",
    [
        "done",
        '{"tool":"execute","args":{}}',
        "<think>private</think>{}",
        '{"tool":"read_source","args":{"path":"../secret.py"}}',
    ],
)
def test_invalid_decisions_never_execute(text):
    before = Box.created
    result = run_candidate(task(), Settings(model="fixture"), text, factory=Box)
    assert result["reward"] < 0 and result["status"] == "invalid_action" and Box.created == before


def test_environment_failure_has_missing_reward_not_fake_zero():
    class Failed(Box):
        def __enter__(self):
            raise RuntimeError("environment fixture")

    result = run_candidate(
        task(), Settings(model="fixture"), '{"tool":"run_tests","args":{}}', factory=Failed
    )
    assert result["status"] == "environment_error" and result["reward"] is None


@pytest.mark.docker
@pytest.mark.skipif(
    __import__("os").getenv("RUN_DOCKER_TESTS") != "1", reason="训练环境奖励只允许真实Docker验收"
)
def test_real_training_candidate_uses_visible_tests_only():
    from pathlib import Path

    from evaluation.task_loader import load_task

    t = load_task(Path("evaluation/dev_tasks/inclusive_sum"))
    text = json.dumps(
        {
            "tool": "replace_source",
            "args": {"path": "calculator.py", "old": "range(1, n)", "new": "range(1, n + 1)"},
        }
    )
    result = run_candidate(t, Settings(model="no-model"), text)
    assert result["status"] == "passed" and result["reward"] > 0 and result["resolved"] is None
