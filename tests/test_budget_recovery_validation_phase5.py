"""损坏检查点不能重置或释放已使用预算。"""

import pytest

from configs.settings import Settings
from harness.budget import DurableBudget
from harness.checkpoint import DurableSaver


@pytest.mark.parametrize(
    "key,value",
    [
        ("model_calls", -1),
        ("tool_calls", False),
        ("known_total_tokens", "unknown"),
        ("_missing_input", 0),
        ("model_calls", 1000),
        ("_reason", {}),
    ],
)
def test_corrupted_counters_fail_closed(tmp_path, key, value):
    store = DurableSaver(tmp_path / "check.sqlite")
    try:
        DurableBudget(Settings(model="test"), store).persist()
        state = store.read("budget")
        state["counters"][key] = value
        store.write("budget", state)
        with pytest.raises(ValueError, match="损坏"):
            DurableBudget(Settings(model="test"), store)
    finally:
        store.close()
