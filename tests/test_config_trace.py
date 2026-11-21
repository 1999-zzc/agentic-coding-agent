import json
from pathlib import Path
from uuid import uuid4

import pytest
from pydantic import ValidationError

from configs.settings import Settings
from memory.trajectory import Trajectory


@pytest.mark.parametrize(
    "changes", [{"max_model_calls": 0}, {"strategy": "reflection"}, {"cpus": 20}, {"unknown": True}]
)
def test_bad_config(changes: dict) -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"model": "test", **changes})


def test_trace_errors_and_no_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    trace = Trajectory(path)
    trace.on_llm_error(ValueError("model failure"), run_id=uuid4())
    trace.on_tool_error(ValueError("tool failure"), run_id=uuid4())
    trace.close()
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [e["kind"] for e in events] == ["model_error", "tool_error"]
    assert path.stat().st_mode & 0o777 == 0o600
    with pytest.raises(FileExistsError):
        Trajectory(path)
