"""持久化初始化失败同样回收连接，保留损坏状态而非静默重置。"""

import sqlite3

import pytest

import harness.checkpoint as module


@pytest.mark.parametrize("payload", ["{broken", '{"storage": [["too-short"]]}'])
def test_corrupt_checkpoint_does_not_leak_sqlite_connection(tmp_path, monkeypatch, payload):
    path = tmp_path / "checkpoint.sqlite"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE local_state (name TEXT PRIMARY KEY, value TEXT)")
        conn.execute("INSERT INTO local_state VALUES ('graph', ?)", (payload,))
    original = sqlite3.connect
    opened = []

    def connect(*args, **kwargs):
        result = original(*args, **kwargs)
        opened.append(result)
        return result

    monkeypatch.setattr(module.sqlite3, "connect", connect)
    with pytest.raises((ValueError, module.RecoveryError)):
        module.DurableSaver(path)
    assert len(opened) == 1
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        opened[0].execute("SELECT 1")
    with original(path) as conn:
        assert (
            conn.execute("SELECT value FROM local_state WHERE name='graph'").fetchone()[0]
            == payload
        )
