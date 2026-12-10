"""复用官方检查点状态语义；本地SQLite只持久化不透明通道与可信控制器记录。"""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver


class RecoveryError(RuntimeError):
    """检查点身份、工作区或操作证据不足，停止恢复。"""


class DurableSaver(InMemorySaver):
    """小规模同步适配器：官方InMemorySaver负责通道、增量和pending writes。

    没有复制官方SqliteSaver或使用pickle。每次put/put_writes原子保存完整序列化状态，
    适合本地有界任务，不是生产数据库或不可信检查点导入接口。
    """

    def __init__(self, path: Path) -> None:
        if path.is_symlink():
            raise RecoveryError("检查点文件不能是符号链接")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, timeout=5, check_same_thread=False)
        try:
            path.chmod(0o600)
            self.conn.execute("PRAGMA synchronous=FULL")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS local_state (name TEXT PRIMARY KEY, value TEXT)"
            )
            self.conn.commit()
            super().__init__()
            state = self.read("graph")
            if state:
                try:
                    for tid, ns, cid, checkpoint, metadata, parent in state["storage"]:
                        self.storage[tid][ns][cid] = (
                            self._decode(checkpoint),
                            self._decode(metadata),
                            parent,
                        )
                    for outer, inner, task, channel, value, task_path in state["writes"]:
                        self.writes[tuple(outer)][tuple(inner)] = (
                            task,
                            channel,
                            self._decode(value),
                            task_path,
                        )
                    for key, value in state["blobs"]:
                        self.blobs[tuple(key)] = self._decode(value)
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    raise RecoveryError("检查点结构损坏，不允许静默重新开始") from exc
        except BaseException as exc:
            try:
                self.conn.close()
            except Exception as cleanup:
                exc.add_note("关闭初始化失败的检查点连接失败：" + str(cleanup))
            raise

    @staticmethod
    def _encode(value: tuple[str, bytes]) -> list[str]:
        return [value[0], base64.b64encode(value[1]).decode("ascii")]

    @staticmethod
    def _decode(value: list[str]) -> tuple[str, bytes]:
        return value[0], base64.b64decode(value[1], validate=True)

    def read(self, key: str) -> Any:
        with self.lock:
            row = self.conn.execute("SELECT value FROM local_state WHERE name=?", (key,)).fetchone()
            return json.loads(row[0]) if row else None

    def write(self, key: str, value: Any) -> None:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False)
        if len(encoded.encode()) > 64 * 1024 * 1024:
            raise RecoveryError("本地检查点超过64MiB上限")
        with self.lock, self.conn:
            self.conn.execute("INSERT OR REPLACE INTO local_state VALUES (?, ?)", (key, encoded))

    def _flush(self) -> None:
        self.write(
            "graph",
            {
                "storage": [
                    [tid, ns, cid, self._encode(c), self._encode(m), p]
                    for tid, spaces in self.storage.items()
                    for ns, entries in spaces.items()
                    for cid, (c, m, p) in entries.items()
                ],
                "writes": [
                    [list(outer), list(inner), t, c, self._encode(v), path]
                    for outer, values in self.writes.items()
                    for inner, (t, c, v, path) in values.items()
                ],
                "blobs": [[list(k), self._encode(v)] for k, v in self.blobs.items()],
            },
        )

    def put(self, config: Any, checkpoint: Any, metadata: Any, new_versions: Any) -> Any:
        with self.lock:
            result = super().put(config, checkpoint, metadata, new_versions)
            self._flush()
            return result

    def put_writes(self, config: Any, writes: Any, task_id: str, task_path: str = "") -> None:
        with self.lock:
            super().put_writes(config, writes, task_id, task_path)
            self._flush()

    def get_tuple(self, config: Any) -> Any:
        with self.lock:
            return super().get_tuple(config)

    def delete_thread(self, thread_id: str) -> None:
        with self.lock:
            super().delete_thread(thread_id)
            self._flush()

    def close(self) -> None:
        self.conn.close()
