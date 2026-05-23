"""SQLite 状态持久化。

这里保存多轮对话需要的状态。当前先落地：
- conversation_turns：会话历史。
- session_state：结构化状态，预留给偏好、last_results、last_plan 等。
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone

from recipe_agent.config import STATE_DB_FILE


MAX_HISTORY_TURNS = 10


@contextmanager
def connect():
    """打开 SQLite 连接，并确保目录存在。"""
    STATE_DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(STATE_DB_FILE)
    connection.row_factory = sqlite3.Row
    try:
        init_db(connection)
        yield connection
        connection.commit()
    finally:
        connection.close()


def now_iso():
    """返回 UTC ISO 时间字符串。"""
    return datetime.now(timezone.utc).isoformat()


def init_db(connection):
    """初始化状态表。"""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS conversation_turns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            thread_id TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_conversation_thread_id
        ON conversation_turns(thread_id, id)
        """
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS session_state (
            thread_id TEXT PRIMARY KEY,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )


def get_history(thread_id, limit=MAX_HISTORY_TURNS):
    """读取最近若干轮对话历史。"""
    with connect() as connection:
        rows = connection.execute(
            """
            SELECT question, answer
            FROM conversation_turns
            WHERE thread_id = ?
            ORDER BY id DESC
            LIMIT ?
            """,
            (thread_id, limit),
        ).fetchall()

    return [
        {"question": row["question"], "answer": row["answer"]}
        for row in reversed(rows)
    ]


def save_turn(thread_id, question, answer):
    """保存一轮问答。"""
    if not answer:
        return

    with connect() as connection:
        connection.execute(
            """
            INSERT INTO conversation_turns(thread_id, question, answer, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (thread_id, question, answer, now_iso()),
        )
        old_rows = connection.execute(
            """
            SELECT id
            FROM conversation_turns
            WHERE thread_id = ?
            ORDER BY id DESC
            LIMIT -1 OFFSET ?
            """,
            (thread_id, MAX_HISTORY_TURNS),
        ).fetchall()
        old_ids = [row["id"] for row in old_rows]
        if old_ids:
            placeholders = ",".join("?" for _ in old_ids)
            connection.execute(
                f"DELETE FROM conversation_turns WHERE id IN ({placeholders})",
                old_ids,
            )


def get_session_state(thread_id):
    """读取结构化会话状态。"""
    with connect() as connection:
        row = connection.execute(
            """
            SELECT state_json
            FROM session_state
            WHERE thread_id = ?
            """,
            (thread_id,),
        ).fetchone()

    if not row:
        return {
            "user_preferences": {},
            "last_results": [],
            "last_plan": None,
        }
    return json.loads(row["state_json"])


def save_session_state(thread_id, state):
    """保存结构化会话状态。"""
    with connect() as connection:
        connection.execute(
            """
            INSERT INTO session_state(thread_id, state_json, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(thread_id) DO UPDATE SET
                state_json = excluded.state_json,
                updated_at = excluded.updated_at
            """,
            (
                thread_id,
                json.dumps(state, ensure_ascii=False),
                now_iso(),
            ),
        )


def clear_thread(thread_id):
    """清除指定会话的历史和结构化状态。"""
    with connect() as connection:
        connection.execute(
            "DELETE FROM conversation_turns WHERE thread_id = ?",
            (thread_id,),
        )
        connection.execute(
            "DELETE FROM session_state WHERE thread_id = ?",
            (thread_id,),
        )
