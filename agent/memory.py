"""会话持久化：Streamlit 侧会话库 + LangGraph SQLite checkpointer。

两类数据写入同一个 SQLite 文件，但职责分离：

* ``ConversationStore`` 保存 UI 需要的会话元数据和 user/assistant 文本，
  侧边栏和聊天区只读它；
* ``create_sqlite_checkpointer`` 返回的 ``SqliteSaver`` 保存 Agent 的
  完整消息状态（含工具调用和工具结果），按 ``thread_id`` 隔离。

UI 历史不从 checkpoint 反推，避免过滤工具消息、配对 tool_call 和处理
半截 checkpoint 的复杂度。
"""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from utils.path_tool import get_abs_path


SCHEMA_VERSION = 5


def _utc_now() -> str:
    """UTC 微秒时间戳，保证同一秒内的写入也能稳定排序。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def parse_events_json(raw: str | None) -> list[dict]:
    """解析持久化的 UI 轨迹；损坏或旧数据不能让页面崩溃。"""
    if not raw:
        return []
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, dict)]


def resolve_memory_db_path(db_path: str | None = None) -> str:
    """解析记忆库路径，并在需要时创建父目录。

    ``config/agent.yml`` 中的 ``memory_db_path`` 使用项目根相对路径；
    显式传入绝对路径时直接使用。
    """
    if not db_path:
        # 延迟导入，让显式传 path 的单测不依赖 YAML 配置模块。
        from utils.config_handler import agent_conf

        db_path = agent_conf.get("memory_db_path", "storage/conversations.db")

    path = Path(db_path)
    if not path.is_absolute():
        path = Path(get_abs_path(str(path)))
    path.parent.mkdir(parents=True, exist_ok=True)
    return str(path)


class ConversationStore:
    """会话与消息存储；owner_id=None 仅访问历史/本地 Streamlit 会话。

    API 必须显式传入已认证的 owner_id。省略 owner_id 不授予全库权限。
    """

    def __init__(self, db_path: str | None = None) -> None:
        self._db_path = resolve_memory_db_path(db_path)
        self._lock = threading.RLock()
        conn = sqlite3.connect(
            self._db_path,
            check_same_thread=False,
            timeout=5.0,
        )
        conn.row_factory = sqlite3.Row
        self._conn: sqlite3.Connection | None = conn

        with self._lock, self._conn:
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    def _init_schema(self) -> None:
        assert self._conn is not None
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                pinned INTEGER NOT NULL DEFAULT 0,
                owner_id TEXT
            );

            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                events_json TEXT,
                feedback TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_messages_conversation
                ON messages(conversation_id, id);

            CREATE INDEX IF NOT EXISTS idx_conversations_updated
                ON conversations(updated_at DESC);
            """
        )
        self._migrate_messages_events_column()
        self._migrate_messages_feedback_column()
        self._migrate_conversations_pinned_column()
        self._migrate_conversations_owner_column()
        self._conn.execute(
            """CREATE INDEX IF NOT EXISTS idx_conversations_owner_updated
               ON conversations(owner_id, pinned DESC, updated_at DESC)"""
        )
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version < SCHEMA_VERSION:
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def _migrate_messages_events_column(self) -> None:
        """给旧库补 events_json 列；以列是否存在为准，不依赖 user_version。"""
        assert self._conn is not None
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(messages)")
        }
        if "events_json" in columns:
            return
        try:
            self._conn.execute(
                "ALTER TABLE messages ADD COLUMN events_json TEXT"
            )
        except sqlite3.OperationalError as exc:
            # 两个进程同时初始化旧库时，另一个进程可能已经加过列。
            if "duplicate column name" not in str(exc).lower():
                raise

    def _migrate_messages_feedback_column(self) -> None:
        """给旧库补 feedback 列；以列是否存在为准，不依赖 user_version。"""
        assert self._conn is not None
        columns = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(messages)")
        }
        if "feedback" in columns:
            return
        try:
            self._conn.execute(
                "ALTER TABLE messages ADD COLUMN feedback TEXT"
            )
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    def _migrate_conversations_pinned_column(self) -> None:
        """给旧库补 conversations.pinned 列。"""
        assert self._conn is not None
        columns = {
            row["name"]
            for row in self._conn.execute(
                "PRAGMA table_info(conversations)"
            )
        }
        if "pinned" in columns:
            return
        try:
            self._conn.execute(
                "ALTER TABLE conversations "
                "ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0"
            )
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    def _migrate_conversations_owner_column(self) -> None:
        """给 API 多租户隔离增加所有者列；历史会话保持 NULL。"""
        assert self._conn is not None
        columns = {
            row["name"]
            for row in self._conn.execute(
                "PRAGMA table_info(conversations)"
            )
        }
        if "owner_id" in columns:
            return
        try:
            self._conn.execute("ALTER TABLE conversations ADD COLUMN owner_id TEXT")
        except sqlite3.OperationalError as exc:
            if "duplicate column name" not in str(exc).lower():
                raise

    # ------------------------------------------------------------------
    # 会话
    # ------------------------------------------------------------------
    def create_conversation(
        self,
        conversation_id: str,
        title: str = "新对话",
        owner_id: str | None = None,
    ) -> str:
        now = _utc_now()
        assert self._conn is not None
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversations
                    (id, title, created_at, updated_at, owner_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, title, now, now, owner_id),
            )
        return conversation_id

    def create_with_first_message(
        self,
        conversation_id: str,
        title: str,
        content: str,
        owner_id: str | None = None,
    ) -> str:
        """原子地创建会话并写入首条 user 消息，避免空会话或半写。"""
        now = _utc_now()
        assert self._conn is not None
        with self._lock, self._conn:
            self._conn.execute(
                """
                INSERT INTO conversations
                    (id, title, created_at, updated_at, owner_id)
                VALUES (?, ?, ?, ?, ?)
                """,
                (conversation_id, title, now, now, owner_id),
            )
            self._conn.execute(
                """
                INSERT INTO messages (conversation_id, role, content, created_at)
                VALUES (?, 'user', ?, ?)
                """,
                (conversation_id, content, now),
            )
        return conversation_id

    def list_conversations(
        self,
        query: str | None = None,
        owner_id: str | None = None,
    ) -> list[dict]:
        assert self._conn is not None
        sql = """
            SELECT id, title, created_at, updated_at, pinned, owner_id
            FROM conversations WHERE owner_id IS ?
        """
        params: tuple = (owner_id,)
        cleaned = (query or "").strip()
        if cleaned:
            escaped = (
                cleaned.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            sql += " AND title LIKE ? ESCAPE '\\'"
            params += (f"%{escaped}%",)
        sql += " ORDER BY pinned DESC, updated_at DESC, rowid DESC"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_conversation(
        self,
        conversation_id: str,
        owner_id: str | None = None,
    ) -> dict | None:
        assert self._conn is not None
        with self._lock:
            row = self._conn.execute(
                """
                SELECT id, title, created_at, updated_at, pinned, owner_id
                FROM conversations
                WHERE id = ? AND owner_id IS ?
                """,
                (conversation_id, owner_id),
            ).fetchone()
            if row is None:
                return None

            message_rows = self._conn.execute(
                """
                SELECT id, role, content, created_at, events_json, feedback
                FROM messages
                WHERE conversation_id = ?
                ORDER BY id ASC
                """,
                (conversation_id,),
            ).fetchall()

        conversation = dict(row)
        conversation["messages"] = []
        for message in message_rows:
            item = dict(message)
            item["events"] = parse_events_json(item.get("events_json"))
            conversation["messages"].append(item)
        return conversation

    def conversation_exists(
        self,
        conversation_id: str,
        owner_id: str | None = None,
    ) -> bool:
        assert self._conn is not None
        with self._lock:
            row = self._conn.execute(
                """SELECT 1 FROM conversations WHERE id = ?
                    AND owner_id IS ?""",
                (conversation_id, owner_id),
            ).fetchone()
        return row is not None

    # ------------------------------------------------------------------
    # 消息与标题
    # ------------------------------------------------------------------
    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        events_json: str | None = None,
        owner_id: str | None = None,
    ) -> None:
        now = _utc_now()
        assert self._conn is not None
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, created_at, events_json)
                SELECT id, ?, ?, ?, ? FROM conversations
                WHERE id = ? AND owner_id IS ?
                """,
                (role, content, now, events_json, conversation_id, owner_id),
            )
            if cursor.rowcount == 0:
                raise ValueError("会话不存在或无访问权限")
            self._conn.execute(
                """UPDATE conversations SET updated_at = ?
                   WHERE id = ? AND owner_id IS ?""",
                (now, conversation_id, owner_id),
            )

    def set_message_feedback(
        self,
        message_id: int,
        feedback: str | None,
        owner_id: str | None = None,
    ) -> bool:
        """写入 up/down/None；返回消息是否存在。"""
        if feedback not in (None, "up", "down"):
            raise ValueError("feedback 只能是 'up'、'down' 或 None")
        assert self._conn is not None
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """UPDATE messages SET feedback = ? WHERE id = ?
                   AND conversation_id IN (
                       SELECT id FROM conversations WHERE owner_id IS ?
                   )""",
                (feedback, int(message_id), owner_id),
            )
        return cursor.rowcount > 0

    def update_title(
        self,
        conversation_id: str,
        title: str,
        owner_id: str | None = None,
    ) -> None:
        now = _utc_now()
        assert self._conn is not None
        with self._lock, self._conn:
            self._conn.execute(
                """UPDATE conversations SET title = ?, updated_at = ?
                   WHERE id = ? AND owner_id IS ?""",
                (title, now, conversation_id, owner_id),
            )

    def set_conversation_pinned(
        self,
        conversation_id: str,
        pinned: bool,
        owner_id: str | None = None,
    ) -> bool:
        """置顶/取消置顶；不修改 updated_at，避免打乱日期分组。"""
        assert self._conn is not None
        with self._lock, self._conn:
            cursor = self._conn.execute(
                """UPDATE conversations SET pinned = ?
                   WHERE id = ? AND owner_id IS ?""",
                (1 if pinned else 0, conversation_id, owner_id),
            )
        return cursor.rowcount > 0

    def delete_conversation(
        self,
        conversation_id: str,
        owner_id: str | None = None,
    ) -> bool:
        """删除会话、其消息（外键级联）和对应的 LangGraph checkpoint。"""
        assert self._conn is not None
        with self._lock, self._conn:
            cursor = self._conn.execute(
                "DELETE FROM conversations WHERE id = ? AND owner_id IS ?",
                (conversation_id, owner_id),
            )
            deleted = cursor.rowcount > 0
            if deleted:
                self._delete_checkpoint_rows(conversation_id)
        return deleted

    def _delete_checkpoint_rows(self, thread_id: str) -> None:
        """清理 thread_id 对应的 checkpoints/writes；表尚未创建时跳过。"""
        assert self._conn is not None
        tables = {
            row["name"]
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        if "checkpoints" in tables:
            self._conn.execute(
                "DELETE FROM checkpoints WHERE thread_id = ?",
                (thread_id,),
            )
        if "writes" in tables:
            self._conn.execute(
                "DELETE FROM writes WHERE thread_id = ?",
                (thread_id,),
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None


def create_sqlite_checkpointer(db_path: str | None = None):
    """创建长期存活的 LangGraph SQLite checkpointer。

    * 不使用 ``from_conn_string``：它是上下文管理器，退出时会关闭连接；
    * 不显式调用 ``setup()``：langgraph-checkpoint-sqlite 3.x 在首次使用时
      自动建表并设置 WAL。
    """
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = resolve_memory_db_path(db_path)
    conn = sqlite3.connect(path, check_same_thread=False, timeout=5.0)
    conn.execute("PRAGMA busy_timeout=5000")
    checkpointer = SqliteSaver(conn)
    return checkpointer, conn
