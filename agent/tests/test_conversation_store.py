"""会话存储自检。

兼容两种运行方式：
    python -m agent.tests.test_conversation_store
    pytest agent/tests/test_conversation_store.py
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path

from agent.memory import ConversationStore, create_sqlite_checkpointer


def _new_store(tmp: str) -> ConversationStore:
    return ConversationStore(str(Path(tmp) / "conversations.db"))


def _create_legacy_db(db_path: str, user_version: int = 1) -> None:
    """构造升级前的 messages 表，验证 events_json 迁移。"""
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE conversations (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id TEXT NOT NULL
                    REFERENCES conversations(id) ON DELETE CASCADE,
                role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX idx_messages_conversation
                ON messages(conversation_id, id);
            CREATE INDEX idx_conversations_updated
                ON conversations(updated_at DESC);

            INSERT INTO conversations
                (id, title, created_at, updated_at)
            VALUES
                ('legacy', '旧会话',
                 '2026-01-01T00:00:00+00:00',
                 '2026-01-01T00:00:00+00:00');

            INSERT INTO messages
                (conversation_id, role, content, created_at)
            VALUES
                ('legacy', 'user', '旧问题',
                 '2026-01-01T00:00:00+00:00');
            """
        )
        conn.execute(f"PRAGMA user_version = {int(user_version)}")
        conn.commit()
    finally:
        conn.close()


def test_create_list_get_and_messages() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "第一个会话", "你好")
            store.add_message("c1", "assistant", "你好，有什么可以帮你？")

            conversations = store.list_conversations()
            assert len(conversations) == 1
            assert conversations[0]["id"] == "c1"
            assert conversations[0]["title"] == "第一个会话"
            assert store.conversation_exists("c1")

            conversation = store.get_conversation("c1")
            assert conversation is not None
            assert [m["role"] for m in conversation["messages"]] == [
                "user",
                "assistant",
            ]
            assert [m["content"] for m in conversation["messages"]] == [
                "你好",
                "你好，有什么可以帮你？",
            ]

            assert store.get_conversation("missing") is None
            assert not store.conversation_exists("missing")
        finally:
            store.close()


def test_order_and_isolation() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "会话一", "问题一")
            time.sleep(0.01)
            store.create_with_first_message("c2", "会话二", "问题二")

            # 最新创建的在前
            assert [c["id"] for c in store.list_conversations()] == ["c2", "c1"]

            time.sleep(0.01)
            store.add_message("c1", "assistant", "回答一")

            # c1 刚刚有更新，应排到最前
            assert [c["id"] for c in store.list_conversations()] == ["c1", "c2"]

            assert [m["content"] for m in store.get_conversation("c1")["messages"]] == [
                "问题一",
                "回答一",
            ]
            assert [m["content"] for m in store.get_conversation("c2")["messages"]] == [
                "问题二",
            ]
        finally:
            store.close()


def test_update_title() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_conversation("c1", "新对话")
            store.update_title("c1", "重命名后的标题")
            assert store.get_conversation("c1")["title"] == "重命名后的标题"
        finally:
            store.close()


def test_pinned_round_trip_and_order() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "会话一", "问题一")
            time.sleep(0.01)
            store.create_with_first_message("c2", "会话二", "问题二")
            time.sleep(0.01)
            store.create_with_first_message("c3", "会话三", "问题三")

            original_updated = store.get_conversation("c1")["updated_at"]
            assert store.set_conversation_pinned("c1", True) is True
            assert store.get_conversation("c1")["pinned"] == 1
            assert (
                store.get_conversation("c1")["updated_at"]
                == original_updated
            )
            assert [c["id"] for c in store.list_conversations()] == [
                "c1",
                "c3",
                "c2",
            ]

            store.set_conversation_pinned("c2", True)
            assert [c["id"] for c in store.list_conversations()] == [
                "c2",
                "c1",
                "c3",
            ]

            store.set_conversation_pinned("c1", False)
            assert [c["id"] for c in store.list_conversations()] == [
                "c2",
                "c3",
                "c1",
            ]

            store.set_conversation_pinned("c2", False)
            assert [c["id"] for c in store.list_conversations()] == [
                "c3",
                "c2",
                "c1",
            ]
            assert store.set_conversation_pinned("missing", True) is False
        finally:
            store.close()


def test_persistence_across_instances() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        store.create_with_first_message("c1", "持久化", "重启后还在吗")
        store.close()

        reopened = _new_store(tmp)
        try:
            assert reopened.conversation_exists("c1")
            conversation = reopened.get_conversation("c1")
            assert conversation["title"] == "持久化"
            assert conversation["messages"][0]["content"] == "重启后还在吗"
        finally:
            reopened.close()


def test_events_json_round_trip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            events = [
                {"type": "meta", "v": 1, "trace_id": "t-1", "ts_ms": 1000},
                {
                    "type": "route",
                    "intent": "incident_analysis",
                    "pending_intent": None,
                    "service_name": "order-service",
                    "time_range": "最近1小时",
                    "ts_ms": 1100,
                },
                {
                    "type": "tool_end",
                    "name": "fetch_alert_data",
                    "label": "查询告警",
                    "ok": True,
                    "elapsed_ms": 34,
                    "ts_ms": 1200,
                },
            ]
            raw = json.dumps(events, ensure_ascii=False, separators=(",", ":"))

            store.create_with_first_message("c1", "轨迹", "问题")
            store.add_message("c1", "assistant", "回答", events_json=raw)
            store.add_message("c1", "assistant", "坏数据", events_json="{not-json")

            messages = store.get_conversation("c1")["messages"]
            assert isinstance(messages[0]["id"], int)
            assert messages[0]["events_json"] is None
            assert messages[0]["events"] == []
            assert messages[1]["events_json"] == raw
            assert messages[1]["events"] == events
            assert messages[2]["events_json"] == "{not-json"
            assert messages[2]["events"] == []
        finally:
            store.close()


def test_migrate_legacy_messages_table() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "legacy.db")
        _create_legacy_db(db_path, user_version=1)

        store = ConversationStore(db_path)
        try:
            conversation = store.get_conversation("legacy")
            assert conversation is not None
            assert conversation["messages"][0]["content"] == "旧问题"
            assert conversation["messages"][0]["events_json"] is None
            assert conversation["messages"][0]["events"] == []
            assert conversation["messages"][0]["feedback"] is None
            assert conversation["pinned"] == 0
            assert conversation["owner_id"] is None
            assert store.list_conversations(owner_id="alice") == []
            assert store.get_conversation("legacy", owner_id="alice") is None

            store.add_message(
                "legacy",
                "assistant",
                "新回答",
                events_json='[{"type":"tool_end","ok":true}]',
            )
            messages = store.get_conversation("legacy")["messages"]
            assert messages[1]["events"] == [{"type": "tool_end", "ok": True}]
        finally:
            store.close()

        conn = sqlite3.connect(db_path)
        try:
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(messages)")
            }
            conversation_columns = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(conversations)"
                )
            }
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        finally:
            conn.close()

        assert "events_json" in columns
        assert "feedback" in columns
        assert "pinned" in conversation_columns
        assert "owner_id" in conversation_columns
        assert version == 5


def test_migration_preserves_newer_user_version() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "newer.db")
        _create_legacy_db(db_path, user_version=7)

        store = ConversationStore(db_path)
        store.close()

        conn = sqlite3.connect(db_path)
        try:
            columns = {
                row[1]
                for row in conn.execute("PRAGMA table_info(messages)")
            }
            conversation_columns = {
                row[1]
                for row in conn.execute(
                    "PRAGMA table_info(conversations)"
                )
            }
            version = conn.execute("PRAGMA user_version").fetchone()[0]
        finally:
            conn.close()

        assert "events_json" in columns
        assert "feedback" in columns
        assert "pinned" in conversation_columns
        assert "owner_id" in conversation_columns
        assert version == 7


def test_owner_scoped_conversations() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message(
                "alice-conv", "Alice", "private", owner_id="alice"
            )
            store.create_with_first_message(
                "bob-conv", "Bob", "private", owner_id="bob"
            )
            store.create_with_first_message("local-conv", "Local", "private")

            assert [c["id"] for c in store.list_conversations(owner_id="alice")] == [
                "alice-conv"
            ]
            assert store.get_conversation("bob-conv", owner_id="alice") is None
            assert not store.conversation_exists("bob-conv", owner_id="alice")
            assert store.get_conversation("local-conv", owner_id="alice") is None
            assert [c["id"] for c in store.list_conversations()] == ["local-conv"]

            try:
                store.add_message(
                    "bob-conv", "user", "cross-tenant", owner_id="alice"
                )
            except ValueError as exc:
                assert "无访问权限" in str(exc)
            else:
                raise AssertionError("cross-tenant message write should fail")
        finally:
            store.close()


def test_owner_scoped_writes_and_persistence() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "Private", "question", owner_id="alice")
            store.add_message("c1", "assistant", "answer", owner_id="alice")
            before = store.get_conversation("c1", owner_id="alice")
            message_id = before["messages"][1]["id"]
            for other_owner in (None, "bob", "' OR 1=1 --"):
                assert store.get_conversation("c1", owner_id=other_owner) is None
                assert not store.conversation_exists("c1", owner_id=other_owner)
                assert store.list_conversations(owner_id=other_owner) == []
                assert store.list_conversations("Private", owner_id=other_owner) == []
                store.update_title("c1", "changed", owner_id=other_owner)
                assert not store.set_conversation_pinned("c1", True, owner_id=other_owner)
                assert not store.set_message_feedback(message_id, "down", owner_id=other_owner)
                assert not store.delete_conversation("c1", owner_id=other_owner)
                try:
                    store.add_message("c1", "user", "changed", owner_id=other_owner)
                except ValueError:
                    pass
                else:
                    raise AssertionError("cross-owner message write succeeded")
                assert store.get_conversation("c1", owner_id="alice") == before

            store.update_title("c1", "Renamed", owner_id="alice")
            assert store.set_conversation_pinned("c1", True, owner_id="alice")
            assert store.set_message_feedback(message_id, "up", owner_id="alice")
            assert store.list_conversations("Renamed", owner_id="alice")[0]["id"] == "c1"
        finally:
            store.close()

        reopened = _new_store(tmp)
        try:
            row = reopened.get_conversation("c1", owner_id="alice")
            assert row["owner_id"] == "alice"
            assert row["pinned"] == 1
            assert row["messages"][1]["feedback"] == "up"
            assert reopened.get_conversation("c1", owner_id="bob") is None
            assert reopened.delete_conversation("c1", owner_id="alice")
            assert reopened.get_conversation("c1", owner_id="alice") is None
        finally:
            reopened.close()


def test_migrate_v4_owner_and_preserve_local_data() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "conversations.db")
        _create_legacy_db(db_path, user_version=4)
        # Match the previous real schema, including persisted UI metadata.
        conn = sqlite3.connect(db_path)
        try:
            conn.execute("ALTER TABLE conversations ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            conn.execute("ALTER TABLE messages ADD COLUMN events_json TEXT")
            conn.execute("ALTER TABLE messages ADD COLUMN feedback TEXT")
            conn.execute("UPDATE conversations SET pinned = 1")
            conn.execute("UPDATE messages SET feedback = 'up', events_json = '[]'")
            conn.commit()
        finally:
            conn.close()

        store = _new_store(tmp)
        try:
            legacy = store.get_conversation("legacy")
            assert legacy["pinned"] == 1
            assert legacy["owner_id"] is None
            assert legacy["messages"][0]["feedback"] == "up"
            assert legacy["messages"][0]["content"] == "旧问题"
            assert store.get_conversation("legacy", owner_id="alice") is None
            store.create_conversation("api-owned", owner_id="alice")
        finally:
            store.close()
        reopened = _new_store(tmp)
        try:
            assert reopened.get_conversation("legacy")["messages"] == legacy["messages"]
            assert reopened.get_conversation("api-owned", owner_id="alice") is not None
        finally:
            reopened.close()


def test_list_conversations_search() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "CPU 使用率过高", "内容一")
            time.sleep(0.01)
            store.create_with_first_message("c2", "内存泄漏排查", "内容二")
            time.sleep(0.01)
            store.create_with_first_message("c3", "100% CPU_usage", "内容三")
            time.sleep(0.01)
            store.create_with_first_message(
                "c4",
                "普通标题",
                "正文包含 CPU 但不是标题",
            )

            assert [c["id"] for c in store.list_conversations("CPU")] == [
                "c3",
                "c1",
            ]
            assert [c["id"] for c in store.list_conversations("cpu")] == [
                "c3",
                "c1",
            ]
            assert [c["id"] for c in store.list_conversations("%")] == ["c3"]
            assert [c["id"] for c in store.list_conversations("_")] == ["c3"]
            assert [c["id"] for c in store.list_conversations("CPU_")] == ["c3"]
            assert store.list_conversations("不存在") == []
            assert [c["id"] for c in store.list_conversations("普通")] == [
                "c4"
            ]
            assert len(store.list_conversations(None)) == 4
            assert len(store.list_conversations("   ")) == 4

            store.set_conversation_pinned("c1", True)
            cpu_matches = store.list_conversations("CPU")
            assert [c["id"] for c in cpu_matches] == ["c1", "c3"]
            assert cpu_matches[0]["pinned"] == 1
            assert store.list_conversations(None)[0]["id"] == "c1"
        finally:
            store.close()


def test_delete_conversation_without_checkpoint_tables() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "删除", "问题")
            store.add_message("c1", "assistant", "回答")

            assert store.delete_conversation("c1") is True
            assert store.get_conversation("c1") is None
            assert store.delete_conversation("c1") is False
        finally:
            store.close()


def test_delete_conversation_cleans_checkpoints() -> None:
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: F401
    except ImportError:
        print("SKIP checkpoints: langgraph-checkpoint-sqlite 未安装")
        return

    with tempfile.TemporaryDirectory() as tmp:
        db_path = str(Path(tmp) / "conversations.db")
        store = ConversationStore(db_path)
        saver, cp_conn = create_sqlite_checkpointer(db_path)
        try:
            store.create_with_first_message("c-del", "删除", "问题")
            store.create_with_first_message("c-keep", "保留", "问题")

            saver.get_tuple({"configurable": {"thread_id": "c-del"}})
            saver.get_tuple({"configurable": {"thread_id": "c-keep"}})
            for thread_id in ("c-del", "c-keep"):
                cp_conn.execute(
                    """
                    INSERT INTO checkpoints
                        (thread_id, checkpoint_ns, checkpoint_id)
                    VALUES (?, '', ?)
                    """,
                    (thread_id, f"cp-{thread_id}"),
                )
                cp_conn.execute(
                    """
                    INSERT INTO writes
                        (thread_id, checkpoint_ns, checkpoint_id,
                         task_id, task_path, idx, channel)
                    VALUES (?, '', ?, 't1', '', 0, 'x')
                    """,
                    (thread_id, f"cp-{thread_id}"),
                )
            cp_conn.commit()

            assert store.delete_conversation("c-del") is True
            assert (
                cp_conn.execute(
                    "SELECT COUNT(*) FROM checkpoints "
                    "WHERE thread_id = 'c-del'"
                ).fetchone()[0]
                == 0
            )
            assert (
                cp_conn.execute(
                    "SELECT COUNT(*) FROM writes "
                    "WHERE thread_id = 'c-del'"
                ).fetchone()[0]
                == 0
            )
            assert (
                cp_conn.execute(
                    "SELECT COUNT(*) FROM checkpoints "
                    "WHERE thread_id = 'c-keep'"
                ).fetchone()[0]
                == 1
            )
            assert (
                cp_conn.execute(
                    "SELECT COUNT(*) FROM writes "
                    "WHERE thread_id = 'c-keep'"
                ).fetchone()[0]
                == 1
            )
        finally:
            store.close()
            cp_conn.close()


def test_feedback_round_trip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        store = _new_store(tmp)
        try:
            store.create_with_first_message("c1", "反馈", "问题")
            store.add_message("c1", "assistant", "回答")
            message = store.get_conversation("c1")["messages"][1]
            assert message["feedback"] is None

            assert store.set_message_feedback(message["id"], "up") is True
            assert (
                store.get_conversation("c1")["messages"][1]["feedback"]
                == "up"
            )
            assert store.set_message_feedback(message["id"], "down") is True
            assert (
                store.get_conversation("c1")["messages"][1]["feedback"]
                == "down"
            )
            assert store.set_message_feedback(message["id"], None) is True
            assert (
                store.get_conversation("c1")["messages"][1]["feedback"]
                is None
            )

            try:
                store.set_message_feedback(message["id"], "maybe")
            except ValueError:
                pass
            else:
                raise AssertionError("非法 feedback 应抛 ValueError")

            assert store.set_message_feedback(999999, "up") is False
        finally:
            store.close()


def test_checkpointer_smoke() -> None:
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: F401
    except ImportError:
        print("SKIP checkpointer: langgraph-checkpoint-sqlite 未安装")
        return

    with tempfile.TemporaryDirectory() as tmp:
        saver, conn = create_sqlite_checkpointer(str(Path(tmp) / "checkpoints.db"))
        try:
            # 首次 get_tuple 会懒初始化 checkpoints/writes 表
            assert saver.get_tuple({"configurable": {"thread_id": "missing"}}) is None

            tables = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                )
            }
            assert "checkpoints" in tables
            assert "writes" in tables
        finally:
            conn.close()


def main() -> None:
    tests = [
        test_create_list_get_and_messages,
        test_order_and_isolation,
        test_update_title,
        test_pinned_round_trip_and_order,
        test_persistence_across_instances,
        test_events_json_round_trip,
        test_migrate_legacy_messages_table,
        test_migration_preserves_newer_user_version,
        test_owner_scoped_conversations,
        test_owner_scoped_writes_and_persistence,
        test_migrate_v4_owner_and_preserve_local_data,
        test_list_conversations_search,
        test_delete_conversation_without_checkpoint_tables,
        test_delete_conversation_cleans_checkpoints,
        test_feedback_round_trip,
        test_checkpointer_smoke,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个自检全部通过")


if __name__ == "__main__":
    main()
