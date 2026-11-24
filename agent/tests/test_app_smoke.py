"""Streamlit 界面冒烟自检（不调用真实模型）。

兼容两种运行方式：
    python -m agent.tests.test_app_smoke
    pytest agent/tests/test_app_smoke.py
"""

from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import sys
import tempfile
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.memory import ConversationStore
from utils.config_handler import agent_conf

try:
    from streamlit.testing.v1 import AppTest
except Exception:  # noqa: BLE001 - 缺少 Streamlit 时跳过
    AppTest = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]
APP_PATH = PROJECT_ROOT / "app.py"


class FakeAgent:
    """避免 AppTest 构造真实模型/嵌入。"""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def execute_stream_events(self, *args, **kwargs):
        yield {"type": "final", "content": "（测试回答）"}

    def close(self) -> None:
        pass


class TraceAgent(FakeAgent):
    """模拟一次带路由和工具调用的流式回答。"""

    def execute_stream_events(self, *args, **kwargs):
        yield {
            "type": "route",
            "intent": "incident_analysis",
            "service_name": "order-service",
            "time_range": "最近1小时",
        }
        yield {
            "type": "tool_start",
            "name": "rag_summarize",
        }
        yield {
            "type": "tool_end",
            "name": "rag_summarize",
            "ok": True,
            "sources": [
                {
                    "indices": [1],
                    "title": "CPU 排查",
                    "section": "步骤",
                    "file": "cpu.md",
                }
            ],
        }
        yield {"type": "token", "content": "模拟回答"}
        yield {"type": "final", "content": "模拟回答"}


@contextlib.contextmanager
def _app_test_env(db_path: str, agent_class=FakeAgent):
    original_cwd = os.getcwd()
    original_init = ConversationStore.__init__
    original_db_path = agent_conf.get("memory_db_path")
    created_stores: list[ConversationStore] = []

    fake_module = types.ModuleType("agent.react_agent")
    fake_module.ReactAgent = agent_class
    previous_module = sys.modules.get("agent.react_agent")

    def tracked_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        created_stores.append(self)

    try:
        ConversationStore.__init__ = tracked_init
        sys.modules["agent.react_agent"] = fake_module
        agent_conf["memory_db_path"] = db_path
        os.chdir(PROJECT_ROOT)

        import streamlit as st

        st.cache_resource.clear()
        at = AppTest.from_file(str(APP_PATH), default_timeout=60)
        at.run()
        yield at
    finally:
        import streamlit as st

        st.cache_resource.clear()
        ConversationStore.__init__ = original_init
        if previous_module is None:
            sys.modules.pop("agent.react_agent", None)
        else:
            sys.modules["agent.react_agent"] = previous_module
        if original_db_path is None:
            agent_conf.pop("memory_db_path", None)
        else:
            agent_conf["memory_db_path"] = original_db_path
        for store in created_stores:
            with contextlib.suppress(Exception):
                store.close()
        os.chdir(original_cwd)


def _assert_no_exception(at) -> None:
    assert not at.exception, [exception.value for exception in at.exception]


def test_app_empty_state() -> None:
    if AppTest is None:
        print("SKIP app smoke: streamlit.testing.v1.AppTest 不可用")
        return

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = str(Path(tmp) / "ui.db")
        with _app_test_env(db_path) as at:
            _assert_no_exception(at)

            text = "\n".join(element.value for element in at.markdown)
            for expected in [
                "OpsPilot",
                "DeepSeek Flash",
                "LangGraph Router",
                "RAG + Rerank",
                "知识问答",
                "故障分析",
                "报告生成",
                "拓扑影响",
            ]:
                assert expected in text, expected

            assert len(at.chat_input) == 1
            assert len(at.chat_message) == 0
            button_keys = {button.key for button in at.button}
            assert {
                "quick_q_1",
                "quick_q_2",
                "quick_q_3",
                "quick_q_4",
            } <= button_keys


def test_app_renders_persisted_trace() -> None:
    if AppTest is None:
        print("SKIP app smoke: streamlit.testing.v1.AppTest 不可用")
        return

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = str(Path(tmp) / "ui.db")

        seed = ConversationStore(db_path)
        try:
            seed.create_with_first_message(
                "trace-conv",
                "轨迹测试",
                "测试问题",
            )
            events = [
                {
                    "type": "meta",
                    "v": 1,
                    "trace_id": "trace-test-1",
                    "ts_ms": 1700000000000,
                },
                {
                    "type": "route",
                    "intent": "knowledge_qa",
                    "pending_intent": None,
                    "service_name": None,
                    "time_range": None,
                    "ts_ms": 1700000000100,
                },
                {
                    "type": "tool_start",
                    "name": "rag_summarize",
                    "label": "检索知识库",
                    "ts_ms": 1700000000200,
                },
                {
                    "type": "tool_end",
                    "name": "rag_summarize",
                    "label": "检索知识库",
                    "ok": True,
                    "elapsed_ms": 12,
                    "ts_ms": 1700000000212,
                },
            ]
            seed.add_message(
                "trace-conv",
                "assistant",
                "回答内容",
                events_json=json.dumps(events, ensure_ascii=False),
            )
        finally:
            seed.close()

        with _app_test_env(db_path) as at:
            _assert_no_exception(at)
            assert [message.name for message in at.chat_message] == [
                "user",
                "assistant",
            ]
            assert [expander.label for expander in at.expander] == [
                "本次分析轨迹"
            ]

            text = "\n".join(element.value for element in at.markdown)
            for expected in [
                "trace-test-1",
                "知识问答",
                "检索知识库",
                "12 ms",
            ]:
                assert expected in text, expected


def test_app_persists_live_trace() -> None:
    if AppTest is None:
        print("SKIP app smoke: streamlit.testing.v1.AppTest 不可用")
        return

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = str(Path(tmp) / "ui.db")
        with _app_test_env(db_path, agent_class=TraceAgent) as at:
            _assert_no_exception(at)
            at.chat_input[0].set_value(
                "分析一下 order-service 最近1小时的异常"
            ).run()
            _assert_no_exception(at)

        store = ConversationStore(db_path)
        try:
            conversations = store.list_conversations()
            assert conversations, "应创建会话"
            messages = store.get_conversation(
                conversations[0]["id"]
            )["messages"]
            assistant = [
                message
                for message in messages
                if message["role"] == "assistant"
            ][-1]
            events = assistant["events"]
            assert [event["type"] for event in events[:4]] == [
                "meta",
                "route",
                "tool_start",
                "tool_end",
            ]
            assert events[1]["intent"] == "incident_analysis"
            assert events[2]["name"] == "rag_summarize"
            assert events[3]["ok"] is True
            assert isinstance(events[3].get("elapsed_ms"), int)
            assert events[3]["sources"][0]["file"] == "cpu.md"
            assert assistant["content"] == "模拟回答"
        finally:
            store.close()


def test_app_citations_and_feedback() -> None:
    if AppTest is None:
        print("SKIP app smoke: streamlit.testing.v1.AppTest 不可用")
        return

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = str(Path(tmp) / "ui.db")
        seed = ConversationStore(db_path)
        assistant_id = None
        try:
            seed.create_with_first_message(
                "cite-conv",
                "引用测试",
                "测试问题",
            )
            events = [
                {
                    "type": "meta",
                    "v": 1,
                    "trace_id": "trace-cite",
                    "ts_ms": 1,
                },
                {
                    "type": "tool_end",
                    "name": "rag_summarize",
                    "label": "检索知识库",
                    "ok": True,
                    "elapsed_ms": 12,
                    "ts_ms": 2,
                    "sources": [
                        {
                            "indices": [1],
                            "title": "CPU 排查",
                            "section": "步骤",
                            "file": "cpu.md",
                        }
                    ],
                },
            ]
            content = "先看 [1]。\n\n```\necho [1]\n```\n\n<uptime>"
            seed.add_message(
                "cite-conv",
                "assistant",
                content,
                events_json=json.dumps(events, ensure_ascii=False),
            )
            assistant_id = seed.get_conversation("cite-conv")["messages"][
                1
            ]["id"]
        finally:
            seed.close()

        with _app_test_env(db_path) as at:
            _assert_no_exception(at)
            labels = [expander.label for expander in at.expander]
            assert "参考资料" in labels
            assert "本次分析轨迹" in labels

            text = "\n".join(element.value for element in at.markdown)
            assert '<span class="citation-pill">[1]</span>' in text
            assert "&lt;uptime>" in text
            assert "<uptime>" not in text
            assert "echo [1]" in text
            assert 'echo <span class="citation-pill">' not in text
            assert "CPU 排查" in text
            assert "步骤" in text
            assert "cpu.md" in text
            assert len(at.feedback) == 1

            at.feedback(key=f"feedback_{assistant_id}").set_value(1).run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert (
                    store.get_conversation("cite-conv")["messages"][1][
                        "feedback"
                    ]
                    == "up"
                )
            finally:
                store.close()

            at.feedback(key=f"feedback_{assistant_id}").set_value(
                None
            ).run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert (
                    store.get_conversation("cite-conv")["messages"][1][
                        "feedback"
                    ]
                    is None
                )
            finally:
                store.close()


def test_app_history_search_rename_delete() -> None:
    if AppTest is None:
        print("SKIP app smoke: streamlit.testing.v1.AppTest 不可用")
        return

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = str(Path(tmp) / "ui.db")
        # 用本地的“现在 / 24h 前 / 72h 前”构造，既有日期分组，也保持相对时间口径；
        # 避免 00:00 附近 now-5min 落到昨天，或 yesterday 落在 12h 前显示“小时前”。
        local_now = datetime.now().astimezone()
        today_local = local_now
        yesterday_local = local_now - timedelta(days=1)
        old_local = local_now - timedelta(days=3)
        seed = ConversationStore(db_path)
        try:
            seed.create_with_first_message(
                "c-today",
                "CPU 今日会话",
                "问题一",
            )
            seed.create_with_first_message(
                "c-yesterday",
                "内存 昨天会话",
                "问题二",
            )
            seed.create_with_first_message(
                "c-old",
                "磁盘 更早会话",
                "问题三",
            )
            conn = sqlite3.connect(db_path)
            try:
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (
                        today_local.astimezone(timezone.utc).isoformat(),
                        "c-today",
                    ),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (
                        yesterday_local.astimezone(timezone.utc).isoformat(),
                        "c-yesterday",
                    ),
                )
                conn.execute(
                    "UPDATE conversations SET updated_at = ? WHERE id = ?",
                    (
                        old_local.astimezone(timezone.utc).isoformat(),
                        "c-old",
                    ),
                )
                conn.commit()
            finally:
                conn.close()
        finally:
            seed.close()

        with _app_test_env(db_path) as at:
            _assert_no_exception(at)
            text = "\n".join(element.value for element in at.markdown)
            assert "今天" in text
            assert "昨天" in text
            assert "更早" in text
            time_values = [
                element.value
                for element in at.markdown
                if "history-time" in element.value
            ]
            assert any("昨天" in value for value in time_values)
            assert any("天前" in value for value in time_values)
            popover_keys = {popover.key for popover in at.get("popover")}
            assert "conv_menu_c-old" in popover_keys

            at.text_input(key="history_search").set_value("CPU").run()
            _assert_no_exception(at)
            text = "\n".join(element.value for element in at.markdown)
            assert "CPU 今日会话" in text
            assert "内存 昨天会话" not in text
            assert "磁盘 更早会话" not in text

            at.text_input(key="history_search").set_value("").run()
            _assert_no_exception(at)

            at.button(key="conv_rename_c-yesterday").click().run()
            _assert_no_exception(at)
            assert (
                at.text_input(key="rename_input_c-yesterday").value
                == "内存 昨天会话"
            )
            at.text_input(
                key="rename_input_c-yesterday"
            ).set_value("重命名后的标题").run()
            at.button(key="rename_save_c-yesterday").click().run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert (
                    store.get_conversation("c-yesterday")["title"]
                    == "重命名后的标题"
                )
            finally:
                store.close()

            at.button(key="conv_pin_c-old").click().run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert store.get_conversation("c-old")["pinned"] == 1
                assert store.list_conversations()[0]["id"] == "c-old"
            finally:
                store.close()
            text = "\n".join(element.value for element in at.markdown)
            assert 'class="history-group-title">置顶' in text

            at.text_input(key="history_search").set_value("磁盘").run()
            _assert_no_exception(at)
            text = "\n".join(element.value for element in at.markdown)
            assert 'class="history-group-title">置顶' in text
            assert any(
                button.key == "history_c-old"
                and "磁盘" in button.label
                for button in at.button
            )

            at.text_input(key="history_search").set_value("").run()
            _assert_no_exception(at)
            at.button(key="conv_pin_c-old").click().run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert store.get_conversation("c-old")["pinned"] == 0
            finally:
                store.close()
            text = "\n".join(element.value for element in at.markdown)
            assert 'class="history-group-title">置顶' not in text

            at.button(key="conv_delete_c-old").click().run()
            _assert_no_exception(at)
            assert "确定删除" in "\n".join(
                element.value for element in at.markdown
            )
            at.button(key="delete_cancel_c-old").click().run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert store.get_conversation("c-old") is not None
            finally:
                store.close()

            at.button(key="conv_delete_c-old").click().run()
            at.button(key="delete_confirm_c-old").click().run()
            _assert_no_exception(at)
            store = ConversationStore(db_path)
            try:
                assert store.get_conversation("c-old") is None
            finally:
                store.close()

            at.button(key="conv_delete_c-today").click().run()
            at.button(key="delete_confirm_c-today").click().run()
            _assert_no_exception(at)
            assert at.session_state["current_conversation_id"] is None
            assert "c" not in at.query_params


def test_app_history_long_title_label() -> None:
    if AppTest is None:
        print("SKIP app smoke: streamlit.testing.v1.AppTest 不可用")
        return

    full_title = "1. *CPU* [磁盘] `code` <b> 这是一个非常非常长的会话标题"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db_path = str(Path(tmp) / "ui.db")
        seed = ConversationStore(db_path)
        try:
            seed.create_with_first_message(
                "c-special",
                full_title,
                "问题一",
            )
            seed.create_with_first_message(
                "c-new",
                "较新的会话",
                "问题二",
            )
        finally:
            seed.close()

        with _app_test_env(db_path) as at:
            _assert_no_exception(at)
            button = at.button(key="history_c-special")
            assert button.label.endswith("…")
            assert "\\*" in button.label
            assert "\\[" in button.label
            assert "\\`" in button.label
            assert button.proto.help == full_title


def main() -> None:
    tests = [
        test_app_empty_state,
        test_app_renders_persisted_trace,
        test_app_persists_live_trace,
        test_app_citations_and_feedback,
        test_app_history_search_rename_delete,
        test_app_history_long_title_label,
    ]
    for test in tests:
        test()
        print(f"OK {test.__name__}")
    print(f"\n{len(tests)} 个自检全部通过")


if __name__ == "__main__":
    main()
