import html
import json
import re
import time
import traceback
import uuid
from datetime import datetime, timedelta, timezone

# 在 LangChain / Agent 导入之前初始化 LangSmith tracing。
from utils.observability import (
    configure_langsmith,
    infer_intent_hint,
    infer_service_hint,
    new_trace_id,
)
from utils.path_tool import get_abs_path
from utils.trace_context import trace_context

configure_langsmith()

import streamlit as st

from agent.memory import ConversationStore
from agent.react_agent import ReactAgent


TOOL_LABELS = {
    "rag_summarize": "检索知识库",
    "get_target_service": "识别服务",
    "get_time_range": "识别时间范围",
    "fetch_alert_data": "查询告警",
    "fetch_metric_data": "查询指标",
    "fetch_log_summary": "查询日志",
    "fetch_service_topology": "查询服务拓扑",
    "fetch_change_events": "查询变更事件",
    "fetch_report_data": "聚合报告数据",
    "fill_context_for_report": "切换报告模式",
}

INTENT_LABELS = {
    "knowledge_qa": "知识问答",
    "incident_analysis": "故障分析",
    "report_generation": "报告生成",
    "topology_impact": "拓扑影响",
    "out_of_scope": "超出范围",
    "clarification": "需要澄清",
}


# ----------------------------
# 页面配置
# ----------------------------
logo_path = get_abs_path("docs/images/logo.png")
st.set_page_config(
    page_title="OpsPilot",
    page_icon=logo_path,
    layout="wide",
    initial_sidebar_state="expanded",
)
st.logo(logo_path, size="large")

AVATARS = {
    "user": ":material/account_circle:",
    "assistant": logo_path,
}


# ----------------------------
# 样式：极简 ChatGPT 风格 + 隐藏 Streamlit 默认元素
# ----------------------------
st.markdown("""
<style>
    /* 整体背景（DeepSeek 风格：通透白底 + 轻量蓝点缀） */
    .stApp {
        background: #FFFFFF;
    }

    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI",
            "PingFang SC", "Hiragino Sans GB", "Microsoft YaHei", sans-serif;
    }

    [data-testid="stDecoration"] {
        display: none !important;
    }

    #MainMenu {
        visibility: hidden !important;
    }

    footer {
        visibility: hidden !important;
    }

    /* header/toolbar 透明，尽量保持现有极简风格 */
    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stToolbar"] {
        background: transparent !important;
    }

    /* 隐藏不需要的工具栏按钮，但不要隐藏 stToolbar 本身 */
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"] {
        display: none !important;
    }

    /* 页面主体宽度 */
    .block-container {
        max-width: 860px;
        padding-top: 1.4rem;
        padding-bottom: 2.2rem;
    }

    html, body, [class*="css"] {
        color: #111827;
    }

    /* 侧边栏 */
    section[data-testid="stSidebar"] {
        background: #F7F8FA;
        border-right: 1px solid #EEF0F4;
        min-width: 282px !important;
        max-width: 282px !important;
    }

    .sidebar-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #1F2937;
        margin-bottom: 0.9rem;
        letter-spacing: -0.01em;
    }

    /* 主标题区 */
    .main-title {
        font-size: 1.95rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }

    .sub-title {
        font-size: 0.98rem;
        color: #4b5563;
        line-height: 1.7;
        margin-bottom: 0.6rem;
    }

    .brand-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin: 0.35rem 0 1rem;
    }

    .badge {
        display: inline-block;
        padding: 0.18rem 0.6rem;
        border-radius: 999px;
        background: #EEF3FF;
        color: #4D6BFE;
        border: 1px solid #DCE5FF;
        font-size: 0.76rem;
        font-weight: 600;
    }

    /* 引用角标 */
    .citation-pill {
        display: inline-block;
        padding: 0.02rem 0.4rem;
        margin: 0 0.1rem;
        border-radius: 999px;
        background: #EEF3FF;
        border: 1px solid #DCE5FF;
        color: #4D6BFE;
        font-size: 0.76rem;
        font-weight: 600;
        line-height: 1.3;
        vertical-align: 0.05em;
    }

    /* 历史分组与相对时间 */
    .history-group-title {
        margin: 0.85rem 0 0.35rem;
        font-size: 0.78rem;
        font-weight: 600;
        color: #6b7280;
    }

    .history-time {
        margin: 0 0 0.35rem 0.55rem;
        font-size: 0.72rem;
        line-height: 1.15;
        font-weight: 400;
        color: #6b7280;
    }

    /* 空状态 */
    .empty-wrap {
        text-align: center;
        padding-top: 2.5vh;
        margin-bottom: 1rem;
        color: #6b7280;
    }

    .empty-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #111827;
        margin-bottom: 0.6rem;
    }

    .empty-desc {
        font-size: 1rem;
        color: #6b7280;
        line-height: 1.7;
    }

    /* 隐藏 Markdown 标题自动附加的 "Link to heading" 锚点 */
    h4 [data-testid="stHeaderActionElements"],
    a[aria-label="Link to heading"] {
        display: none !important;
    }

    /* 消息区 */
    div[data-testid="stChatMessage"] {
        background: transparent;
        border: none;
        padding-top: 0.3rem;
        padding-bottom: 0.3rem;
        margin-bottom: 0.35rem;
    }

    div[data-testid="stChatMessageAvatarCustom"] svg {
        width: 1.15rem;
        height: 1.15rem;
    }

    /* 输入框区域 */
    .stChatInputContainer {
        background: #f7f7f8;
    }

    /* 历史记录说明 */
    .history-tip {
        font-size: 0.85rem;
        color: #6b7280;
        line-height: 1.6;
        margin-top: 0.8rem;
    }

    .quick-label {
        font-size: 0.92rem;
        font-weight: 600;
        color: #4b5563;
        margin-bottom: 0.75rem;
    }

    hr {
        border-color: #e5e7eb;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }

    /* 通用按钮 */
    div.stButton > button {
        width: 100%;
        border-radius: 14px;
        border: 1px solid #d1d5db;
        background: #ffffff;
        color: #111827;
        font-weight: 500;
        padding: 0.62rem 0.85rem;
        box-shadow: none;
    }

    div.stButton > button:hover {
        background: #f3f4f6;
        border-color: #c7cdd4;
        color: #111827;
    }

    /* 左侧历史小框按钮更像卡片 */
    section[data-testid="stSidebar"] div.stButton > button {
        text-align: left !important;
        justify-content: flex-start !important;
        border-radius: 12px;
        border: 1px solid #d7d9df;
        background: #f8f8fb;
        color: #111827;
        padding: 0.72rem 0.85rem;
        margin-bottom: 0.35rem;
        font-size: 0.92rem;
        min-height: 48px;
    }

    section[data-testid="stSidebar"] div.stButton > button:hover {
        background: #ECEFF5;
        border-color: transparent;
    }

    /* 会话行：标题占满剩余宽度，右侧固定 36px 菜单 */
    section[data-testid="stSidebar"] div[class*="st-key-conv_row_"] {
        align-items: center;
        gap: 0.35rem;
        min-width: 0;
        margin-bottom: 0.1rem;
    }
    section[data-testid="stSidebar"] div[class*="st-key-conv_row_"] > div {
        min-width: 0;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-conv_row_"] > div:first-child {
        flex: 1 1 0;
        min-width: 0;
    }

    /* 标题按钮：透明紧凑，label 单行省略 */
    section[data-testid="stSidebar"]
    div[class*="st-key-history_"] button {
        width: 100% !important;
        min-width: 0 !important;
        min-height: 2.25rem !important;
        height: 2.25rem !important;
        padding: 0.2rem 0.55rem !important;
        margin-bottom: 0 !important;
        border: 1px solid transparent !important;
        border-radius: 8px !important;
        background: transparent !important;
        color: #111827 !important;
        box-shadow: none !important;
        justify-content: flex-start !important;
        text-align: left !important;
        overflow: hidden;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-history_"] button:hover {
        background: #e3e4e9 !important;
        border-color: transparent !important;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-history_"] button > div {
        width: 100% !important;
        justify-content: flex-start !important;
        text-align: left !important;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-history_"] button
    div[data-testid="stMarkdownContainer"] {
        flex: 1 1 auto;
        min-width: 0;
        overflow: hidden;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-history_"] button p {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        margin: 0;
        text-align: left !important;
    }

    /* 三点菜单触发器 */
    section[data-testid="stSidebar"] div[class*="st-key-conv_menu_"] {
        flex: 0 0 auto;
        width: 2.25rem;
        min-width: 2.25rem;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-conv_menu_"] button[data-testid="stPopoverButton"] {
        width: 2.25rem !important;
        min-width: 2.25rem !important;
        height: 2.25rem !important;
        min-height: 2.25rem !important;
        padding: 0 !important;
        border: none !important;
        border-radius: 8px !important;
        background: transparent !important;
        color: #6b7280 !important;
        box-shadow: none !important;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-conv_menu_"] button[data-testid="stPopoverButton"]:hover {
        background: #e3e4e9 !important;
        color: #111827 !important;
    }

    /* 当前选中会话 */
    .active-history {
        min-width: 0;
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
        color: #3B5BDB;
        font-size: 0.9rem;
        font-weight: 600;
        background: #EEF3FF;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 0.45rem 0.6rem;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-conv_row_"]:has(.active-history) {
        background: #EEF3FF;
        border: 1px solid transparent;
        border-radius: 10px;
        padding: 0.2rem 0.3rem;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-conv_row_"]:has(.active-history) .active-history {
        background: transparent;
        border: 0;
        border-radius: 0;
        padding: 0;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-conv_row_"]:has(.active-history)
    div[data-testid="stCaptionContainer"] {
        margin-left: 0;
    }

    /* 行内重命名按钮 */
    section[data-testid="stSidebar"]
    div[class*="st-key-rename_save_"] button,
    section[data-testid="stSidebar"]
    div[class*="st-key-rename_cancel_"] button {
        width: auto !important;
        min-width: 2.8rem !important;
        min-height: 2.2rem !important;
        height: 2.2rem;
        padding: 0 0.5rem !important;
        margin-bottom: 0 !important;
        border-radius: 8px;
        font-size: 0.82rem;
        white-space: nowrap;
    }

    /* Popover 菜单在 portal 中，使用全局选择器 */
    div[data-testid="stPopoverBody"] {
        padding: 0.3rem !important;
        min-width: 9rem;
    }
    div[data-testid="stPopoverBody"] div[data-testid="stButton"] > button {
        width: 100% !important;
        min-height: 2.2rem !important;
        padding: 0.35rem 0.6rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        border: none !important;
        border-radius: 8px !important;
        background: transparent !important;
        box-shadow: none !important;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }
    div[data-testid="stPopoverBody"] div[data-testid="stButton"] > button:hover {
        background: #f3f4f6 !important;
    }
    div[data-testid="stPopoverBody"]
    div[class*="st-key-conv_delete_"] button {
        color: #b91c1c !important;
    }

    /* 新建对话按钮 */
    .new-chat-wrap {
        margin-bottom: 0.8rem;
    }

    /* 常用问题按钮更宽更长 */
    .quick-question-note {
        font-size: 0.88rem;
        color: #6b7280;
        margin-bottom: 0.8rem;
    }
    /* =========================================================
       DeepSeek 网页问答风格增强（2026-12-15）
       ========================================================= */

    /* 页面底部与聊天输入区 */
    [data-testid="stAppViewContainer"] {
        background: #FFFFFF;
    }
    [data-testid="stBottom"] {
        background: linear-gradient(
            180deg,
            rgba(255, 255, 255, 0) 0%,
            #FFFFFF 16%,
            #FFFFFF 100%
        );
    }
    [data-testid="stBottom"] > div {
        background: transparent;
    }
    [data-testid="stBottomBlockContainer"] {
        max-width: 860px;
        padding-bottom: 1.05rem;
    }
    [data-testid="stBottomBlockContainer"]::after {
        content: "内容由 AI 生成，仅供参考";
        display: block;
        text-align: center;
        font-size: 0.72rem;
        color: #A0A6B1;
        margin-top: 0.42rem;
        letter-spacing: 0.01em;
    }
    [data-testid="stBottomBlockContainer"] .stChatInputContainer {
        background: transparent !important;
    }
    [data-testid="stChatInput"] {
        background: #FFFFFF !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 24px !important;
        box-shadow: 0 6px 24px rgba(15, 23, 42, 0.07) !important;
        padding: 0.32rem 0.42rem !important;
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: #B9C8FF !important;
        box-shadow: 0 6px 28px rgba(77, 107, 254, 0.14) !important;
    }
    [data-testid="stChatInput"] > div {
        background: transparent !important;
    }
    [data-testid="stChatInputTextArea"] {
        background: transparent !important;
        color: #1F2937 !important;
        font-size: 0.95rem !important;
        line-height: 1.55 !important;
        padding: 0.42rem 0.5rem !important;
    }
    [data-testid="stChatInputTextArea"]::placeholder {
        color: #9CA3AF !important;
    }
    [data-testid="stChatInputSubmitButton"] {
        background: #4D6BFE !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 50% !important;
        width: 2.05rem !important;
        height: 2.05rem !important;
        min-width: 2.05rem !important;
        min-height: 2.05rem !important;
        box-shadow: 0 2px 8px rgba(77, 107, 254, 0.28) !important;
    }
    [data-testid="stChatInputSubmitButton"]:hover {
        background: #3B5BDB !important;
    }
    [data-testid="stChatInputSubmitButton"] svg {
        fill: #FFFFFF !important;
    }

    /* 欢迎页 */
    .welcome-hero {
        text-align: center;
        padding: 7vh 0 1.1rem;
    }
    .welcome-mark {
        width: 54px;
        height: 54px;
        line-height: 54px;
        margin: 0 auto 0.9rem;
        border-radius: 18px;
        background: linear-gradient(135deg, #4D6BFE, #7B93FF);
        color: #FFFFFF;
        font-size: 1.65rem;
        box-shadow: 0 10px 28px rgba(77, 107, 254, 0.22);
    }
    .welcome-hero .main-title {
        font-size: 1.85rem;
        margin-bottom: 0.35rem;
    }
    .welcome-hero .sub-title {
        margin: 0 auto 0.55rem;
        max-width: 620px;
    }
    .welcome-hero .brand-badges {
        justify-content: center;
        margin-bottom: 1.25rem;
    }
    .welcome-hero .empty-title {
        font-size: 1.28rem;
        font-weight: 650;
        margin: 0.15rem 0 0.35rem;
        color: #1F2937;
    }
    .welcome-hero .empty-desc {
        font-size: 0.92rem;
        color: #8A909C;
        line-height: 1.6;
    }
    .empty-wrap {
        padding-top: 0;
    }

    /* 欢迎页能力卡片 */
    div[data-testid="stVerticalBlockBorderWrapper"]:has(
        div[class*="st-key-quick_q_"]
    ) {
        border: 1px solid #EEF0F4 !important;
        border-radius: 16px !important;
        background: #FFFFFF !important;
        padding: 0.55rem 0.7rem 0.35rem !important;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
        transition: border-color 0.15s ease, box-shadow 0.15s ease,
            transform 0.15s ease;
    }
    div[data-testid="stVerticalBlockBorderWrapper"]:has(
        div[class*="st-key-quick_q_"]
    ):hover {
        border-color: #BFD0FF !important;
        box-shadow: 0 8px 24px rgba(77, 107, 254, 0.10);
        transform: translateY(-1px);
    }
    div[class*="st-key-quick_card_"] h4 {
        font-size: 0.95rem !important;
        font-weight: 650 !important;
        color: #1F2937;
        margin-bottom: 0.08rem !important;
    }
    div[class*="st-key-quick_card_"] [data-testid="stCaptionContainer"] {
        color: #8A909C;
        font-size: 0.78rem;
    }
    div[class*="st-key-quick_q_"] button {
        width: 100% !important;
        min-height: auto !important;
        margin: 0 !important;
        padding: 0.25rem 0.1rem 0.28rem !important;
        justify-content: flex-start !important;
        text-align: left !important;
        border: none !important;
        border-radius: 8px !important;
        background: transparent !important;
        box-shadow: none !important;
        color: #5B6472 !important;
        font-size: 0.84rem !important;
        font-weight: 500 !important;
    }
    div[class*="st-key-quick_q_"] button:hover {
        color: #4D6BFE !important;
        background: transparent !important;
    }

    /* 聊天顶部紧凑标题条 */
    .chat-topbar {
        display: flex;
        align-items: center;
        gap: 0.55rem;
        padding: 0.1rem 0 0.8rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid #F1F3F6;
    }
    .chat-topbar-brand {
        font-size: 0.92rem;
        font-weight: 700;
        color: #1F2937;
        letter-spacing: -0.01em;
    }
    .chat-topbar-model {
        font-size: 0.72rem;
        font-weight: 600;
        color: #4D6BFE;
        background: #EEF3FF;
        border: 1px solid #DCE5FF;
        border-radius: 999px;
        padding: 0.12rem 0.5rem;
    }
    .stApp:has(.deepseek-chat-mode) .block-container {
        padding-top: 0.85rem;
    }

    /* 消息区：统一去掉 Streamlit 默认气泡感 */
    div[data-testid="stChatMessage"] {
        background: transparent !important;
        border: none !important;
        padding: 0.32rem 0 !important;
        gap: 0.68rem;
        align-items: flex-start;
    }
    /* 用户消息：右侧浅蓝圆角气泡，隐藏头像 */
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageAvatarCustom"],
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageAvatarUser"],
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageAvatarImage"],
    div[class*="st-key-msg_live_user"] div[data-testid="stChatMessageAvatarCustom"],
    div[class*="st-key-msg_live_user"] div[data-testid="stChatMessageAvatarUser"],
    div[class*="st-key-msg_live_user"] div[data-testid="stChatMessageAvatarImage"] {
        display: none !important;
    }
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessage"],
    div[class*="st-key-msg_live_user"] div[data-testid="stChatMessage"] {
        justify-content: flex-end;
        gap: 0;
    }
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageContent"],
    div[class*="st-key-msg_live_user"] div[data-testid="stChatMessageContent"] {
        flex: 0 1 auto !important;
        flex-grow: 0 !important;
        width: fit-content !important;
        max-width: 78% !important;
        min-width: 0 !important;
        margin: 0 0 0 auto !important;
        background: #EFF4FF;
        color: #1F2937;
        border: 1px solid #E1EAFF;
        border-radius: 18px !important;
        padding: 9px 15px !important;
        line-height: 1.65;
        font-size: 0.95rem;
        text-align: left;
        box-shadow: 0 1px 2px rgba(77, 107, 254, 0.05);
        align-self: center;
    }
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageContent"]
    [data-testid="stMarkdown"],
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageContent"]
    [data-testid="stMarkdownContainer"],
    div[class*="st-key-msg_live_user"]
    div[data-testid="stChatMessageContent"] [data-testid="stMarkdown"],
    div[class*="st-key-msg_live_user"]
    div[data-testid="stChatMessageContent"]
    [data-testid="stMarkdownContainer"] {
        width: auto !important;
        max-width: 100% !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[class*="st-key-msg_user_"] div[data-testid="stChatMessageContent"] p,
    div[class*="st-key-msg_live_user"] div[data-testid="stChatMessageContent"] p {
        margin: 0 !important;
    }
    /* 助手消息：左侧无气泡正文 + 小圆角 logo */
    div[class*="st-key-msg_assistant_"] div[data-testid="stChatMessageAvatarCustom"],
    div[class*="st-key-msg_assistant_"] div[data-testid="stChatMessageAvatarAssistant"],
    div[class*="st-key-msg_assistant_"] div[data-testid="stChatMessageAvatarImage"],
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stChatMessageAvatarCustom"],
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stChatMessageAvatarAssistant"],
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stChatMessageAvatarImage"] {
        width: 1.9rem !important;
        height: 1.9rem !important;
        min-width: 1.9rem !important;
        border-radius: 50% !important;
        overflow: hidden;
        border: 1px solid #E6E9F2;
        background: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-top: 0.15rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.08);
    }
    div[class*="st-key-msg_assistant_"]
    div[data-testid="stChatMessageAvatarCustom"] img,
    div[class*="st-key-msg_assistant_"]
    div[data-testid="stChatMessageAvatarImage"] img,
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stChatMessageAvatarCustom"] img,
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stChatMessageAvatarImage"] img {
        object-fit: contain;
    }
    div[class*="st-key-msg_assistant_"] div[data-testid="stChatMessageContent"],
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stChatMessageContent"] {
        flex: 1 1 auto !important;
        width: auto !important;
        max-width: 100% !important;
        min-width: 0 !important;
        margin: 0 !important;
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        box-shadow: none !important;
        color: #1F2937;
        font-size: 0.95rem;
        line-height: 1.78;
    }
    div[data-testid="stChatMessageContent"] .stMarkdown p {
        margin-bottom: 0.62rem;
    }
    div[data-testid="stChatMessageContent"] code {
        background: #F4F5F7;
        border-radius: 6px;
        padding: 0.08rem 0.3rem;
        font-size: 0.86em;
    }
    div[data-testid="stChatMessageContent"] pre {
        border: 1px solid #EEF0F4 !important;
        border-radius: 14px !important;
        background: #F8F9FB !important;
    }
    /* 回答反馈与折叠区（轨迹/参考资料） */
    div[data-testid="stFeedback"] {
        margin: 0.45rem 0 0.15rem !important;
        opacity: 0.78;
    }
    div[data-testid="stFeedback"] button {
        border-radius: 8px !important;
        padding: 0.12rem !important;
    }
    div[class*="st-key-msg_assistant_"] div[data-testid="stExpander"],
    div[class*="st-key-msg_live_assistant"] div[data-testid="stExpander"] {
        border: 1px solid #EEF0F4 !important;
        border-radius: 14px !important;
        background: #F9FAFC !important;
        margin-top: 0.5rem;
        overflow: hidden;
    }
    div[class*="st-key-msg_assistant_"]
    div[data-testid="stExpander"] summary,
    div[class*="st-key-msg_live_assistant"]
    div[data-testid="stExpander"] summary {
        font-size: 0.83rem !important;
        color: #6B7280 !important;
    }
    div[data-testid="stStatusWidget"] {
        border: 1px solid #EEF0F4 !important;
        border-radius: 14px !important;
        background: #F9FAFC !important;
    }

    /* 侧边栏 DeepSeek 风格细节 */
    section[data-testid="stSidebar"] hr {
        margin: 0.7rem 0 0.65rem;
        border-color: #E9ECF2;
    }
    section[data-testid="stSidebar"] div[class*="st-key-new_chat_btn"] button {
        background: #4D6BFE !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 14px !important;
        font-weight: 600 !important;
        min-height: 44px !important;
        padding: 0.55rem 0.85rem !important;
        box-shadow: 0 4px 14px rgba(77, 107, 254, 0.18) !important;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-new_chat_btn"] button:hover {
        background: #3B5BDB !important;
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stTextInput"] input {
        background: #F0F2F6 !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        color: #374151 !important;
        font-size: 0.86rem !important;
        padding: 0.42rem 0.65rem !important;
    }
    section[data-testid="stSidebar"] div[data-testid="stTextInput"] input:focus {
        background: #FFFFFF !important;
        border-color: #C7D5FF !important;
        box-shadow: 0 0 0 3px rgba(77, 107, 254, 0.10) !important;
    }
    section[data-testid="stSidebar"]
    div[class*="st-key-history_"] button:hover {
        background: #ECEFF5 !important;
    }
    .history-tip {
        font-size: 0.72rem;
        color: #A0A6B1;
        line-height: 1.45;
        margin-top: 0.7rem;
    }
    .sidebar-footer {
        display: flex;
        align-items: center;
        gap: 0.6rem;
        margin-top: 1rem;
        padding: 0.68rem 0.35rem 0.1rem;
        border-top: 1px solid #E9ECF2;
    }
    .sidebar-avatar {
        width: 1.9rem;
        height: 1.9rem;
        min-width: 1.9rem;
        border-radius: 50%;
        background: linear-gradient(135deg, #4D6BFE, #7B93FF);
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 0.82rem;
        font-weight: 700;
    }
    .sidebar-user-name {
        font-size: 0.84rem;
        font-weight: 600;
        color: #374151;
        line-height: 1.2;
    }
    .sidebar-user-meta {
        font-size: 0.72rem;
        color: #9CA3AF;
        margin-top: 0.12rem;
    }
</style>
""", unsafe_allow_html=True)


# ----------------------------
# 初始化：会话库 / Agent（进程级单例）
# ----------------------------
@st.cache_resource
def get_conversation_store() -> ConversationStore:
    return ConversationStore()


@st.cache_resource
def get_react_agent() -> ReactAgent:
    return ReactAgent(enable_memory=True)


store = get_conversation_store()
agent = get_react_agent()

if "current_conversation_id" not in st.session_state:
    st.session_state["current_conversation_id"] = None

if "pending_prompt" not in st.session_state:
    st.session_state["pending_prompt"] = None

if "rename_conversation_id" not in st.session_state:
    st.session_state["rename_conversation_id"] = None

if "delete_conversation_id" not in st.session_state:
    st.session_state["delete_conversation_id"] = None

# 在创建任何 widget 之前清理上次编辑残留的输入框状态。
_active_rename_id = st.session_state.get("rename_conversation_id")
for _state_key in list(st.session_state.keys()):
    if (
        _state_key.startswith("rename_input_")
        and _state_key != f"rename_input_{_active_rename_id}"
    ):
        st.session_state.pop(_state_key, None)

# 只在浏览器会话的第一次 rerun 恢复当前会话：
# 用户点“新建对话”后，不能被后续 rerun 自动拉回旧会话。
if not st.session_state.get("_conversation_restored"):
    raw_conversation_id = st.query_params.get("c")
    if isinstance(raw_conversation_id, list):
        raw_conversation_id = raw_conversation_id[0] if raw_conversation_id else None

    if raw_conversation_id and store.conversation_exists(raw_conversation_id):
        st.session_state["current_conversation_id"] = raw_conversation_id
    else:
        conversations = store.list_conversations()
        latest = max(
            conversations,
            key=lambda item: item.get("updated_at", ""),
            default=None,
        )
        st.session_state["current_conversation_id"] = (
            latest["id"] if latest else None
        )
    st.session_state["_conversation_restored"] = True

# 当前会话可能已被外部删除，回退到“新建对话”状态
current_id = st.session_state["current_conversation_id"]
if current_id and not store.conversation_exists(current_id):
    st.session_state["current_conversation_id"] = None
    if "c" in st.query_params:
        del st.query_params["c"]


def get_current_conversation():
    conv_id = st.session_state["current_conversation_id"]
    if not conv_id:
        return None
    conversation = store.get_conversation(conv_id)
    if conversation is None:
        st.session_state["current_conversation_id"] = None
    return conversation


def build_title(prompt: str) -> str:
    title = prompt.strip().replace("\n", " ")
    if not title:
        return "新对话"
    return title[:22] + ("..." if len(title) > 22 else "")


HISTORY_TITLE_MAX_CHARS = 18
_MARKDOWN_ESCAPE_RE = re.compile(
    r"([\\`*_{}\[\]()#+\-.!|>~$<>])"
)


def normalize_title(title: str) -> str:
    text = (title or "").replace("\r", " ").replace("\n", " ").strip()
    return text or "新对话"


def truncate_title(
    title: str,
    limit: int = HISTORY_TITLE_MAX_CHARS,
) -> str:
    text = normalize_title(title)
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "…"


def escape_markdown(text: str) -> str:
    """按钮 label 按 Markdown 渲染，标题中的特殊字符需要转义。"""
    return _MARKDOWN_ESCAPE_RE.sub(r"\\\1", text)


def create_new_conversation():
    st.session_state["current_conversation_id"] = None
    st.session_state["pending_prompt"] = None
    st.session_state["rename_conversation_id"] = None
    st.session_state["delete_conversation_id"] = None
    if "c" in st.query_params:
        del st.query_params["c"]


def open_conversation(conversation_id: str):
    st.session_state["current_conversation_id"] = conversation_id
    st.session_state["pending_prompt"] = None
    st.session_state["rename_conversation_id"] = None
    st.session_state["delete_conversation_id"] = None
    st.query_params["c"] = conversation_id


def ensure_conversation(prompt: str) -> str:
    """返回当前会话 id；首条消息时原子创建会话。"""
    conversation_id = st.session_state["current_conversation_id"]
    if conversation_id and store.conversation_exists(conversation_id):
        store.add_message(conversation_id, "user", prompt)
        return conversation_id

    conversation_id = str(uuid.uuid4())
    store.create_with_first_message(
        conversation_id,
        build_title(prompt),
        prompt,
    )
    st.session_state["current_conversation_id"] = conversation_id
    st.query_params["c"] = conversation_id
    return conversation_id


# ----------------------------
# 历史分组与相对时间
# ----------------------------
def _parse_utc(value: str | None) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip())
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def conversation_group(updated_at: str) -> str:
    parsed = _parse_utc(updated_at)
    if parsed is None:
        return "更早"
    local_date = parsed.astimezone().date()
    today = datetime.now().astimezone().date()
    if local_date == today:
        return "今天"
    if local_date == today - timedelta(days=1):
        return "昨天"
    return "更早"


def format_relative_time(updated_at: str) -> str:
    parsed = _parse_utc(updated_at)
    if parsed is None:
        return ""
    seconds = max(
        0,
        int((datetime.now(timezone.utc) - parsed).total_seconds()),
    )
    if seconds < 60:
        return "刚刚"
    if seconds < 3600:
        return f"{seconds // 60} 分钟前"
    if seconds < 86400:
        return f"{seconds // 3600} 小时前"
    if seconds < 172800:
        return "昨天"
    if seconds < 7 * 86400:
        return f"{seconds // 86400} 天前"
    return parsed.astimezone().strftime("%Y-%m-%d")


# ----------------------------
# 分析轨迹：只存路由/工具/错误，不存 token 和工具结果
# ----------------------------
TRACE_SCHEMA_VERSION = 1
MAX_TRACE_EVENTS = 60
MAX_TRACE_ERROR_CHARS = 500


def _now_ms() -> int:
    return int(time.time() * 1000)


def _append_trace(events: list[dict], event: dict) -> None:
    if len(events) < MAX_TRACE_EVENTS:
        events.append(event)


def intent_label(
    intent: str | None,
    pending_intent: str | None = None,
) -> str:
    if intent == "clarification" and pending_intent:
        pending_label = INTENT_LABELS.get(pending_intent, "未识别")
        return f"需要澄清（待补充：{pending_label}）"
    return INTENT_LABELS.get(intent, "未识别")


def serialize_trace(events: list[dict]) -> str | None:
    try:
        return json.dumps(
            events,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        traceback.print_exc()
        return None


def render_trace(events: list[dict]) -> None:
    if not events:
        return

    meta = next(
        (event for event in events if event.get("type") == "meta"),
        {},
    )
    trace_id = meta.get("trace_id")
    start_ts = meta.get("ts_ms")

    with st.expander("本次分析轨迹", expanded=False):
        if trace_id:
            st.markdown(f"`trace_id`: `{trace_id}`")

        for event in events:
            if not isinstance(event, dict):
                continue
            event_type = event.get("type")
            if event_type == "meta":
                continue

            offset = ""
            ts_ms = event.get("ts_ms")
            if isinstance(ts_ms, int) and isinstance(start_ts, int):
                offset = f"+{max(0, ts_ms - start_ts) / 1000:.2f}s "

            if event_type == "route":
                st.markdown(
                    f"- {offset}意图："
                    f"**{intent_label(event.get('intent'), event.get('pending_intent'))}**"
                    f" · 服务：{event.get('service_name') or '未指定'}"
                    f" · 时间：{event.get('time_range') or '未指定'}"
                )
            elif event_type == "tool_start":
                label = event.get("label") or event.get("name") or "未知工具"
                st.markdown(f"- {offset}开始调用：**{label}**")
            elif event_type == "tool_end":
                label = event.get("label") or event.get("name") or "未知工具"
                raw_name = event.get("name") or "unknown_tool"
                if event.get("skipped"):
                    result = "已跳过（循环护栏）"
                else:
                    result = "成功" if event.get("ok") else "失败"
                elapsed = event.get("elapsed_ms")
                elapsed_text = (
                    f" · {elapsed} ms" if isinstance(elapsed, int) else ""
                )
                st.markdown(
                    f"- {offset}{result}：**{label}**"
                    f"（`{raw_name}`）{elapsed_text}"
                )
            elif event_type == "error":
                st.error(
                    f"{event.get('error_type') or '错误'}："
                    f"{event.get('message') or ''}"
                )


# ----------------------------
# 参考资料与引用角标
# ----------------------------
MAX_SOURCES = 10
MAX_SOURCE_TEXT_CHARS = 200

_CITATION_RE = re.compile(
    r"[\[【]\s*(?:参考资料)?\s*(\d{1,2})\s*[\]】](?!\()"
)
_PROTECTED_CODE_RE = re.compile(
    r"(```.*?```|~~~.*?~~~|`[^`\n]*`)",
    re.DOTALL,
)
_TRAILING_MODEL_SOURCES_RE = re.compile(
    r"\n[ \t]*参考资料[ \t]*[:：][ \t]*\n"
    r"(?:[ \t]*\[[^\]\n]+\][^\n]*(?:\n|$))+\s*\Z"
)
_FEEDBACK_TO_UI = {"up": 1, "down": 0}
_UI_TO_FEEDBACK = {1: "up", 0: "down"}


def _safe_source_text(value: object) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip()[:MAX_SOURCE_TEXT_CHARS]


def normalize_sources(raw_sources: object) -> list[dict]:
    if not isinstance(raw_sources, list):
        return []
    merged: dict[tuple[str, str, str], dict] = {}
    for item in raw_sources:
        if not isinstance(item, dict):
            continue
        title = _safe_source_text(item.get("title"))
        if not title:
            continue
        section = _safe_source_text(item.get("section")) or "正文"
        file_name = _safe_source_text(item.get("file")) or "-"
        raw_indices = item.get("indices")
        if not isinstance(raw_indices, list):
            continue
        indices = sorted(
            {
                int(index)
                for index in raw_indices
                if isinstance(index, int) and 1 <= index <= 99
            }
        )
        if not indices:
            continue
        key = (title, section, file_name)
        if key not in merged:
            merged[key] = {
                "indices": indices,
                "title": title,
                "section": section,
                "file": file_name,
            }
        else:
            merged[key]["indices"] = sorted(
                set(merged[key]["indices"]) | set(indices)
            )
    return list(merged.values())[:MAX_SOURCES]


def collect_sources(events: list[dict]) -> list[dict]:
    merged: list[dict] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("type") != "tool_end":
            continue
        merged.extend(normalize_sources(event.get("sources")))
    return normalize_sources(merged)


def _escape_markup(text: str) -> str:
    # 只转义能构造标签的 & 和 <，保留 > 以免破坏 Markdown 引用块。
    return text.replace("&", "&amp;").replace("<", "&lt;")


def _pillify(segment: str) -> str:
    escaped = _escape_markup(segment)
    return _CITATION_RE.sub(
        lambda match: (
            '<span class="citation-pill">'
            f"[{match.group(1)}]"
            "</span>"
        ),
        escaped,
    )


def style_citations(content: str) -> str:
    """把正文中的引用编号替换为 HTML 角标；代码块保持原样。"""
    parts = _PROTECTED_CODE_RE.split(content)
    for index in range(0, len(parts), 2):
        parts[index] = _pillify(parts[index])
    return "".join(parts)


def strip_model_sources_block(content: str) -> str:
    return _TRAILING_MODEL_SOURCES_RE.sub("", content).rstrip()


def render_references(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander("参考资料", expanded=False):
        for source in sources:
            indices = "、".join(
                f"[{index}]" for index in source["indices"]
            )
            st.markdown(
                f"- **{indices}** {source['title']} / "
                f"{source['section']}（{source['file']}）"
            )


def render_feedback(message: dict) -> None:
    message_id = message.get("id")
    if not isinstance(message_id, int):
        return
    stored = message.get("feedback")
    if stored not in ("up", "down"):
        stored = None
    value = st.feedback(
        "thumbs",
        key=f"feedback_{message_id}",
        default=_FEEDBACK_TO_UI.get(stored),
    )
    selected = _UI_TO_FEEDBACK.get(value)
    if selected != stored:
        store.set_message_feedback(message_id, selected)


def render_message(message: dict, *, index: int | None = None) -> None:
    role = message.get("role", "assistant")
    events = message.get("events") or []
    message_key = message.get("id")
    if message_key is None:
        message_key = index if index is not None else uuid.uuid4().hex[:8]
    with st.container(key=f"msg_{role}_{message_key}"):
        with st.chat_message(role, avatar=AVATARS.get(role)):
            content = message.get("content", "")
            if role != "assistant":
                st.markdown(content)
                return

            sources = collect_sources(events)
            if sources:
                content = strip_model_sources_block(content)
            st.markdown(style_citations(content), unsafe_allow_html=True)
            render_feedback(message)
            render_references(sources)
            render_trace(events)


# ----------------------------
# 删除确认对话框
# ----------------------------
def _clear_pending_delete() -> None:
    st.session_state.pop("delete_conversation_id", None)


@st.dialog("删除会话", width="small", on_dismiss=_clear_pending_delete)
def _show_delete_dialog(conversation_id: str, title: str) -> None:
    st.markdown(
        "确定删除会话"
        f"「{escape_markdown(title)}」及其全部分析记录？"
        "此操作不可撤销。"
    )
    cancel_col, confirm_col = st.columns(2)
    if cancel_col.button(
        "取消",
        key=f"delete_cancel_{conversation_id}",
        width="stretch",
    ):
        _clear_pending_delete()
        st.rerun()
    if confirm_col.button(
        "删除",
        key=f"delete_confirm_{conversation_id}",
        width="stretch",
        type="primary",
    ):
        store.delete_conversation(conversation_id)
        if (
            st.session_state.get("rename_conversation_id")
            == conversation_id
        ):
            st.session_state["rename_conversation_id"] = None
        if (
            st.session_state.get("current_conversation_id")
            == conversation_id
        ):
            create_new_conversation()
        _clear_pending_delete()
        st.rerun()


# ----------------------------
# 左侧历史栏
# ----------------------------
with st.sidebar:
    st.markdown('<div class="sidebar-title">OpsPilot</div>', unsafe_allow_html=True)

    if st.button("＋ 新建对话", key="new_chat_btn"):
        create_new_conversation()
        st.rerun()

    st.markdown("---")

    search_query = st.text_input(
        "搜索会话",
        key="history_search",
        placeholder="按标题搜索",
        max_chars=100,
        label_visibility="collapsed",
    )
    conversations = store.list_conversations(search_query or None)
    current_id = st.session_state["current_conversation_id"]

    groups: dict[str, list[dict]] = {
        "置顶": [],
        "今天": [],
        "昨天": [],
        "更早": [],
    }
    for conversation in conversations:
        if conversation.get("pinned"):
            groups["置顶"].append(conversation)
        else:
            groups[
                conversation_group(conversation.get("updated_at", ""))
            ].append(conversation)

    if not conversations:
        st.caption(
            "没有匹配的会话"
            if (search_query or "").strip()
            else "暂无历史会话"
        )

    for group_name in ("置顶", "今天", "昨天", "更早"):
        items = groups[group_name]
        if not items:
            continue
        st.markdown(
            f'<div class="history-group-title">{group_name}</div>',
            unsafe_allow_html=True,
        )
        for conversation in items:
            cid = conversation["id"]
            raw_title = conversation["title"] or "新对话"
            display_title = normalize_title(raw_title)
            relative = format_relative_time(
                conversation.get("updated_at", "")
            )
            pinned = bool(conversation.get("pinned"))
            is_renaming = (
                st.session_state.get("rename_conversation_id") == cid
            )

            with st.container(
                horizontal=True,
                wrap=False,
                vertical_alignment="center",
                gap="small",
                key=f"conv_row_{cid}",
            ):
                if is_renaming:
                    new_title = st.text_input(
                        "会话标题",
                        value=raw_title,
                        key=f"rename_input_{cid}",
                        max_chars=100,
                        label_visibility="collapsed",
                        width="stretch",
                    )
                    if st.button(
                        "保存",
                        key=f"rename_save_{cid}",
                        width="content",
                    ):
                        cleaned = (new_title or "").strip()
                        if cleaned and cleaned != raw_title:
                            store.update_title(cid, cleaned)
                        st.session_state["rename_conversation_id"] = None
                        st.rerun()
                    if st.button(
                        "取消",
                        key=f"rename_cancel_{cid}",
                        width="content",
                    ):
                        st.session_state["rename_conversation_id"] = None
                        st.rerun()
                else:
                    if cid == current_id:
                        st.markdown(
                            '<div class="active-history" '
                            f'title="{html.escape(display_title, quote=True)}">'
                            f"{html.escape(truncate_title(display_title))}"
                            "</div>",
                            unsafe_allow_html=True,
                        )
                    else:
                        if st.button(
                            escape_markdown(
                                truncate_title(display_title)
                            ),
                            key=f"history_{cid}",
                            width="stretch",
                            wrap=False,
                            help=display_title,
                            icon=(
                                ":material/push_pin:"
                                if pinned
                                else None
                            ),
                        ):
                            open_conversation(cid)
                            st.rerun()

                    with st.popover(
                        ":material/more_horiz:",
                        key=f"conv_menu_{cid}",
                        width=36,
                        help="会话操作",
                    ):
                        if st.button(
                            "重命名",
                            key=f"conv_rename_{cid}",
                            icon=":material/edit:",
                            width="stretch",
                        ):
                            st.session_state["rename_conversation_id"] = cid
                            st.rerun()
                        if st.button(
                            "取消置顶" if pinned else "置顶",
                            key=f"conv_pin_{cid}",
                            icon=(
                                ":material/keep_off:"
                                if pinned
                                else ":material/push_pin:"
                            ),
                            width="stretch",
                        ):
                            store.set_conversation_pinned(cid, not pinned)
                            st.rerun()
                        if st.button(
                            "删除",
                            key=f"conv_delete_{cid}",
                            icon=":material/delete:",
                            width="stretch",
                        ):
                            st.session_state["delete_conversation_id"] = cid

            if relative:
                st.markdown(
                    f'<div class="history-time">'
                    f"{html.escape(relative)}</div>",
                    unsafe_allow_html=True,
                )

    pending_delete_id = st.session_state.get("delete_conversation_id")
    if pending_delete_id:
        pending = store.get_conversation(pending_delete_id)
        if pending is None:
            _clear_pending_delete()
        else:
            _show_delete_dialog(
                pending["id"],
                pending["title"] or "新对话",
            )

    st.markdown(
        '<div class="history-tip">'
        "支持按标题搜索、置顶、重命名和删除；"
        "删除会同时清理该会话的分析记忆。"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="sidebar-footer">
            <div class="sidebar-avatar">O</div>
            <div class="sidebar-user">
                <div class="sidebar-user-name">本地工作区</div>
                <div class="sidebar-user-meta">OpsPilot · Local</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------
# 右侧主聊天区
# ----------------------------
current_conv = get_current_conversation()
messages = current_conv["messages"] if current_conv else []

if len(messages) == 0:
    st.markdown(
        """
        <div class="welcome-hero">
            <div class="welcome-mark">✦</div>
            <div class="main-title">OpsPilot · 企业 AIOps 智能体</div>
            <div class="sub-title">
                面向运维知识问答、故障分析、运行报告与拓扑影响评估的智能助手。
            </div>
            <div class="brand-badges">
                <span class="badge">DeepSeek Flash</span>
                <span class="badge">LangGraph Router</span>
                <span class="badge">RAG + Rerank</span>
            </div>
            <div class="empty-title">有什么可以帮你？</div>
            <div class="empty-desc">
                选择下方能力卡片，或直接在输入框描述你的运维问题。
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    capabilities = [
        (
            ":material/menu_book:",
            "知识问答",
            "排查思路、SOP 与原理讲解",
            "CPU 使用率过高一般怎么排查",
        ),
        (
            ":material/monitor_heart:",
            "故障分析",
            "告警、指标、日志联合定位",
            "分析一下 order-service 最近1小时的异常情况",
        ),
        (
            ":material/description:",
            "报告生成",
            "汇总服务运行情况并生成报告",
            "生成 inventory-service 本月运行报告",
        ),
        (
            ":material/hub:",
            "拓扑影响",
            "查看上下游依赖与影响范围",
            "order-service 故障会影响哪些上下游服务",
        ),
    ]

    card_columns = st.columns(2, gap="medium")
    for index, (icon, title, description, example_prompt) in enumerate(
        capabilities
    ):
        with card_columns[index % 2]:
            with st.container(border=True, key=f"quick_card_{index + 1}"):
                st.markdown(f"#### {icon} {title}")
                st.caption(description)
                if st.button(example_prompt, key=f"quick_q_{index + 1}"):
                    st.session_state["pending_prompt"] = example_prompt
                    st.rerun()
else:
    st.markdown(
        """
        <div class="deepseek-chat-mode"></div>
        <div class="chat-topbar">
            <span class="chat-topbar-brand">OpsPilot</span>
            <span class="chat-topbar-model">DeepSeek Flash</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ----------------------------
# 展示当前会话消息
# ----------------------------
for message_index, message in enumerate(messages):
    render_message(message, index=message_index)


# ----------------------------
# 输入处理
# ----------------------------
user_input = st.chat_input("请输入你的问题...")

if st.session_state["pending_prompt"]:
    prompt = st.session_state["pending_prompt"]
    st.session_state["pending_prompt"] = None
elif user_input:
    prompt = user_input
else:
    prompt = None


# ----------------------------
# 流式输出
# ----------------------------
if prompt:
    conversation_id = ensure_conversation(prompt)
    trace_id = new_trace_id()
    trace_events: list[dict] = [
        {
            "type": "meta",
            "v": TRACE_SCHEMA_VERSION,
            "trace_id": trace_id,
            "ts_ms": _now_ms(),
        }
    ]
    pending_tool_starts: dict[str, list[float]] = {}
    live_sources: list[dict] = []

    with st.container(key="msg_live_user"):
        with st.chat_message("user", avatar=AVATARS["user"]):
            st.markdown(prompt)

    with st.container(key="msg_live_assistant"):
        with st.chat_message("assistant", avatar=AVATARS["assistant"]):
            status = st.status("正在分析…", expanded=True)
            placeholder = st.empty()
            full_response = ""

            try:
                with trace_context(trace_id, conversation_id, user_id="local"):
                    for event in agent.execute_stream_events(
                        prompt,
                        thread_id=conversation_id,
                        entrypoint="streamlit",
                        trace_id=trace_id,
                        tags=["streamlit", "stream"],
                        metadata={
                            "service": infer_service_hint(prompt),
                            "intent": infer_intent_hint(prompt),
                        },
                    ):
                        event_type = event["type"]

                        if event_type == "token":
                            full_response += event["content"]
                            placeholder.markdown(full_response + "▌")

                        elif event_type == "route":
                            intent = event.get("intent")
                            pending_intent = event.get("pending_intent")
                            service_name = event.get("service_name")
                            time_range = event.get("time_range")

                            _append_trace(
                                trace_events,
                                {
                                    "type": "route",
                                    "intent": intent,
                                    "pending_intent": pending_intent,
                                    "service_name": service_name,
                                    "time_range": time_range,
                                    "ts_ms": _now_ms(),
                                },
                            )
                            status.write(
                                f"意图：{intent_label(intent, pending_intent)}"
                                f" · 服务：{service_name or '未指定'}"
                                f" · 时间：{time_range or '未指定'}"
                            )

                        elif event_type == "tool_start":
                            name = event.get("name") or "unknown_tool"
                            label = TOOL_LABELS.get(name, name)
                            pending_tool_starts.setdefault(name, []).append(
                                time.perf_counter()
                            )
                            _append_trace(
                                trace_events,
                                {
                                    "type": "tool_start",
                                    "name": name,
                                    "label": label,
                                    "ts_ms": _now_ms(),
                                },
                            )
                            status.write(f"正在调用：{label}")

                        elif event_type == "tool_end":
                            name = event.get("name") or "unknown_tool"
                            label = TOOL_LABELS.get(name, name)
                            starts = pending_tool_starts.get(name)
                            started = starts.pop() if starts else None
                            elapsed_ms = (
                                int((time.perf_counter() - started) * 1000)
                                if started is not None
                                else None
                            )
                            ok = bool(event.get("ok"))
                            skipped = bool(event.get("skipped"))

                            tool_event = {
                                "type": "tool_end",
                                "name": name,
                                "label": label,
                                "ok": ok,
                                "skipped": skipped,
                                "ts_ms": _now_ms(),
                            }
                            if elapsed_ms is not None:
                                tool_event["elapsed_ms"] = elapsed_ms
                            sources = normalize_sources(event.get("sources"))
                            if sources:
                                tool_event["sources"] = sources
                                live_sources = normalize_sources(
                                    live_sources + sources
                                )
                            _append_trace(trace_events, tool_event)

                            elapsed_text = (
                                f"（{elapsed_ms} ms）"
                                if elapsed_ms is not None
                                else ""
                            )
                            status.write(
                                f"{'已跳过（循环护栏）' if skipped else ('完成' if ok else '失败')}"
                                f"：{label}{elapsed_text}"
                            )

                        elif event_type == "final":
                            if event.get("content"):
                                full_response = event["content"]

                if not full_response.strip():
                    full_response = "（模型未返回文本，请重试或查看日志）"

                final_content = full_response
                if live_sources:
                    final_content = strip_model_sources_block(final_content)
                placeholder.markdown(
                    style_citations(final_content),
                    unsafe_allow_html=True,
                )
                render_references(live_sources)
                status.update(label="分析完成", state="complete", expanded=False)

            except Exception as e:
                traceback.print_exc()
                _append_trace(
                    trace_events,
                    {
                        "type": "error",
                        "error_type": type(e).__name__,
                        "message": str(e)[:MAX_TRACE_ERROR_CHARS],
                        "ts_ms": _now_ms(),
                    },
                )
                full_response = f"系统运行出错：{type(e).__name__}: {str(e)}"
                placeholder.error(full_response)
                status.update(label="分析失败", state="error")

    events_json = serialize_trace(trace_events)
    store.add_message(
        conversation_id,
        "assistant",
        full_response,
        events_json=events_json,
    )

    # 刷新侧边栏标题/排序和当前会话高亮；rerun 后 prompt 为 None，不会重复发送。
    st.rerun()
