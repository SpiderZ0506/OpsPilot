"""OpsPilot FastAPI + SSE 服务。

纯新增层：复用 ``ReactAgent`` / ``ConversationStore``，不修改 Streamlit 与
Agent 核心。启动方式：
    python -m api
    # 或
    uvicorn api.main:app --reload --port 8000
"""

from utils.observability import configure_langsmith, flush_traces

# 在导入 Agent / LangChain 之前初始化 tracing
configure_langsmith()

import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

from api import service
from api.schemas import (
    ChatRequest,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdate,
)
from utils.logger_handler import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[api] OpsPilot API starting")
    yield
    try:
        flush_traces()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[api] flush_traces 失败：{exc}")
    service.close_singletons()
    logger.info("[api] OpsPilot API stopped")


app = FastAPI(
    title="OpsPilot API",
    version="1.0.0",
    description="AIOps Agent 的 HTTP/SSE 接口，复用现有 ReactAgent 与 ConversationStore。",
    lifespan=lifespan,
)

# 本地演示允许所有来源；生产请改为明确的前端域名并加鉴权
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict:
    return {
        "service": "OpsPilot API",
        "docs": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "service": "OpsPilot API"}


@app.get("/conversations", response_model=list[ConversationSummary])
def list_conversations():
    return service.get_store().list_conversations()


@app.post(
    "/conversations",
    response_model=ConversationSummary,
    status_code=201,
)
def create_conversation(body: ConversationCreate):
    store = service.get_store()
    conversation_id = str(uuid.uuid4())
    store.create_conversation(
        conversation_id,
        body.title.strip() or "新对话",
    )
    conversation = store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=500, detail="创建会话失败")
    conversation.pop("messages", None)
    return conversation


@app.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
)
def get_conversation(conversation_id: str):
    conversation = service.get_store().get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation


@app.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationSummary,
)
def update_conversation(conversation_id: str, body: ConversationUpdate):
    store = service.get_store()
    if not store.conversation_exists(conversation_id):
        raise HTTPException(status_code=404, detail="会话不存在")

    title = body.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="title 不能为空")

    store.update_title(conversation_id, title)
    conversation = store.get_conversation(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    conversation.pop("messages", None)
    return conversation


@app.post("/chat")
def chat(body: ChatRequest):
    """SSE 流式对话。

    第一个事件是 ``meta``（含 conversation_id / trace_id），随后是
    ``token`` / ``tool_start`` / ``tool_end`` / ``final`` / ``done``；
    异常时发送 ``error`` 再发送 ``done``。
    """
    try:
        conversation_id = service.prepare_conversation(body)
    except service.ConversationNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail=f"会话不存在: {exc}",
        ) from exc

    return StreamingResponse(
        service.stream_chat(body, conversation_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
