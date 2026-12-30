"""OpsPilot FastAPI + SSE 服务。

复用 ``ReactAgent`` / ``ConversationStore``，Bearer 身份认证与所有者校验
保护会话端点。启动方式（先配置 API_BEARER_TOKENS）：
    python -m api
    # 或
    uvicorn api.main:app --reload --port 8000
"""

from utils.observability import configure_langsmith, flush_traces

# 在导入 Agent / LangChain 之前初始化 tracing
configure_langsmith()

import os
import uuid
import asyncio
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from api import service
from api.auth import require_user
from api.schemas import (
    ChatRequest,
    ConversationCreate,
    ConversationDetail,
    ConversationSummary,
    ConversationUpdate,
    RunCreated,
    RunSummary,
)
from api.runs import IdempotencyConflict, RunStoreUnavailable
from utils.logger_handler import logger


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[api] OpsPilot API starting")
    run_store = service.get_run_store()
    if run_store is not None:
        run_store.open()
    yield
    try:
        flush_traces()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[api] flush_traces 失败：{exc}")
    service.close_singletons()
    logger.info("[api] OpsPilot API stopped")


app = FastAPI(
    title="OpsPilot API",
    version="1.1.0",
    description=(
        "AIOps Agent 的 HTTP/SSE 接口。`/chat` 提供兼容流式入口，"
        "`/runs` 提供 PostgreSQL 持久化任务生命周期。"
    ),
    lifespan=lifespan,
)


async def handle_database_error(request, exc: Exception):
    logger.exception("[api] PostgreSQL request failed path=%s", request.url.path)
    return JSONResponse(
        status_code=503,
        content={"detail": "Run database is temporarily unavailable"},
    )


try:
    from psycopg import Error as PsycopgError
except ImportError:
    PsycopgError = None

if PsycopgError is not None:
    app.add_exception_handler(PsycopgError, handle_database_error)

cors_origins = [
    origin.strip()
    for origin in os.getenv(
        "API_CORS_ORIGINS", "http://localhost:3000,http://localhost:8501"
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_methods=["GET", "POST", "PATCH", "OPTIONS"],
    allow_headers=[
        "Authorization",
        "Content-Type",
        "Idempotency-Key",
        "Last-Event-ID",
    ],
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
def list_conversations(user_id: str = Depends(require_user)):
    return service.get_store().list_conversations(owner_id=user_id)


@app.post(
    "/conversations",
    response_model=ConversationSummary,
    status_code=201,
)
def create_conversation(
    body: ConversationCreate,
    user_id: str = Depends(require_user),
):
    store = service.get_store()
    conversation_id = str(uuid.uuid4())
    store.create_conversation(
        conversation_id,
        body.title.strip() or "新对话",
        owner_id=user_id,
    )
    conversation = store.get_conversation(conversation_id, owner_id=user_id)
    if conversation is None:
        raise HTTPException(status_code=500, detail="创建会话失败")
    conversation.pop("messages", None)
    return conversation


@app.get(
    "/conversations/{conversation_id}",
    response_model=ConversationDetail,
)
def get_conversation(
    conversation_id: str,
    user_id: str = Depends(require_user),
):
    conversation = service.get_store().get_conversation(
        conversation_id, owner_id=user_id
    )
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    return conversation


@app.patch(
    "/conversations/{conversation_id}",
    response_model=ConversationSummary,
)
def update_conversation(
    conversation_id: str,
    body: ConversationUpdate,
    user_id: str = Depends(require_user),
):
    store = service.get_store()
    if not store.conversation_exists(conversation_id, owner_id=user_id):
        raise HTTPException(status_code=404, detail="会话不存在")

    title = body.title.strip()
    if not title:
        raise HTTPException(status_code=400, detail="title 不能为空")

    store.update_title(conversation_id, title, owner_id=user_id)
    conversation = store.get_conversation(conversation_id, owner_id=user_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="会话不存在")
    conversation.pop("messages", None)
    return conversation


@app.post("/chat")
def chat(body: ChatRequest, user_id: str = Depends(require_user)):
    """SSE 流式对话。

    第一个事件是 ``meta``（含 conversation_id / trace_id），随后是
    ``token`` / ``tool_start`` / ``tool_end`` / ``final`` / ``done``；
    异常时发送 ``error`` 再发送 ``done``。
    """
    try:
        conversation_id = service.prepare_conversation(body, owner_id=user_id)
    except service.ConversationNotFound as exc:
        raise HTTPException(
            status_code=404,
            detail="会话不存在",
        ) from exc

    return StreamingResponse(
        service.stream_chat(body, conversation_id, authenticated_user_id=user_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _run_store():
    store = service.get_run_store()
    if store is None:
        raise HTTPException(
            status_code=503,
            detail="Asynchronous Agent runs require DATABASE_URL",
        )
    return store


def _run_summary(row: dict) -> RunSummary:
    payload = dict(row)
    for key in ("created_at", "started_at", "finished_at"):
        value = payload.get(key)
        if value is not None:
            payload[key] = value.isoformat()
    return RunSummary.model_validate(payload)


@app.post("/runs", response_model=RunCreated, status_code=202)
def create_run(
    body: ChatRequest,
    user_id: str = Depends(require_user),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
):
    """Create a durable Agent run. A separate worker executes queued runs."""
    store = _run_store()
    if idempotency_key is not None:
        idempotency_key = idempotency_key.strip()
        if not idempotency_key or len(idempotency_key) > 200:
            raise HTTPException(status_code=400, detail="Invalid Idempotency-Key")

    run_id = str(uuid.uuid4())
    conversation_id = (body.conversation_id or "").strip() or str(uuid.uuid4())
    trace_id = service.new_trace_id()
    request_data = {
        "message": body.message,
        "conversation_id": (body.conversation_id or "").strip() or None,
        "metadata": body.metadata,
    }
    try:
        row, created = store.reserve_run(
            run_id=run_id,
            owner_id=user_id,
            conversation_id=conversation_id,
            request=request_data,
            trace_id=trace_id,
            idempotency_key=idempotency_key,
        )
    except IdempotencyConflict as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except RunStoreUnavailable as exc:
        raise HTTPException(status_code=503, detail="Run database unavailable") from exc

    if created:
        try:
            service.prepare_conversation(
                body,
                owner_id=user_id,
                new_conversation_id=conversation_id,
            )
            store.enqueue(run_id)
        except service.ConversationNotFound as exc:
            store.fail_preparing(run_id, "Conversation not found or not accessible")
            raise HTTPException(status_code=404, detail="会话不存在") from exc
        except Exception as exc:  # noqa: BLE001
            store.fail_preparing(run_id, f"Could not prepare run: {type(exc).__name__}")
            logger.exception("[api] 创建 Agent run 失败 run_id=%s", run_id)
            raise HTTPException(status_code=500, detail="创建 Agent 任务失败") from exc

    return RunCreated(
        run_id=row["id"],
        conversation_id=row["conversation_id"],
        status=row["status"] if not created else "queued",
        trace_id=row["trace_id"],
        events_url=f"/runs/{row['id']}/events",
    )


@app.get("/runs/{run_id}", response_model=RunSummary)
def get_run(run_id: str, user_id: str = Depends(require_user)):
    row = _run_store().get_run(run_id, user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return _run_summary(row)


@app.post("/runs/{run_id}/cancel", response_model=RunSummary)
def cancel_run(run_id: str, user_id: str = Depends(require_user)):
    store = _run_store()
    row = store.get_run(run_id, user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    if row["status"] in {"queued", "running"}:
        row = store.request_cancel(run_id, user_id)
        if row is None:
            row = store.get_run(run_id, user_id)
    if row is None:
        raise HTTPException(status_code=404, detail="任务不存在")
    return _run_summary(row)


@app.get("/runs/{run_id}/events")
async def stream_run_events(
    run_id: str,
    user_id: str = Depends(require_user),
    last_event_id: str | None = Header(default=None, alias="Last-Event-ID"),
):
    store = _run_store()
    try:
        cursor = max(0, int(last_event_id or "0"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid Last-Event-ID") from exc
    if store.get_run(run_id, user_id) is None:
        raise HTTPException(status_code=404, detail="任务不存在")

    async def event_stream():
        nonlocal cursor
        while True:
            events = await asyncio.to_thread(
                store.events_after, run_id, user_id, cursor
            )
            if events is None:
                return
            for event in events:
                cursor = int(event["event_seq"])
                yield service.sse_event(
                    event["event_type"],
                    event["payload"],
                    event_id=cursor,
                )

            row = await asyncio.to_thread(store.get_run, run_id, user_id)
            if row is None or row["status"] in {
                "succeeded", "failed", "cancelled"
            }:
                # Drain events committed with the terminal state before closing.
                tail = await asyncio.to_thread(
                    store.events_after, run_id, user_id, cursor
                )
                if not tail:
                    return
                continue
            if not events:
                yield ": keep-alive\n\n"
                await asyncio.sleep(0.5)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
