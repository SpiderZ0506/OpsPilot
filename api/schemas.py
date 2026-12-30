"""FastAPI 请求/响应模型。"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户问题")
    conversation_id: str | None = Field(
        default=None,
        description="已有会话 id；为空时自动创建新会话",
    )
    user_id: str | None = Field(
        default=None,
        deprecated=True,
        description="兼容旧客户端；此字段被忽略，身份完全由 Bearer token 决定",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="额外的 trace metadata，例如 service / intent",
    )

    @field_validator("message")
    @classmethod
    def _strip_message(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("message 不能为空")
        return value


class ConversationCreate(BaseModel):
    title: str = Field(default="新对话", max_length=100)


class ConversationUpdate(BaseModel):
    title: str = Field(..., min_length=1, max_length=100)


class MessageOut(BaseModel):
    role: str
    content: str
    created_at: str


class ConversationSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str


class ConversationDetail(ConversationSummary):
    messages: list[MessageOut] = Field(default_factory=list)


class RunSummary(BaseModel):
    id: str
    conversation_id: str
    status: str
    trace_id: str
    result: str | None = None
    error: str | None = None
    cancel_requested: bool
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None


class RunCreated(BaseModel):
    run_id: str
    conversation_id: str
    status: str
    trace_id: str
    events_url: str
