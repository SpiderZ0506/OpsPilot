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
    user_id: str = Field(default="local", description="用户标识，仅用于日志/trace")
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
