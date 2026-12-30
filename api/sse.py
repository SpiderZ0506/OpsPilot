"""Server-Sent Events 格式化。"""

from __future__ import annotations

import json
from typing import Any


def sse_event(
    event: str,
    data: dict[str, Any] | None = None,
    *,
    event_id: int | str | None = None,
) -> str:
    """返回一个标准 SSE 帧。

    `data` 始终用 JSON 编码，避免内容里的换行破坏 SSE 分帧。
    """
    payload = json.dumps(data if data is not None else {}, ensure_ascii=False)
    identifier = f"id: {event_id}\n" if event_id is not None else ""
    return f"{identifier}event: {event}\ndata: {payload}\n\n"
