"""Bearer token authentication for the local API service."""

from __future__ import annotations

import hashlib
import hmac
import json
import os

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer


bearer_scheme = HTTPBearer(auto_error=False)


def _configured_tokens() -> dict[str, str]:
    """Read ``API_BEARER_TOKENS`` as a JSON mapping of token to user id."""
    raw = os.getenv("API_BEARER_TOKENS", "").strip()
    if not raw:
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured",
        )
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=503,
            detail="API_BEARER_TOKENS must be a JSON object",
        ) from exc
    if not isinstance(parsed, dict) or not parsed:
        raise HTTPException(
            status_code=503,
            detail="API_BEARER_TOKENS must be a non-empty JSON object",
        )

    tokens: dict[str, str] = {}
    for token, user_id in parsed.items():
        if (
            not isinstance(token, str)
            or not 32 <= len(token) <= 512
            or not token.isascii()
            or any(char.isspace() or not char.isprintable() for char in token)
            or not isinstance(user_id, str)
            or not user_id.strip()
            or user_id != user_id.strip()
            or len(user_id) > 128
            or not user_id.isprintable()
        ):
            # A partially invalid configuration must not silently grant access.
            raise HTTPException(
                status_code=503,
                detail="Invalid API token configuration",
            )
        tokens[token] = user_id
    return tokens


def require_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> str:
    """Authenticate a Bearer token and return its server-configured subject."""
    tokens = _configured_tokens()
    if credentials is None:
        raise HTTPException(
            status_code=401,
            detail="Bearer token required",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if not 32 <= len(credentials.credentials) <= 512:
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    presented_hash = hashlib.sha256(credentials.credentials.encode("utf-8")).digest()
    matched_user: str | None = None
    for token, user_id in tokens.items():
        if hmac.compare_digest(
            hashlib.sha256(token.encode("utf-8")).digest(), presented_hash
        ):
            matched_user = user_id
    if matched_user is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return matched_user
