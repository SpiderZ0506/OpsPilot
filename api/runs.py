"""PostgreSQL persistence for asynchronous Agent runs and their event streams."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

class RunStoreUnavailable(RuntimeError):
    """Raised when the run database is not configured or reachable."""


class IdempotencyConflict(ValueError):
    """An idempotency key was reused for a different request."""


class RunStore:
    def __init__(self, database_url: str | None = None) -> None:
        conninfo = (database_url or os.getenv("DATABASE_URL", "")).strip()
        if not conninfo:
            raise RunStoreUnavailable("DATABASE_URL is not configured")
        try:
            from psycopg.rows import dict_row
            from psycopg.types.json import Jsonb
            from psycopg_pool import ConnectionPool
        except ImportError as exc:
            raise RunStoreUnavailable(
                "PostgreSQL runs require psycopg and psycopg_pool; "
                "install the project requirements"
            ) from exc

        self._jsonb = Jsonb
        self._pool = ConnectionPool(
            conninfo=conninfo,
            min_size=1,
            max_size=int(os.getenv("API_DB_POOL_SIZE", "8")),
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self) -> None:
        try:
            self._pool.open(wait=True, timeout=10)
            migration_path = Path(__file__).parent / "migrations" / "001_agent_runs.sql"
            migration_sql = migration_path.read_text(encoding="utf-8")
            with self._pool.connection() as connection:
                for statement in migration_sql.split(";"):
                    if statement.strip():
                        connection.execute(statement)
        except Exception as exc:  # noqa: BLE001
            self._pool.close()
            raise RunStoreUnavailable(f"Could not initialize run database: {exc}") from exc

    def close(self) -> None:
        self._pool.close()

    @staticmethod
    def request_hash(request: dict[str, Any]) -> str:
        encoded = json.dumps(
            request,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def reserve_run(
        self,
        *,
        run_id: str,
        owner_id: str,
        conversation_id: str,
        request: dict[str, Any],
        trace_id: str,
        idempotency_key: str | None,
    ) -> tuple[dict[str, Any], bool]:
        request_hash = self.request_hash(request)
        with self._pool.connection() as connection, connection.transaction():
            cursor = connection.execute(
                """
                INSERT INTO agent_runs (
                    id, owner_id, conversation_id, request_json, request_hash,
                    idempotency_key, status, trace_id
                ) VALUES (%s, %s, %s, %s, %s, %s, 'preparing', %s)
                ON CONFLICT (owner_id, idempotency_key) DO NOTHING
                RETURNING *
                """,
                (
                    run_id,
                    owner_id,
                    conversation_id,
                    self._jsonb(request),
                    request_hash,
                    idempotency_key,
                    trace_id,
                ),
            )
            created = cursor.fetchone()
            if created is not None:
                self._insert_event(
                    connection,
                    run_id,
                    "meta",
                    {
                        "run_id": run_id,
                        "conversation_id": conversation_id,
                        "trace_id": trace_id,
                    },
                )
                return created, True

            existing = connection.execute(
                """
                SELECT * FROM agent_runs
                WHERE owner_id = %s AND idempotency_key = %s
                """,
                (owner_id, idempotency_key),
            ).fetchone()
            if existing is None:
                raise RuntimeError("Run insert conflicted without an existing run")
            if existing["request_hash"] != request_hash:
                raise IdempotencyConflict(
                    "Idempotency-Key was already used with a different request"
                )
            return existing, False

    def enqueue(self, run_id: str) -> None:
        with self._pool.connection() as connection, connection.transaction():
            result = connection.execute(
                """
                UPDATE agent_runs
                SET status = 'queued', updated_at = NOW()
                WHERE id = %s AND status = 'preparing'
                RETURNING id
                """,
                (run_id,),
            ).fetchone()
            if result is None:
                raise ValueError("Run is not in preparing state")

    def fail_preparing(self, run_id: str, error: str) -> None:
        with self._pool.connection() as connection, connection.transaction():
            connection.execute(
                """
                UPDATE agent_runs
                SET status = 'failed', error = %s, updated_at = NOW(),
                    finished_at = NOW()
                WHERE id = %s AND status = 'preparing'
                """,
                (error[:2000], run_id),
            )
            self._insert_event(connection, run_id, "error", {"message": error})
            self._insert_event(connection, run_id, "done", {"status": "failed"})

    def get_run(self, run_id: str, owner_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as connection:
            return connection.execute(
                "SELECT * FROM agent_runs WHERE id = %s AND owner_id = %s",
                (run_id, owner_id),
            ).fetchone()

    def events_after(
        self,
        run_id: str,
        owner_id: str,
        sequence: int,
        limit: int = 200,
    ) -> list[dict[str, Any]] | None:
        with self._pool.connection() as connection:
            owned = connection.execute(
                "SELECT 1 FROM agent_runs WHERE id = %s AND owner_id = %s",
                (run_id, owner_id),
            ).fetchone()
            if owned is None:
                return None
            return connection.execute(
                """
                SELECT event_seq, event_type, payload, created_at
                FROM agent_run_events
                WHERE run_id = %s AND event_seq > %s
                ORDER BY event_seq
                LIMIT %s
                """,
                (run_id, sequence, limit),
            ).fetchall()

    def append_event(
        self,
        run_id: str,
        event_type: str,
        payload: dict[str, Any],
    ) -> int:
        with self._pool.connection() as connection, connection.transaction():
            return self._insert_event(connection, run_id, event_type, payload)

    def _insert_event(self, connection, run_id: str, event_type: str, payload: dict) -> int:
        row = connection.execute(
            """
            INSERT INTO agent_run_events (run_id, event_type, payload)
            VALUES (%s, %s, %s)
            RETURNING event_seq
            """,
            (run_id, event_type, self._jsonb(payload)),
        ).fetchone()
        return int(row["event_seq"])

    def claim_next(self, worker_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """
                SELECT id FROM agent_runs
                WHERE status = 'queued' AND cancel_requested = FALSE
                ORDER BY created_at
                LIMIT 1
                FOR UPDATE SKIP LOCKED
                """
            ).fetchone()
            if row is None:
                return None
            return connection.execute(
                """
                UPDATE agent_runs
                SET status = 'running', worker_id = %s,
                    lease_until = NOW() + INTERVAL '90 seconds',
                    started_at = COALESCE(started_at, NOW()), updated_at = NOW()
                WHERE id = %s
                RETURNING *
                """,
                (worker_id, row["id"]),
            ).fetchone()

    def heartbeat(self, run_id: str, worker_id: str) -> bool:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """
                UPDATE agent_runs SET lease_until = NOW() + INTERVAL '90 seconds',
                    updated_at = NOW()
                WHERE id = %s AND worker_id = %s AND status = 'running'
                RETURNING id
                """,
                (run_id, worker_id),
            ).fetchone()
            return row is not None

    def recover_expired(self) -> int:
        with self._pool.connection() as connection, connection.transaction():
            rows = connection.execute(
                """
                UPDATE agent_runs
                SET status = 'failed', error = 'Worker lease expired',
                    updated_at = NOW(), finished_at = NOW(), worker_id = NULL,
                    lease_until = NULL
                WHERE status = 'running' AND lease_until < NOW()
                RETURNING id
                """
            ).fetchall()
            for row in rows:
                self._insert_event(
                    connection,
                    row["id"],
                    "error",
                    {"message": "Worker lease expired"},
                )
                self._insert_event(
                    connection,
                    row["id"],
                    "done",
                    {"status": "failed"},
                )
            return len(rows)

    def is_cancel_requested(self, run_id: str) -> bool:
        with self._pool.connection() as connection:
            row = connection.execute(
                "SELECT cancel_requested FROM agent_runs WHERE id = %s",
                (run_id,),
            ).fetchone()
            return row is None or bool(row["cancel_requested"])

    def request_cancel(self, run_id: str, owner_id: str) -> dict[str, Any] | None:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """
                UPDATE agent_runs
                SET cancel_requested = TRUE,
                    status = CASE WHEN status = 'queued'
                        THEN 'cancelled' ELSE status END,
                    updated_at = NOW(),
                    finished_at = CASE WHEN status = 'queued'
                        THEN NOW() ELSE finished_at END
                WHERE id = %s AND owner_id = %s
                    AND status IN ('queued', 'running')
                RETURNING *
                """,
                (run_id, owner_id),
            ).fetchone()
            if row is not None and row["status"] == "cancelled":
                self._insert_event(
                    connection, run_id, "cancelled", {"status": "cancelled"}
                )
                self._insert_event(
                    connection, run_id, "done", {"status": "cancelled"}
                )
            return row

    def finish(
        self,
        run_id: str,
        worker_id: str,
        *,
        status: str,
        result: str | None = None,
        error: str | None = None,
    ) -> str:
        with self._pool.connection() as connection, connection.transaction():
            row = connection.execute(
                """
                UPDATE agent_runs
                SET status = CASE WHEN cancel_requested THEN 'cancelled' ELSE %s END,
                    result = %s, error = %s, worker_id = NULL, lease_until = NULL,
                    updated_at = NOW(), finished_at = NOW()
                WHERE id = %s AND worker_id = %s AND status = 'running'
                RETURNING status
                """,
                (status, result, error, run_id, worker_id),
            ).fetchone()
            if row is None:
                return "lost"
            final_status = row["status"]
            if error:
                self._insert_event(connection, run_id, "error", {"message": error})
            if final_status == "cancelled":
                self._insert_event(connection, run_id, "cancelled", {"status": final_status})
            self._insert_event(connection, run_id, "done", {"status": final_status})
            return final_status

    def cleanup_preparing(self, older_than_seconds: int = 300) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(seconds=older_than_seconds)
        with self._pool.connection() as connection, connection.transaction():
            rows = connection.execute(
                """
                UPDATE agent_runs
                SET status = 'failed', error = 'Request preparation expired',
                    updated_at = NOW(), finished_at = NOW()
                WHERE status = 'preparing' AND created_at < %s
                RETURNING id
                """,
                (cutoff,),
            ).fetchall()
            for row in rows:
                self._insert_event(
                    connection,
                    row["id"],
                    "error",
                    {"message": "Request preparation expired"},
                )
                self._insert_event(
                    connection,
                    row["id"],
                    "done",
                    {"status": "failed"},
                )
            return len(rows)
