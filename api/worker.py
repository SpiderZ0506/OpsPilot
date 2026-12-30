"""Poll and execute durable Agent runs from PostgreSQL."""

from __future__ import annotations

import argparse
import os
import threading
import time
import uuid

from api import service
from api.runs import RunStore
from utils.logger_handler import logger
from utils.trace_context import trace_context


def _save_assistant(conversation_id: str, owner_id: str, content: str) -> None:
    if not content.strip():
        return
    try:
        service.get_store().add_message(
            conversation_id,
            "assistant",
            content,
            owner_id=owner_id,
        )
    except Exception:  # noqa: BLE001
        logger.exception(
            "[worker] Could not save assistant message conversation_id=%s",
            conversation_id,
        )


def execute_run(store: RunStore, run: dict, worker_id: str) -> None:
    run_id = run["id"]
    owner_id = run["owner_id"]
    conversation_id = run["conversation_id"]
    request = run["request_json"]
    query = request["message"]
    metadata = request.get("metadata") or {}
    response_text = ""
    error_text = None
    completion_status = "succeeded"
    heartbeat_stop = threading.Event()

    def heartbeat_loop() -> None:
        while not heartbeat_stop.wait(25):
            try:
                if not store.heartbeat(run_id, worker_id):
                    return
            except Exception:  # noqa: BLE001
                logger.exception("[worker] Lease heartbeat failed run_id=%s", run_id)

    heartbeat = threading.Thread(
        target=heartbeat_loop,
        name=f"run-heartbeat-{run_id[:8]}",
        daemon=True,
    )
    heartbeat.start()
    agent_stream = None
    try:
        agent = service.get_agent()
        with trace_context(run["trace_id"], conversation_id, owner_id):
            agent_stream = iter(
                agent.execute_stream_events(
                    query,
                    thread_id=conversation_id,
                    entrypoint="api-run-worker",
                    trace_id=run["trace_id"],
                    user_id=owner_id,
                    tags=["api", "durable-run"],
                    metadata={
                        **metadata,
                        "user_id": owner_id,
                        "conversation_id": conversation_id,
                        "thread_id": conversation_id,
                        "trace_id": run["trace_id"],
                        "entrypoint": "api-run-worker",
                        "run_id": run_id,
                    },
                )
            )
            while True:
                if store.is_cancel_requested(run_id):
                    completion_status = "cancelled"
                    break
                try:
                    event = next(agent_stream)
                except StopIteration:
                    break

                event_type = event.get("type", "message")
                if event_type == "token":
                    response_text += event.get("content", "")
                elif event_type == "final" and event.get("content"):
                    response_text = event["content"]
                store.append_event(run_id, event_type, event)

        if completion_status == "cancelled":
            store.append_event(run_id, "cancel_requested", {"run_id": run_id})
        elif not response_text.strip():
            response_text = "（模型未返回文本，请重试或查看日志）"

        _save_assistant(conversation_id, owner_id, response_text)
    except Exception as exc:  # noqa: BLE001
        completion_status = "failed"
        error_text = f"Agent run failed: {type(exc).__name__}"
        logger.exception("[worker] Agent run failed run_id=%s", run_id)
        _save_assistant(conversation_id, owner_id, response_text)
    finally:
        heartbeat_stop.set()
        heartbeat.join(timeout=2)
        close = getattr(agent_stream, "close", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001
                logger.exception("[worker] Could not close Agent stream run_id=%s", run_id)

    final_status = store.finish(
        run_id,
        worker_id,
        status=completion_status,
        result=response_text or None,
        error=error_text,
    )
    logger.info(
        "[worker] run completed run_id=%s status=%s",
        run_id,
        final_status,
    )


def run_worker(poll_interval: float = 1.0) -> None:
    store = RunStore()
    store.open()
    worker_id = f"{os.getenv('HOSTNAME', 'local')}:{os.getpid()}:{uuid.uuid4().hex[:8]}"
    try:
        recovered = store.recover_expired()
        abandoned = store.cleanup_preparing()
        if recovered or abandoned:
            logger.warning(
                "[worker] marked stale runs failed expired=%d preparing=%d",
                recovered,
                abandoned,
            )

        logger.info("[worker] started worker_id=%s", worker_id)
        next_cleanup = time.monotonic() + 30
        while True:
            if time.monotonic() >= next_cleanup:
                store.recover_expired()
                store.cleanup_preparing()
                next_cleanup = time.monotonic() + 30
            run = store.claim_next(worker_id)
            if run is None:
                time.sleep(poll_interval)
                continue
            execute_run(store, run, worker_id)
    except KeyboardInterrupt:
        logger.info("[worker] stopping worker_id=%s", worker_id)
    finally:
        store.close()
        service.close_singletons()


def main() -> None:
    parser = argparse.ArgumentParser(description="OpsPilot durable Agent worker")
    parser.add_argument("--poll-interval", type=float, default=1.0)
    args = parser.parse_args()
    if args.poll_interval <= 0:
        parser.error("--poll-interval must be positive")
    run_worker(args.poll_interval)


if __name__ == "__main__":
    main()
