"""检查 Prometheus / Alertmanager / Loki 是否可用。

在录制真实故障前先跑：
    python -m scripts.verify_observability
可选覆盖地址：
    python -m scripts.verify_observability --prometheus-url http://localhost:9090
"""

from __future__ import annotations

import argparse
import sys

import httpx

from utils.config_handler import agent_conf


def _check(client: httpx.Client, name: str, url: str, path: str, params: dict | None = None) -> bool:
    if not url:
        print(f"[verify] {name}: 未配置，跳过")
        return True
    try:
        response = client.get(f"{url.rstrip('/')}{path}", params=params or {})
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        print(f"[verify] {name}: FAIL {type(exc).__name__}: {exc}")
        return False

    detail = ""
    if name == "prometheus":
        result = (payload.get("data") or {}).get("result") or []
        detail = f"up series={len(result)}"
        if payload.get("status") != "success" or not result:
            print(f"[verify] {name}: FAIL {detail}")
            return False
    elif name == "alertmanager":
        detail = f"alerts={len(payload) if isinstance(payload, list) else 'unknown'}"
    elif name == "loki":
        values = payload.get("data") or []
        detail = f"labels={len(values) if isinstance(values, list) else 'unknown'}"
    print(f"[verify] {name}: OK {detail}")
    return True


def main() -> int:
    live = (agent_conf.get("data_source") or {}).get("live") or {}
    parser = argparse.ArgumentParser(description="检查监控栈连通性")
    parser.add_argument(
        "--prometheus-url",
        default=str(live.get("prometheus_url") or ""),
    )
    parser.add_argument(
        "--alertmanager-url",
        default=str(live.get("alertmanager_url") or ""),
    )
    parser.add_argument(
        "--loki-url",
        default=str(live.get("loki_url") or ""),
    )
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    client = httpx.Client(timeout=args.timeout)
    try:
        results = [
            _check(
                client,
                "prometheus",
                args.prometheus_url,
                "/api/v1/query",
                {"query": "up"},
            ),
            _check(
                client,
                "alertmanager",
                args.alertmanager_url,
                "/api/v2/alerts",
            ),
            _check(
                client,
                "loki",
                args.loki_url,
                "/loki/api/v1/labels",
            ),
        ]
    finally:
        client.close()

    if all(results):
        print("[verify] 全部通过")
        return 0
    print("[verify] 存在不可用组件", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
