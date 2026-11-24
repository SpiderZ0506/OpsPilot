"""切换 OpenTelemetry Demo 的 flagd 故障开关，并追加一条变更事件。

flagd 的 file provider 会监听 demo.flagd.json 的修改，通常几秒内生效。
变更事件写入 changes JSONL，`scripts.record_incident.py` 在录制结束时按时间窗裁剪。

用法（从仓库根运行）：
    python -I deploy/otel-demo/inject_fault.py \
        --flag-file "$HOME/opentelemetry-demo/src/flagd/demo.flagd.json" \
        --changes-file data/changes/payment-failure.jsonl \
        --flag paymentFailure --variant 100% --service payment-service \
        --description "注入故障：paymentFailure=100%"
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="切换 flagd 故障开关")
    parser.add_argument("--flag-file", required=True, help="demo.flagd.json 路径")
    parser.add_argument("--changes-file", required=True, help="变更事件 JSONL 输出")
    parser.add_argument("--flag", required=True, help="flag 名称，例如 paymentFailure")
    parser.add_argument("--variant", required=True, help="目标 variant，例如 100% / on / off")
    parser.add_argument("--service", required=True, help="受影响服务（agent 侧名称）")
    parser.add_argument("--description", default="", help="变更说明")
    parser.add_argument("--dry-run", action="store_true", help="只打印，不写入")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    flag_path = Path(args.flag_file)
    if not flag_path.exists():
        raise SystemExit(f"[flag] 文件不存在：{flag_path}")

    data = json.loads(flag_path.read_text(encoding="utf-8"))
    flags = data.get("flags") or {}
    flag = flags.get(args.flag)
    if not isinstance(flag, dict):
        available = ", ".join(sorted(flags))
        raise SystemExit(f"[flag] 未知 flag：{args.flag}；可选：{available}")

    variants = flag.get("variants") or {}
    if args.variant != "off" and args.variant not in variants:
        available = ", ".join(["off", *sorted(variants)])
        raise SystemExit(
            f"[flag] {args.flag} 不支持 variant={args.variant}；可选：{available}"
        )

    previous = flag.get("defaultVariant")
    description = args.description or f"feature flag {args.flag}={args.variant}"
    if args.dry_run:
        print(f"[flag] dry-run: {args.flag} {previous} -> {args.variant}")
        return 0

    flag["defaultVariant"] = args.variant
    flag_path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    now = datetime.now(timezone.utc)
    row = {
        "service": args.service,
        "started_at": now.isoformat(),
        "type": "config",
        "source": "flagd",
        "description": description,
        "operator": "demo",
        "flag": args.flag,
        "variant": args.variant,
    }
    changes_path = Path(args.changes_file)
    changes_path.parent.mkdir(parents=True, exist_ok=True)
    with changes_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[flag] {args.flag}: {previous} -> {args.variant} "
        f"({now.isoformat()}); change -> {changes_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
