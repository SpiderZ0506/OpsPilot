#!/usr/bin/env bash
# 录制一个真实故障窗口：先采集 baseline，再注入 flagd 故障，按需采集恢复阶段。
#
#   bash deploy/otel-demo/record_window.sh \
#     --incident payment-failure-20261123 \
#     --flag paymentFailure --variant 100% --service payment-service \
#     --baseline 180 --fault 360
#
# 使用 --recovery <秒> 在窗口内恢复 flag 并继续采集，默认在录制结束后恢复。
# 使用 --topology-file <路径> 指定服务拓扑。
# 监控栈需先通过 `bash deploy/otel-demo/up.sh up -d` 启动并健康。
# 日志来自 promtail（container_name 标签），默认 baseline 180s / fault 360s。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
DEMO_DIR="${DEMO_DIR:-$HOME/opentelemetry-demo}"
FLAG_FILE="${FLAG_FILE:-$DEMO_DIR/src/flagd/demo.flagd.json}"
INCIDENT=""
FLAG=""
VARIANT=""
SERVICE=""
BASELINE=180
FAULT=360
RECOVERY=0
INTERVAL=15
TOPOLOGY_FILE="deploy/otel-demo/topology.otel-demo.json"
SERVICES="order-service payment-service inventory-service gateway-service user-service"
CHANGES=""
DESCRIPTION=""

while [ $# -gt 0 ]; do
  case "$1" in
    --incident) INCIDENT="$2"; shift 2 ;;
    --flag) FLAG="$2"; shift 2 ;;
    --variant) VARIANT="$2"; shift 2 ;;
    --service) SERVICE="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    --fault) FAULT="$2"; shift 2 ;;
    --recovery) RECOVERY="$2"; shift 2 ;;
    --topology-file) TOPOLOGY_FILE="$2"; shift 2 ;;
    --interval) INTERVAL="$2"; shift 2 ;;
    --services) SERVICES="$2"; shift 2 ;;
    --changes-file) CHANGES="$2"; shift 2 ;;
    --description) DESCRIPTION="$2"; shift 2 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "[record] 未知参数：$1" >&2; exit 2 ;;
  esac
done

if [ -z "$INCIDENT" ] || [ -z "$FLAG" ] || [ -z "$VARIANT" ] || [ -z "$SERVICE" ]; then
  echo "[record] 需要 --incident/--flag/--variant/--service" >&2
  exit 2
fi
[ -f "$FLAG_FILE" ] || { echo "[record] flag 文件不存在：$FLAG_FILE" >&2; exit 2; }

cd "$ROOT"
CHANGES="${CHANGES:-data/changes/$INCIDENT.jsonl}"
OUTPUT="data/incidents/$INCIDENT"

if [ -n "${PYTHON:-}" ]; then
  PY=("$PYTHON")
elif command -v conda >/dev/null 2>&1; then
  PY=(conda run --no-capture-output -n "${CONDA_ENV:-aiops}" python)
else
  PY=(python)
fi

echo "[record] incident=$INCIDENT flag=$FLAG variant=$VARIANT service=$SERVICE"
echo "[record] baseline=${BASELINE}s fault=${FAULT}s recovery=${RECOVERY}s interval=${INTERVAL}s output=$OUTPUT"
echo "[record] changes=$CHANGES"

# 监控栈预检，避免录出一个空窗口。
for endpoint in "http://localhost:9090/-/ready" "http://localhost:9093/-/ready" "http://localhost:3100/ready"; do
  if ! curl -sf --max-time 5 "$endpoint" >/dev/null; then
    echo "[record] 监控栈未就绪：$endpoint" >&2
    exit 1
  fi
done

# 保持主机上的 flag 文件与故障注入一致：录制开始前先复位，避免上一个窗口的状态残留。
if [ -n "${RESET_FLAG:-1}" ]; then
  "${PY[@]}" -I deploy/otel-demo/inject_fault.py \
    --flag-file "$FLAG_FILE" \
    --changes-file "$CHANGES" \
    --flag "$FLAG" --variant off --service "$SERVICE" \
    --description "录制前复位 $FLAG=off" >/dev/null
fi

"${PY[@]}" -m scripts.record_incident \
  --output "$OUTPUT" \
  --duration "$((BASELINE + FAULT + RECOVERY))" \
  --interval "$INTERVAL" \
  --services $SERVICES \
  --prometheus-url http://localhost:9090 \
  --alertmanager-url http://localhost:9093 \
  --loki-url http://localhost:3100 \
  --query-config deploy/otel-demo/record_queries.otel-demo.yml \
  --service-map deploy/otel-demo/service_map.otel-demo.yml \
  --topology-file "$TOPOLOGY_FILE" \
  --loki-query-template '{service_name="{{service}}"} |~ "(?i)error|fail|exception|timeout|refused|unavailable|panic|deadline|invalid token|lock|contention|could not charge"' \
  --alert-label service_name \
  --changes-file "$CHANGES" \
  --force &
RECORDER_PID=$!

echo "[record] baseline 采集中（${BASELINE}s）..."
sleep "$BASELINE"

if ! kill -0 "$RECORDER_PID" 2>/dev/null; then
  echo "[record] 录制进程提前退出，请检查日志" >&2
  wait "$RECORDER_PID" || true
  exit 1
fi

DESC="${DESCRIPTION:-注入故障：$FLAG=$VARIANT}"
"${PY[@]}" -I deploy/otel-demo/inject_fault.py \
  --flag-file "$FLAG_FILE" \
  --changes-file "$CHANGES" \
  --flag "$FLAG" --variant "$VARIANT" --service "$SERVICE" \
  --description "$DESC"

echo "[record] 故障保持 ${FAULT}s..."
sleep "$FAULT"

if [ "$RECOVERY" -gt 0 ]; then
  echo "[record] 注入恢复（$FLAG=off），继续采集 recovery=${RECOVERY}s..."
  "${PY[@]}" -I deploy/otel-demo/inject_fault.py \
    --flag-file "$FLAG_FILE" \
    --changes-file "$CHANGES" \
    --flag "$FLAG" --variant off --service "$SERVICE" \
    --description "恢复故障：$FLAG=off"
  wait "$RECORDER_PID"
else
  echo "[record] 等待录制自动结束..."
  wait "$RECORDER_PID"

  # 录制结束后恢复，避免影响下一场；恢复事件发生在 window_end 之后，不会进入本次 changes.jsonl。
  "${PY[@]}" -I deploy/otel-demo/inject_fault.py \
    --flag-file "$FLAG_FILE" \
    --changes-file "$CHANGES" \
    --flag "$FLAG" --variant off --service "$SERVICE" \
    --description "录制结束恢复 $FLAG=off" >/dev/null
fi

echo "[record] 完成：$OUTPUT"
if [ -f "$OUTPUT/meta.json" ]; then
  "${PY[@]}" - "$OUTPUT/meta.json" <<'PY'
import json, sys
meta = json.load(open(sys.argv[1], encoding="utf-8"))
print("[record] counts:", json.dumps(meta.get("counts"), ensure_ascii=False))
print("[record] window:", meta.get("window_start"), "->", meta.get("window_end"))
PY
fi
