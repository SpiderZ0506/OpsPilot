#!/usr/bin/env bash
# 启动/停止 OpenTelemetry Demo + 录制所需监控栈。
#
#   bash deploy/otel-demo/up.sh up -d
#   bash deploy/otel-demo/up.sh ps
#   bash deploy/otel-demo/up.sh logs -f otel-collector
#   bash deploy/otel-demo/up.sh down
#
# 环境变量：
#   DEMO_DIR       opentelemetry-demo 源码目录，默认 $HOME/opentelemetry-demo
#   POSTGRES_IMAGE postgres 镜像（默认 postgres:18.6）
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEMO_DIR="${DEMO_DIR:-$HOME/opentelemetry-demo}"

if [ ! -f "$DEMO_DIR/compose.yaml" ]; then
  echo "[up] 未找到 $DEMO_DIR/compose.yaml；请设置 DEMO_DIR" >&2
  exit 2
fi

# Docker Desktop 需要 Windows 风格路径作为 bind mount 源；Git Bash 下用 cygpath -m。
if command -v cygpath >/dev/null 2>&1; then
  export RECORDING_DIR="$(cygpath -m "$HERE")"
else
  export RECORDING_DIR="$HERE"
fi

export POSTGRES_IMAGE="${POSTGRES_IMAGE:-postgres:18.6}"

# WSL2 + Docker Desktop 下 memory_limiter 的百分比配置可能报
# "invalid format for MountPoint"；官方配置注释建议改成固定 MiB。
COLLECTOR_CONF="$DEMO_DIR/src/otel-collector/otelcol-config.yml"
if [ -f "$COLLECTOR_CONF" ] && grep -q "limit_percentage: 80" "$COLLECTOR_CONF"; then
  sed -i 's/    limit_percentage: 80/    limit_mib: 320/; s/    spike_limit_percentage: 25/    spike_limit_mib: 100/' "$COLLECTOR_CONF"
  echo "[up] patched collector memory_limiter (WSL2 workaround)"
fi

cd "$DEMO_DIR"
exec docker compose \
  -f compose.yaml \
  -f "$RECORDING_DIR/compose.recording.yaml" \
  "$@"
