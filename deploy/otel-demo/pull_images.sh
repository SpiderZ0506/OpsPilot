#!/usr/bin/env bash
# 用 crane 拉取镜像并 docker load 导入，适用于 Docker daemon 无法直连镜像仓库的环境。
#
# 前置：
#   - crane 已安装并在 PATH 中（或用 CRANE 指定路径）
#   - 如网络需要代理，提前设置 HTTP_PROXY / HTTPS_PROXY
#
# 用法：
#   bash deploy/otel-demo/pull_images.sh
#   HTTP_PROXY=http://127.0.0.1:7890 CRANE=/path/to/crane bash deploy/otel-demo/pull_images.sh
set -euo pipefail

CRANE="${CRANE:-crane}"
TMP="${TMP_IMAGES:-${TMPDIR:-/tmp}/otel-images}"
if [ -n "${HTTP_PROXY:-}" ] && [ -z "${HTTPS_PROXY:-}" ]; then
  export HTTPS_PROXY="$HTTP_PROXY"
fi
export NO_PROXY="${NO_PROXY:-localhost,127.0.0.1}"

command -v "$CRANE" >/dev/null 2>&1 || { echo "[pull] 未找到 crane：$CRANE" >&2; exit 2; }
mkdir -p "$TMP"

IMAGES=(
  # OpenTelemetry Demo（核心链路）
  "ghcr.io/open-telemetry/demo:latest-ad"
  "ghcr.io/open-telemetry/demo:latest-cart"
  "ghcr.io/open-telemetry/demo:latest-checkout"
  "ghcr.io/open-telemetry/demo:latest-currency"
  "ghcr.io/open-telemetry/demo:latest-email"
  "ghcr.io/open-telemetry/demo:latest-frontend"
  "ghcr.io/open-telemetry/demo:latest-frontend-proxy"
  "ghcr.io/open-telemetry/demo:latest-image-provider"
  "ghcr.io/open-telemetry/demo:latest-load-generator"
  "ghcr.io/open-telemetry/demo:latest-payment"
  "ghcr.io/open-telemetry/demo:latest-product-catalog"
  "ghcr.io/open-telemetry/demo:latest-quote"
  "ghcr.io/open-telemetry/demo:latest-recommendation"
  "ghcr.io/open-telemetry/demo:latest-shipping"
  # frontend-proxy 的 depends_on 引用了这两个服务，启动时不能省略
  "ghcr.io/open-telemetry/demo:latest-flagd-ui"
  "ghcr.io/open-telemetry/demo:latest-telemetry-docs"
  # 依赖组件
  "ghcr.io/open-feature/flagd:v0.16.0"
  "ghcr.io/valkey-io/valkey:9.1.2-alpine3.24"
  "ghcr.io/open-telemetry/opentelemetry-collector-releases/opentelemetry-collector-contrib:0.160.0"
  "postgres:18.6"
  # 录制监控栈
  "prom/prometheus:v3.5.0"
  "prom/alertmanager:latest"
  "grafana/loki:3.5.0"
  "grafana/promtail:3.5.0"
)

for image in "${IMAGES[@]}"; do
  if docker image inspect "$image" >/dev/null 2>&1; then
    echo "[pull] skip $image"
    continue
  fi
  name="$(echo "$image" | tr '/:@' '___')"
  tar_path="$TMP/$name.tar"
  echo "[pull] $image -> $tar_path"
  "$CRANE" pull --platform linux/amd64 "$image" "$tar_path"
  docker load -i "$tar_path"
  rm -f "$tar_path"
  echo "[pull] loaded $image"
done

echo "[pull] done"
