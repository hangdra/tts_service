#!/usr/bin/env bash
# scripts/docker_build_mac.sh —— macOS：构建 novel-tts 镜像（CPU 版）
#
# 先明确 Mac 上的现实（别指望和 Windows 那台一样快）：
#   - Docker Desktop for Mac 没有 NVIDIA 直通，也没有 Metal/MPS 直通 → 容器只能跑 CPU。
#   - 0.6B 自回归模型在 CPU 上 RTF 大概是 10~30 倍，只适合验证接口/界面，不适合听书。
#   - 想在 Mac 上"听书"：用原生 ./scripts/fast_mac.sh（MLX），或把引擎留在 Windows 那台，
#     用 ebook-library 阅读器连接 Windows 的朗读服务（默认 8787）。
#
# 所以本脚本默认只装 mock 引擎依赖（构建快、镜像 ~1 GB）：
#   ./scripts/docker_build_mac.sh                 # mock 引擎 + 模型挂载
#   ./scripts/docker_build_mac.sh --with-engine   # 装 Qwen3-TTS（CPU 推理，慢）
#   ./scripts/docker_build_mac.sh --models copy   # 把本地 4.7 GB 权重打进镜像
#   ./scripts/docker_build_mac.sh --proxy http://127.0.0.1:7890
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

MODELS=mount
WITH_ENGINE=0
IMAGE=novel-tts:local-mac
PYTHON_IMAGE=python:3.12-slim-bookworm
TORCH_VERSION=2.13.0
TORCHAUDIO_VERSION=2.11.0
# Mac 没有 CUDA：torch 走 PyPI 的 CPU 轮子
TORCH_INDEX_URL=https://pypi.org/simple
BASE_INDEX_URL=https://pypi.org/simple
PROXY=""
NO_CACHE=0
SKIP_VERIFY=0
DOWNLOAD_MISSING=0

usage() {
  sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --models) MODELS="${2:?--models 需要 copy 或 mount}"; shift 2 ;;
    --with-engine) WITH_ENGINE=1; shift ;;
    --no-engine) WITH_ENGINE=0; shift ;;
    --image) IMAGE="${2:?}"; shift 2 ;;
    --python-image) PYTHON_IMAGE="${2:?}"; shift 2 ;;
    --torch-version) TORCH_VERSION="${2:?}"; shift 2 ;;
    --torch-audio-version) TORCHAUDIO_VERSION="${2:?}"; shift 2 ;;
    --torch-index) TORCH_INDEX_URL="${2:?}"; shift 2 ;;
    --base-index) BASE_INDEX_URL="${2:?}"; shift 2 ;;
    --proxy) PROXY="${2:?}"; shift 2 ;;
    --no-cache) NO_CACHE=1; shift ;;
    --download-missing) DOWNLOAD_MISSING=1; shift ;;
    --skip-verify) SKIP_VERIFY=1; shift ;;
    -h|--help) usage ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

case "$MODELS" in copy|mount) ;; *) echo "--models 只能是 copy 或 mount" >&2; exit 2 ;; esac

step()  { printf '\n== %s ==\n' "$1"; }
info()  { printf '   %s\n' "$1"; }
ok()    { printf '   [ok] %s\n' "$1"; }
warn()  { printf '   [!]  %s\n' "$1"; }
fail()  { printf '%s\n' "$1" >&2; exit "${2:-1}"; }

human_size() {
  du -sh "$1" 2>/dev/null | awk '{print $1}'
}

model_present() {
  [ -f "$1/config.json" ] && [ -f "$1/model.safetensors" ]
}

# --------------------------------------------------------------------------- #
# 1) Docker
# --------------------------------------------------------------------------- #
step '1/6 检查 Docker'

command -v docker >/dev/null 2>&1 || fail '没找到 docker：先安装 Docker Desktop for Mac。' 2
if ! docker info --format '{{.ServerVersion}}' >/dev/null 2>&1; then
  fail 'Docker 守护进程没起来：先启动 Docker Desktop（菜单栏鲸鱼图标），再重试。' 2
fi
ok "daemon $(docker info --format '{{.ServerVersion}}' 2>/dev/null)"

ARCH="$(uname -m)"
info "架构: $ARCH（Docker Desktop for Mac 无 NVIDIA/Metal 直通 → 容器内只能 CPU）"
if [ "$ARCH" != "arm64" ] && [ "$ARCH" != "aarch64" ]; then
  warn 'Intel Mac：镜像和依赖都是 linux/amd64 原生，能跑，但 CPU 推理更慢'
fi

# --------------------------------------------------------------------------- #
# 2) 本地模型
# --------------------------------------------------------------------------- #
step '2/6 检查本地模型权重'

MISSING=()
for NAME in qwen3tts-0.6b-base qwen3tts-0.6b-custom; do
  DIR="$ROOT/data/models/$NAME"
  if model_present "$DIR"; then
    ok "$NAME  $(human_size "$DIR")"
  else
    warn "$NAME 缺失"
    MISSING+=("$NAME")
  fi
done

if [ "${#MISSING[@]}" -gt 0 ]; then
  if [ "$DOWNLOAD_MISSING" = "1" ]; then
    PY=""
    if [ -x "$ROOT/.venv/bin/python" ]; then PY="$ROOT/.venv/bin/python"; else PY="$(command -v python3 || true)"; fi
    [ -n "$PY" ] || fail '找不到 python3，无法下载模型（-m novel_tts models download）。' 2
    info "下载缺失模型（约 4.7 GB）: ${MISSING[*]}"
    if [ -n "$PROXY" ]; then
      HTTPS_PROXY="$PROXY" HTTP_PROXY="$PROXY" "$PY" -m novel_tts models download --engine all --proxy "$PROXY"
    else
      "$PY" -m novel_tts models download --engine all
    fi
    for NAME in qwen3tts-0.6b-base qwen3tts-0.6b-custom; do
      model_present "$ROOT/data/models/$NAME" || fail "下载后仍然缺失：$NAME" 1
    done
    MISSING=()
  else
    printf '\n本地缺模型：%s\n' "${MISSING[*]}" >&2
    info '先下载，或加 --download-missing 让本脚本自动下：'
    info '  ./.venv/bin/python -m novel_tts models download --engine all'
    fail '也可以只用 mock 引擎：--no-engine 且容器里 NOVEL_TTS_ENGINE=mock' 2
  fi
fi

# --------------------------------------------------------------------------- #
# 3) 模型构建上下文
# --------------------------------------------------------------------------- #
step "3/6 模型构建上下文（模式: $MODELS）"

PLACEHOLDER_CTX="$ROOT/docker/build-context/models"

if [ "$MODELS" = "copy" ]; then
  [ "${#MISSING[@]}" -eq 0 ] || fail '缺模型时不能 --models copy；先补模型或改用 --models mount + mock 引擎。' 2
  # 直接把 data/models 当命名上下文：目录结构正好对上 Dockerfile 的两条 COPY，零拷贝
  CTX="$ROOT/data/models"
  for NAME in qwen3tts-0.6b-base qwen3tts-0.6b-custom; do
    info "$NAME: $(human_size "$CTX/$NAME")"
  done
  ok "构建上下文 = $CTX（直接 COPY 进镜像）"
else
  # mount 模式：只给占位目录，运行时把 ./data/models 只读挂进去
  for NAME in qwen3tts-0.6b-base qwen3tts-0.6b-custom; do
    mkdir -p "$PLACEHOLDER_CTX/$NAME"
    if [ ! -f "$PLACEHOLDER_CTX/$NAME/.placeholder" ]; then
      echo 'models mounted at runtime from ./data/models' > "$PLACEHOLDER_CTX/$NAME/.placeholder"
    fi
  done
  CTX="$PLACEHOLDER_CTX"
  ok '占位上下文就绪（运行时只读挂载 ./data/models）'
fi

printf '%s' "$MODELS" > "$ROOT/docker/.models-mode"

# --------------------------------------------------------------------------- #
# 4) 构建
# --------------------------------------------------------------------------- #
step '4/6 docker build'

BUILD_ARGS=(
  build
  --file "$ROOT/docker/Dockerfile"
  --tag "$IMAGE"
  --build-context "models=$CTX"
  --build-arg "PYTHON_IMAGE=$PYTHON_IMAGE"
  --build-arg "TORCH_VERSION=$TORCH_VERSION"
  --build-arg "TORCHAUDIO_VERSION=$TORCHAUDIO_VERSION"
  --build-arg "TORCH_INDEX_URL=$TORCH_INDEX_URL"
  --build-arg "BASE_INDEX_URL=$BASE_INDEX_URL"
  --build-arg "WITH_ENGINE=$WITH_ENGINE"
)
if [ -n "$PROXY" ]; then
  BUILD_ARGS+=(
    --build-arg "HTTP_PROXY=$PROXY"
    --build-arg "HTTPS_PROXY=$PROXY"
    --build-arg "http_proxy=$PROXY"
    --build-arg "https_proxy=$PROXY"
    --build-arg "NO_PROXY=127.0.0.1,localhost"
  )
  info "构建代理 = $PROXY"
fi
if [ "$NO_CACHE" = "1" ]; then
  BUILD_ARGS+=(--no-cache)
fi
BUILD_ARGS+=("$ROOT")

info "镜像 = $IMAGE"
if [ "$WITH_ENGINE" = "1" ]; then
  info '引擎依赖 = 含 Qwen3-TTS（CPU 推理，慢）'
else
  info '引擎依赖 = 不装（mock only）'
fi
info "torch = $TORCH_VERSION from $TORCH_INDEX_URL"
printf '\n'

if ! docker "${BUILD_ARGS[@]}"; then
  printf '\n' >&2
  fail '构建失败。常见原因：代理（--proxy）、torch 版本/索引不匹配（--torch-version/--torch-index）、磁盘不足。' 1
fi

IMAGE_SIZE="$(docker image inspect "$IMAGE" --format '{{.Size}}' 2>/dev/null || true)"
if [ -n "$IMAGE_SIZE" ]; then
  ok "镜像大小 $(awk -v b="$IMAGE_SIZE" 'BEGIN{printf "%.2f GB", b/1024/1024/1024}')"
fi

# --------------------------------------------------------------------------- #
# 5) 自检
# --------------------------------------------------------------------------- #
if [ "$SKIP_VERIFY" = "1" ]; then
  step '5/6 自检（已跳过）'
else
  step '5/6 容器自检'

  if [ "$WITH_ENGINE" = "1" ]; then
    info '— torch（CPU）—'
    docker run --rm "$IMAGE" python -c 'import torch; print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| threads", torch.get_num_threads())' 2>&1 | sed 's/^/   /' || true
  else
    warn 'mock-only 镜像：没装 torch，真实引擎不可用'
  fi

  info '— 模型 —'
  docker run --rm "$IMAGE" python -c 'from novel_tts.engines import qwen3tts; print("base_present", qwen3tts.base_present()); print("custom_present", qwen3tts.custom_present())' 2>&1 | sed 's/^/   /' || true
  if [ "$MODELS" = "mount" ]; then
    warn 'mount 模式：镜像里没有权重，false 属正常，运行时会挂载 ./data/models'
  fi
fi

step '6/6 完成'
ok "镜像: $IMAGE   模型模式: $MODELS"
info "启动: ./scripts/docker_run_mac.sh --models $MODELS"
if [ "$WITH_ENGINE" = "0" ]; then
  warn 'mock-only 镜像：容器里保持 NOVEL_TTS_ENGINE=mock'
fi
