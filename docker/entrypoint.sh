#!/usr/bin/env bash
# docker/entrypoint.sh —— 容器入口：补默认环境 + 建目录，然后把命令交给 novel_tts
#
#   docker run ... novel-tts:local                  # 等价 serve
#   docker run ... novel-tts:local doctor           # python -m novel_tts doctor
#   docker run ... novel-tts:local models download --engine all
#   docker run ... novel-tts:local bash             # 进容器排查
#   docker run ... novel-tts:local python -c "..."  # 任意可执行文件
set -euo pipefail

: "${NOVEL_TTS_HOME:=/app}"
export NOVEL_TTS_HOME

: "${NOVEL_TTS_DATA_DIR:=${NOVEL_TTS_HOME}/data}"
export NOVEL_TTS_DATA_DIR

: "${PYTHONPATH:=${NOVEL_TTS_HOME}/src}"
export PYTHONPATH

: "${TMPDIR:=${NOVEL_TTS_HOME}/.tmp}"
export TMPDIR

: "${HF_HOME:=${NOVEL_TTS_HOME}/.cache/hf}"
: "${HUGGINGFACE_HUB_CACHE:=${HF_HOME}/hub}"
export HF_HOME HUGGINGFACE_HUB_CACHE

: "${NOVEL_TTS_HOST:=0.0.0.0}"
: "${NOVEL_TTS_PORT:=8787}"
: "${NOVEL_TTS_ENGINE:=auto}"
export NOVEL_TTS_HOST NOVEL_TTS_PORT NOVEL_TTS_ENGINE

# 真实引擎要有 GPU：--gpus all / compose 的 nvidia 设备请求会把 /dev/nvidia0 注进来。
# 没有就提前说清楚，免得在日志里翻半天才知道在跑 CPU。
if [ "${NOVEL_TTS_ENGINE,,}" != "mock" ] && [ ! -e /dev/nvidia0 ]; then
  echo "[docker] 警告：容器里没有 /dev/nvidia0 —— GPU 未注入，真实引擎会退回 CPU（很慢）。" >&2
  echo "[docker] Windows/Linux 请带上 docker-compose.gpu.yml（scripts/docker_run*.? 会自动带）。" >&2
fi

mkdir -p \
  "${NOVEL_TTS_DATA_DIR}/voices" \
  "${NOVEL_TTS_DATA_DIR}/cache" \
  "${NOVEL_TTS_DATA_DIR}/db" \
  "${NOVEL_TTS_DATA_DIR}/dict" \
  "${NOVEL_TTS_DATA_DIR}/logs" \
  "${NOVEL_TTS_DATA_DIR}/novels" \
  "${NOVEL_TTS_DATA_DIR}/readaloud" \
  "${NOVEL_TTS_DATA_DIR}/run" \
  "${TMPDIR}" "${HF_HOME}" 2>/dev/null || true

cmd="${1:-serve}"
shift || true

case "${cmd}" in
  serve)
    args=(serve --host "${NOVEL_TTS_HOST}" --port "${NOVEL_TTS_PORT}" --no-open)
    # 容器里 PID 1 由 tini 兜着，单进程更干净；要宿主机那套"崩了自动重启"就设 NOVEL_TTS_SUPERVISOR=1
    if [ "${NOVEL_TTS_SUPERVISOR:-0}" != "1" ]; then
      args+=(--no-supervisor)
    fi
    echo "[docker] novel-tts serve -> http://0.0.0.0:${NOVEL_TTS_PORT}/  engine=${NOVEL_TTS_ENGINE} data=${NOVEL_TTS_DATA_DIR}"
    exec python -m novel_tts "${args[@]}" "$@"
    ;;
  sh|bash|shell)
    exec /bin/bash "$@"
    ;;
  *)
    if command -v "${cmd}" >/dev/null 2>&1; then
      exec "${cmd}" "$@"
    fi
    exec python -m novel_tts "${cmd}" "$@"
    ;;
esac
