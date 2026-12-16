#!/usr/bin/env bash
# scripts/docker_run_mac.sh —— macOS：启动 / 停止 / 查看 novel-tts 容器
#
#   ./scripts/docker_run_mac.sh                 # 启动（CPU 容器；默认 mock 引擎）
#   ./scripts/docker_run_mac.sh --engine qwen3tts   # 真引擎跑 CPU（很慢，只适合接口验证）
#   ./scripts/docker_run_mac.sh --port 8788     # 换宿主机端口（默认 8787）
#   ./scripts/docker_run_mac.sh --action logs   # 跟踪日志
#   ./scripts/docker_run_mac.sh --action status # 状态 + 服务自报
#   ./scripts/docker_run_mac.sh --action down   # 停止
#   ./scripts/docker_run_mac.sh --action shell  # 进容器
#   ./scripts/docker_run_mac.sh --action doctor # 容器内 novel_tts doctor
#   ./scripts/docker_run_mac.sh --action build  # 先构建再启动
#
# 想在 Mac 上真正"听书"：用原生 ./scripts/fast_mac.sh（MLX），比容器里 CPU 快一个量级。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ACTION=up
PORT=8787
MODELS=auto
ENGINE=mock
IMAGE=novel-tts:local-mac
CONTAINER=novel-tts
TIMEOUT_SEC=300

usage() {
  sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
  exit 0
}

while [ $# -gt 0 ]; do
  case "$1" in
    --action|-a) ACTION="${2:?}"; shift 2 ;;
    --port|-p) PORT="${2:?}"; shift 2 ;;
    --models) MODELS="${2:?}"; shift 2 ;;
    --engine) ENGINE="${2:?}"; shift 2 ;;
    --image) IMAGE="${2:?}"; shift 2 ;;
    --container) CONTAINER="${2:?}"; shift 2 ;;
    --timeout) TIMEOUT_SEC="${2:?}"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

case "$ACTION" in
  up|down|restart|logs|status|ps|shell|doctor|build|wait) ;;
  *) echo "--action 只能是 up|down|restart|logs|status|ps|shell|doctor|build|wait" >&2; exit 2 ;;
esac
case "$MODELS" in copy|mount|auto) ;; *) echo "--models 只能是 copy|mount|auto" >&2; exit 2 ;; esac
case "$ENGINE" in auto|mock|qwen3tts) ;; *) echo "--engine 只能是 auto|mock|qwen3tts" >&2; exit 2 ;; esac

info() { printf '   %s\n' "$1"; }
ok()   { printf '   [ok] %s\n' "$1"; }
warn() { printf '   [!]  %s\n' "$1"; }
step() { printf '\n== %s ==\n' "$1"; }
fail() { printf '%s\n' "$1" >&2; exit "${2:-1}"; }

resolve_models_mode() {
  if [ "$MODELS" != "auto" ]; then
    printf '%s' "$MODELS"
    return
  fi
  if [ -f "$ROOT/docker/.models-mode" ]; then
    local mode
    mode="$(cat "$ROOT/docker/.models-mode")"
    if [ "$mode" = "mount" ] || [ "$mode" = "copy" ]; then
      printf '%s' "$mode"
      return
    fi
  fi
  printf 'copy'
}

assert_docker() {
  command -v docker >/dev/null 2>&1 || fail '没找到 docker：先安装 Docker Desktop for Mac。' 2
  docker info --format '{{.ServerVersion}}' >/dev/null 2>&1 || fail 'Docker 守护进程没起来：先启动 Docker Desktop。' 2
}

container_state() {
  local raw
  if ! raw="$(docker inspect --format '{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' "$CONTAINER" 2>/dev/null)"; then
    printf 'absent'
    return
  fi
  printf '%s' "${raw:-absent}"
}

wait_healthy() {
  local deadline=$((SECONDS + TIMEOUT_SEC)) state="" last=""
  while [ "$SECONDS" -lt "$deadline" ]; do
    state="$(container_state)"
    if [ "$state" != "$last" ]; then
      info "state: $state"
      last="$state"
    fi
    case "$state" in
      running\|healthy) return 0 ;;
      exited\|*) return 1 ;;
      absent) return 1 ;;
    esac
    sleep 3
  done
  return 1
}

MODELS_MODE="$(resolve_models_mode)"

COMPOSE=(docker compose -f "$ROOT/docker-compose.yml")
if [ "$MODELS_MODE" = "mount" ]; then
  COMPOSE+=(-f "$ROOT/docker-compose.models-mount.yml")
fi

export NOVEL_TTS_HOST_PORT="$PORT"
export NOVEL_TTS_ENGINE="$ENGINE"
export NOVEL_TTS_IMAGE="$IMAGE"
export NOVEL_TTS_CONTAINER="$CONTAINER"

assert_docker

if [ "$ACTION" = "build" ]; then
  step '先构建镜像'
  BUILD_FLAG=(--models "$MODELS_MODE" --image "$IMAGE")
  if [ "$ENGINE" = "qwen3tts" ] || [ "$ENGINE" = "auto" ]; then
    BUILD_FLAG+=(--with-engine)
  fi
  "$ROOT/scripts/docker_build_mac.sh" "${BUILD_FLAG[@]}"
  ACTION=up
fi

if [ "$ACTION" = "up" ] || [ "$ACTION" = "restart" ]; then
  if ! docker image inspect "$IMAGE" --format '{{.Id}}' >/dev/null 2>&1; then
    fail "本地没有镜像 $IMAGE。先构建：./scripts/docker_build_mac.sh --models $MODELS_MODE" 2
  fi
fi

case "$ACTION" in
  up)
    step "启动 novel-tts（模型: $MODELS_MODE / 引擎: $ENGINE / 端口: $PORT）"
    "${COMPOSE[@]}" up -d
    if wait_healthy; then
      ok "已就绪 -> http://127.0.0.1:$PORT/   （阅读器由 ebook-library 项目提供）"
      info "停止: ./scripts/docker_run_mac.sh --action down"
      info "日志: ./scripts/docker_run_mac.sh --action logs"
    else
      warn '健康检查未通过。最近日志：'
      "${COMPOSE[@]}" logs --tail 40
      fail '一直不健康就按上面的日志排查（模型加载/端口占用/内存不足）。' 1
    fi
    ;;

  down)
    step '停止并移除容器'
    "${COMPOSE[@]}" down
    ok '已停止（音色库/预生成音频都在宿主机 data/ 里，没删）'
    ;;

  restart)
    step '重启容器'
    "${COMPOSE[@]}" restart
    wait_healthy || fail '没在超时内就绪，看日志：./scripts/docker_run_mac.sh --action logs' 1
    ok "已就绪 -> http://127.0.0.1:$PORT/"
    ;;

  logs)
    "${COMPOSE[@]}" logs --tail 120 -f
    ;;

  ps)
    "${COMPOSE[@]}" ps
    ;;

  wait)
    wait_healthy || fail '未在超时内就绪' 1
    ok "已就绪 -> http://127.0.0.1:$PORT/"
    ;;

  status)
    step '容器'
    "${COMPOSE[@]}" ps
    STATE="$(container_state)"
    info "state = $STATE"
    if [ "$STATE" = "absent" ]; then
      fail '容器没在跑；先执行 ./scripts/docker_run_mac.sh' 1
    fi
    step '服务自报（/api/v1/system/info）'
    docker exec "$CONTAINER" python -c '
import json, os, urllib.request
port = os.environ.get("NOVEL_TTS_PORT", "8787")
try:
    with urllib.request.urlopen("http://127.0.0.1:" + port + "/api/v1/system/info", timeout=5) as resp:
        info = json.load(resp)
except Exception as exc:
    print("拿不到 system/info:", exc)
    raise SystemExit(1)
print("engine   :", info.get("engine"))
print("device   :", info.get("device"))
print("batch    :", info.get("batch_size"))
for item in info.get("engines", []):
    print("engines  :", item.get("name"), "ok" if item.get("available") else "missing", item.get("detail") or "")
'
    step '最近日志'
    "${COMPOSE[@]}" logs --tail 15
    ;;

  shell)
    info '进入容器（exit 退出）。容器内可用：python -m novel_tts doctor / ls /app/data'
    docker exec -it "$CONTAINER" bash
    ;;

  doctor)
    docker exec "$CONTAINER" python -m novel_tts doctor
    ;;
esac
