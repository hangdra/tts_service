#!/usr/bin/env bash
# scripts/start.sh —— 前台启动服务
set -e
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/env.sh"
exec "$NOVEL_TTS_PYTHON" -m novel_tts serve "$@"
