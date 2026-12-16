#!/usr/bin/env bash
# scripts/pack_mac.sh —— 在 macOS/Linux 上重新打一次便携包（通常用不到，Windows 那边打就行）
#   ./scripts/pack_mac.sh
#   ./scripts/pack_mac.sh --tar --out /tmp/novel-tts-mac.tar.gz
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  PY="$(command -v python3 || command -v python)"
fi
exec "$PY" "$ROOT/scripts/pack_for_mac.py" "$@"
