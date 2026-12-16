#!/usr/bin/env bash
# scripts/env.sh —— macOS / Linux：所有入口先 source 此文件
set -a
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export NOVEL_TTS_HOME="$ROOT"
export TMPDIR="$ROOT/.tmp"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export HF_HOME="$ROOT/.cache/hf"
export HUGGINGFACE_HUB_CACHE="$ROOT/.cache/hf/hub"
export MODELSCOPE_CACHE="$ROOT/.cache/modelscope"
export TORCH_HOME="$ROOT/.cache/torch"
export TORCH_EXTENSIONS_DIR="$ROOT/.cache/torch_ext"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export NOVEL_TTS_DATA_DIR="$ROOT/data"
export PYTHONPATH="$ROOT/src"
set +a

mkdir -p "$ROOT/.tmp" "$ROOT/.cache/pip" "$ROOT/.cache/uv" "$ROOT/.cache/hf" \
  "$ROOT/.cache/modelscope" "$ROOT/.cache/torch" "$ROOT/.cache/torch_ext" \
  "$ROOT/.cache/matplotlib" "$ROOT/data/models" "$ROOT/data/voices" \
  "$ROOT/data/dict" "$ROOT/data/cache" "$ROOT/data/db" "$ROOT/data/logs" \
  "$ROOT/exports" "$ROOT/backups"

if [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3 || command -v python)"
fi
export NOVEL_TTS_PYTHON="$PY"

echo "[env] root   = $ROOT"
echo "[env] python = $PY"
echo "[env] data   = $NOVEL_TTS_DATA_DIR"
