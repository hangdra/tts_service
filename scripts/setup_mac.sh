#!/usr/bin/env bash
# scripts/setup_mac.sh —— macOS 安装
#   ./scripts/setup_mac.sh                # 只装主服务（mock 引擎，秒级可跑）
#   ./scripts/setup_mac.sh --with-engine  # 额外装 Qwen3-TTS（Apple Silicon 走 MPS，慢但能跑）
#   ./scripts/setup_mac.sh --with-mlx     # 装 mlx-audio（Apple Silicon 原生，最快；推荐）
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# 0) 先确保项目内有 .venv。
#    Homebrew / python.org 的 Python 3.12+ 是 externally-managed，直接 pip install 会被
#    拒绝（PEP 668: externally-managed-environment），所以必须建独立 venv 再装。
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "== 创建项目内 .venv =="
  for cand in python3.13 python3.12 python3; do
    if command -v "$cand" >/dev/null 2>&1 && \
       "$cand" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 12) else 1)' 2>/dev/null; then
      echo "   使用 $cand ($("$cand" -V 2>&1))"
      "$cand" -m venv "$ROOT/.venv"
      break
    fi
  done
fi
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  cat >&2 <<'ERR'
[错误] 需要 Python 3.12+ 才能建 .venv。先装：
  brew install python@3.12
再重跑：./scripts/setup_mac.sh --with-mlx
ERR
  exit 1
fi

source "$ROOT/scripts/env.sh"

WITH_ENGINE=0
WITH_MLX=0
for arg in "$@"; do
  case "$arg" in
    --with-engine) WITH_ENGINE=1 ;;
    --with-mlx) WITH_MLX=1 ;;
    *) echo "未知参数: $arg" >&2; exit 2 ;;
  esac
done

echo "== 安装主服务依赖 =="
"$NOVEL_TTS_PYTHON" -m pip install --disable-pip-version-check -r "$ROOT/requirements.txt"

if [ "$WITH_ENGINE" = "1" ]; then
  echo "== 安装 Qwen3-TTS 引擎依赖（Apple Silicon 专用 torch 轮子，不需要 CUDA）=="
  "$NOVEL_TTS_PYTHON" -m pip install --disable-pip-version-check -r "$ROOT/requirements-engine.txt"
  echo "== 下载两套 0.6B 权重（约 4.7 GB）=="
  "$NOVEL_TTS_PYTHON" -m novel_tts models download --engine all
fi

if [ "$WITH_MLX" = "1" ]; then
  echo "== 安装 mlx-audio（Apple Silicon 原生，首次加载模型会自动下载到 .cache/hf）=="
  "$NOVEL_TTS_PYTHON" -m pip install --disable-pip-version-check -U mlx-audio
  echo "== MLX 引擎自检 =="
  "$NOVEL_TTS_PYTHON" -c "import mlx_audio, mlx.core as mx; print('mlx-audio ok, default device:', mx.default_device())"
fi

echo "== 初始化 =="
"$NOVEL_TTS_PYTHON" -m novel_tts init
echo "== 自检 =="
"$NOVEL_TTS_PYTHON" -m novel_tts doctor
cat <<'TIP'

完成。启动（推荐）： ./scripts/fast_mac.sh

Mac 上跑真实引擎的策略：
  - 首选 MLX：先 ./scripts/setup_mac.sh --with-mlx，再 ./scripts/fast_mac.sh
    （8 GB Air 自动 0.6B-4bit + 批 2；16 GB+ 自动 8bit + 批 4）
  - 只有 MPS 也能跑，但实测 16 GB M1 的 0.6B RTF≈4.36（合成比播放慢 4 倍），不建议
  - 想省事：把引擎留在 Windows 那台，Mac 用 ebook-library 阅读器连接 http://<Windows-IP>:8787
TIP
