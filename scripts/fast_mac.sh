#!/usr/bin/env bash
# scripts/fast_mac.sh —— Mac（Apple Silicon）最快组合
#
#   ./scripts/fast_mac.sh              # 前台
#   ./scripts/fast_mac.sh --detach     # 后台（serve --detach）
#
# 策略：
#   1) 装了 mlx-audio → 用 MLX 原生引擎（0.6B 8bit/4bit）。这是 M1 上唯一
#      能把 RTF 从 3~8 压到 ~0.3~0.8 的路线。
#   2) 没装 → 退回 PyTorch MPS，但把批量压到 2 句、关掉无意义的预热，
#      先把“能听”跑起来；建议再按 docs 里的说明装 mlx-audio。
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"

MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
MEM_GB=$(( MEM_BYTES / 1024 / 1024 / 1024 ))

if "$NOVEL_TTS_PYTHON" -c "import mlx_audio" >/dev/null 2>&1; then
  export NOVEL_TTS_ENGINE=mlx
  if [ "$MEM_GB" -lt 12 ]; then
    # 8 GB Air：4bit，批 2（再大就 swap）
    export NOVEL_TTS_MLX_CUSTOM_MODEL="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-4bit"
    export NOVEL_TTS_MLX_BASE_MODEL="mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit"
    export NOVEL_TTS_BATCH_SIZE=2
  else
    # 16 GB+：8bit，批 4
    export NOVEL_TTS_MLX_CUSTOM_MODEL="mlx-community/Qwen3-TTS-12Hz-0.6B-CustomVoice-8bit"
    export NOVEL_TTS_MLX_BASE_MODEL="mlx-community/Qwen3-TTS-12Hz-0.6B-Base-8bit"
    export NOVEL_TTS_BATCH_SIZE=4
  fi
  echo "[fast-mac] MLX 引擎：${NOVEL_TTS_MLX_CUSTOM_MODEL} / batch=${NOVEL_TTS_BATCH_SIZE}（内存 ${MEM_GB}GB）"
else
  export NOVEL_TTS_ENGINE=qwen3tts
  export NOVEL_TTS_QWEN_DEVICE=mps
  export NOVEL_TTS_QWEN_DTYPE=fp16
  export NOVEL_TTS_GPU_GRAPH=0
  export NOVEL_TTS_BATCH_SIZE=2
  export NOVEL_TTS_WARMUP_SYNTH=0
  echo "[fast-mac] 未装 mlx-audio，退回 PyTorch MPS（慢）。建议：./scripts/setup_mac.sh --with-mlx"
  echo "[fast-mac] 如果只是想听书，把引擎留在 Windows：用 ebook-library 阅读器连接 http://<Windows-IP>:8787"
fi

exec "$NOVEL_TTS_PYTHON" -m novel_tts serve "$@"
