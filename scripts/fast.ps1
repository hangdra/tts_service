param(
  [switch]$Detach,
  [int]$Port = 8787
)
# scripts/fast.ps1 —— 按显存自动选“本机最快组合”，然后启动服务
#
#   .\scripts\fast.ps1              # 前台
#   .\scripts\fast.ps1 -Detach      # 后台常驻
#
# 组合依据（5070 Ti 16 GB 实测）：
#   - CUDA Graph 解码必开（关掉慢 6 倍）
#   - 批 32 + 按句子长度分桶 + 跨块合并，比旧的批 10~12 快约 1.5~2 倍；
#     预置音色只加载 CustomVoice（Base 克隆模型懒加载），显存留给 CUDA Graph
#   - 图预算跟着显存走；批 32 需要 batch×档位 ≤ 帧预算（16 GB → 40000 帧）
#   - 启动预热把 codec autotune + 图捕获提前付掉

. (Join-Path $PSScriptRoot 'env.ps1')
$root = Split-Path -Parent $PSScriptRoot

$vram = 0
try {
  $line = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  if ($line) { $vram = [int]($line.Trim()) }
} catch { }

if ($vram -ge 20000) {
  $batch = 32; $frames = 48000
} elseif ($vram -ge 14000) {
  $batch = 32; $frames = 40000
} elseif ($vram -ge 10000) {
  $batch = 16; $frames = 24000
} elseif ($vram -gt 0) {
  $batch = 8; $frames = 12000
} else {
  $batch = 6; $frames = 6000
}

$env:NOVEL_TTS_GPU_GRAPH = '1'
$env:NOVEL_TTS_GRAPH_MAX_FRAMES = "$frames"
$env:NOVEL_TTS_BATCH_SIZE = "$batch"
$env:NOVEL_TTS_WARMUP_SYNTH = '1'
$env:NOVEL_TTS_NO_GC = '1'

Write-Host "[fast] VRAM=${vram}MiB → batch=$batch, graph_frames=$frames, CUDA Graph=on, warmup=on"
Write-Host "[fast] 交互朗读仍按 1→3→6 句分组；后台预生成会吃满 batch=$batch"

if ($Detach) {
  & $env:NOVEL_TTS_PYTHON -m novel_tts serve --detach --port $Port @args
} else {
  & $env:NOVEL_TTS_PYTHON -m novel_tts serve --port $Port @args
}
exit $LASTEXITCODE
