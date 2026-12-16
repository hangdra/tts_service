param(
  [switch]$Detach,
  [int]$Port = 8787
)
# scripts/fast.ps1 —— 按显存自动选“本机最快组合”，然后启动服务
#
#   .\scripts\fast.ps1              # 前台
#   .\scripts\fast.ps1 -Detach      # 后台常驻
#
# 组合依据（5070 Ti 16 GB 实测，见 docs/eval/perf-2026-12-14-fastest.md）：
#   - CUDA Graph 解码必开（关掉慢 6 倍）
#   - 批 12 是 0.6B CustomVoice 的吞吐拐点（RTF 0.06）；批 16 反而回退
#   - 图预算要跟着显存走：8 GB 卡用 6 句/8000 帧，16 GB 卡用 12 句/16000 帧
#   - 启动预热把 codec autotune + 图捕获提前付掉

. (Join-Path $PSScriptRoot 'env.ps1')
$root = Split-Path -Parent $PSScriptRoot

$vram = 0
try {
  $line = (& nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1)
  if ($line) { $vram = [int]($line.Trim()) }
} catch { }

if ($vram -ge 20000) {
  $batch = 12; $frames = 20000
} elseif ($vram -ge 14000) {
  $batch = 12; $frames = 16000
} elseif ($vram -ge 10000) {
  $batch = 10; $frames = 12000
} elseif ($vram -gt 0) {
  $batch = 6; $frames = 8000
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
