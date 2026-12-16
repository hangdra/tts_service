# scripts/start.ps1 —— 前台启动；-Detach 则后台常驻
param([switch]$Detach)
. (Join-Path $PSScriptRoot 'env.ps1')
$root = Split-Path -Parent $PSScriptRoot
if ($Detach) {
  & $env:NOVEL_TTS_PYTHON -m novel_tts serve --detach @args
  exit $LASTEXITCODE
}
& $env:NOVEL_TTS_PYTHON -m novel_tts serve @args
