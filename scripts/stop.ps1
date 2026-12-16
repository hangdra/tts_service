# scripts/stop.ps1 —— 停止 --detach 启动的后台服务
. (Join-Path $PSScriptRoot 'env.ps1')
& $env:NOVEL_TTS_PYTHON -m novel_tts stop
