# scripts/launch_service.ps1 —— 计划任务/NSSM 的启动包装：先设置落盘变量再起服务
. (Join-Path $PSScriptRoot 'env.ps1')
$root = Split-Path -Parent $PSScriptRoot
$log = Join-Path $env:NOVEL_TTS_DATA_DIR 'logs\service.log'
& $env:NOVEL_TTS_PYTHON -m novel_tts serve --no-open *>> $log
