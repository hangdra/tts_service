# scripts/setup_windows.ps1 —— Windows 一键安装（不新建 Python 环境，不写 C 盘）
param(
  [string]$Python = "",
  [string]$Proxy = "",
  [switch]$SkipEngine,
  [switch]$SkipModels
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
. (Join-Path $PSScriptRoot "env.ps1")

if (-not $Python) { $Python = $env:NOVEL_TTS_PYTHON }
if (-not (Test-Path -LiteralPath $Python)) {
  Write-Error "找不到解释器: $Python（请先把 .venv 放到项目内）"
}
if ($Proxy) {
  $env:HTTPS_PROXY = $Proxy
  $env:HTTP_PROXY = $Proxy
  $env:NO_PROXY = "127.0.0.1,localhost"
  Write-Host "[setup] proxy = $Proxy"
}

Write-Host "`n== 1/4 安装主服务依赖 =="
& $Python -m pip install --disable-pip-version-check -r "$root\requirements.txt" -c "$root\constraints-torch.txt"

if (-not $SkipEngine) {
  Write-Host "`n== 2/4 安装 Qwen3-TTS 引擎依赖 =="
  & $Python -m pip install --disable-pip-version-check -r "$root\requirements-engine.txt" -c "$root\constraints-torch.txt"
  if (-not $SkipModels) {
    Write-Host "`n== 3/4 下载模型（两套，约 4.7 GB） =="
    $modelArgs = @("-m", "novel_tts", "models", "download", "--engine", "all")
    if ($Proxy) { $modelArgs += @("--proxy", $Proxy) }
    & $Python @modelArgs
  }
} else {
  Write-Host "`n== 跳过引擎依赖与模型（仅 mock 引擎） =="
}

Write-Host "`n== 4/4 初始化 + 自检 =="
& $Python -m novel_tts init
& $Python -m novel_tts doctor --strict-no-c
Write-Host "`n完成。启动： .\scripts\start.ps1"

