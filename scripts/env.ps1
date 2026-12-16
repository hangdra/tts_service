# scripts/env.ps1 —— 所有启动/安装/测试入口先 dot-source 此文件
# 目的：C 盘零写入。缓存、临时文件、模型、日志全部落在项目目录内。
$root = Split-Path -Parent $PSScriptRoot

$env:NOVEL_TTS_HOME = $root
$env:TMP = "$root\.tmp"
$env:TEMP = "$root\.tmp"
$env:TMPDIR = "$root\.tmp"
$env:PIP_CACHE_DIR = "$root\.cache\pip"
$env:UV_CACHE_DIR = "$root\.cache\uv"
$env:HF_HOME = "$root\.cache\hf"
$env:HUGGINGFACE_HUB_CACHE = "$root\.cache\hf\hub"
$env:MODELSCOPE_CACHE = "$root\.cache\modelscope"
$env:TORCH_HOME = "$root\.cache\torch"
$env:TORCH_EXTENSIONS_DIR = "$root\.cache\torch_ext"
$env:TORCHINDUCTOR_CACHE_DIR = "$root\.cache\torchinductor"
$env:TRITON_CACHE_DIR = "$root\.cache\triton"
$env:CUDA_CACHE_PATH = "$root\.cache\cuda"
$env:MPLCONFIGDIR = "$root\.cache\matplotlib"
$env:PNPM_HOME = "$root\.cache\pnpm"
$env:npm_config_cache = "$root\.cache\npm"
$env:NOVEL_TTS_DATA_DIR = "$root\data"
$env:PYTHONPATH = "$root\src"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$dirs = @(
  "$root\.tmp", "$root\.cache\pip", "$root\.cache\uv", "$root\.cache\hf",
  "$root\.cache\modelscope", "$root\.cache\torch", "$root\.cache\torch_ext",
  "$root\.cache\torchinductor", "$root\.cache\triton", "$root\.cache\cuda",
  "$root\.cache\matplotlib", "$root\.cache\npm", "$root\.cache\pnpm",
  "$root\data", "$root\data\models", "$root\data\voices", "$root\data\dict",
  "$root\data\cache", "$root\data\db", "$root\data\logs", "$root\exports", "$root\backups"
)
New-Item -ItemType Directory -Force -Path $dirs | Out-Null

# 解释器：优先项目内 .venv，回退 TrainModel（两者都不在 C 盘）
$py = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $py)) {
  $py = 'F:\code\TrainModel\.venv\Scripts\python.exe'
}
$env:NOVEL_TTS_PYTHON = $py

# ffmpeg：环境变量 > PATH > 已知目录
if (-not $env:NOVEL_TTS_FFMPEG) {
  $cmd = Get-Command ffmpeg -ErrorAction SilentlyContinue
  if ($cmd) {
    $env:NOVEL_TTS_FFMPEG = $cmd.Source
  } else {
    $cand = Get-ChildItem 'F:\code' -Directory -Filter 'ffmpeg*' -ErrorAction SilentlyContinue |
      ForEach-Object { Join-Path $_.FullName 'bin\ffmpeg.exe' } |
      Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($cand) { $env:NOVEL_TTS_FFMPEG = $cand }
  }
}

Write-Host "[env] root      = $root"
Write-Host "[env] python    = $py"
Write-Host "[env] data      = $env:NOVEL_TTS_DATA_DIR"
Write-Host "[env] tmp/cache = F:\code\voice_project\.tmp / .cache"
if ($env:NOVEL_TTS_FFMPEG) { Write-Host "[env] ffmpeg    = $env:NOVEL_TTS_FFMPEG" }
