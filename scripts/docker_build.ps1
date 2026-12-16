#Requires -Version 5.1
<#
scripts/docker_build.ps1 —— Windows：构建 novel-tts 的 Linux + CUDA 镜像

环境策略（本地有就复制，本地没有才下载）：
  ✅ 模型权重 data/models（约 4.7 GB）  → 作为命名构建上下文直接 COPY 进镜像，不下载、不产生临时副本
  ✅ 项目代码 / web / assets            → COPY 进镜像
  ⬇️ Linux 版 Python 依赖（torch+cu130 等） → 镜像内 pip 装一次（宿主机 .venv 是 Windows 二进制，进不了 Linux 容器）
  ⬇️ ffmpeg / libsndfile                → apt 装（本地那个 ffmpeg 是 Windows 的 exe，同样不通）

用法：
  .\scripts\docker_build.ps1                     # 默认：模型复制进镜像（镜像自包含）
  .\scripts\docker_build.ps1 -Models mount       # 模型不进镜像，运行时挂载（重建快、镜像小）
  .\scripts\docker_build.ps1 -Proxy http://127.0.0.1:1080
  .\scripts\docker_build.ps1 -NoEngine           # 只装 mock 引擎依赖（构建快，不能真实合成）
  .\scripts\docker_build.ps1 -DownloadMissing    # 本地缺模型时先下载（约 4.7 GB）

构建完直接跑： .\scripts\docker_run.ps1
#>
param(
  # 模型怎么进容器：copy=COPY 进镜像（默认）；mount=运行时只读挂载本地 data/models
  [ValidateSet('copy', 'mount')][string]$Models = 'copy',
  # 不装 Qwen3-TTS 引擎依赖（只要 mock 引擎时用，镜像小 ~4 GB）
  [switch]$NoEngine,
  [string]$Image = 'novel-tts:local',
  [string]$PythonImage = 'python:3.12-slim-bookworm',
  [string]$TorchVersion = '2.13.0',
  [string]$TorchAudioVersion = '2.11.0',
  [string]$TorchIndexUrl = 'https://download.pytorch.org/whl/cu130',
  [string]$BaseIndexUrl = 'https://pypi.org/simple',
  # 构建期代理（容器构建走 Docker Desktop 的网络；需要时显式传进来）
  [string]$Proxy = '',
  [switch]$NoCache,
  # 本地缺模型时自动下载（需要 .venv 里的 huggingface_hub + 网络）
  [switch]$DownloadMissing,
  # 跳过构建后的容器自检
  [switch]$SkipVerify
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$stopwatch = [System.Diagnostics.Stopwatch]::StartNew()

function Write-Step([string]$Text) {
  Write-Host ""
  Write-Host "== $Text ==" -ForegroundColor Cyan
}

function Write-Ok([string]$Text) { Write-Host "   [ok] $Text" -ForegroundColor Green }
function Write-Warn([string]$Text) { Write-Host "   [!]  $Text" -ForegroundColor Yellow }
function Write-Info([string]$Text) { Write-Host "   $Text" }

function Get-HumanSize([double]$Bytes) {
  if ($Bytes -ge 1GB) { return '{0:N2} GB' -f ($Bytes / 1GB) }
  if ($Bytes -ge 1MB) { return '{0:N1} MB' -f ($Bytes / 1MB) }
  return '{0:N0} KB' -f ($Bytes / 1KB)
}

function Test-ModelDir([string]$Dir) {
  return (Test-Path -LiteralPath (Join-Path $Dir 'config.json')) -and
         (Test-Path -LiteralPath (Join-Path $Dir 'model.safetensors'))
}

function Get-DirSize([string]$Dir) {
  if (-not (Test-Path -LiteralPath $Dir)) { return [double]0 }
  $sum = (Get-ChildItem -LiteralPath $Dir -Recurse -File -ErrorAction SilentlyContinue |
          Measure-Object -Property Length -Sum).Sum
  if ($null -eq $sum) { return [double]0 }
  return [double]$sum
}

# --------------------------------------------------------------------------- #
# 1) Docker 可用性
# --------------------------------------------------------------------------- #
Write-Step '1/6 检查 Docker'

$dockerCmd = Get-Command docker -ErrorAction SilentlyContinue
if (-not $dockerCmd) {
  Write-Host '找不到 docker 命令。请先安装 Docker Desktop 并重启终端。' -ForegroundColor Red
  exit 2
}
Write-Info "docker = $($dockerCmd.Source)"

$serverVersion = (& docker info --format '{{.ServerVersion}}' 2>$null)
if ($LASTEXITCODE -ne 0 -or -not $serverVersion) {
  Write-Host 'Docker 守护进程没起来（Docker Desktop 未启动 / 当前会话没权限）。' -ForegroundColor Red
  Write-Info '先手动启动 Docker Desktop，等托盘图标变绿后再跑本脚本。'
  exit 2
}
Write-Ok "daemon $serverVersion"

$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if ($nvidiaSmi) {
  $gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null | Select-Object -First 1)
  Write-Ok "宿主机 GPU: $gpu"
} else {
  Write-Warn '宿主机没找到 nvidia-smi：镜像能建，但真实引擎跑 CUDA 用不了'
}

# --------------------------------------------------------------------------- #
# 2) 本地模型（本地有 → 复制；本地没有 → 可选下载）
# --------------------------------------------------------------------------- #
Write-Step '2/6 检查本地模型权重'

$modelSpecs = @(
  @{ Name = 'qwen3tts-0.6b-base';   Label = 'Base（录制/上传音色克隆）' },
  @{ Name = 'qwen3tts-0.6b-custom'; Label = 'CustomVoice（预置/随机音色）' }
)

$missing = @()
foreach ($m in $modelSpecs) {
  $dir = Join-Path $root "data\models\$($m.Name)"
  if (Test-ModelDir $dir) {
    Write-Ok "$($m.Name)  $(Get-HumanSize (Get-DirSize $dir))  $($m.Label)"
  } else {
    Write-Warn "$($m.Name) 缺失  $($m.Label)"
    $missing += $m.Name
  }
}

if ($missing.Count -gt 0) {
  if ($DownloadMissing) {
    . (Join-Path $PSScriptRoot 'env.ps1')
    $py = $env:NOVEL_TTS_PYTHON
    if (-not (Test-Path -LiteralPath $py)) {
      Write-Host "找不到本地解释器：$py（-DownloadMissing 需要项目内 .venv）" -ForegroundColor Red
      exit 2
    }
    Write-Info "下载缺失模型（约 4.7 GB）: $($missing -join ', ')"
    $downloadArgs = @('-m', 'novel_tts', 'models', 'download', '--engine', 'all')
    if ($Proxy) { $downloadArgs += @('--proxy', $Proxy) }
    & $py @downloadArgs
    if ($LASTEXITCODE -ne 0) {
      Write-Host '模型下载失败。' -ForegroundColor Red
      exit 1
    }
    foreach ($m in $modelSpecs) {
      if (-not (Test-ModelDir (Join-Path $root "data\models\$($m.Name)"))) {
        Write-Host "下载后仍然缺失：$($m.Name)" -ForegroundColor Red
        exit 1
      }
    }
    $missing = @()
  } else {
    Write-Host ''
    Write-Host "本地缺模型：$($missing -join ', ')" -ForegroundColor Red
    Write-Info '先下载，或加 -DownloadMissing 让本脚本自动下：'
    Write-Info '  .\.venv\Scripts\python.exe -m novel_tts models download --engine all --proxy http://127.0.0.1:1080'
    Write-Info '只想跑 mock 引擎（不需要模型）：加 -NoEngine，并让容器 NOVEL_TTS_ENGINE=mock'
    exit 2
  }
}

# --------------------------------------------------------------------------- #
# 3) 模型构建上下文（本地文件直接进镜像，不下载、不产生临时副本）
# --------------------------------------------------------------------------- #
Write-Step "3/6 模型构建上下文（模式: $Models）"

$placeholderCtx = Join-Path $root 'docker\build-context\models'

if ($Models -eq 'copy') {
  # 直接把 data/models 当命名上下文：目录结构就是 qwen3tts-0.6b-base/ 与 qwen3tts-0.6b-custom/，
  # 正好对上 Dockerfile 里两条 COPY，零拷贝、零临时磁盘。
  $modelsContext = Join-Path $root 'data\models'
  foreach ($m in $modelSpecs) {
    $dir = Join-Path $modelsContext $m.Name
    Write-Info "$($m.Name): $(Get-HumanSize (Get-DirSize $dir))"
  }
  Write-Ok "构建上下文 = $modelsContext（直接 COPY 进镜像）"
  if ($NoEngine) {
    Write-Warn 'mock-only 镜像也会把这 4.7 GB 打进去；想省空间/时间用 -Models mount'
  }
} else {
  # mount 模式：只给占位目录，运行时再把 ./data/models 挂进去
  foreach ($m in $modelSpecs) {
    $dst = Join-Path $placeholderCtx $m.Name
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    if (-not (Test-Path -LiteralPath (Join-Path $dst '.placeholder'))) {
      Set-Content -LiteralPath (Join-Path $dst '.placeholder') -Value 'models mounted at runtime' -Encoding ASCII
    }
  }
  $modelsContext = $placeholderCtx
  Write-Ok '占位上下文就绪（运行时只读挂载 ./data/models）'
}

# 记住模式：运行脚本据此自动带上 docker-compose.models-mount.yml
Set-Content -LiteralPath (Join-Path $root 'docker\.models-mode') -Value $Models -Encoding ASCII -NoNewline

# --------------------------------------------------------------------------- #
# 4) 构建
# --------------------------------------------------------------------------- #
Write-Step '4/6 docker build'

$withEngine = '1'
if ($NoEngine) { $withEngine = '0' }

$buildArgs = @(
  'build',
  '--file', (Join-Path $root 'docker\Dockerfile'),
  '--tag', $Image,
  '--build-context', "models=$modelsContext",
  '--build-arg', "PYTHON_IMAGE=$PythonImage",
  '--build-arg', "TORCH_VERSION=$TorchVersion",
  '--build-arg', "TORCHAUDIO_VERSION=$TorchAudioVersion",
  '--build-arg', "TORCH_INDEX_URL=$TorchIndexUrl",
  '--build-arg', "BASE_INDEX_URL=$BaseIndexUrl",
  '--build-arg', "WITH_ENGINE=$withEngine"
)
if ($Proxy) {
  $buildArgs += @(
    '--build-arg', "HTTP_PROXY=$Proxy",
    '--build-arg', "HTTPS_PROXY=$Proxy",
    '--build-arg', "http_proxy=$Proxy",
    '--build-arg', "https_proxy=$Proxy",
    '--build-arg', 'NO_PROXY=127.0.0.1,localhost'
  )
  Write-Info "构建代理 = $Proxy"
}
if ($NoCache) { $buildArgs += '--no-cache' }
$buildArgs += $root

Write-Info "镜像 = $Image"
if ($NoEngine) { Write-Info '引擎依赖 = 不装（mock only）' } else { Write-Info '引擎依赖 = 含 Qwen3-TTS' }
Write-Info "torch = $TorchVersion from $TorchIndexUrl"
Write-Info '首次构建要下 Linux 版 torch/CUDA 运行时（约 3~4 GB，进镜像层后重建不会重复下）'
Write-Host ''

& docker @buildArgs
$buildExit = $LASTEXITCODE

if ($buildExit -ne 0) {
  Write-Host ''
  Write-Host "构建失败（exit $buildExit）。" -ForegroundColor Red
  Write-Info '常见原因：'
  Write-Info '  - 网络/代理：加 -Proxy http://127.0.0.1:1080（Docker Desktop 的网络设置也要能出网）'
  Write-Info '  - torch 索引没有该版本：用 -TorchVersion / -TorchIndexUrl 换成可用的 cuXXX 索引'
  Write-Info '  - 磁盘不够：copy 模式镜像约 12~14 GB（Docker Desktop 默认放 C 盘，见 docs/docker.md）'
  exit 1
}

$imageSize = (& docker image inspect $Image --format '{{.Size}}' 2>$null)
if ($imageSize) { Write-Ok "镜像大小 $(Get-HumanSize ([double]$imageSize))" }

# --------------------------------------------------------------------------- #
# 5) 自检：GPU + 模型
# --------------------------------------------------------------------------- #
if ($SkipVerify) {
  Write-Step '5/6 自检（已跳过）'
} else {
  Write-Step '5/6 容器自检'

  # 原生命令（docker）会把进度写 stderr，Windows PowerShell 5.1 在 Stop 模式下会把它当异常；
  # 自检这一段只做展示，放宽错误策略，避免"验证"本身把脚本打断。
  $savedEap = $ErrorActionPreference
  $ErrorActionPreference = 'Continue'
  try {
    if ($NoEngine) {
      Write-Warn 'mock-only 镜像：没装 torch，真实引擎不可用'
    } else {
      Write-Info '— CUDA / torch —'
      $probe = @'
import torch
print("torch", torch.__version__, "| cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0), "| cuda runtime", torch.version.cuda)
    print("capability", torch.cuda.get_device_capability(0))
else:
    print("!! CUDA 不可用：确认 compose 带了 docker-compose.gpu.yml、Docker Desktop 是 WSL2 后端")
'@
      $torchOut = & docker run --rm --gpus all $Image python -c $probe 2>&1
      $gpuExit = $LASTEXITCODE
      $torchOut | ForEach-Object { Write-Info "$_" }
      if ($gpuExit -ne 0) {
        Write-Warn 'GPU 自检失败（镜像本身没问题，但容器现在拿不到 GPU）'
        Write-Info '  排查：docker run --rm --gpus all python:3.12-slim nvidia-smi'
      }
    }

    Write-Info '— 模型 —'
    $modelProbe = @'
from novel_tts.engines import qwen3tts
from novel_tts.platform import paths
print("models_dir", paths.models_dir())
print("base_present", qwen3tts.base_present())
print("custom_present", qwen3tts.custom_present())
'@
    & docker run --rm $Image python -c $modelProbe 2>&1 | ForEach-Object { Write-Info "$_" }

    if ($Models -eq 'mount') {
      Write-Warn 'mount 模式：镜像里没有权重，模型自检 False 属正常，运行时会挂载 ./data/models'
    }
  } finally {
    $ErrorActionPreference = $savedEap
  }
}

# --------------------------------------------------------------------------- #
# 6) 收尾
# --------------------------------------------------------------------------- #
Write-Step '6/6 完成'
$stopwatch.Stop()
Write-Ok ("用时 {0:N1} 分钟" -f $stopwatch.Elapsed.TotalMinutes)
Write-Info "镜像: $Image   模型模式: $Models"
Write-Info "启动: .\scripts\docker_run.ps1 -Models $Models"
if ($NoEngine) {
  Write-Warn '这是 mock-only 镜像：容器里 NOVEL_TTS_ENGINE=mock 才有声音'
}
