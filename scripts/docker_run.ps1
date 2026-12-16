#Requires -Version 5.1
<#
scripts/docker_run.ps1 —— Windows：启动 / 停止 / 查看 novel-tts 容器

用法：
  .\scripts\docker_run.ps1                  # 启动（自动带 GPU 设备请求）
  .\scripts\docker_run.ps1 -Action status   # 容器状态 + 服务自报（引擎/设备/批量）
  .\scripts\docker_run.ps1 -Action logs     # 跟踪日志（Ctrl+C 退出）
  .\scripts\docker_run.ps1 -Action down     # 停止并移除容器（数据保留在 data/）
  .\scripts\docker_run.ps1 -Action doctor   # 容器内跑 novel_tts doctor
  .\scripts\docker_run.ps1 -Action shell    # 进容器 bash
  .\scripts\docker_run.ps1 -Action build    # 先重新构建镜像再启动

参数：
  -Port 8787              宿主机端口；和本机原生服务冲突就换 8788
  -Models copy|mount|auto 默认 auto：读 docker_build 写下的 docker/.models-mode
  -Engine auto|mock|qwen3tts
#>
param(
  [ValidateSet('up', 'down', 'restart', 'logs', 'status', 'ps', 'shell', 'doctor', 'build', 'wait')]
  [string]$Action = 'up',
  [int]$Port = 8787,
  [ValidateSet('copy', 'mount', 'auto')][string]$Models = 'auto',
  [ValidateSet('auto', 'mock', 'qwen3tts')][string]$Engine = 'auto',
  [string]$Image = 'novel-tts:local',
  [string]$Container = 'novel-tts',
  [int]$TimeoutSec = 300
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot

function Write-Step([string]$Text) {
  Write-Host ""
  Write-Host "== $Text ==" -ForegroundColor Cyan
}

function Write-Info([string]$Text) { Write-Host "   $Text" }
function Write-Ok([string]$Text) { Write-Host "   [ok] $Text" -ForegroundColor Green }
function Write-Warn([string]$Text) { Write-Host "   [!]  $Text" -ForegroundColor Yellow }

function Resolve-ModelsMode {
  if ($Models -ne 'auto') { return $Models }
  $marker = Join-Path $root 'docker\.models-mode'
  if (Test-Path -LiteralPath $marker) {
    $value = (Get-Content -LiteralPath $marker -Raw).Trim()
    if ($value -eq 'mount' -or $value -eq 'copy') { return $value }
  }
  return 'copy'
}

function Assert-Docker {
  $cmd = Get-Command docker -ErrorAction SilentlyContinue
  if (-not $cmd) {
    Write-Host '找不到 docker 命令，请先安装 Docker Desktop。' -ForegroundColor Red
    exit 2
  }
  $server = (& docker info --format '{{.ServerVersion}}' 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $server) {
    Write-Host 'Docker 守护进程没起来：请先启动 Docker Desktop。' -ForegroundColor Red
    exit 2
  }
}

function Get-ContainerState {
  # 返回 "running|healthy" / "exited|none" / "absent" 这类便于判断的字符串
  $raw = (& docker inspect --format '{{.State.Status}}|{{if .State.Health}}{{.State.Health.Status}}{{else}}none{{end}}' $Container 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $raw) { return 'absent' }
  return $raw.Trim()
}

function Wait-Healthy([int]$Seconds) {
  $deadline = (Get-Date).AddSeconds($Seconds)
  $last = ''
  while ((Get-Date) -lt $deadline) {
    $state = Get-ContainerState
    if ($state -ne $last) {
      Write-Info "state: $state"
      $last = $state
    }
    if ($state -eq 'running|healthy') { return $true }
    if ($state -like 'exited*') { return $false }
    if ($state -eq 'absent') { return $false }
    Start-Sleep -Seconds 3
  }
  return $false
}

$modelsMode = Resolve-ModelsMode

# 绝对路径的 -f：脚本在哪里调用都成立；compose 的工程目录取第一个 -f 的所在目录
$composeFiles = @(
  '-f', (Join-Path $root 'docker-compose.yml'),
  '-f', (Join-Path $root 'docker-compose.gpu.yml')
)
if ($modelsMode -eq 'mount') {
  $composeFiles += @('-f', (Join-Path $root 'docker-compose.models-mount.yml'))
}

# compose 用这些变量做插值
$env:NOVEL_TTS_HOST_PORT = "$Port"
$env:NOVEL_TTS_ENGINE = $Engine
$env:NOVEL_TTS_IMAGE = $Image
$env:NOVEL_TTS_CONTAINER = $Container

Assert-Docker

switch ($Action) {
  'build' {
    Write-Step '重新构建镜像'
    & (Join-Path $PSScriptRoot 'docker_build.ps1') -Models $modelsMode -Image $Image
    if (-not $?) { exit 1 }
    Write-Ok '构建完成，继续执行 up'
    $Action = 'up'
  }
  default { }
}

if ($Action -eq 'up' -or $Action -eq 'restart') {
  $existing = (& docker image inspect $Image --format '{{.Id}}' 2>$null)
  if ($LASTEXITCODE -ne 0 -or -not $existing) {
    Write-Host "本地没有镜像 $Image。" -ForegroundColor Red
    Write-Info "先构建： .\scripts\docker_build.ps1 -Models $modelsMode"
    Write-Info "或一条命令： .\scripts\docker_run.ps1 -Action build"
    exit 2
  }
}

switch ($Action) {
  'up' {
    Write-Step "启动 novel-tts（模型: $modelsMode / 引擎: $Engine / 端口: $Port）"
    & docker compose @composeFiles up -d
    if ($LASTEXITCODE -ne 0) {
      Write-Host '启动失败。' -ForegroundColor Red
      exit 1
    }
    if (Wait-Healthy $TimeoutSec) {
      Write-Ok "已就绪 -> http://127.0.0.1:$Port/   （阅读器由 ebook-library 项目提供）"
      Write-Info "停止: .\scripts\docker_run.ps1 -Action down"
      Write-Info "日志: .\scripts\docker_run.ps1 -Action logs"
    } else {
      Write-Warn '健康检查未通过。最近日志：'
      & docker compose @composeFiles logs --tail 40
      Write-Info '首次启动要加载并预热两套 0.6B 模型（最长几分钟）；一直不健康再按上面的日志排查。'
      exit 1
    }
  }

  'down' {
    Write-Step '停止并移除容器'
    & docker compose @composeFiles down
    Write-Ok '已停止（音色库/预生成音频都在宿主机 data/ 里，没删）'
  }

  'restart' {
    Write-Step '重启容器'
    & docker compose @composeFiles restart
    if (Wait-Healthy $TimeoutSec) {
      Write-Ok "已就绪 -> http://127.0.0.1:$Port/"
    } else {
      Write-Warn '没在超时内就绪，看日志： .\scripts\docker_run.ps1 -Action logs'
      exit 1
    }
  }

  'logs' {
    & docker compose @composeFiles logs --tail 120 -f
  }

  'ps' {
    & docker compose @composeFiles ps
  }

  'wait' {
    if (Wait-Healthy $TimeoutSec) {
      Write-Ok "已就绪 -> http://127.0.0.1:$Port/"
    } else {
      Write-Warn '未在超时内就绪'
      exit 1
    }
  }

  'status' {
    Write-Step '容器'
    & docker compose @composeFiles ps
    $state = Get-ContainerState
    Write-Info "state = $state"
    if ($state -eq 'absent') {
      Write-Warn '容器没在跑；先执行 .\scripts\docker_run.ps1'
      exit 1
    }

    Write-Step '服务自报（/api/v1/system/info）'
    $probe = @'
import json, os, urllib.request
port = os.environ.get("NOVEL_TTS_PORT", "8787")
try:
    with urllib.request.urlopen("http://127.0.0.1:" + port + "/api/v1/system/info", timeout=5) as resp:
        info = json.load(resp)
except Exception as exc:
    print("拿不到 system/info:", exc)
    raise SystemExit(1)
print("engine   :", info.get("engine"))
print("device   :", info.get("device"))
print("batch    :", info.get("batch_size"))
for item in info.get("engines", []):
    print("engines  :", item.get("name"), "ok" if item.get("available") else "missing", item.get("detail") or "")
'@
    & docker exec $Container python -c $probe

    Write-Step '最近日志'
    & docker compose @composeFiles logs --tail 15
  }

  'shell' {
    Write-Info '进入容器（exit 退出）。容器内可用：python -m novel_tts doctor / ls /app/data'
    & docker exec -it $Container bash
    exit $LASTEXITCODE
  }

  'doctor' {
    & docker exec $Container python -m novel_tts doctor
    exit $LASTEXITCODE
  }
}
