# scripts/stop_service.ps1 —— 停掉本项目的服务进程树（含 supervisor 子进程）。
# 直接用 taskkill 杀子进程会留下 supervisor 反复重启，所以要先找到树根再 /T。
param([int]$Port = 8787)

$ErrorActionPreference = 'SilentlyContinue'

function Get-ParentId([int]$procId) {
  (Get-CimInstance Win32_Process -Filter "ProcessId=$procId").ParentProcessId
}

$listener = (Get-NetTCPConnection -LocalPort $Port -State Listen | Select-Object -First 1).OwningProcess
if ($listener) {
  $root = $listener
  for ($i = 0; $i -lt 6; $i++) {
    $parent = Get-ParentId $root
    if (-not $parent) { break }
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$parent"
    if (-not $p) { break }
    if ($p.Name -match 'python|powershell' -and $p.CommandLine -match 'novel_tts|start\.ps1|launch_service') { $root = $parent } else { break }
  }
  Write-Host "listener=$listener root=$root"
  taskkill /PID $root /T /F 2>&1 | Out-Null
}

# 兜底：清掉残留的 serve 进程
$left = Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -match 'novel_tts serve' }
foreach ($p in $left) { taskkill /PID $p.ProcessId /T /F 2>&1 | Out-Null }

Start-Sleep -Seconds 1
$still = (Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -match 'novel_tts serve' } | Measure-Object).Count
$port = (Get-NetTCPConnection -LocalPort $Port -State Listen | Measure-Object).Count
Write-Host "left=$still port_listen=$port"
