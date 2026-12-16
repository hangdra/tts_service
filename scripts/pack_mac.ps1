<#
.SYNOPSIS
  打出能在 MacBook（Apple Silicon）上直接跑的最小压缩包。

.DESCRIPTION
  只带源码 / 前端 / 脚本 / 资产 / 音色库 / 测试 / 文档；
  自动剔除 .venv（Windows 二进制）、data/models（4.7 GB 权重）、
  data/cache、data/readaloud、.cache、.tmp、exports 等运行产物。
  输出 zip 用正斜杠 + UTF-8 文件名，并把 .sh 转成 LF、写入 755 权限，
  Mac 上双击解压即可 ./scripts/setup_mac.sh --with-mlx。

.EXAMPLE
  .\scripts\pack_mac.ps1
  默认输出 dist\novel-tts-mac-YYYYMMDD.zip（约 6 MB）

.EXAMPLE
  .\scripts\pack_mac.ps1 -Out D:\tmp\给Mac.zip -WithExports
  额外带上 exports 里的试听 wav

.EXAMPLE
  .\scripts\pack_mac.ps1 -List
  只看看会打进去哪些文件
#>
param(
  [string]$Out = "",
  [switch]$Tar,
  [switch]$WithModels,
  [switch]$WithExports,
  [switch]$NoTests,
  [switch]$NoDocs,
  [switch]$NoDocker,
  [switch]$NoVoices,
  [switch]$List,
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot

if (-not $Python) {
  $cand = Join-Path $root ".venv\Scripts\python.exe"
  if (Test-Path -LiteralPath $cand) { $Python = $cand }
}
if (-not $Python) {
  $cmd = Get-Command python -ErrorAction SilentlyContinue
  if ($cmd) { $Python = $cmd.Source }
}
if (-not $Python -or -not (Test-Path -LiteralPath $Python)) {
  Write-Error "找不到 Python：先在项目内建 .venv，或用 -Python 指定解释器"
}

$pyArgs = @((Join-Path $PSScriptRoot "pack_for_mac.py"))
if ($Out) { $pyArgs += @("--out", $Out) }
if ($Tar) { $pyArgs += "--tar" }
if ($WithModels) { $pyArgs += "--with-models" }
if ($WithExports) { $pyArgs += "--with-exports" }
if ($NoTests) { $pyArgs += "--no-tests" }
if ($NoDocs) { $pyArgs += "--no-docs" }
if ($NoDocker) { $pyArgs += "--no-docker" }
if ($NoVoices) { $pyArgs += "--no-voices" }
if ($List) { $pyArgs += "--list" }

$env:PYTHONIOENCODING = "utf-8"
Write-Host "[pack] python = $Python"
& $Python @pyArgs
exit $LASTEXITCODE
