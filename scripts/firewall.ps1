# scripts/firewall.ps1 —— 放行 / 撤销 Windows 防火墙规则（需要管理员）
#
#   .\scripts\firewall.ps1                 # 放行 TCP 8787
#   .\scripts\firewall.ps1 -Port 8788      # 其它端口
#   .\scripts\firewall.ps1 -Remove         # 撤销
param([int]$Port = 8787, [switch]$Remove)

$name = "novel-tts TCP $Port"
$isAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
  [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $isAdmin) {
  Write-Warning "需要管理员权限：右键 PowerShell -> 以管理员身份运行，再执行本脚本。"
}

if ($Remove) {
  netsh advfirewall firewall delete rule name="$name"
} else {
  netsh advfirewall firewall add rule name="$name" dir=in action=allow protocol=TCP localport=$Port profile=any
}
exit $LASTEXITCODE
