<#
.SYNOPSIS
Runs ggml-rpc-server on a second PC, so the main PC's llama-server can put layers on this PC's GPU.

.DESCRIPTION
Copy this folder (made by rpc\make-rpc-package.ps1 on the main PC) to the second PC and run this script there.
The main PC then starts with:
    .\run-kt-server.ps1 -Config .\kt-config-qwen4.json -Bin <the RPC build>\bin -Model <file with Q4 experts in layers 28-39> -Rpc <this PC's IP>:50052 -RpcLayers 12

ggml-rpc-server has no password and no encryption: anyone who can reach its port can run work on this GPU and read
what it holds. The script therefore allows its port only from the main PC's address (a Windows Firewall rule, made
once from an administrator PowerShell). If Windows asks whether to allow ggml-rpc-server on networks, choose Cancel:
the rule below is the narrower permission. Never forward the port on the router.

The GPU is picked by name (default: the first NVIDIA device), not by position: a CPU with integrated graphics, such as
a Ryzen 7000, can come first in the list.

.EXAMPLE
.\start-rpc-server.ps1 -MainPc 192.168.8.121
.\start-rpc-server.ps1 -MainPc 192.168.8.121 -AddFirewallRule   # once, from an administrator PowerShell
#>
param(
    [Parameter(Mandatory)][string]$MainPc,   # the main PC's IPv4 address
    [int]$Port = 50052,
    [string]$Gpu = 'NVIDIA',   # part of the GPU's name
    [switch]$AddFirewallRule,
    [switch]$NoCache   # -c keeps the received weights on disk, so a restart does not resend them (~6.5 GB)
)
$ErrorActionPreference = 'Stop'
$exe = Join-Path $PSScriptRoot 'ggml-rpc-server.exe'
if (-not (Test-Path $exe)) { throw "Not found: $exe" }
$ruleName = "llama.cpp rpc-server from $MainPc"

if ($AddFirewallRule) {
    $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $admin) { throw 'Making the firewall rule needs an administrator PowerShell' }
    Get-NetFirewallRule -DisplayName 'llama.cpp rpc-server from *' -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port `
        -RemoteAddress $MainPc -Program $exe -Profile Any | Out-Null
    Write-Host "Firewall: TCP $Port allowed from $MainPc only"
}
if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
    Write-Warning "No firewall rule for $MainPc yet: run this once from an administrator PowerShell with -AddFirewallRule"
}

# ggml-vulkan prints "ggml_vulkan: N = <name> | ..." for each device
$ErrorActionPreference = 'Continue'
$list = & $exe --help 2>&1 | Out-String
$ErrorActionPreference = 'Stop'
$dev = [regex]::Matches($list, 'ggml_vulkan: (\d+) = ([^|]+)\|') | Where-Object { $_.Groups[2].Value -match [regex]::Escape($Gpu) } | Select-Object -First 1
if (-not $dev) { throw "No Vulkan GPU named like '$Gpu'. Devices:`n$(([regex]::Matches($list, 'ggml_vulkan: \d+ = [^|]+') | ForEach-Object Value) -join "`n")" }
$id = "Vulkan$($dev.Groups[1].Value)"
$ip = (Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway } | Select-Object -First 1).IPv4Address.IPAddress
Write-Host "GPU: $id, $($dev.Groups[2].Value.Trim())"
Write-Host "On the main PC: -Rpc ${ip}:$Port. Stop with Ctrl+C."

$a = @('-H', $(if ($ip) { $ip } else { '0.0.0.0' }), '-p', "$Port", '-d', $id)   # listen on the LAN address only
if (-not $NoCache) { $a += '-c' }
& $exe @a
