<#
.SYNOPSIS
Builds and runs the week-1 kill tests, then writes killtests-report.md.

.DESCRIPTION
1. Builds the KillTests tool (.NET 8 SDK; no other toolchain needed).
2. Runs the Vulkan and CPU microbenchmarks.
3. Runs the llama.cpp hand-off probe (LM Studio's Vulkan llama-server and a local GGUF).
4. Writes results.json, llama-probe.json and killtests-report.md to results\<timestamp>.
Close LM Studio first so it does not hold VRAM. The whole run takes about 5-8 minutes.

.EXAMPLE
.\run-killtests.ps1
.\run-killtests.ps1 -Quick -SkipLlama
#>
param(
    [switch]$Quick,
    [switch]$SkipLlama,
    [string]$Model = "",
    [string]$ServerDir = "",
    [string]$Out = ""
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Out) { $Out = Join-Path $here ("..\results\" + (Get-Date -Format 'yyyyMMdd-HHmmss')) }
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path

$env:DOTNET_CLI_TELEMETRY_OPTOUT = '1'
$env:DOTNET_NOLOGO = '1'
Write-Host "Building KillTests ..."
dotnet build (Join-Path $here 'KillTests.csproj') -c Release -nologo -v quiet | Out-Host
if ($LASTEXITCODE -ne 0) { throw "Build failed." }
$tool = Join-Path $here 'bin\Release\net8.0\KillTests.exe'

$toolArgs = @('all', '--out', $Out)
if ($Quick) { $toolArgs += '--quick' }
& $tool @toolArgs
if ($LASTEXITCODE -ne 0) { throw "KillTests failed with exit code $LASTEXITCODE." }

if (-not $SkipLlama) {
    $probeArgs = @{ Out = $Out }
    if ($Model) { $probeArgs.Model = $Model }
    if ($ServerDir) { $probeArgs.ServerDir = $ServerDir }
    if ($Quick) { $probeArgs.Reps = 2; $probeArgs.Tokens = 128 }
    try { & (Join-Path $here 'llama-sync-probe.ps1') @probeArgs }
    catch { Write-Warning "llama.cpp probe failed: $($_.Exception.Message). The report will cover the microbenchmarks only." }
}

& $tool report --out $Out
Write-Host ""
Write-Host "Report: $(Join-Path $Out 'killtests-report.md')"
