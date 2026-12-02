<#
.SYNOPSIS
Builds "LLM Server.exe" (a window to start and stop llama-server) into the folder that holds run-kt-server.ps1.

.DESCRIPTION
Uses the C# compiler that ships with Windows (.NET Framework 4), so no SDK is needed. The exe runs run-kt-server.ps1
from its own folder, so keep it beside that script.
#>
param([string]$OutDir = '')   # default: the folder above this one, where run-kt-server.ps1 is
$ErrorActionPreference = 'Stop'
if (-not $OutDir) { $OutDir = Split-Path $PSScriptRoot -Parent }
$csc = Join-Path $env:WINDIR 'Microsoft.NET\Framework64\v4.0.30319\csc.exe'
if (-not (Test-Path $csc)) { throw "Not found: $csc" }
if (-not (Test-Path (Join-Path $OutDir 'run-kt-server.ps1'))) { Write-Warning "run-kt-server.ps1 is not in $OutDir; the exe needs it beside it" }
$src = Join-Path $PSScriptRoot 'LlmServerApp.cs'
$out = Join-Path $OutDir 'LLM Server.exe'
$open = Get-Process -Name 'LLM Server' -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $out }
if ($open) { throw "Close the LLM Server window first (the running exe cannot be replaced); the server can stay running" }
& $csc /nologo /target:winexe /platform:anycpu /optimize+ "/out:$out" /r:System.Windows.Forms.dll /r:System.Drawing.dll $src
if ($LASTEXITCODE -ne 0) { throw "csc failed ($LASTEXITCODE)" }
Write-Host "Built $out"
