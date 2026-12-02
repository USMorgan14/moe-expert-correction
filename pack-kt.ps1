<#
.SYNOPSIS
Zips what setup-kt.ps1 needs to set up the corrected Qwen3.5-35B-A3B or Qwen3-30B-A3B-2507 server on another PC.

.DESCRIPTION
Copies the setup and launch scripts, the prototype patch, the tools the setup runs and SETUP.md into one zip. No models,
builds or machine-specific settings (kt-config.json) go in; the other PC downloads and builds its own.

.EXAMPLE
.\pack-kt.ps1
.\pack-kt.ps1 -Out D:\share\kt-setup.zip
#>
param([string]$Out = '')
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
if (-not $Out) { $Out = Join-Path (Split-Path $here -Parent) ('kt-setup-' + (Get-Date -Format 'yyyyMMdd') + '.zip') }
$files = 'SETUP.md', 'setup-kt.ps1', 'run-kt-server.ps1', 'test-kt-server.ps1', 'build-llama.ps1', 'download-models.ps1', 'run-kt-speed.ps1',
         'prototype\llama-kt.patch', 'tools\make_calib.py', 'tools\gguf_splice.py', 'tools\gguf_fuse_gate_up.py', 'tools\gguf_info.py'
$stage = Join-Path $env:TEMP ('kt-pack-' + [guid]::NewGuid().ToString('N'))
try {
    foreach ($f in $files) {
        $src = Join-Path $here $f
        if (-not (Test-Path $src)) { throw "Not found: $src" }
        $dst = Join-Path $stage $f
        New-Item -ItemType Directory -Force (Split-Path $dst -Parent) | Out-Null
        Copy-Item $src $dst
    }
    if (Test-Path $Out) { Remove-Item -LiteralPath $Out -Force }
    Compress-Archive -Path (Join-Path $stage '*') -DestinationPath $Out
    $size = (Get-Item $Out).Length
    Write-Host ("Wrote {0} ({1:N0} KB, {2} files)" -f $Out, ($size / 1KB), $files.Count)
} finally {
    Remove-Item -LiteralPath $stage -Recurse -Force -ErrorAction SilentlyContinue
}
