<#
.SYNOPSIS
Runs the MoE kill tests on Qwen3.5-35B-A3B: real decode speeds (K1d, K3, K6), gate mass (K4),
correction size (K5) and the coarse tier's KL gap, then writes the combined report.

.DESCRIPTION
Needs the two GGUFs from download-models.ps1 and about 25 minutes (most of it loading the 22 GB
Q4_K_M from disk). Close LM Studio first. Steps:
  1. moe-speed-probe.ps1        llama-server decode speeds (GPU)
  2. KillTests moe-capture      Q4_K_M on the CPU through llama.cpp, with an eval callback
  3. KillTests moe-analyze      every routed expert recomputed with Q4 and coarse weights
  4. KillTests moe-kl           coarse model on the same tokens, KL against Q4
  5. KillTests report           report in the output folder, reusing the newest week-1 results.json
The capture (about 1 GB) goes to %TEMP%\killtests-moe-work unless -Work is given.

.EXAMPLE
.\run-moe-tests.ps1
.\run-moe-tests.ps1 -SkipSpeed -Out ..\results\moe-rerun
#>
param(
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$Coarse = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf',
    [string]$Out = '',
    [string]$Work = (Join-Path $env:TEMP 'killtests-moe-work'),
    [string]$Base = '',
    [switch]$SkipSpeed,
    [switch]$SkipCapture
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$results = Join-Path (Split-Path $here -Parent) 'results'
if (-not $Out) { $Out = Join-Path $results ((Get-Date -Format 'yyyyMMdd-HHmmss') + '-moe') }
New-Item -ItemType Directory -Force $Out, $Work | Out-Null
$Out = (Resolve-Path $Out).Path
foreach ($m in $Q4, $Coarse) { if (-not (Test-Path $m)) { throw "Model not found: $m (run download-models.ps1)" } }

Write-Host "Building ..."
& dotnet build (Join-Path $here 'KillTests.csproj') -c Release -nologo -v q | Out-Null
if ($LASTEXITCODE -ne 0) { throw "build failed" }
$exe = Join-Path $here 'bin\Release\net8.0\KillTests.exe'

if (-not $SkipSpeed) {
    Write-Host "Decode speeds (llama-server) ..."
    & (Join-Path $here 'moe-speed-probe.ps1') -Coarse $Coarse -Q4 $Q4 -Out $Out
}

if (-not $SkipCapture) {
    # Corpus: text the model cannot have memorized (this project's README, Python and C# from this
    # project), plus a chat reply the reference model writes itself. Public files such as Python's
    # LICENSE.txt are memorized (perplexity near 1), which inflates the KL gap.
    $corpus = Join-Path $Out 'corpus'
    New-Item -ItemType Directory -Force $corpus | Out-Null
    function Copy-Head([string]$src, [string]$name) {
        $t = [IO.File]::ReadAllText($src)
        [IO.File]::WriteAllText((Join-Path $corpus "$name.txt"), $t.Substring(0, [math]::Min(9000, $t.Length)))
    }
    Copy-Head (Join-Path $here 'README.md') 'prose-readme'
    Copy-Head (Join-Path $here 'tools\gguf_info.py') 'code-python-ggufinfo'
    Copy-Head (Join-Path $here 'VkBench.cs') 'code-csharp-vkbench'
    [IO.File]::WriteAllText((Join-Path $corpus 'chat-reasoning.txt'), 'A cyclist rides 18 km at 24 km/h, then 12 km at 16 km/h. What is the average speed over the whole trip? Then write a short Python function that returns the average speed for any list of (distance_km, speed_kmh) legs, and explain why the answer is not the mean of the two speeds.')
    $docs = 'prose-readme', 'code-python-ggufinfo', 'code-csharp-vkbench', 'chat-reasoning'
    $corpusArgs = @(); foreach ($d in $docs) { $corpusArgs += @('--corpus', (Join-Path $corpus "$d.txt")) }

    Write-Host "Capture (Q4_K_M on the CPU) ..."
    & $exe moe-capture --model $Q4 @corpusArgs --work $Work --out $Out
    if ($LASTEXITCODE -ne 0) { throw "moe-capture failed" }
    Write-Host "Analysis ..."
    & $exe moe-analyze --model $Q4 --coarse $Coarse --work $Work --out $Out
    if ($LASTEXITCODE -ne 0) { throw "moe-analyze failed" }
    Write-Host "KL of the coarse tier ..."
    & $exe moe-kl --coarse $Coarse --work $Work --out $Out
    if ($LASTEXITCODE -ne 0) { throw "moe-kl failed" }
}

if (-not $Base) {
    $Base = Get-ChildItem $results -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'results.json') } |
        Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
}
if ($Base) {
    & $exe report --out $Out --base $Base
}
else { Write-Warning "No week-1 results.json found; run run-killtests.ps1 first for the full report." }
Write-Host "Done: $Out"
