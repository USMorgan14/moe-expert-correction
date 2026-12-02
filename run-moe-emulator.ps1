<#
.SYNOPSIS
Weeks 2-3 lag emulator: does a correction that arrives L layers late still work?

.DESCRIPTION
1. KillTests moe-hybrid   (once) writes Q4_K_M with its routed experts replaced by the coarse ones (~11.5 GB)
2. KillTests moe-capture  Q4_K_M reference logits on four documents of equal length (one batch per pass)
3. KillTests moe-emulate  runs the hybrid with lagged top-r corrections and scores every r:L by KL divergence
4. KillTests report       combined report, reusing the newest week-1 and MoE results
The default sweep takes about 35 minutes; each pass streams the Q4 experts (19.5 GB) from disk once.
Close LM Studio first.

.EXAMPLE
.\run-moe-emulator.ps1
.\run-moe-emulator.ps1 -Configs '0:0,2:0,2:1' -Out ..\results\emu-quick
#>
param(
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$Coarse = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf',
    [string]$Hybrid = 'E:\llm-models\killtests\Qwen3.5-35B-A3B-Q4_K_M-experts-UD-IQ2_XXS.gguf',
    [string]$Configs = '0:0,8:0,2:0,2:1,2:2,3:0,3:1,3:2,4:0,4:1,1:0,8:1',
    [string]$Out = '',
    [string]$Work = 'E:\llama.cpp-killtests\kt-work'   # outside TEMP, which Windows may clean
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$results = Join-Path (Split-Path $here -Parent) 'results'
if (-not $Out) { $Out = Join-Path $results ((Get-Date -Format 'yyyyMMdd-HHmmss') + '-moe-emulate') }
New-Item -ItemType Directory -Force $Out, $Work | Out-Null
$Out = (Resolve-Path $Out).Path
foreach ($m in $Q4, $Coarse) { if (-not (Test-Path $m)) { throw "Model not found: $m (run download-models.ps1)" } }

Write-Host "Building ..."
& dotnet build (Join-Path $here 'KillTests.csproj') -c Release -nologo -v q | Out-Null
if ($LASTEXITCODE -ne 0) { throw "build failed" }
$exe = Join-Path $here 'bin\Release\net8.0\KillTests.exe'

if (-not (Test-Path $Hybrid)) {
    Write-Host "Hybrid model ..."
    & $exe moe-hybrid --model $Q4 --coarse $Coarse --hybrid-out $Hybrid
    if ($LASTEXITCODE -ne 0) { throw "moe-hybrid failed" }
}

# Same corpus as run-moe-tests.ps1, with the chat reply generated to full length so all documents match.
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
$corpusArgs = @()
foreach ($d in 'prose-readme', 'code-python-ggufinfo', 'code-csharp-vkbench', 'chat-reasoning') { $corpusArgs += @('--corpus', (Join-Path $corpus "$d.txt")) }

Write-Host "Reference capture (Q4_K_M on the CPU) ..."
& $exe moe-capture --model $Q4 @corpusArgs --chat-tokens 960 --work $Work --out $Out
if ($LASTEXITCODE -ne 0) { throw "moe-capture failed" }
Write-Host "Emulator sweep: $Configs ..."
& $exe moe-emulate --model $Q4 --coarse $Hybrid --work $Work --out $Out --configs $Configs
if ($LASTEXITCODE -ne 0) { throw "moe-emulate failed" }

# Combined report: copy the newest MoE results (routing, speeds) next to the emulator's.
$moeDir = Get-ChildItem $results -Directory | Where-Object { $_.FullName -ne $Out -and (Test-Path (Join-Path $_.FullName 'moe-probe.json')) } |
    Sort-Object Name -Descending | Select-Object -First 1
if ($moeDir) {
    Get-ChildItem $moeDir.FullName -File | Where-Object { $_.Name -eq 'moe-probe.json' -or $_.Name -like 'moe-speed*.json' } |
        ForEach-Object { Copy-Item $_.FullName (Join-Path $Out $_.Name) -Force }
}
$base = Get-ChildItem $results -Directory | Where-Object { Test-Path (Join-Path $_.FullName 'results.json') } |
    Sort-Object Name -Descending | Select-Object -First 1 -ExpandProperty FullName
if ($base) { & $exe report --out $Out --base $base }
else { Write-Warning "No week-1 results.json found; run run-killtests.ps1 first for the full report." }
Write-Host "Done: $Out"
