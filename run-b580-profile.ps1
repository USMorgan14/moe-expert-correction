<#
.SYNOPSIS
Where the B580's decode time goes: llama-bench with and without llama.cpp's Vulkan per-operation timer.

.DESCRIPTION
For each configuration, runs llama-bench's token-generation test on the coarse model twice: first plainly (-Reps runs)
for the real speed, then once with GGML_VK_PERF_LOGGER=1 and no warm-up, which times every GPU operation on its own (a
timestamp and a barrier after each). tools\vk_perf_summary.py then sums the timings per decoded token and the
bandwidth each matrix product reaches. Writes <cfg>-speed.json, <cfg>-perf.log and <cfg>-summary.txt to -Out.

Configurations:
  off   the prototype's correction off: the coarse tier alone
  rN    the top N experts of every GPU layer corrected at Q4 on the CPU (as in run-kt-speed.ps1, prediction on)

.EXAMPLE
.\run-b580-profile.ps1
.\run-b580-profile.ps1 -Configs off,r3 -Gen 64
#>
param(
    [string]$Bin = 'E:\llama.cpp-killtests\build-vulkan\bin',
    [string]$Model = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf',
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$Configs = 'off',
    [int]$NCpuMoe = 4,
    [int]$Gen = 64,
    [int]$Reps = 3,
    [int]$KtThreads = 7,
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Out) { $Out = Join-Path (Split-Path $here -Parent) ('results\' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-b580-profile') }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$bench = Join-Path $Bin 'llama-bench.exe'
$summary = Join-Path $here 'tools\vk_perf_summary.py'
foreach ($p in $bench, $Model, $Q4, $summary) { if (-not (Test-Path $p)) { throw "Not found: $p" } }
if (Get-Process -Name 'LM Studio', 'llama-server', 'llama-bench' -ErrorAction SilentlyContinue) { throw 'Close LM Studio and other llama.cpp processes first' }

$ktVars = 'LLAMA_KT_Q4', 'LLAMA_KT_R', 'LLAMA_KT_THREADS', 'LLAMA_KT_LAYERS', 'LLAMA_KT_PREFETCH', 'LLAMA_KT_PREDICT',
          'LLAMA_KT_FAST_DOWN', 'LLAMA_KT_DRY', 'LLAMA_KT_AFFINITY'
$perfVars = 'GGML_VK_PERF_LOGGER', 'GGML_VK_PERF_LOGGER_FREQUENCY', 'GGML_VK_PERF_LOGGER_CONCURRENT'
$common = @('-m', ('"' + $Model + '"'), '-dev', 'Vulkan0', '-ngl', '99', '-ncmoe', "$NCpuMoe", '-p', '0', '-n', "$Gen",
            '-lm', 'dio', '--cpu-mask', '0xAAAA', '--cpu-strict', '1', '-o', 'json')
foreach ($cfg in $Configs.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ }) {
    foreach ($v in $ktVars + $perfVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
    if ($cfg -match '^r(\d+)$') {
        $env:LLAMA_KT_Q4 = $Q4
        $env:LLAMA_KT_R = $Matches[1]
        $env:LLAMA_KT_THREADS = "$KtThreads"
        $env:LLAMA_KT_LAYERS = "$NCpuMoe-1023"
        $env:LLAMA_KT_PREFETCH = '2'
    } elseif ($cfg -ne 'off') { throw "Unknown configuration '$cfg' (want off or rN)" }

    Write-Host ("{0} {1}: speed, {2} runs of {3} tokens" -f (Get-Date -Format 'HH:mm:ss'), $cfg, $Reps, $Gen)
    $json = Join-Path $Out "$cfg-speed.json"
    $p = Start-Process -FilePath $bench -ArgumentList ($common + @('-r', "$Reps")) -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput $json -RedirectStandardError (Join-Path $Out "$cfg-speed.log")
    $row = @((Get-Content $json -Raw | ConvertFrom-Json) | Where-Object { $_.n_gen -gt 0 })[0]
    $ts = [double]$row.avg_ts
    Write-Host ("  {0:F2} tokens/s (+-{1:F2}), {2:F2} ms per token" -f $ts, [double]$row.stddev_ts, (1000 / $ts))

    Write-Host ("{0} {1}: one timed run of {2} tokens" -f (Get-Date -Format 'HH:mm:ss'), $cfg, $Gen)
    $env:GGML_VK_PERF_LOGGER = '1'
    $log = Join-Path $Out "$cfg-perf.log"
    $p2 = Start-Process -FilePath $bench -ArgumentList ($common + @('-r', '1', '--no-warmup')) -NoNewWindow -Wait -PassThru `
        -RedirectStandardOutput (Join-Path $Out "$cfg-perf.json") -RedirectStandardError $log
    Remove-Item Env:GGML_VK_PERF_LOGGER
    if ($p2.ExitCode -ne 0) { Write-Warning "timed run exited with $($p2.ExitCode) (see $log)" }
    & py -3.13 -I $summary $log --tokens $Gen --wall-ms (1000 / $ts) --out (Join-Path $Out "$cfg-summary.txt")
}
foreach ($v in $ktVars + $perfVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
Write-Host "Results in $Out"
