<#
.SYNOPSIS
Week-4 decode speed of the synchronous-correction prototype (ggml-vulkan-kt.cpp) with llama-bench.

.DESCRIPTION
Runs llama-bench's token-generation test on the coarse model once per configuration:
  off      the prototype build with the correction off (the coarse tier's own speed)
  dry      every hand-off runs (export, CPU answer, in-shader wait, apply) but nothing is corrected
  rN       the top N gated experts of every GPU layer corrected at Q4 on the CPU
  rNtM     the same with M CPU threads (default -Threads)
  ...kK    any rN with LLAMA_KT_PREDICT=K: the K experts predicted for the next layer are prefetched into the CPU caches
  ...f     any rN with LLAMA_KT_FAST_DOWN=1: Q5_K down projections use the worker's own AVX2 kernel
  ...pK    any of these with llama.cpp's --poll K (its CPU thread pool spins between graphs unless K is 0)
  ...u     the worker's threads left unpinned (LLAMA_KT_AFFINITY=0); they are pinned one per physical core by default
The Q4 experts of the corrected layers are read into RAM before the first token (LLAMA_KT_PREFETCH=2).
Writes kt-speed.json and one log per configuration to -Out. Close LM Studio first.

.EXAMPLE
.\run-kt-speed.ps1
.\run-kt-speed.ps1 -Configs 'off,r2,r2t8' -Out ..\results\kt-speed-threads
#>
param(
    [string]$Bin = 'E:\llama.cpp-killtests\build-vulkan\bin',
    [string]$Model = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf',
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$Device = 'auto',   # see kt-device.ps1
    [int]$NCpuMoe = 8,
    [int]$Gen = 128,
    [int]$Reps = 3,
    [int]$Threads = 8,
    [string]$Configs = 'off,dry,r1,r2,r3,r4',
    [string]$Extra = '',
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Out) { $Out = Join-Path (Split-Path $here -Parent) ('results\' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '-kt-speed') }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$bench = Join-Path $Bin 'llama-bench.exe'
foreach ($p in $bench, $Model, $Q4) { if (-not (Test-Path $p)) { throw "Not found: $p" } }
. (Join-Path $here 'kt-device.ps1')
$Device = Resolve-KtDevice $Bin $Device
if (Get-Process -Name 'LM Studio', 'llama-server', 'llama-bench' -ErrorAction SilentlyContinue) { throw "Close LM Studio and other llama.cpp processes first" }

$ktVars = 'LLAMA_KT_Q4', 'LLAMA_KT_R', 'LLAMA_KT_THREADS', 'LLAMA_KT_DRY', 'LLAMA_KT_LAYERS', 'LLAMA_KT_PREFETCH', 'LLAMA_KT_AFFINITY', 'LLAMA_KT_PREDICT', 'LLAMA_KT_FAST_DOWN'
$results = @()
foreach ($cfg in $Configs.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ }) {
    foreach ($v in $ktVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
    $r = 0; $t = $Threads; $dry = $false; $poll = $null; $pin = $false; $pred = 0; $fastDown = $false
    if ($cfg -notmatch '^(off|dry|r(\d+))(?:t(\d+))?(?:k(\d+))?(f)?(?:p(\d+))?(a|u)?$') { throw "Unknown configuration '$cfg' (want off, dry or rN, then optional tM, kK, f, pK and a or u)" }
    $kind = $Matches[1]
    if ($Matches[2]) { $r = [int]$Matches[2] }
    if ($Matches[3]) { $t = [int]$Matches[3] }
    if ($Matches[4]) { $pred = [int]$Matches[4] }
    $fastDown = [bool]$Matches[5]
    if ($Matches[6]) { $poll = [int]$Matches[6] }
    $pin = $Matches[7] -ne 'u'
    if ($kind -eq 'dry') { $dry = $true }
    if ($kind -ne 'off') {
        $env:LLAMA_KT_AFFINITY = $(if ($pin) { '1' } else { '0' })
        $env:LLAMA_KT_Q4 = $Q4
        $env:LLAMA_KT_R = "$r"
        $env:LLAMA_KT_THREADS = "$t"
        $env:LLAMA_KT_LAYERS = "$NCpuMoe-1023"
        $env:LLAMA_KT_PREFETCH = '2'
        $env:LLAMA_KT_PREDICT = "$pred"   # set even when 0, so a configuration without kK runs without prediction
        $env:LLAMA_KT_FAST_DOWN = $(if ($fastDown) { '1' } else { '0' })
        if ($dry) { $env:LLAMA_KT_DRY = '1' }
    }
    $log = Join-Path $Out "kt-speed-$cfg.log"
    $json = Join-Path $Out "kt-speed-$cfg.json"
    $benchArgs = @('-m', ('"' + $Model + '"'), '-dev', $Device, '-ngl', '99', '-ncmoe', "$NCpuMoe", '-p', '0', '-n', "$Gen", '-r', "$Reps", '-o', 'json')
    if ($null -ne $poll) { $benchArgs += @('--poll', "$poll") }  # llama.cpp's CPU thread pool: 0 sleeps instead of spinning
    if ($Extra) { $benchArgs += $Extra.Split(' ') }
    Write-Host ("{0,-6} ..." -f $cfg) -NoNewline
    $sw = [Diagnostics.Stopwatch]::StartNew()
    $p = Start-Process -FilePath $bench -ArgumentList $benchArgs -NoNewWindow -Wait -PassThru -RedirectStandardOutput $json -RedirectStandardError $log
    $tg = $null; $sd = $null
    try {
        $j = Get-Content $json -Raw | ConvertFrom-Json
        $row = @($j | Where-Object { $_.n_gen -gt 0 })[0]
        $tg = [double]$row.avg_ts; $sd = [double]$row.stddev_ts
    } catch { }
    $stats = (Select-String -Path $log -Pattern 'expert correction: \d+ graphs' | Select-Object -Last 1).Line
    $lockNote = (Select-String -Path $log -Pattern 'resident after' | Select-Object -Last 1).Line
    $predStats = (Select-String -Path $log -Pattern 'idle between layers' | Select-Object -Last 1).Line
    $results += [pscustomobject]@{ Name = $cfg; R = $r; Threads = $(if ($kind -eq 'off') { 0 } else { $t }); Predict = $pred; Dry = $dry; Poll = $poll; Pinned = $pin; TokPerSec = $tg; StdDev = $sd;
                                   ExitCode = $p.ExitCode; Seconds = [math]::Round($sw.Elapsed.TotalSeconds); Stats = $stats; PredictStats = $predStats; Prefetch = $lockNote }
    Write-Host (" {0} tok/s (+-{1}), exit {2}, {3:F0} s" -f $(if ($tg) { $tg.ToString('F2') } else { '-' }), $(if ($sd) { $sd.ToString('F2') } else { '-' }), $p.ExitCode, $sw.Elapsed.TotalSeconds)
    if ($stats) { Write-Host "       $stats" }
    if ($predStats) { Write-Host "       $predStats" }
}
foreach ($v in $ktVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
$meta = [pscustomobject]@{ Timestamp = (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'); Bench = $bench; Model = (Split-Path $Model -Leaf); Q4 = (Split-Path $Q4 -Leaf);
                           NCpuMoe = $NCpuMoe; Gen = $Gen; Reps = $Reps; Runs = $results }
$meta | ConvertTo-Json -Depth 5 | Set-Content -Path (Join-Path $Out 'kt-speed.json') -Encoding utf8
Write-Host "Wrote $(Join-Path $Out 'kt-speed.json')"
