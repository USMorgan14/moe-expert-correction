<#
.SYNOPSIS
MMLU-Pro on stock Q4_K_M offload, the coarse tier alone and the synchronous correction: one llama-server per configuration.

.DESCRIPTION
For each configuration: starts llama-server (non-thinking chat, one slot, no prompt cache, the server launcher's CPU
mask), waits until it answers, asks the selected questions with tools\mmlu_pro_bench.py (zero-shot, brief chain of
thought, greedy), and stops the server. Each configuration writes <name>.jsonl to -Out; a stopped run resumes where it
left off. The questions are -PerCategory per category, drawn with -Seed and kept in -Out\selection.json.

Configurations:
  q4km    Q4_K_M with stock layer-wise offload (--n-cpu-moe -Q4CpuMoe): B1, the reference's weights
  coarse  the 2-bit coarse GGUF alone, prototype off (B3)
  rN      the coarse GGUF with the top N experts corrected at Q4 on the CPU, with the prototype's defaults (prediction on)
  rNx     as rN, and every prompt runs on the Q4_K_M experts (LLAMA_KT_PREFILL, -ub 2048), as run-kt-server -ExactPrompt

Score with:
  py -3.13 -I tools\mmlu_pro_bench.py score --data <data> --ref q4km q4km=<Out>\q4km.jsonl coarse=<Out>\coarse.jsonl r3=<Out>\r3.jsonl

.EXAMPLE
.\run-mmlu-pro.ps1 -Configs r3 -Limit 28     # a pilot: two questions per category
.\run-mmlu-pro.ps1                           # 1,400 questions on r3, coarse, q4km and r2, in that order
#>
param(
    [string]$Configs = 'r3,coarse,q4km,r2',
    [int]$PerCategory = 100,
    [int]$Seed = 1,
    [int]$Limit = 0,
    [int]$MaxTokens = 1024,
    [int]$Context = 4096,
    [int]$Port = 8090,
    [int]$CpuMoe = 4,
    [int]$Q4CpuMoe = 26,
    [int]$KtThreads = 7,
    [string]$Device = 'auto',   # see kt-device.ps1
    [string]$Data = 'E:\llama.cpp-killtests\bench-data\mmlu-pro\test.json',
    [string]$Bin = 'E:\llama.cpp-killtests\build-vulkan\bin',
    [string]$Coarse = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf',
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$Out = ''
)
$ErrorActionPreference = 'Stop'
# no idle sleep while this script runs (ES_CONTINUOUS | ES_SYSTEM_REQUIRED); released when it exits, settings unchanged
Add-Type -Namespace KtBench -Name Power -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint esFlags);'
[void][KtBench.Power]::SetThreadExecutionState([uint32]2147483649)
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Out) { $Out = Join-Path (Split-Path $here -Parent) ('results\' + (Get-Date -Format 'yyyyMMdd') + '-mmlu-pro') }
New-Item -ItemType Directory -Force $Out | Out-Null
$Out = (Resolve-Path $Out).Path
$bench = Join-Path $here 'tools\mmlu_pro_bench.py'
$server = Join-Path $Bin 'llama-server.exe'
foreach ($p in $server, $Coarse, $Q4, $Data, $bench) { if (-not (Test-Path $p)) { throw "Not found: $p" } }
. (Join-Path $here 'kt-device.ps1')
$Device = Resolve-KtDevice $Bin $Device
if (Get-Process -Name 'LM Studio', 'llama-server', 'llama-bench' -ErrorAction SilentlyContinue) { throw 'Close LM Studio and other llama.cpp processes first' }

$sel = Join-Path $Out 'selection.json'
if (-not (Test-Path $sel)) {
    $p = Start-Process py -ArgumentList @('-3.13', '-I', "`"$bench`"", 'select', '--data', "`"$Data`"", '--per-category', "$PerCategory", '--seed', "$Seed", '--out', "`"$sel`"") -NoNewWindow -PassThru
    $p.WaitForExit()
    if (-not (Test-Path $sel)) { throw 'selection failed' }
}

$ktVars = 'LLAMA_KT_Q4', 'LLAMA_KT_R', 'LLAMA_KT_THREADS', 'LLAMA_KT_LAYERS', 'LLAMA_KT_PREFETCH', 'LLAMA_KT_MAX_T', 'LLAMA_KT_PREDICT',
          'LLAMA_KT_FAST_DOWN', 'LLAMA_KT_PREFILL', 'LLAMA_KT_PREFILL_Q4', 'LLAMA_KT_PREFILL_MIN', 'LLAMA_KT_DRY'
foreach ($cfg in $Configs.Split(',') | ForEach-Object { $_.Trim() } | Where-Object { $_ }) {
    foreach ($v in $ktVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
    $model = $Coarse; $ncmoe = $CpuMoe; $ub = 512
    if ($cfg -eq 'q4km') { $model = $Q4; $ncmoe = $Q4CpuMoe }
    elseif ($cfg -match '^r(\d+)(x?)$') {
        $env:LLAMA_KT_Q4 = $Q4
        $env:LLAMA_KT_R = $Matches[1]
        $env:LLAMA_KT_THREADS = "$KtThreads"
        $env:LLAMA_KT_LAYERS = "$CpuMoe-1023"
        $env:LLAMA_KT_PREFETCH = '2'
        if ($Matches[2]) {
            # rNx: every prompt (49+ tokens) runs on the Q4_K_M experts, copied to the GPU per batch, as run-kt-server -ExactPrompt
            $env:LLAMA_KT_PREFILL = '1'
            $env:LLAMA_KT_PREFILL_Q4 = $Q4
            $env:LLAMA_KT_PREFILL_MIN = '49'
            $ub = 2048
        }
    }
    elseif ($cfg -ne 'coarse') { throw "Unknown configuration '$cfg' (want q4km, coarse, rN or rNx)" }
    $srvArgs = @('-m', "`"$model`"", '-dev', $Device, '-ngl', '99', '--n-cpu-moe', "$ncmoe", '-lm', 'dio', '-c', "$Context", '-np', '1',
                 '-fa', 'on', '-ub', "$ub", '-b', '2048', '--port', "$Port", '--host', '127.0.0.1', '--reasoning', 'off',
                 '--no-cache-prompt', '--no-webui', '--cpu-mask', '0xAAAA', '--cpu-strict', '1')
    $log = Join-Path $Out "$cfg-server"
    Write-Host ("{0} {1}: starting llama-server" -f (Get-Date -Format 'HH:mm:ss'), $cfg)
    $srv = Start-Process $server -ArgumentList $srvArgs -NoNewWindow -PassThru -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    try {
        $ready = $false
        $sw = [Diagnostics.Stopwatch]::StartNew()
        while (-not $ready -and $sw.Elapsed.TotalMinutes -lt 20) {
            if ($srv.HasExited) { throw "llama-server exited during start-up (see $log.err)" }
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:$Port/health" -UseBasicParsing -TimeoutSec 5
                $ready = $r.StatusCode -eq 200
            } catch { Start-Sleep -Seconds 2 }
        }
        if (-not $ready) { throw "llama-server did not become ready in 20 minutes" }
        Write-Host ("{0} {1}: ready after {2:F0} s, asking questions" -f (Get-Date -Format 'HH:mm:ss'), $cfg, $sw.Elapsed.TotalSeconds)
        $runArgs = @('-3.13', '-I', "`"$bench`"", 'run', '--data', "`"$Data`"", '--select', "`"$sel`"", '--url', "http://127.0.0.1:$Port",
                     '--out', "`"$(Join-Path $Out "$cfg.jsonl")`"", '--server-log', "`"$log.err`"", '--max-tokens', "$MaxTokens", '--limit', "$Limit")
        $cli = Start-Process py -ArgumentList $runArgs -NoNewWindow -PassThru -RedirectStandardOutput (Join-Path $Out "$cfg-client.log") -RedirectStandardError (Join-Path $Out "$cfg-client.err")
        $cli.WaitForExit()
        Write-Host ("{0} {1}: client exit {2}; {3}" -f (Get-Date -Format 'HH:mm:ss'), $cfg, $cli.ExitCode, ((Get-Content (Join-Path $Out "$cfg-client.log") -Tail 1) -join ''))
    } finally {
        if (-not $srv.HasExited) { Stop-Process -Id $srv.Id -Force -ErrorAction SilentlyContinue; $srv.WaitForExit(30000) | Out-Null }
    }
}
foreach ($v in $ktVars) { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
Write-Host "Results in $Out"
