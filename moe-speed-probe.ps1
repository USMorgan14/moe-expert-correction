<#
.SYNOPSIS
Decode speed of Qwen3.5-35B-A3B on this PC: the coarse tier alone and stock llama.cpp offload of Q4_K_M.

.DESCRIPTION
Runs llama-server (Vulkan) once per configuration and times greedy decoding, like llama-sync-probe.ps1:
  coarse-gpu        coarse GGUF fully on the GPU (baseline B3; gives the real per-layer GPU time for K3)
  coarse-islands-1  the same with each layer's attn_norm weight forced to the CPU: the hand-off cost inside an MoE graph
  coarse-fit        coarse GGUF with llama.cpp's --fit choosing the offload
  coarse-ncmoe-N    coarse GGUF with the experts of N layers on the CPU (shows whether VRAM is oversubscribed)
  q4-fit            Q4_K_M with llama.cpp's --fit choosing the offload (what a user gets by default)
  q4-ncmoe-N        Q4_K_M with --n-cpu-moe N (baseline B1 is the fastest one that fits)
  q4-cpu-moe        Q4_K_M with every expert on the CPU
  q4-moe-cache      Q4_K_M with every expert on the CPU plus a GPU expert cache (baseline B2)
Each run also records the server's GPU memory from Windows' counters: dedicated VRAM, and shared system
memory, where Windows pages device memory when VRAM is oversubscribed. Writes moe-speed.json (or -JsonName)
and one log per run; -Only REGEX runs a subset.

.EXAMPLE
.\moe-speed-probe.ps1 -Out ..\results\run1
.\moe-speed-probe.ps1 -Out ..\results\run1 -Only '^coarse' -JsonName moe-speed-coarse.json
#>
param(
    [string]$Coarse = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf',
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$ServerDir = "",
    [string]$Device = "Vulkan0",
    [string]$Out = "results",
    [int[]]$NCpuMoe = @(32, 28, 26),
    [int[]]$CoarseNCpuMoe = @(4, 8, 12, 16),
    [int]$IslandBase = 8,
    [int]$MoeCacheMiB = 5120,
    [string]$Only = '',
    [string]$JsonName = 'moe-speed.json',
    [int]$Tokens = 192,
    [int]$Reps = 3,
    [int]$Port = 18182,
    [int]$Context = 4096
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path

if (-not $ServerDir) {
    $backends = Join-Path $env:USERPROFILE '.lmstudio\extensions\backends'
    $cands = Get-ChildItem $backends -Directory -Filter 'llama.cpp-win-x86_64-vulkan-*' -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName 'llama-server.exe') } |
        Sort-Object { [version]($_.Name -replace '^.*-(\d+\.\d+\.\d+)$', '$1') } -Descending
    if (-not $cands) { throw "No llama-server.exe found. Pass -ServerDir pointing at a llama.cpp Vulkan build." }
    $ServerDir = $cands[0].FullName
}
$exe = Join-Path $ServerDir 'llama-server.exe'
$ErrorActionPreference = 'Continue'
$versionText = (& $exe --version 2>&1 | ForEach-Object { "$_" }) -join "`n"
$ErrorActionPreference = 'Stop'
$commit = if ($versionText -match 'commit\s+([0-9a-f]+)') { $Matches[1] } else { 'unknown' }
foreach ($m in $Coarse, $Q4) { if (-not (Test-Path $m)) { throw "Model not found: $m" } }
if (Get-Process -Name 'LM Studio', 'llama-server' -ErrorAction SilentlyContinue) {
    Write-Warning "LM Studio or another llama-server is running; it may hold VRAM and skew the timings."
}

$python = (Get-Command python -ErrorAction SilentlyContinue).Source
function Get-GgufInfo([string]$model, [string]$pattern) {
    $pyArgs = @('-I', (Join-Path $here 'tools\gguf_info.py'), $model)
    if ($pattern) { $pyArgs += @('--match', $pattern) }
    (& $python @pyArgs) | ConvertFrom-Json
}
$coarseInfo = Get-GgufInfo $Coarse ''
$q4Info = Get-GgufInfo $Q4 ''
$layers = [int]$coarseInfo.main_layers
Write-Host "MoE speed probe: $($coarseInfo.name), $layers layers; server commit $commit"

$prompt = 'Write a detailed technical explanation of how a lighthouse lens focuses light, covering the history of Fresnel lenses, the optics involved, and how modern LED beacons differ.'

# GPU memory from Windows' performance counters. Windows lets device memory be oversubscribed and pages
# the excess to system RAM ("shared"), where the GPU reads it across PCIe; a run that spills is slow.
function Get-GpuMem([int]$procId) {
    $m = [ordered]@{ AdapterDedicatedGB = $null; AdapterSharedGB = $null; ProcessDedicatedGB = $null; ProcessSharedGB = $null }
    try {
        $a = (Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage', '\GPU Adapter Memory(*)\Shared Usage' -ErrorAction Stop).CounterSamples
        $ded = $a | Where-Object { $_.Path -like '*\dedicated usage' } | Sort-Object CookedValue -Descending | Select-Object -First 1
        $luid = [regex]::Match($ded.Path, 'luid_0x[0-9a-f]+_0x[0-9a-f]+').Value
        $sh = $a | Where-Object { $_.Path -like "*$luid*\shared usage" } | Select-Object -First 1
        $m.AdapterDedicatedGB = $ded.CookedValue / 1GB
        if ($sh) { $m.AdapterSharedGB = $sh.CookedValue / 1GB }
        $p = (Get-Counter "\GPU Process Memory(pid_${procId}_*)\Dedicated Usage", "\GPU Process Memory(pid_${procId}_*)\Shared Usage" -ErrorAction Stop).CounterSamples
        $m.ProcessDedicatedGB = ($p | Where-Object { $_.Path -like '*\dedicated usage' } | Measure-Object CookedValue -Sum).Sum / 1GB
        $m.ProcessSharedGB = ($p | Where-Object { $_.Path -like '*\shared usage' } | Measure-Object CookedValue -Sum).Sum / 1GB
    }
    catch { }
    [pscustomobject]$m
}

function Invoke-Run([string]$name, [string]$model, [string[]]$extra, [int]$islands = 0) {
    $log = Join-Path $Out "moe-speed-$name.log"
    $argList = @('-m', ('"' + $model + '"'), '-dev', $Device, '-c', "$Context", '-np', '1',
        '--host', '127.0.0.1', '--port', "$Port", '--no-webui') + $extra
    Write-Host ("  {0,-17} {1}" -f $name, ($extra -join ' '))
    $t0 = Get-Date
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $ServerDir -PassThru -WindowStyle Hidden `
        -RedirectStandardError $log -RedirectStandardOutput "$log.stdout"
    $samples = @()
    $status = 'ok'
    $loadSec = 0
    $mem = Get-GpuMem 0
    try {
        $deadline = (Get-Date).AddSeconds(900)
        $ready = $false
        while (-not $ready) {
            if ($p.HasExited) { throw "exited during load (code $($p.ExitCode))" }
            if ((Get-Date) -gt $deadline) { throw "not ready after 900 s" }
            Start-Sleep -Milliseconds 500
            try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2; $ready = ($h.status -eq 'ok') } catch { $ready = $false }
        }
        $loadSec = ((Get-Date) - $t0).TotalSeconds
        $body = @{ prompt = $prompt; n_predict = $Tokens; temperature = 0; top_k = 1; seed = 1; ignore_eos = $true; cache_prompt = $false } | ConvertTo-Json
        for ($i = 0; $i -le $Reps; $i++) {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 1800
            $ms = [double]$r.timings.predicted_ms / [double]$r.timings.predicted_n
            if ($i -gt 0) { $samples += $ms }  # the first request is a warm-up
            else { $mem = Get-GpuMem $p.Id }   # buffers are allocated by now
        }
    }
    catch {
        $status = "$_"
    }
    finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
        $p.WaitForExit(30000) | Out-Null
    }
    $median = $null
    if ($samples.Count -gt 0) {
        $sorted = $samples | Sort-Object
        $median = $sorted[[int][math]::Floor(($sorted.Count - 1) / 2)]
        Write-Host ("  {0,-17} {1:F2} ms per token ({2:F1} tokens/s), loaded in {3:F0} s; GPU memory {4:F2} GB dedicated, {5:F2} GB shared" -f $name, $median, (1000 / $median), $loadSec, $mem.ProcessDedicatedGB, $mem.ProcessSharedGB)
    }
    else {
        Write-Host ("  {0,-17} no result: {1}" -f $name, $status)
    }
    $fitNotes = @()
    if (Test-Path $log) {
        $fitNotes = @(Select-String -Path $log -Pattern 'fit|n_cpu_moe|offloaded|out of memory|failed to allocate|ErrorOutOfDeviceMemory' |
            Select-Object -First 25 | ForEach-Object { $_.Line.Trim() })
    }
    [pscustomobject]@{
        Name = $name; Model = (Split-Path $model -Leaf); Args = ($extra -join ' '); Islands = $islands; Status = $status
        MsPerToken = $median; TokPerSec = if ($median) { 1000 / $median } else { $null }; Samples = @($samples)
        LoadSeconds = $loadSec; LogNotes = $fitNotes
        GpuDedicatedGB = $mem.ProcessDedicatedGB; GpuSharedGB = $mem.ProcessSharedGB
        AdapterDedicatedGB = $mem.AdapterDedicatedGB; AdapterSharedGB = $mem.AdapterSharedGB
    }
}

$isl = [int](Get-GgufInfo $Coarse 'blk\.\d+\.attn_norm\.weight').match_count_main
$plan = @(
    @{ Name = 'coarse-gpu'; Model = $Coarse; Args = @('-ngl', '999', '--fit', 'off') },
    @{ Name = 'coarse-islands-1'; Model = $Coarse; Args = @('-ngl', '999', '--fit', 'off', '-ot', 'blk\.\d+\.attn_norm\.weight=CPU'); Islands = $isl },
    @{ Name = 'coarse-fit'; Model = $Coarse; Args = @('--fit', 'on') }
)
foreach ($n in $CoarseNCpuMoe) { $plan += @{ Name = "coarse-ncmoe-$n"; Model = $Coarse; Args = @('-ngl', '999', '--fit', 'off', '--n-cpu-moe', "$n") } }
# Hand-off cost measured on a configuration that does not spill out of VRAM.
$plan += @{ Name = "coarse-ncmoe-$IslandBase-islands"; Model = $Coarse; Args = @('-ngl', '999', '--fit', 'off', '--n-cpu-moe', "$IslandBase", '-ot', 'blk\.\d+\.attn_norm\.weight=CPU'); Islands = $isl }
$plan += @{ Name = 'q4-fit'; Model = $Q4; Args = @('--fit', 'on') }
foreach ($n in $NCpuMoe) { $plan += @{ Name = "q4-ncmoe-$n"; Model = $Q4; Args = @('-ngl', '999', '--fit', 'off', '--n-cpu-moe', "$n") } }
$plan += @{ Name = 'q4-cpu-moe'; Model = $Q4; Args = @('-ngl', '999', '--fit', 'off', '--cpu-moe') }
$plan += @{ Name = 'q4-moe-cache'; Model = $Q4; Args = @('-ngl', '999', '--fit', 'off', '--cpu-moe', '--moe-cache-mib', "$MoeCacheMiB") }
if ($Only) { $plan = @($plan | Where-Object { $_.Name -match $Only }) }

$runs = @()
foreach ($r in $plan) {
    $n = if ($r.Islands) { [int]$r.Islands } else { 0 }
    $runs += Invoke-Run $r.Name $r.Model $r.Args $n
}

$headBytes = [double](Get-GgufInfo $Coarse '^output\.weight$').matched_bytes
$result = [pscustomobject]@{
    Server = $ServerDir; Commit = $commit; Layers = $layers; Tokens = $Tokens; Context = $Context
    CoarseModel = (Split-Path $Coarse -Leaf); CoarseBytesPerToken = [double]$coarseInfo.bytes_per_token; CoarseHeadBytes = $headBytes
    Q4Model = (Split-Path $Q4 -Leaf); Q4BytesPerToken = [double]$q4Info.bytes_per_token
    Runs = $runs
}
Set-Content -Path (Join-Path $Out $JsonName) -Value ($result | ConvertTo-Json -Depth 5) -Encoding UTF8
Write-Host "Wrote $(Join-Path $Out $JsonName)"
