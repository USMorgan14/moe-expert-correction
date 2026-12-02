<#
.SYNOPSIS
Measures what one CPU<->GPU hand-off costs inside real llama.cpp on this machine.

.DESCRIPTION
Runs llama-server (Vulkan) on one model, three ways:
  baseline   everything on the GPU
  islands-1  each layer's attn_norm weight forced to the CPU (one CPU island per layer)
  islands-2  attn_norm and post_attention_norm forced to the CPU (two islands per layer)
A norm multiply is almost free on the CPU, so each island costs two hand-offs per
token (GPU to CPU and back) and nothing else. The cost of one hand-off is
    (ms per token - baseline ms per token) / (2 x islands per token).
The baseline also gives the GPU time per layer, used by kill test K3.
Writes llama-probe.json (read by "KillTests report") and one log per run.

.EXAMPLE
.\llama-sync-probe.ps1 -Out ..\results\run1
.\llama-sync-probe.ps1 -Model D:\models\some.gguf -ServerDir C:\llama.cpp\build\bin -Out ..\results\run1
#>
param(
    [string]$Model = "",
    [string]$ServerDir = "",
    [string]$Device = "Vulkan0",
    [string]$Out = "results",
    [int]$Tokens = 192,
    [int]$Reps = 3,
    [int]$Port = 18181,
    [int]$Context = 4096
)

$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
New-Item -ItemType Directory -Force -Path $Out | Out-Null
$Out = (Resolve-Path $Out).Path

# --- locate llama-server: newest LM Studio Vulkan engine unless given ---
if (-not $ServerDir) {
    $backends = Join-Path $env:USERPROFILE '.lmstudio\extensions\backends'
    $cands = Get-ChildItem $backends -Directory -Filter 'llama.cpp-win-x86_64-vulkan-*' -ErrorAction SilentlyContinue |
        Where-Object { Test-Path (Join-Path $_.FullName 'llama-server.exe') } |
        Sort-Object { [version]($_.Name -replace '^.*-(\d+\.\d+\.\d+)$', '$1') } -Descending
    if (-not $cands) { throw "No llama-server.exe found. Pass -ServerDir pointing at a llama.cpp Vulkan build." }
    $ServerDir = $cands[0].FullName
}
$exe = Join-Path $ServerDir 'llama-server.exe'
if (-not (Test-Path $exe)) { throw "llama-server.exe not found in $ServerDir" }
# llama-server prints its version on stderr; Windows PowerShell treats that as an error record under 'Stop'.
$ErrorActionPreference = 'Continue'
$versionText = (& $exe --version 2>&1 | ForEach-Object { "$_" }) -join "`n"
$ErrorActionPreference = 'Stop'
$commit = if ($versionText -match 'commit\s+([0-9a-f]+)') { $Matches[1] } else { 'unknown' }

# --- locate a model: prefer the local Qwen3.5-9B, else the smallest real GGUF over 1 GB ---
if (-not $Model) {
    $models = Get-ChildItem (Join-Path $env:USERPROFILE '.lmstudio\models') -Recurse -Filter *.gguf -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notmatch '^(mmproj|mtp-)' -and $_.Length -gt 1GB }
    $pick = $models | Where-Object { $_.Name -like 'Qwen3.5-9B*' } | Select-Object -First 1
    if (-not $pick) { $pick = $models | Sort-Object Length | Select-Object -First 1 }
    if (-not $pick) { throw "No GGUF model found. Pass -Model." }
    $Model = $pick.FullName
}
if (-not (Test-Path $Model)) { throw "Model not found: $Model" }

if (Get-Process -Name 'LM Studio', 'llama-server' -ErrorAction SilentlyContinue) {
    Write-Warning "LM Studio or another llama-server is running; it may hold VRAM and skew the timings."
}

$python = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $python) { throw "Python is needed for tools\gguf_info.py" }
function Get-GgufInfo([string]$pattern) {
    $pyArgs = @('-I', (Join-Path $here 'tools\gguf_info.py'), $Model)
    if ($pattern) { $pyArgs += @('--match', $pattern) }
    (& $python @pyArgs) | ConvertFrom-Json
}
$info = Get-GgufInfo ''
$layers = [int]$info.main_layers
Write-Host "llama.cpp probe: $($info.name) ($($info.arch)), $layers layers that run per token; server commit $commit"

$prompt = 'Write a detailed technical explanation of how a lighthouse lens focuses light, covering the history of Fresnel lenses, the optics involved, and how modern LED beacons differ.'

function Invoke-Run([string]$name, [string]$pattern) {
    $log = Join-Path $Out "llama-probe-$name.log"
    $islands = 0
    if ($pattern) { $islands = [int](Get-GgufInfo $pattern).match_count_main }
    $argList = @('-m', ('"' + $Model + '"'), '-ngl', '999', '-dev', $Device, '-c', "$Context", '-np', '1',
        '--host', '127.0.0.1', '--port', "$Port", '--no-webui')
    if ($pattern) { $argList += @('-ot', ($pattern + '=CPU')) }
    Write-Host ("  {0,-10} forcing {1,3} tensors to the CPU ..." -f $name, $islands)
    $p = Start-Process -FilePath $exe -ArgumentList $argList -WorkingDirectory $ServerDir -PassThru -WindowStyle Hidden `
        -RedirectStandardError $log -RedirectStandardOutput "$log.stdout"
    $samples = @()
    try {
        $deadline = (Get-Date).AddSeconds(300)
        $ready = $false
        while (-not $ready) {
            if ($p.HasExited) { throw "llama-server exited early (code $($p.ExitCode)); see $log" }
            if ((Get-Date) -gt $deadline) { throw "llama-server did not become ready in 300 s; see $log" }
            Start-Sleep -Milliseconds 500
            try { $h = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2; $ready = ($h.status -eq 'ok') } catch { $ready = $false }
        }
        $body = @{ prompt = $prompt; n_predict = $Tokens; temperature = 0; top_k = 1; seed = 1; ignore_eos = $true; cache_prompt = $false } | ConvertTo-Json
        for ($i = 0; $i -le $Reps; $i++) {
            $r = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/completion" -Method Post -Body $body -ContentType 'application/json' -TimeoutSec 900
            $ms = [double]$r.timings.predicted_ms / [double]$r.timings.predicted_n
            if ($i -gt 0) { $samples += $ms }  # the first request is a warm-up
        }
    }
    finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
        $p.WaitForExit(15000) | Out-Null
    }
    $sorted = $samples | Sort-Object
    $median = $sorted[[int][math]::Floor(($sorted.Count - 1) / 2)]
    Write-Host ("  {0,-10} {1:F2} ms per token ({2:F1} tokens/s)" -f $name, $median, (1000 / $median))
    [pscustomobject]@{
        Name = $name; OverridePattern = $pattern; OverriddenTensors = $islands
        MsPerToken = $median; TokPerSec = 1000 / $median; Samples = @($samples)
    }
}

$runs = @()
$runs += Invoke-Run 'baseline' ''
$runs += Invoke-Run 'islands-1' 'blk\.\d+\.attn_norm\.weight'
$runs += Invoke-Run 'islands-2' 'blk\.\d+\.(attn_norm|post_attention_norm)\.weight'

$base = $runs[0].MsPerToken
foreach ($r in $runs | Where-Object { $_.OverriddenTensors -gt 0 }) {
    $cost = ($r.MsPerToken - $base) * 1000 / (2 * $r.OverriddenTensors)
    Write-Host ("  {0}: {1:F1} us per hand-off ({2} islands per token)" -f $r.Name, $cost, $r.OverriddenTensors)
}
Write-Host ("  GPU time per layer (baseline): {0:F0} us" -f ($base * 1000 / $layers))

$bytesPerToken = [double]$info.bytes_per_token
Write-Host ("  weights read per token: {0:F2} GB -> effective GPU bandwidth {1:F0} GB/s" -f ($bytesPerToken / 1e9), ($bytesPerToken / 1e9 / ($base / 1000)))

$result = [pscustomobject]@{
    Model = $info.name; Server = $ServerDir; Commit = $commit; NLayers = $layers
    BytesPerToken = $bytesPerToken; Runs = $runs
}
$json = $result | ConvertTo-Json -Depth 5
Set-Content -Path (Join-Path $Out 'llama-probe.json') -Value $json -Encoding UTF8
Write-Host "Wrote $(Join-Path $Out 'llama-probe.json')"
