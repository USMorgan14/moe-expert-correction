<#
.SYNOPSIS
Starts run-kt-server.ps1 in the background and times one reply after a short prompt and one after a long prompt.

.DESCRIPTION
Waits for /health (or reports that the server did not start), reads the GPU's dedicated memory in use, then asks for
-Gen tokens twice: after a one-line question, and after about -LongChars characters of -Text asking for a summary (the
calibration text setup-kt.ps1 writes to kt-install\work\calib.txt by default; the long test is skipped if there is no
text). Settings not given here come from the launcher's kt-config.json. Leaves the server running unless -Stop.

.EXAMPLE
.\test-kt-server.ps1 -Stop
.\test-kt-server.ps1 -CpuMoe 6 -Context 65536 -Text C:\some\long\file.txt
#>
param(
    [string]$Model = '',
    [string]$Q4 = '',          # the model's Q4_K_M (needed with -Model for another model)
    [int]$R = -1,
    [int]$CpuMoe = -1,
    [int]$Context = 0,
    [string]$CacheType = '',   # f16 or q8_0 (passed to the launcher's -CacheType)
    [int]$Gen = 300,
    [string]$Text = '',
    [int]$LongChars = 70000,
    [string]$Launcher = '',
    [string]$Tag = 'test',
    [switch]$Stop
)
$ErrorActionPreference = 'Stop'
if (-not $Launcher) { $Launcher = Join-Path $PSScriptRoot 'run-kt-server.ps1' }
if (-not $Text) { $Text = Join-Path $PSScriptRoot 'kt-install\work\calib.txt' }
$logDir = Split-Path $Launcher -Parent
$log = Join-Path $logDir "server-$Tag.log"
$a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$Launcher`"")
if ($Model) { $a += @('-Model', "`"$Model`"") }
if ($Q4) { $a += @('-Q4', "`"$Q4`"") }
if ($R -ge 0) { $a += @('-R', "$R") }
if ($CpuMoe -ge 0) { $a += @('-CpuMoe', "$CpuMoe") }
if ($Context -gt 0) { $a += @('-Context', "$Context") }
if ($CacheType) { $a += @('-CacheType', $CacheType) }
Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force; $_.WaitForExit(30000) | Out-Null }
Start-Process powershell -ArgumentList $a -WorkingDirectory $logDir -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir "server-$Tag.out") -RedirectStandardError $log | Out-Null
$ready = $false
for ($i = 0; $i -lt 150 -and -not $ready; $i++) {
    Start-Sleep -Seconds 2
    try { $ready = (Invoke-WebRequest -Uri 'http://127.0.0.1:8080/health' -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { }
    if (-not $ready -and $i -gt 10 -and -not (Get-Process llama-server -ErrorAction SilentlyContinue)) { break }
}
if (-not $ready) { Write-Warning "$Tag : the server did not start (see $log)"; return }
$vram = ((Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage').CounterSamples | Measure-Object CookedValue -Maximum).Maximum

function Ask([string]$content) {
    $body = @{ messages = @(@{ role = 'user'; content = $content }); max_tokens = $Gen; temperature = 0
               chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5
    # Windows PowerShell sends a string body in a legacy code page: send UTF-8 bytes instead
    $bytes = [Text.Encoding]::UTF8.GetBytes($body)
    $r = Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json; charset=utf-8' -Body $bytes -TimeoutSec 1800
    '{0} prompt tokens at {1:F0} tok/s; {2} generated at {3:F1} tok/s' -f $r.timings.prompt_n, $r.timings.prompt_per_second, $r.timings.predicted_n, $r.timings.predicted_per_second
}
$short = Ask 'Write a detailed explanation, about 400 words, of how mixture-of-experts language models route tokens to experts.'
'{0}: ready, {1:F2} GiB of GPU memory in use after loading' -f $Tag, ($vram / 1GB)
"  short prompt: $short"
if (Test-Path $Text) {
    $doc = [IO.File]::ReadAllText($Text, [Text.Encoding]::UTF8)   # Get-Content would read it as ANSI
    $doc = $doc.Substring(0, [Math]::Min($LongChars, $doc.Length))
    "  long prompt:  $(Ask ($doc + "`n`nSummarize the text above in about 300 words."))"
    # weights or cache that did not fit in VRAM show up as the server's shared GPU memory
    $srv = Get-Process llama-server -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($srv) {
        $sh = ((Get-Counter '\GPU Process Memory(*)\Shared Usage').CounterSamples | Where-Object { $_.InstanceName -like "pid_$($srv.Id)_*" } | Measure-Object CookedValue -Maximum).Maximum
        '  shared (system) memory used by the GPU after the long prompt: {0:F2} GiB' -f ($sh / 1GB)
    }
} else { "  long prompt:  skipped ($Text not found)" }
if ($Stop) { Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force } }
