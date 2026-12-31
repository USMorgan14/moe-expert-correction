<#
.SYNOPSIS
Runs a worker model (default Qwen3.5-9B, 4-bit) on a second PC's NVIDIA GPU, for agent work handed out by the
supervisor model on the main PC (Qwen4 on the B580; see test-supervisor.ps1).

.DESCRIPTION
Run this on the worker PC from an administrator PowerShell the first time:
    .\start-worker.ps1 -MainPc 192.168.8.121 -Setup -AddFirewallRule
-Setup downloads, into this folder, and checks each file's SHA-256 against what the site publishes:
  - llama.cpp's latest Windows CUDA 12.4 build from github.com/ggml-org/llama.cpp (two zips, about 730 MB)
  - the model from huggingface.co/unsloth/Qwen3.5-9B-GGUF (Qwen3.5-9B-Q4_K_M.gguf, 5.68 GB)
Later runs need neither switch nor an administrator window.
Without the CUDA build, a llama-vulkan folder (the main PC's Vulkan release, copied over) is used instead, and the
model may sit in a models folder here. A spill guard restarts the server smaller when its GPU memory starts going to
system RAM (see the guard below; -NoGuard turns it off).

The server listens on this PC's LAN address with an API key (worker-key.txt, made on the first run; copy it to the
main PC). The firewall rule allows the port only from the main PC. Never forward the port on the router.
The GPU must be free: stop ggml-rpc-server (start-rpc-server.ps1) first, it holds the same VRAM.

.EXAMPLE
.\start-worker.ps1 -MainPc 192.168.8.121
.\start-worker.ps1 -MainPc 192.168.8.121 -Parallel 2   # two subtasks at once, 16K context each
#>
param(
    [Parameter(Mandatory)][string]$MainPc,   # the main PC's IPv4 address
    [int]$Port = 8090,
    [int]$Context = 32768,   # shared by the -Parallel slots
    [int]$Parallel = 1,
    [string]$ModelRepo = 'unsloth/Qwen3.5-9B-GGUF',
    [string]$ModelFile = 'Qwen3.5-9B-Q4_K_M.gguf',
    [switch]$Thinking,   # the worker answers without a thinking block unless this is set (faster for subtasks)
    [string]$Backend = 'auto',   # cuda (llama-cuda, made by -Setup), vulkan (llama-vulkan, copied from the main PC), or auto: cuda if present
    [string]$CacheType = 'q8_0',
    [double]$SpillLimitMB = 250,   # the spill guard's limit (see below); healthy starts on the Arc cards showed 40-190 MB
    [int]$MinContext = 8192,   # the guard does not shrink the context below this
    [int]$CpuMoe = 0,
    [int]$Ubatch = 512,   # prompt batch; 256 keeps the compute buffers smaller when experts sit on the CPU
    [string]$LoadMode = '',   # -lm, e.g. mmap: the CPU experts are read from the file as needed (Qwen3.6-35B on the 4060, 24 Dec)   # MoE models: the experts of the first N layers stay in system RAM and run on the CPU (--n-cpu-moe)
    [double]$MinFreeRamGB = 1.0,   # the guard warns below this much available RAM: Windows would page the CPU experts to disk
    [switch]$NoGuard,   # run llama-server directly, without the spill guard
    [switch]$Setup,
    [switch]$AddFirewallRule
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dir = $PSScriptRoot
$bin = Join-Path $dir 'llama-cuda'
if ($Backend -eq 'vulkan' -or ($Backend -eq 'auto' -and -not $Setup -and -not (Test-Path (Join-Path $bin 'llama-server.exe')) -and
        (Test-Path (Join-Path $dir 'llama-vulkan\llama-server.exe')))) { $bin = Join-Path $dir 'llama-vulkan' }
$model = Join-Path $dir $ModelFile
if (-not (Test-Path $model) -and (Test-Path (Join-Path $dir "models\$ModelFile"))) { $model = Join-Path $dir "models\$ModelFile" }
$keyFile = Join-Path $dir 'worker-key.txt'

function Get-Checked([string]$Url, [string]$Out, [string]$Sha256, [string]$What) {
    if ((Test-Path $Out) -and (Get-FileHash $Out -Algorithm SHA256).Hash -eq $Sha256.ToUpper()) { Write-Host "$What already here"; return }
    Write-Host "Downloading $What ..."
    & curl.exe -L --fail --retry 3 -C - -o $Out $Url
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $Url" }
    $h = (Get-FileHash $Out -Algorithm SHA256).Hash
    if ($h -ne $Sha256.ToUpper()) { Remove-Item $Out; throw "$What failed its SHA-256 check (got $h); deleted" }
}

if ($Setup) {
    if (-not (Get-Command curl.exe -ErrorAction SilentlyContinue)) { throw 'curl.exe is missing (it ships with Windows 10 1803 and later)' }
    # llama.cpp: the newest b#### build that has the Windows CUDA 12.4 zips (works with any recent NVIDIA driver)
    $rel = Invoke-RestMethod 'https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10' -TimeoutSec 60 |
        Where-Object { $_.tag_name -match '^b\d+$' -and ($_.assets.name -match 'bin-win-cuda-12\.4-x64\.zip') } | Select-Object -First 1
    if (-not $rel) { throw 'No llama.cpp release with a Windows CUDA 12.4 build found' }
    New-Item -ItemType Directory -Force $bin | Out-Null
    foreach ($pat in "^llama-$($rel.tag_name)-bin-win-cuda-12\.4-x64\.zip$", '^cudart-llama-bin-win-cuda-12\.4-x64\.zip$') {
        $a = $rel.assets | Where-Object name -match $pat | Select-Object -First 1
        if (-not $a) { throw "Release $($rel.tag_name) lacks $pat" }
        if ($a.digest -notmatch '^sha256:([0-9a-f]{64})$') { throw "GitHub gave no SHA-256 for $($a.name)" }
        $zip = Join-Path $dir $a.name
        Get-Checked $a.browser_download_url $zip $Matches[1] "$($a.name) ($([math]::Round($a.size / 1MB)) MB)"
        Expand-Archive $zip $bin -Force
    }
    Write-Host "llama.cpp $($rel.tag_name) (CUDA 12.4) in $bin"
    # the model: Hugging Face lists each file's SHA-256 (its LFS id)
    $t = Invoke-RestMethod "https://huggingface.co/api/models/$ModelRepo/tree/main" -TimeoutSec 60 | Where-Object path -eq $ModelFile
    if (-not $t -or -not $t.lfs.oid) { throw "$ModelFile not found in $ModelRepo" }
    Get-Checked "https://huggingface.co/$ModelRepo/resolve/main/$ModelFile" $model $t.lfs.oid "$ModelFile ($([math]::Round($t.size / 1e9, 2)) GB)"
}

$exe = Join-Path $bin 'llama-server.exe'
foreach ($p in $exe, $model) { if (-not (Test-Path $p)) { throw "Not found: $p (run once with -Setup)" } }
if (Get-Process ggml-rpc-server -ErrorAction SilentlyContinue) { throw 'ggml-rpc-server is running and holds the GPU: stop it first' }

$ruleName = "llama.cpp worker from $MainPc"
if ($AddFirewallRule) {
    $admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
    if (-not $admin) { throw 'Making the firewall rule needs an administrator PowerShell' }
    Get-NetFirewallRule -DisplayName 'llama.cpp worker from *' -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    New-NetFirewallRule -DisplayName $ruleName -Direction Inbound -Action Allow -Protocol TCP -LocalPort $Port `
        -RemoteAddress $MainPc -Program $exe -Profile Any | Out-Null
    Write-Host "Firewall: TCP $Port allowed from $MainPc only"
}
if (-not (Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue)) {
    Write-Warning "No firewall rule for $MainPc yet: run once from an administrator PowerShell with -AddFirewallRule"
}

if (-not (Test-Path $keyFile)) {
    $bytes = New-Object byte[] 24
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    Set-Content $keyFile (($bytes | ForEach-Object { $_.ToString('x2') }) -join '') -Encoding ascii -NoNewline
    Write-Host "Made an API key in ${keyFile}: copy that file to the main PC (test-supervisor.ps1 -WorkerKeyFile)"
}
$ip = (Get-NetIPConfiguration | Where-Object { $_.IPv4DefaultGateway } | Select-Object -First 1).IPv4Address.IPAddress
if (-not $ip) { throw 'No LAN address found' }

function Get-ServerArgs([int]$ctx, [string]$kv, [int]$ngl) {
    $a = @('-m', $model, '-ngl', "$ngl", '-c', "$ctx", '-np', "$Parallel", '-fa', 'on', '-ctk', $kv, '-ctv', $kv,
           '--jinja', '--host', $ip, '--port', "$Port", '--api-key-file', $keyFile)
    if (-not $Thinking) { $a += @('--reasoning', 'off') }
    if ($script:cpuMoe -gt 0) { $a += @('--n-cpu-moe', "$script:cpuMoe") }
    $a += @('-ub', "$Ubatch")
    if ($LoadMode) { $a += @('-lm', $LoadMode) }
    return $a
}
Write-Host "Worker: $ModelFile on the GPU ($(Split-Path $bin -Leaf)), $Context context, $Parallel slot(s)$(if (-not $Thinking) { ', thinking off' })"
Write-Host "On the main PC: -WorkerUrl http://${ip}:$Port. Stop with Ctrl+C."
if ($NoGuard) { & $exe @(Get-ServerArgs $Context $CacheType 99); return }

# The spill guard. Past the GPU's memory, Windows moves the server's buffers to system RAM ("shared" GPU memory) and
# replies get several times slower (Qwen4 on the main PC: 40 -> under 15 tokens/s; 19 Dec). The guard watches the
# server's shared usage per GPU (the GPU Process Memory counters):
#  - just after the model loads, before any job: over -SpillLimitMB, restart one step smaller by itself;
#  - every 30 s while running (a game or another program took GPU memory): after 2 checks in a row over the limit,
#    restart one step smaller once no slot is working on a job, so a job in progress is never cut off.
# Steps: half the context (down to -MinContext), then a q4_0 cache, then 4 and 8 layers on the CPU. At most 6 steps;
# after that it only logs. Messages also go to worker-guard.log; the server's own output to worker-server.log.
$guardLog = Join-Path $dir 'worker-guard.log'
$serverLog = Join-Path $dir 'worker-server.log'
function Say([string]$m) { $l = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $m; Write-Host $l; Add-Content $guardLog $l }
function Get-SpillMB([int]$procId) {
    try {
        $cat = New-Object Diagnostics.PerformanceCounterCategory 'GPU Process Memory'
        $worst = 0.0
        foreach ($n in ($cat.GetInstanceNames() | Where-Object { $_ -like "pid_$($procId)_*" })) {
            $c = New-Object Diagnostics.PerformanceCounter 'GPU Process Memory', 'Shared Usage', $n, $true
            try { $worst = [math]::Max($worst, $c.NextValue() / 1MB) } finally { $c.Dispose() }
        }
        return $worst
    } catch { return -1 }
}
function Test-Ready { try { (Invoke-WebRequest "http://${ip}:$Port/health" -UseBasicParsing -TimeoutSec 3).StatusCode -eq 200 } catch { $false } }
function Test-Idle {   # $false when unsure, so the guard waits rather than cut off a job
    try {
        $key = (Get-Content $keyFile -Raw).Trim()
        $s = Invoke-RestMethod "http://${ip}:$Port/slots" -Headers @{ Authorization = "Bearer $key" } -TimeoutSec 5
        return -not ($s | Where-Object { $_.is_processing })
    } catch { return $false }
}
$ctx = $Context; $kv = $CacheType; $ngl = 99; $layers = 0; $steps = 0; $MaxSteps = 6; $cpuMoe = $CpuMoe
function Get-FreeRamGB { try { (Get-Counter '\Memory\Available MBytes').CounterSamples[0].CookedValue / 1024 } catch { -1 } }
function Step-Down {   # one step smaller; $false when nothing is left
    # MoE with CPU experts: first move 2 more layers' experts to the CPU (no quality cost), while RAM has room
    if ($script:cpuMoe -gt 0 -and ($script:layers -eq 0 -or $script:cpuMoe + 2 -lt $script:layers) -and (Get-FreeRamGB) -gt $MinFreeRamGB + 1.5) { $script:cpuMoe += 2; return "$($script:cpuMoe) layers' experts on the CPU" }
    if ($script:ctx -gt $MinContext) { $script:ctx = [math]::Max($MinContext, [int]($script:ctx / 2)); return "$($script:ctx / 1024)K context" }
    if ($script:kv -ne 'q4_0') { $script:kv = 'q4_0'; return 'a q4_0 cache' }
    if ($script:layers -gt 8) {
        $next = if ($script:ngl -ge $script:layers) { $script:layers - 4 } else { $script:ngl - 4 }
        if ($next -ge $script:layers - 8) { $script:ngl = $next; return "$($script:layers - $next) layers on the CPU" }
    }
    return $false
}
$proc = $null
try {
    while ($true) {
        Remove-Item $serverLog -ErrorAction SilentlyContinue
        $proc = Start-Process $exe -ArgumentList (Get-ServerArgs $ctx $kv $ngl) -RedirectStandardError $serverLog -RedirectStandardOutput "$serverLog.out" -WindowStyle Hidden -PassThru
        $null = $proc.Handle   # keeps ExitCode readable after the process ends
        while (-not $proc.HasExited -and -not (Test-Ready)) { Start-Sleep 2 }
        if ($proc.HasExited) {
            # NVIDIA's Vulkan driver refuses memory it does not have (ErrorOutOfDeviceMemory) instead of spilling: retry smaller
            $oom = Select-String -Path $serverLog -Pattern 'OutOfDeviceMemory|failed to allocate' -Quiet
            $step = if ($oom -and $steps -lt $MaxSteps) { Step-Down } else { $false }
            if ($step) { $steps++; Say "Spill guard: the GPU ran out of memory while loading; retrying with $step"; Start-Sleep 3; continue }
            Say "llama-server stopped while loading (exit $($proc.ExitCode)); see $serverLog"; exit 1
        }
        if (-not $layers) { $mt = Select-String -Path $serverLog -Pattern 'n_layer\s*=\s*(\d+)' | Select-Object -First 1; if ($mt) { $layers = [int]$mt.Matches[0].Groups[1].Value } }
        Start-Sleep 3
        $mb = Get-SpillMB $proc.Id
        $gpuLayers = if ($ngl -ge 99) { 'all layers on the GPU' } else { "$ngl layers on the GPU" }
        if ($cpuMoe -gt 0) { $gpuLayers += ", $cpuMoe layers' experts on the CPU" }
        Say ("Ready: {0}K context, {1} cache, {2}; {3:N0} MB of GPU memory in system RAM; {4:N1} GB of RAM available" -f ($ctx / 1024), $kv, $gpuLayers, $mb, (Get-FreeRamGB))
        $restart = $false
        if ($mb -gt $SpillLimitMB) {
            $step = if ($steps -lt $MaxSteps) { Step-Down } else { $false }
            if ($step) { $steps++; Say "Spill guard: over the $SpillLimitMB MB limit just after loading; restarting with $step"; $restart = $true }
            else { Say 'WARNING: replies will be slow and the guard has no smaller setting left. Close other programs that use the GPU.' }
        }
        $hits = 0; $waiting = $false; $ramLow = 0
        while (-not $restart -and -not $proc.HasExited) {
            Start-Sleep 30
            if ($proc.HasExited) { break }
            $mb = Get-SpillMB $proc.Id
            # RAM: with experts on the CPU, Windows pages them to disk when RAM runs short; nothing smaller helps, so warn
            $ram = Get-FreeRamGB
            if ($ram -ge 0 -and $ram -lt $MinFreeRamGB) { $ramLow++; if ($ramLow -eq 2) { Say ("WARNING: only {0:N1} GB of RAM available; Windows may move the model to disk and replies would crawl. Close programs on this PC, or stop the worker." -f $ram) } }
            elseif ($ramLow -ge 2) { Say ("RAM back to normal ({0:N1} GB available)" -f $ram); $ramLow = 0 } else { $ramLow = 0 }
            if ($mb -le $SpillLimitMB) {
                if ($hits -ge 2) { Say ("GPU memory back to normal ({0:N0} MB in system RAM)" -f $mb) }
                $hits = 0; $waiting = $false; continue
            }
            $hits++
            if ($hits -lt 2) { continue }
            if ($hits -eq 2) { Say ("WARNING: {0:N0} MB of the server's GPU memory moved to system RAM; replies are slower (another program may be using the GPU)" -f $mb) }
            if ($steps -ge $MaxSteps) { continue }
            if (-not (Test-Idle)) { if (-not $waiting) { Say 'Spill guard: a job is running; restarting smaller once it finishes' }; $waiting = $true; continue }
            $step = Step-Down
            if ($step) { $steps++; Say "Spill guard: restarting with $step"; $restart = $true }
        }
        if (-not $restart) { Say "llama-server stopped (exit $($proc.ExitCode)); see $serverLog"; exit $proc.ExitCode }
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue; $proc.WaitForExit(15000) | Out-Null
        Start-Sleep 3   # the driver frees the memory
    }
} finally {
    if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue }
}
