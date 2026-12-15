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
    [switch]$Setup,
    [switch]$AddFirewallRule
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dir = $PSScriptRoot
$bin = Join-Path $dir 'llama-cuda'
$model = Join-Path $dir $ModelFile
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

$a = @('-m', $model, '-ngl', '99', '-c', "$Context", '-np', "$Parallel", '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0',
       '--jinja', '--host', $ip, '--port', "$Port", '--api-key-file', $keyFile)
if (-not $Thinking) { $a += @('--reasoning', 'off') }
Write-Host "Worker: $ModelFile on the GPU, $Context context, $Parallel slot(s)$(if (-not $Thinking) { ', thinking off' })"
Write-Host "On the main PC: -WorkerUrl http://${ip}:$Port. Stop with Ctrl+C."
& $exe @a
