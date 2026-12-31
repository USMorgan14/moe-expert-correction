<#
.SYNOPSIS
Starts xe-serve in WSL (Ubuntu) with Qwen4 EXL3 4.17-bit split over the B580 + B50. LLM Server runs this for its
"xe-serve" model entry; -Stop ends it.

.NOTES
Runs as WSL's root only to allow memory locking (ulimit -l), then drops to the distro's normal user for the server.
Windows reaches it on http://127.0.0.1:<Port> through WSL's localhost forwarding. Measured 30 Dec: 98.7 tokens/s
decode, about 1.45x llama.cpp with MTP on the same cards, at equal quality on six Roblox tasks.
#>
param([int]$Context = 32768, [int]$Port = 8080, [string]$Model = 'Qwen4-35B-A3B-exl3-4.17', [switch]$Stop)
$ErrorActionPreference = 'Stop'
$distro = 'Ubuntu'
if ($Stop) {
    # the bracket keeps pkill from matching the shell that runs it
    & wsl.exe -d $distro -u root -- pkill -f '[x]e-serve serve'
    exit 0
}
# Only one xe-serve at a time: a second one opening the GPUs breaks the running one ("device lost", 30 Dec).
$running = ((& wsl.exe -d $distro -u root -- pgrep -af '[x]e-serve serve') | Out-String).Trim()
if ($running) {
    $name = if ($running -match '--model \S*/([^/\s]+)') { $Matches[1] } else { 'unknown model' }
    Write-Host "xe-serve is already running in WSL ($name). Not starting a second one: stop the running one first (LLM Server's Stop, or this script with -Stop)."
    exit 2
}
$busy = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
if ($busy) {
    $pn = (Get-Process -Id $busy.OwningProcess -ErrorAction SilentlyContinue).Name
    Write-Host "Port $Port is already in use by $pn (process $($busy.OwningProcess)). Not starting xe-serve: stop that server or pick another port."
    exit 3
}
$user = ((& wsl.exe -d $distro -- id -un) | Out-String).Trim()
if (-not $user) { throw "WSL distro '$distro' did not answer" }
$sh = '/mnt/e/llama.cpp-killtests/xe-serve/run-xe-serve.sh'
& wsl.exe -d $distro -u root -- bash -c "ulimit -l unlimited && exec setpriv --reuid=$user --regid=$user --init-groups env HOME=/home/$user bash $sh $Context $Port $Model"
exit $LASTEXITCODE
