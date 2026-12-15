# Resolve-KtDevice: turns a -Device setting into the llama.cpp device id (Vulkan0, Vulkan1, ...) to pass to -dev.
#
# Windows can renumber the GPUs: with a monitor on the CPU's integrated graphics and the discrete card's monitor off,
# Vulkan0 became the UHD 630 and the server ran there at 1.7 tokens/s instead of 58 on the B580 (3 Dec). So devices are
# picked by what they are, not by position:
#   'auto'       the discrete GPU with the most memory (the default)
#   'B580'       the first device whose name contains this text (setup-kt.ps1 saves the full name)
#   'Vulkan1'    that device, unless it is an integrated GPU while a discrete one exists (old settings files saved ids)
function Get-KtDevices([string]$Bin) {
    # llama-bench's listing also prints ggml-vulkan's device lines, which flag integrated GPUs ("uma: 1"), on stderr;
    # under the callers' ErrorActionPreference = 'Stop', Windows PowerShell would treat those lines as an error
    $ErrorActionPreference = 'Continue'
    $exe = Join-Path $Bin 'llama-bench.exe'
    if (-not (Test-Path $exe)) { $exe = Join-Path $Bin 'llama-server.exe' }   # a build of llama-server only lists them too
    $text = (& $exe --list-devices 2>&1 | Out-String)
    $uma = @{}
    foreach ($m in [regex]::Matches($text, 'ggml_vulkan: (\d+) = .*?\| uma: (\d)')) { $uma["Vulkan$($m.Groups[1].Value)"] = $m.Groups[2].Value -eq '1' }
    $devs = foreach ($m in [regex]::Matches($text, '(?m)^\s*(Vulkan\d+):\s*(.+?)\s*\((\d+) MiB, (\d+) MiB free\)')) {
        $id = $m.Groups[1].Value; $nm = $m.Groups[2].Value
        $integ = if ($uma.ContainsKey($id)) { $uma[$id] } else { $nm -match 'UHD|Iris|Intel\(R\) (HD )?Graphics|Radeon\(TM\) Graphics|Vega \d|Radeon \d{3}M' }
        [pscustomobject]@{ id = $id; name = $nm; totalMiB = [int]$m.Groups[3].Value; freeMiB = [int]$m.Groups[4].Value; integrated = [bool]$integ }
    }
    return @($devs)
}

function Resolve-KtDevice([string]$Bin, [string]$Device = 'auto') {
    $devs = Get-KtDevices $Bin
    if (-not $devs) { throw 'No Vulkan GPU found (llama-bench --list-devices)' }
    $best = $devs | Where-Object { -not $_.integrated } | Sort-Object totalMiB -Descending | Select-Object -First 1
    if (-not $Device -or $Device -eq 'auto') {
        if (-not $best) { throw 'Only integrated GPUs found; this needs a discrete GPU with its own VRAM' }
        return $best.id
    }
    if ($Device -match '^Vulkan\d+$') {
        $d = $devs | Where-Object id -eq $Device
        if (-not $d) { throw "No device $Device (found: $(($devs | ForEach-Object { "$($_.id) $($_.name)" }) -join ', '))" }
        if ($d.integrated -and $best) {
            Write-Warning "$Device is now $($d.name), an integrated GPU (Windows renumbered the GPUs); using $($best.id), $($best.name)"
            return $best.id
        }
        return $d.id
    }
    $d = $devs | Where-Object { $_.name.IndexOf($Device, [StringComparison]::OrdinalIgnoreCase) -ge 0 } | Select-Object -First 1
    if (-not $d) { throw "No GPU named like '$Device' (found: $(($devs | ForEach-Object { $_.name }) -join ', '))" }
    return $d.id
}
