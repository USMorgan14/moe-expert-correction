<#
.SYNOPSIS
Downloads the Qwen3.5-35B-A3B GGUFs that the MoE tests need, with resume and SHA-256 checks.

.DESCRIPTION
Hugging Face's CDN sometimes serves one connection at a few MB/s while others get tens of MB/s,
so the remaining bytes are fetched as fixed-size ranges over several parallel connections.
Ranges land in a temporary folder (default %TEMP%\killtests-download), are appended in order
to <file>.part, and the file is renamed only after its SHA-256 matches the Hugging Face listing.
Rerunning resumes: finished ranges and the .part prefix are kept.

.EXAMPLE
.\download-models.ps1                       # both Qwen3.5-35B-A3B files
.\download-models.ps1 -Only IQ2_XXS         # one file (matches part of the name)
.\download-models.ps1 -Dest D:\models\qwen  # somewhere else
.\download-models.ps1 -Repo unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF -Files UD-IQ2_XXS.gguf,Q4_K_M.gguf
                                            # another repo: the files whose names end with these, sizes and
                                            # SHA-256 read from its Hugging Face listing; -Dest defaults to
                                            # D:\llm-models\<owner>\<repo name>
#>
param(
    [string]$Dest = '',
    [string]$Only = '',
    [string]$Repo = 'unsloth/Qwen3.5-35B-A3B-GGUF',
    [string[]]$Files = @(),
    [int]$Connections = 6,
    [int]$SegmentMB = 256,
    [string]$TempDir = (Join-Path $env:TEMP 'killtests-download')
)
$ErrorActionPreference = 'Continue'
if (-not $Dest) { $Dest = Join-Path 'D:\llm-models' ($Repo -replace '/', '\') }
$base = "https://huggingface.co/$Repo/resolve/main"
$Files = @($Files | ForEach-Object { $_ -split ',' } | Where-Object { $_ })   # powershell -File passes "a,b" as one string
if ($Files.Count -gt 0) {
    # Windows PowerShell returns a JSON array as one object: write-output enumerates it
    $list = @(Invoke-RestMethod -Uri "https://huggingface.co/api/models/$Repo/tree/main?recursive=true" -UseBasicParsing | Write-Output)
    $fileList = @(foreach ($suffix in $Files) {
        $e = @($list | Where-Object { $_.type -eq 'file' -and $_.path -like "*$suffix" -and $_.lfs })
        if ($e.Count -ne 1) { throw "$Repo has $($e.Count) files ending in '$suffix' (need exactly one)" }
        @{ Name = (Split-Path $e[0].path -Leaf); Remote = $e[0].path; Bytes = [int64]$e[0].lfs.size; Sha = $e[0].lfs.oid }
    })
} else {
    # Sizes and SHA-256 from https://huggingface.co/api/models/unsloth/Qwen3.5-35B-A3B-GGUF/tree/main, 28 Nov 2026.
    $fileList = @(
        @{ Name = 'Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf'; Bytes = 10656955008; Sha = '2a809de317cfd49ac9130b95619ee6ac039a855e467015b3e996eb61af84718b' },
        @{ Name = 'Qwen3.5-35B-A3B-Q4_K_M.gguf';     Bytes = 22016023168; Sha = '3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375' }
    )
}
if ($Only) { $fileList = @($fileList | Where-Object { $_.Name -like "*$Only*" }) }
if (-not $fileList) { throw "No file matches '$Only'" }

New-Item -ItemType Directory -Force $Dest | Out-Null
$curl = Join-Path $env:SystemRoot 'System32\curl.exe'
function Write-Log([string]$m) { Write-Output ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }

$failed = 0
foreach ($f in $fileList) {
    $path = Join-Path $Dest $f.Name
    $part = "$path.part"
    if ((Test-Path $path) -and (Get-Item $path).Length -eq $f.Bytes) {
        Write-Log "$($f.Name): already downloaded and verified"
        continue
    }
    $url = "$base/$(if ($f.Remote) { $f.Remote } else { $f.Name })"   # files in a repo subfolder (split quants) are saved flat
    $have = if (Test-Path $part) { (Get-Item $part).Length } else { 0 }
    $segDir = Join-Path $TempDir "$($f.Name).ranges"
    New-Item -ItemType Directory -Force $segDir | Out-Null

    # Fixed-size ranges from the end of the .part prefix to the end of the file.
    $segBytes = [int64]$SegmentMB * 1MB
    $segs = New-Object System.Collections.Generic.List[object]
    for ([int64]$a = $have; $a -lt $f.Bytes; $a += $segBytes) {
        $b = [math]::Min($a + $segBytes - 1, $f.Bytes - 1)
        $segs.Add([pscustomobject]@{ Index = $segs.Count; From = $a; To = $b; File = (Join-Path $segDir ('{0:D5}-{1}.bin' -f $segs.Count, $a)); Tries = 0 })
    }
    $pending = New-Object System.Collections.Generic.Queue[object]
    $doneBytes = [int64]0
    foreach ($s in $segs) {
        $want = $s.To - $s.From + 1
        if ((Test-Path $s.File) -and (Get-Item $s.File).Length -eq $want) { $doneBytes += $want } else { $pending.Enqueue($s) }
    }
    $remaining = $f.Bytes - $have
    Write-Log ("{0}: {1:N2} GB already in the .part file; fetching {2:N2} GB as {3} ranges over {4} connections" -f $f.Name, ($have / 1e9), (($remaining - $doneBytes) / 1e9), $pending.Count, $Connections)

    $t0 = Get-Date
    $lastLog = $t0
    $running = @{}
    $gaveUp = $false
    while (($pending.Count -gt 0 -or $running.Count -gt 0) -and -not $gaveUp) {
        while ($running.Count -lt $Connections -and $pending.Count -gt 0) {
            $s = $pending.Dequeue()
            $s.Tries++
            if ($s.Tries -gt 10) { Write-Log "range $($s.Index) failed 10 times; giving up"; $gaveUp = $true; break }
            Remove-Item -LiteralPath $s.File -ErrorAction SilentlyContinue
            # Drop a connection that falls under 4 MB/s for 20 s; the range is retried on a new one.
            $argList = @('-L', '-s', '-S', '--fail', '--connect-timeout', '30', '--speed-limit', '4000000', '--speed-time', '20',
                '-r', "$($s.From)-$($s.To)", '-o', ('"' + $s.File + '"'), $url)
            $p = Start-Process -FilePath $curl -ArgumentList $argList -PassThru -WindowStyle Hidden
            $null = $p.Handle  # keeps ExitCode readable after exit
            $running[$p.Id] = @{ P = $p; S = $s }
        }
        Start-Sleep -Milliseconds 500
        foreach ($id in @($running.Keys)) {
            $r = $running[$id]
            if (-not $r.P.HasExited) { continue }
            $want = $r.S.To - $r.S.From + 1
            $len = if (Test-Path $r.S.File) { (Get-Item $r.S.File).Length } else { 0 }
            if ($r.P.ExitCode -eq 0 -and $len -eq $want) { $doneBytes += $want }
            else { $pending.Enqueue($r.S) }
            $running.Remove($id)
        }
        if (((Get-Date) - $lastLog).TotalSeconds -ge 30) {
            $lastLog = Get-Date
            $sec = [math]::Max(((Get-Date) - $t0).TotalSeconds, 1)
            Write-Log ("  {0:N2} of {1:N2} GB fetched, {2:N0} MB/s average" -f ($doneBytes / 1e9), ($remaining / 1e9), ($doneBytes / 1e6 / $sec))
        }
    }
    if ($gaveUp) {
        foreach ($r in $running.Values) { Stop-Process -Id $r.P.Id -Force -ErrorAction SilentlyContinue }
        $failed++
        continue
    }
    $min = ((Get-Date) - $t0).TotalMinutes
    Write-Log ("{0}: ranges fetched in {1:N1} min ({2:N0} MB/s); appending to the .part file" -f $f.Name, $min, ($remaining / 1e6 / [math]::Max($min * 60, 1)))

    $out = [IO.File]::Open($part, [IO.FileMode]::Append, [IO.FileAccess]::Write, [IO.FileShare]::None)
    try {
        foreach ($s in $segs) {
            $in = [IO.File]::OpenRead($s.File)
            try { $in.CopyTo($out, 16MB) } finally { $in.Dispose() }
        }
    }
    finally { $out.Dispose() }
    foreach ($s in $segs) { Remove-Item -LiteralPath $s.File -ErrorAction SilentlyContinue }
    Remove-Item -LiteralPath $segDir -ErrorAction SilentlyContinue

    $size = (Get-Item $part).Length
    if ($size -ne $f.Bytes) {
        Write-Log ("{0}: FAILED, have {1} of {2} bytes" -f $f.Name, $size, $f.Bytes)
        $failed++
        continue
    }
    Write-Log "$($f.Name): checking SHA-256"
    $sha = (Get-FileHash -Algorithm SHA256 -LiteralPath $part).Hash.ToLowerInvariant()
    if ($sha -ne $f.Sha) {
        Write-Log "$($f.Name): SHA-256 MISMATCH ($sha); deleting the partial file"
        Remove-Item -LiteralPath $part -Force
        $failed++
        continue
    }
    Move-Item -LiteralPath $part -Destination $path -Force
    Write-Log "$($f.Name): verified, saved to $path"
}
exit $failed
