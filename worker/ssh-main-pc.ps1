<#
.SYNOPSIS
The main PC's half of the SSH link to the RTX 4060 worker PC: makes a key for it, adds an "rtx4060" entry to
~/.ssh/config and tests the connection. The worker PC's half is enable-ssh.ps1.

.DESCRIPTION
1. On the main PC (an ordinary PowerShell window):
       .\ssh-main-pc.ps1
   makes ~/.ssh/id_ed25519_rtx4060 (no passphrase, so Claude Code can use it without a prompt) and prints the public
   key line.
2. On the RTX 4060 PC, from an administrator PowerShell, with that line:
       .\enable-ssh.ps1 -MainPc 192.168.8.121 -PublicKey 'ssh-ed25519 AAAA... moe-main-pc'
3. Back on the main PC, with the account name that enable-ssh.ps1 printed:
       .\ssh-main-pc.ps1 -User <name> -Test
   writes the config entry and runs one command there. After that, "ssh rtx4060 <command>" works.

The private key gives administrator access to the RTX 4060 PC from this account. It is readable only by you; never
copy it anywhere. To revoke it, run enable-ssh.ps1 -Remove on the RTX 4060 PC and delete both key files here.
#>
param(
    [string]$RtxPc = '192.168.8.145',
    [string]$User,              # the account on the RTX 4060 PC (enable-ssh.ps1 prints it)
    [string]$HostAlias = 'rtx4060',
    [switch]$Test
)
$ErrorActionPreference = 'Stop'
foreach ($exe in 'ssh.exe', 'ssh-keygen.exe') {
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) {
        throw "$exe is missing: add OpenSSH Client under Settings > System > Optional features"
    }
}
$sshDir = Join-Path $HOME '.ssh'
$key = Join-Path $sshDir "id_ed25519_$HostAlias"
$cfg = Join-Path $sshDir 'config'
$utf8 = New-Object System.Text.UTF8Encoding $false   # ssh rejects a config file that starts with a BOM
New-Item -ItemType Directory -Force $sshDir | Out-Null

# ---- 1. the key
if (-not (Test-Path $key)) {
    # An empty passphrase: Windows PowerShell 5.1 drops a '' argument, so it needs '""'; PowerShell 7.3+ passes ''.
    $empty = if ($PSVersionTable.PSVersion -ge [version]'7.3') { '' } else { '""' }
    & ssh-keygen.exe -q -t ed25519 -N $empty -C 'moe-main-pc' -f $key
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path "$key.pub")) { throw 'ssh-keygen failed' }
    Write-Host "Made $key"
}
$pub = (Get-Content "$key.pub" -Raw).Trim()

if (-not $User) {
    Write-Host ''
    Write-Host 'Public key (safe to copy; the private key stays here):'
    Write-Host "    $pub"
    Write-Host ''
    Write-Host 'On the RTX 4060 PC, from an administrator PowerShell in the worker folder:'
    Write-Host "    .\enable-ssh.ps1 -MainPc <this PC's IPv4> -PublicKey '$pub'"
    Write-Host 'Then here:'
    Write-Host '    .\ssh-main-pc.ps1 -User <the name it printed> -Test'
    return
}

# ---- 2. the config entry
$text = if (Test-Path $cfg) { [IO.File]::ReadAllText($cfg) } else { '' }
if ($text -match "(?m)^\s*Host\s+$([regex]::Escape($HostAlias))\s*$") {
    Write-Host "$cfg already has 'Host $HostAlias'; left as it is"
} else {
    $entry = @(
        "Host $HostAlias"
        "    HostName $RtxPc"
        "    User $User"
        "    IdentityFile ~/.ssh/id_ed25519_$HostAlias"
        '    IdentitiesOnly yes'
        '    ServerAliveInterval 30'
    ) -join "`r`n"
    $sep = if ($text -and -not $text.EndsWith("`n")) { "`r`n`r`n" } elseif ($text) { "`r`n" } else { '' }
    [IO.File]::WriteAllText($cfg, $text + $sep + $entry + "`r`n", $utf8)
    Write-Host "Added 'Host $HostAlias' ($User@$RtxPc) to $cfg"
}

# ---- 3. test: the first connection records the PC's host key (accept-new); a changed one is refused later
if ($Test) {
    & ssh.exe -o BatchMode=yes -o StrictHostKeyChecking=accept-new -o ConnectTimeout=10 $HostAlias `
        'hostname; whoami; nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader'
    if ($LASTEXITCODE -ne 0) {
        throw "ssh $HostAlias failed. Check that enable-ssh.ps1 finished on $RtxPc, that -User matches the name it printed, and that this PC's address is the -MainPc you gave it."
    }
    Write-Host ''
    Write-Host "Connected. Run commands there with: ssh $HostAlias <command>"
}
