<#
.SYNOPSIS
Lets the main PC reach this PC (the RTX 4060 worker) over SSH with one key, so Claude Code on the main PC can run the
worker setup here. Run ssh-main-pc.ps1 on the main PC first: it makes the key and prints the line to pass here.

.DESCRIPTION
Run on this PC from an administrator PowerShell:
    .\enable-ssh.ps1 -MainPc 192.168.8.121 -PublicKey 'ssh-ed25519 AAAA... moe-main-pc'
or, with the .pub file copied over:
    .\enable-ssh.ps1 -MainPc 192.168.8.121 -PublicKeyFile .\id_ed25519_rtx4060.pub
Only ever copy the .pub file. The private key stays on the main PC.

What it does:
  - installs Windows' own OpenSSH Server if it is missing (a small download from Windows Update)
  - lets in only that one key: password logins are turned off
  - allows port 22 only from the main PC's address, and turns off Windows' built-in rule that allows it from anywhere
  - starts sshd and sets it to start with Windows; remote commands run in Windows PowerShell
  - backs up sshd_config once, to sshd_config.before-enable-ssh, and checks the new one with sshd -t

Every command run over SSH runs as the account that runs this script, with its administrator rights. Never forward
port 22 on the router.

To undo it:
    .\enable-ssh.ps1 -Remove
stops and disables sshd, deletes the firewall rule and this script's key. OpenSSH Server itself stays installed
(remove it under Settings > System > Optional features).
#>
param(
    [string]$MainPc,          # the main PC's IPv4 address
    [string]$PublicKey,       # the one-line public key that ssh-main-pc.ps1 printed
    [string]$PublicKeyFile,   # or the .pub file it made
    [switch]$Remove
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$tag = 'moe-main-pc'                  # comment on the key line this script writes, so -Remove finds it
$ruleName = 'moe-ssh-from-main-pc'
$sshDir = Join-Path $env:ProgramData 'ssh'
$config = Join-Path $sshDir 'sshd_config'
$backup = Join-Path $sshDir 'sshd_config.before-enable-ssh'
$keys = Join-Path $sshDir 'administrators_authorized_keys'   # sshd reads this one for members of Administrators
$sshd = Join-Path $env:WINDIR 'System32\OpenSSH\sshd.exe'
$blockStart = '# --- enable-ssh.ps1 (moe-expert-correction) ---'
$blockEnd = '# --- end enable-ssh.ps1 ---'
$utf8 = New-Object System.Text.UTF8Encoding $false

$me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this from an administrator PowerShell (right-click PowerShell > Run as administrator)'
}

function Get-KeyLines { if (Test-Path $keys) { @(Get-Content $keys) } else { @() } }

if ($Remove) {
    if (Get-Service sshd -ErrorAction SilentlyContinue) {
        Stop-Service sshd -ErrorAction SilentlyContinue
        Set-Service sshd -StartupType Disabled
        Write-Host 'sshd stopped and disabled'
    }
    Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
    Write-Host "Firewall rule $ruleName removed"
    if (Test-Path $keys) {
        $kept = Get-KeyLines | Where-Object { $_ -notmatch " $tag$" }
        [IO.File]::WriteAllText($keys, (($kept | ForEach-Object { "$_`r`n" }) -join ''), $utf8)
        Write-Host "Key '$tag' removed from $keys"
    }
    Write-Host 'Done. OpenSSH Server stays installed; remove it under Settings > System > Optional features.'
    return
}

# ---- check the arguments before changing anything
if ($MainPc -notmatch '^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$' -or ($Matches[1..4] | Where-Object { [int]$_ -gt 255 })) {
    throw '-MainPc must be the main PC''s IPv4 address, for example 192.168.8.121'
}
if ($PublicKeyFile) { $PublicKey = (Get-Content $PublicKeyFile -Raw) }
if (-not $PublicKey) { throw 'Give -PublicKey (the line ssh-main-pc.ps1 printed) or -PublicKeyFile' }
$PublicKey = $PublicKey.Trim()
if ($PublicKey -match 'PRIVATE KEY') { throw 'That is a private key. Copy only the .pub file; delete the private key from this PC.' }
if ($PublicKey -notmatch '^(ssh-ed25519|ecdsa-sha2-nistp256|ssh-rsa) ([A-Za-z0-9+/]+={0,2})(\s.*)?$') {
    throw 'That does not look like one OpenSSH public key line (it should start with ssh-ed25519 AAAA...)'
}
$keyLine = "$($Matches[1]) $($Matches[2]) $tag"

# ---- 1. OpenSSH Server
$cap = Get-WindowsCapability -Online -Name 'OpenSSH.Server*' | Select-Object -First 1
if (-not $cap) { throw 'This Windows has no OpenSSH Server capability (Windows 10 1809 or later is needed)' }
if ($cap.State -ne 'Installed') {
    Write-Host "Installing $($cap.Name) from Windows Update ..."
    Add-WindowsCapability -Online -Name $cap.Name | Out-Null
}
if (-not (Test-Path $config)) {
    # the first start writes the default sshd_config and the host keys
    Start-Service sshd
    Stop-Service sshd
}
Write-Host 'OpenSSH Server is installed'

# ---- 2. the main PC's key, readable only by Administrators and SYSTEM (sshd ignores the file otherwise)
$lines = @(Get-KeyLines | Where-Object { $_ -notmatch " $tag$" }) + $keyLine
[IO.File]::WriteAllText($keys, (($lines | ForEach-Object { "$_`r`n" }) -join ''), $utf8)
& icacls.exe $keys /inheritance:r /grant '*S-1-5-32-544:F' /grant '*S-1-5-18:F' | Out-Null
if ($LASTEXITCODE -ne 0) { throw "icacls could not set the permissions on $keys" }
Write-Host "Key added to $keys"

# ---- 3. keys only, no passwords. sshd takes the first value it reads, so the block goes at the top.
if (-not (Test-Path $backup)) { Copy-Item $config $backup }
$old = [IO.File]::ReadAllText($config)
$rest = [regex]::Replace($old, "(?s)$([regex]::Escape($blockStart)).*?$([regex]::Escape($blockEnd))\r?\n", '')
$block = ($blockStart, 'PubkeyAuthentication yes', 'PasswordAuthentication no', 'PermitEmptyPasswords no',
    $blockEnd, '') -join "`r`n"
[IO.File]::WriteAllText($config, $block + $rest, $utf8)
& $sshd -t
if ($LASTEXITCODE -ne 0) {
    [IO.File]::WriteAllText($config, $old, $utf8)
    throw 'sshd -t rejected the new sshd_config; the old one is back'
}
Write-Host 'sshd_config: key logins only'

# ---- 4. remote commands run in Windows PowerShell
New-Item -Path 'HKLM:\SOFTWARE\OpenSSH' -Force | Out-Null
New-ItemProperty -Path 'HKLM:\SOFTWARE\OpenSSH' -Name DefaultShell -PropertyType String -Force `
    -Value (Join-Path $env:WINDIR 'System32\WindowsPowerShell\v1.0\powershell.exe') | Out-Null

# ---- 5. firewall: port 22 from the main PC only
Get-NetFirewallRule -Name 'OpenSSH-Server-In-TCP' -ErrorAction SilentlyContinue | Disable-NetFirewallRule
Get-NetFirewallRule -Name $ruleName -ErrorAction SilentlyContinue | Remove-NetFirewallRule
New-NetFirewallRule -Name $ruleName -DisplayName 'SSH from the main PC (moe-expert-correction)' -Direction Inbound `
    -Protocol TCP -LocalPort 22 -RemoteAddress $MainPc -Action Allow -Profile Any | Out-Null
Write-Host "Firewall: port 22 open to $MainPc only"

# ---- 6. start it, now and with Windows
Set-Service sshd -StartupType Automatic
Restart-Service sshd
if ((Get-Service sshd).Status -ne 'Running') { throw 'sshd did not start; see Event Viewer > Applications and Services Logs > OpenSSH' }

$ips = Get-NetIPAddress -AddressFamily IPv4 |
    Where-Object { $_.IPAddress -notlike '127.*' -and $_.IPAddress -notlike '169.254.*' } | ForEach-Object IPAddress
Write-Host ''
Write-Host 'Done. On the main PC, run:'
Write-Host "    .\ssh-main-pc.ps1 -RtxPc $($ips | Select-Object -First 1) -User $env:USERNAME -Test"
Write-Host "(this PC's addresses: $($ips -join ', '); log in as: $env:USERNAME)"
