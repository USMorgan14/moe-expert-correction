<#
.SYNOPSIS
Sets up the corrected Qwen3.5-35B-A3B (or Qwen3-30B-A3B-2507 or Qwen4-35B-A3B, -Model) server on another Windows PC: checks, llama.cpp
source, build, models, the corrected 2-bit file, tuning for this machine, and the launcher's config.

.DESCRIPTION
Stages, run in order (-Stages picks some; a stage that already finished is skipped unless -Force):
  check      Windows x64, an AVX2 CPU and its core layout, RAM, disk space, Visual Studio Build Tools (C++),
             the Vulkan SDK, git, and Python 3 with numpy
  source     llama.cpp at the prototype's base commit (-LlamaRepo, a URL or a local clone), plus prototype\llama-kt.patch;
             Qwen4 needs a newer llama.cpp, so the qwen4 models get their own copy (7a7142b, prototype\llama-kt-qwen4.patch)
  build      llama-server, llama-bench, llama-imatrix and llama-quantize (build-llama.ps1), then lists the Vulkan GPUs
  models     the model's Unsloth GGUFs in -ModelDir (download-models.ps1; 32.7 GB for qwen35, 28.9 GB for a Qwen3-30B
             model, 47.1 GB for Qwen4: both parts of UD-IQ2_XXS and part 1 of UD-Q4_K_M; from Hugging Face, resumable)
  derive     the corrected 2-bit file: an importance matrix from Q4_K_M over local text, then for qwen35 Q2_K down
             projections, for Qwen3-30B Q4_K_M's attention and Q4_K for the IQ4_XS down projections; then merged same-input
             tensors (tools\gguf_splice.py, tools\gguf_fuse_gate_up.py); about 30 minutes. qwen4 uses Unsloth's file as it
             is; qwen4-hybrid takes Q4_K_M's non-expert weights (tools\gguf_hybrid.py, 5 minutes)
  tune       how many layers' experts must stay on the CPU at -Context without spilling out of VRAM, then r = 2 or 3
  configure  writes kt-config.json beside run-kt-server.ps1, so the launcher runs with this machine's settings
  bionic     optional (-Bionic): adds the model to LM Studio Bionic's external-api-models.json
The results go to <InstallDir>\setup-state.json. Tested on one PC only (Arc B580, i7-10700K, Windows 11).

.EXAMPLE
.\setup-kt.ps1                                   # everything, into .\kt-install
.\setup-kt.ps1 -ModelDir D:\models\qwen35        # keep the 33 GB of models elsewhere (or reuse ones already there)
.\setup-kt.ps1 -Stages check                     # only see whether this PC qualifies
.\setup-kt.ps1 -Model qwen3-instruct              # Qwen3-30B-A3B-Instruct-2507 instead (source and build are shared)
.\setup-kt.ps1 -Model qwen4-hybrid                # Qwen4-35B-A3B with Q4_K_M's non-expert weights (-Model qwen4: Unsloth's file, ~8% faster)
.\setup-kt.ps1 -Stages tune,configure -Force     # re-tune, e.g. after a GPU or driver change
.\setup-kt.ps1 -Stages bionic -Bionic -AcceptBionicExternalModelTerms
#>
param(
    [string]$InstallDir = '',
    [string]$ModelDir = '',
    [ValidateSet('qwen35', 'qwen3-instruct', 'qwen3-thinking', 'qwen4', 'qwen4-hybrid')][string]$Model = 'qwen35',
    [string]$LlamaRepo = 'https://github.com/ggml-org/llama.cpp',
    [string]$LlamaCommit = '',   # default: the commit the model's patch was made against (33aeb17, or 7a7142b for qwen4)
    [string]$Stages = 'check,source,build,models,derive,tune,configure',
    [int]$Context = 32768,
    [switch]$Bionic,
    [switch]$AcceptBionicExternalModelTerms,
    [switch]$KeepTemp,
    [switch]$Force
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
. (Join-Path $here 'kt-device.ps1')   # Resolve-KtDevice: GPUs by name, since Windows can renumber them
if (-not $InstallDir) { $InstallDir = Join-Path $here 'kt-install' }
New-Item -ItemType Directory -Force $InstallDir | Out-Null
$InstallDir = (Resolve-Path $InstallDir).Path
if (-not $ModelDir) { $ModelDir = Join-Path $InstallDir 'models' }
New-Item -ItemType Directory -Force $ModelDir | Out-Null
$ModelDir = (Resolve-Path $ModelDir).Path
$Work = Join-Path $InstallDir 'work'
# Per-model facts. Sizes are bytes from Hugging Face's listings; GB figures are measured on the derived files.
#   expertGB: one layer's routed experts in the derived file; kvKB: f16 context cache per token (full-attention layers)
#   q4ExpertGB / q4OtherGB: the same for Q4_K_M; gpuMs: the 2-bit tier's GPU time per token on the B580
$Profiles = @{
    'qwen35' = @{ Title = 'Qwen3.5-35B-A3B'; Repo = 'unsloth/Qwen3.5-35B-A3B-GGUF'; Arch = 'qwen35moe'
        Coarse = 'Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf'; CoarseBytes = 10656955008
        Q4 = 'Qwen3.5-35B-A3B-Q4_K_M.gguf'; Q4Bytes = 22016023168
        Out = 'Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs-merged.gguf'; OutGB = 10.74
        Layers = 40; ExpertGB = 0.2265; KvKB = 20; Q4ExpertGB = 0.4865; Q4OtherGB = 2.5; MBPerExpert = 1.9; GpuMs = 13
        Recipe = 'q2k-downs'; Think = 'both' }
    'qwen3-instruct' = @{ Title = 'Qwen3-30B-A3B-Instruct-2507'; Repo = 'unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF'; Arch = 'qwen3moe'
        Coarse = 'Qwen3-30B-A3B-Instruct-2507-UD-IQ2_XXS.gguf'; CoarseBytes = 10341814688
        Q4 = 'Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf'; Q4Bytes = 18556686752
        Out = 'Qwen3-30B-A3B-Instruct-2507-kt.gguf'; OutGB = 10.41
        Layers = 48; ExpertGB = 0.19; KvKB = 96; Q4ExpertGB = 0.366; Q4OtherGB = 1.0; MBPerExpert = 2.9; GpuMs = 12.5
        Recipe = 'q4-attn'; DownsQ4KM = '28'; DownsPure = '1|2|3|41|42|43|45|46|47'; Think = 'never' }
    'qwen3-thinking' = @{ Title = 'Qwen3-30B-A3B-Thinking-2507'; Repo = 'unsloth/Qwen3-30B-A3B-Thinking-2507-GGUF'; Arch = 'qwen3moe'
        Coarse = 'Qwen3-30B-A3B-Thinking-2507-UD-IQ2_XXS.gguf'; CoarseBytes = 10341814688
        Q4 = 'Qwen3-30B-A3B-Thinking-2507-Q4_K_M.gguf'; Q4Bytes = 18556686752
        Out = 'Qwen3-30B-A3B-Thinking-2507-kt.gguf'; OutGB = 10.41
        Layers = 48; ExpertGB = 0.19; KvKB = 96; Q4ExpertGB = 0.366; Q4OtherGB = 1.0; MBPerExpert = 2.9; GpuMs = 12.5
        Recipe = 'q4-attn'; DownsQ4KM = '28'; DownsPure = '1|2|3|41|42|44|45|46|47'; Think = 'always' }
}
# Qwen4-35B-A3B (qwen4exp) needs llama.cpp 7a7142b. Its GGUFs come in two parts: part 2 of both is the same 11.5 GB per-layer
# embedding, which stays in RAM (-ot per_layer_token_embd=CPU, mmap); the corrections read Q4_K_M's part 1 only. KvKB is
# for the q8_0 cache it runs with (10 attention layers). Measured 4 Dec on the B580 at 32K, r = 3: qwen4 at 1 CPU layer
# 48.8-51.0 tokens/s, KL 0.078 (4 layers: 43.6, KL 0.082); qwen4-hybrid at 4 CPU layers 39.8-41.2 (8 layers: 34-36.5,
# KL 0.071) (LAB-NOTES, "Qwen4-35B-A3B" and "Qwen4: CPU layers, prediction, per-layer r and the GPU").
$q4Common = @{ Title = 'Qwen4-35B-A3B'; Repo = 'unsloth/Qwen4-35B-A3B-GGUF'; Arch = 'qwen4exp'; Llama = 'qwen4'
    Coarse = 'Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf'; CoarseBytes = 11876524128
    Embed = 'Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf'; EmbedBytes = 11520258240
    Q4 = 'Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf'; Q4Bytes = 23664328800
    DownloadFiles = @('UD-IQ2_XXS-00001-of-00002.gguf', 'UD-IQ2_XXS-00002-of-00002.gguf', 'UD-Q4_K_M-00001-of-00002.gguf')
    Layers = 40; ExpertGB = 0.24; KvKB = 11; Q4ExpertGB = 0.505; Q4OtherGB = 2.95; MBPerExpert = 1.97; GpuMs = 16
    OffGpuGB = 1.05   # in part 1 but never on the GPU: the CPU-side token embedding and the MTP block's experts
    Think = 'both'; CacheType = 'q8_0'; TensorOverride = 'per_layer_token_embd=CPU'; LoadMode = 'mmap'; NoExact = $true
    # run-kt-server.ps1 -Mtp loads the MTP block too: about 0.75 GB more VRAM, so configure adds CpuMoeMtp (4 Dec on the B580,
    # measured: plain 1 CPU layer, 4 with MTP; hybrid 4, 8 with MTP). Past ~11.25 GB of the B580's VRAM decode halves.
    CanMtp = $true; MtpGB = 0.75 }
$Profiles['qwen4'] = $q4Common.Clone()
$Profiles['qwen4'].Out = $q4Common.Coarse; $Profiles['qwen4'].OutGB = 11.88; $Profiles['qwen4'].Recipe = 'none'
$Profiles['qwen4-hybrid'] = $q4Common.Clone()
$Profiles['qwen4-hybrid'].Out = 'hybrid\Qwen4-35B-A3B-KT-hybrid-00001-of-00002.gguf'; $Profiles['qwen4-hybrid'].OutGB = 12.73
$Profiles['qwen4-hybrid'].Recipe = 'hybrid'; $Profiles['qwen4-hybrid'].Title = 'Qwen4-35B-A3B hybrid'
if (-not $Profiles.ContainsKey($Model)) { throw "Unknown -Model '$Model' (want $($Profiles.Keys -join ', '))" }
$P = $Profiles[$Model]
# the llama.cpp each model needs: the prototype's base, or the newer one Qwen4 needs, in its own folder
$Llamas = @{
    'base' = @{ Commit = '33aeb17f85869279e3821f746bc645357139bc2c'; Patch = 'prototype\llama-kt.patch'; Dir = 'llama.cpp' }
    'qwen4' = @{ Commit = '7a7142b20f012d06e9a351e3ab0bc9b6553b9475'; Patch = 'prototype\llama-kt-qwen4.patch'; Dir = 'llama.cpp-qwen4' }
}
$L = $Llamas[$(if ($P.Llama) { $P.Llama } else { 'base' })]
if (-not $LlamaCommit) { $LlamaCommit = $L.Commit }
$Src = Join-Path $InstallDir $L.Dir
$Build = Join-Path $Src 'build-vulkan'
$Bin = Join-Path $Build 'bin'
$Coarse = Join-Path $ModelDir $P.Coarse
$Q4 = Join-Path $ModelDir $P.Q4
$Merged = Join-Path $ModelDir $P.Out
$Embed = if ($P.Embed) { Join-Path $ModelDir $P.Embed } else { $null }
$GpuGB = $P.OutGB - $(if ($P.OffGpuGB) { $P.OffGpuGB } else { 0 })   # what the GPU must hold before any experts move to the CPU
$statePath = Join-Path $InstallDir 'setup-state.json'
$state = if (Test-Path $statePath) { Get-Content $statePath -Raw | ConvertFrom-Json } else { [pscustomobject]@{ done = @() } }
# models, derive, tune and configure are done once per model: their names in the state carry the model ('derive:qwen3-instruct');
# qwen35's keep the bare names that earlier versions wrote
$perModel = 'models', 'derive', 'tune', 'configure'
# source and build are shared by the models on the same llama.cpp: 'source' for the base, 'source:qwen4' for Qwen4's
function Get-StageKey([string]$s) {
    if ($perModel -contains $s -and $Model -ne 'qwen35') { "${s}:$Model" }
    elseif (($s -eq 'source' -or $s -eq 'build') -and $P.Llama) { "${s}:$($P.Llama)" }
    else { $s }
}

function Write-Step([string]$m) { Write-Host ("{0:HH:mm:ss} {1}" -f (Get-Date), $m) }
function Save-State { $state | ConvertTo-Json -Depth 6 | Set-Content -Path $statePath -Encoding UTF8 }
function Set-StateValue([string]$name, $value) {
    if ($state.PSObject.Properties[$name]) { $state.$name = $value } else { $state | Add-Member -NotePropertyName $name -NotePropertyValue $value }
    Save-State
}
function Complete-Stage([string]$s) { $k = Get-StageKey $s; Set-StateValue 'done' (@($state.done | Where-Object { $_ -ne $k }) + $k) }
function Test-StageDone([string]$s) { (-not $Force) -and (@($state.done) -contains (Get-StageKey $s)) }
# Native programs write progress to stderr, which Windows PowerShell turns into errors: run them with redirected output
function Invoke-Logged([string]$exe, [string[]]$argList, [string]$log) {
    $p = Start-Process -FilePath $exe -ArgumentList $argList -NoNewWindow -PassThru -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    $null = $p.Handle   # Windows PowerShell reports no exit code unless the handle is read while the process runs
    $p.WaitForExit()
    return $p.ExitCode
}
$script:python = $null
# the first installed Python 3 that has numpy (the py launcher's versions newest first, then python on PATH)
function Get-Python {
    if ($script:python) { return $script:python }
    $cands = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        $list = (& cmd /c 'py --list 2>nul') -join "`n"
        foreach ($m in [regex]::Matches($list, '-V:(3\.\d+)')) { $cands += , @('py', "-$($m.Groups[1].Value)") }
        $cands += , @('py', '-3')
    }
    if (Get-Command python -ErrorAction SilentlyContinue) { $cands += , @('python') }
    foreach ($c in $cands) {
        $exe = (Get-Command $c[0]).Source
        $pyArgs = @($c | Select-Object -Skip 1)
        $out = & cmd /c ("`"$exe`" " + ($pyArgs -join ' ') + ' -c "import sys, numpy; print(sys.version.split()[0], numpy.__version__)" 2>nul')
        if ($LASTEXITCODE -eq 0 -and $out) { $script:python = @{ Exe = $exe; Args = $pyArgs; Version = "$out" }; return $script:python }
    }
    return $null
}

Add-Type -TypeDefinition @'
using System; using System.Collections.Generic; using System.Runtime.InteropServices;
public static class KtCpu {
    [DllImport("kernel32.dll", SetLastError = true)] static extern bool GetLogicalProcessorInformationEx(int rel, IntPtr buf, ref uint len);
    [DllImport("kernel32.dll")] public static extern bool IsProcessorFeaturePresent(uint feature);
    public class Core { public int Eff; public List<int> Lps = new List<int>(); }
    // physical cores of processor group 0 (RelationProcessorCore), with their efficiency class and logical processors
    public static List<Core> Cores() {
        var list = new List<Core>();
        uint len = 0;
        GetLogicalProcessorInformationEx(0, IntPtr.Zero, ref len);
        if (len == 0) return list;
        IntPtr buf = Marshal.AllocHGlobal((int) len);
        try {
            if (!GetLogicalProcessorInformationEx(0, buf, ref len)) return list;
            for (int off = 0; off < len; ) {
                IntPtr p = IntPtr.Add(buf, off);
                int rel = Marshal.ReadInt32(p), size = Marshal.ReadInt32(p, 4);
                if (rel == 0 && Marshal.ReadInt16(p, 30) >= 1 && Marshal.ReadInt16(p, 40) == 0) {
                    var c = new Core { Eff = Marshal.ReadByte(p, 9) };
                    long mask = Marshal.ReadInt64(p, 32);
                    for (int b = 0; b < 64; b++) if (((mask >> b) & 1) != 0) c.Lps.Add(b);
                    if (c.Lps.Count > 0) list.Add(c);
                }
                off += size;
            }
        } finally { Marshal.FreeHGlobal(buf); }
        return list;
    }
}
'@

# ---------------------------------------------------------------- scan
# Read-only: what this PC has, and which of three setups suits it, before anything is installed or built.
function Get-DisplayAdapters {
    # VRAM from the display drivers' registry entries (64-bit qwMemorySize; Win32_VideoController caps at 4 GB)
    $class = 'HKLM:\SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}'
    $list = foreach ($k in Get-ChildItem $class -ErrorAction SilentlyContinue | Where-Object { $_.PSChildName -match '^\d{4}$' }) {
        $p = Get-ItemProperty $k.PSPath -ErrorAction SilentlyContinue
        if (-not $p.DriverDesc) { continue }
        $mem = $p.'HardwareInformation.qwMemorySize'
        if ($mem -is [byte[]]) { $mem = [BitConverter]::ToUInt64($mem, 0) }
        $gb = if ($mem) { [math]::Round([double]$mem / 1GB, 1) } else { 0 }
        $integ = ($gb -lt 2) -or ($p.DriverDesc -match 'UHD|Iris|Intel\(R\) (HD )?Graphics$|Radeon\(TM\) Graphics|Vega \d|Radeon \d{3}M')
        [pscustomobject]@{ name = $p.DriverDesc; vramGB = $gb; integrated = [bool]$integ; vendor = $(if ($p.ProviderName) { $p.ProviderName } else { '' }) }
    }
    return @($list | Sort-Object name -Unique)
}
function Invoke-Scan {
    Write-Step 'scan: this PC (read-only)'
    $cores = [KtCpu]::Cores()
    $top = ($cores | Measure-Object Eff -Maximum).Maximum
    $fast = @($cores | Where-Object { $_.Eff -eq $top }).Count
    $avx2 = [KtCpu]::IsProcessorFeaturePresent(40)
    $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
    $ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
    $dimms = @(Get-CimInstance Win32_PhysicalMemory)
    $mts = ($dimms | Measure-Object ConfiguredClockSpeed -Maximum).Maximum
    $ddr = switch (($dimms | Select-Object -First 1).SMBIOSMemoryType) { 26 { 'DDR4' } 34 { 'DDR5' } default { 'DDR' } }
    # desktop boards run two channels with 2 or 4 DIMMs; DDR5 DIMMs have two 32-bit subchannels, same total width
    $channels = [math]::Max(1, [math]::Min(2, $dimms.Count))
    $bwGB = [math]::Round($mts * 8 * $channels / 1000 * 0.85, 0)   # about 85% of the rated peak is reachable
    $gpus = Get-DisplayAdapters
    $dgpu = $gpus | Where-Object { -not $_.integrated } | Sort-Object vramGB -Descending | Select-Object -First 1
    $tools = [ordered]@{
        'Visual Studio C++ tools' = [bool](Test-Path (Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'))
        'Vulkan SDK' = [bool](Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue)
        'git' = [bool](Get-Command git -ErrorAction SilentlyContinue)
        'Python 3 with numpy' = [bool](Get-Python)
    }
    Write-Host ("  CPU:  {0}; {1} fast cores; AVX2 {2}" -f $cpu, $fast, $(if ($avx2) { 'yes' } else { 'no' }))
    Write-Host ("  RAM:  {0} GB {1}-{2}, {3} module(s); about {4} GB/s usable (estimate)" -f $ramGB, $ddr, $mts, $dimms.Count, $bwGB)
    foreach ($g in $gpus) { Write-Host ("  GPU:  {0}, {1} GB{2}" -f $g.name, $g.vramGB, $(if ($g.integrated) { ' (integrated)' } else { '' })) }
    foreach ($t in $tools.Keys) { Write-Host ("  {0}: {1}" -f $t, $(if ($tools[$t]) { 'yes' } else { 'missing' })) }

    # the corrected file, its experts per layer and 32K of context cache (from the -Model profile); about 1.6 GB of buffers
    # and what Windows keeps for the desktop when it runs on the same GPU
    $vram = if ($dgpu) { $dgpu.vramGB } else { 0 }
    $usable = $vram - 1.6
    $kv32 = 32768 * $P.KvKB / 1MB
    $cpuLayers = [int][math]::Min($P.Layers, [math]::Max(0, [math]::Ceiling(($GpuGB + $kv32 - $usable) / $P.ExpertGB)))
    # r: the CPU reads MBPerExpert per corrected expert, on each GPU layer, while the GPU spends GpuMs per token;
    # scaled to the bandwidth that gave r = 3 on the tested PC (qwen35: 38 GB/s)
    $need = 38 * ($P.MBPerExpert * ($P.Layers - 4) / $P.GpuMs) / (1.9 * 36 / 13)
    $r = if ($bwGB -ge 1.85 * $need) { 4 } elseif ($bwGB -ge $need) { 3 } elseif ($bwGB -ge 0.66 * $need) { 2 } else { 1 }
    $full = $avx2 -and $dgpu -and $vram -ge 6 -and $ramGB -ge 30 -and $fast -ge 4
    Write-Host ''
    Write-Host 'Recommendation:'
    if ($full) {
        Write-Host '  1. Full corrected setup (setup-kt.ps1): this PC qualifies.' -ForegroundColor Green
        Write-Host ("     {0}: expect about {1} of {2} layers' experts on the CPU at 32K context (uncorrected), and r = {3}" -f $P.Title, $cpuLayers, $P.Layers, $r)
        if ($cpuLayers -gt 12) { Write-Host '     That many CPU layers leaves much of the model at 2 bits: the gain over plain 2-bit shrinks.' }
        $missing = @($tools.Keys | Where-Object { -not $tools[$_] })
        if ($missing) { Write-Host ('     Install first: ' + ($missing -join ', ')) }
        Write-Host '     The tune stage measures the real numbers.'
    } else {
        $why = @()
        if (-not $avx2) { $why += 'no AVX2' }
        if (-not $dgpu) { $why += 'no discrete GPU' } elseif ($vram -lt 6) { $why += "only $vram GB of VRAM" }
        if ($ramGB -lt 30) { $why += "$ramGB GB of RAM (the 4-bit experts need about 18 GB)" }
        if ($fast -lt 4) { $why += 'fewer than 4 fast cores' }
        Write-Host ('  Full corrected setup: not recommended (' + ($why -join '; ') + ').') -ForegroundColor Yellow
        if ($dgpu -and $vram -ge 6) {
            Write-Host "  2. The 2-bit file on stock llama.cpp or LM Studio: $($P.Out) (or Unsloth's"
            Write-Host ("     UD-IQ2_XXS), with about {0} layers' experts on the CPU (--n-cpu-moe {0}). No corrections, so about 3x the KL of r = 3." -f $cpuLayers)
        }
        if ($ramGB -ge 24) {
            $q4cpu = [int][math]::Min($P.Layers, [math]::Max(0, [math]::Ceiling($P.Layers - ($usable - $kv32 - $P.Q4OtherGB) / $P.Q4ExpertGB)))
            Write-Host ("  3. Stock Q4_K_M with --n-cpu-moe {0}: full 4-bit quality, slower." -f $q4cpu)
        }
        if (-not $dgpu -or $vram -lt 6) { Write-Host '  Without a discrete GPU, a smaller model (a 4-bit 8-14B dense model, or Qwen3.5-35B-A3B on the CPU) is the practical choice.' }
    }
    Set-StateValue 'scan' ([pscustomobject]@{ cpu = $cpu; fastCores = $fast; avx2 = $avx2; ramGB = $ramGB; ramBandwidthGBs = $bwGB
                                              gpu = $(if ($dgpu) { $dgpu.name } else { '' }); vramGB = $vram; fullSetup = [bool]$full; model = $Model; cpuLayers = $cpuLayers; r = $r })
}

# ---------------------------------------------------------------- check
function Invoke-Check {
    Write-Step 'check: this PC'
    $issues = New-Object System.Collections.Generic.List[string]
    $notes = New-Object System.Collections.Generic.List[string]
    if (-not [Environment]::Is64BitOperatingSystem) { $issues.Add('64-bit Windows is required') }
    if (-not [KtCpu]::IsProcessorFeaturePresent(40)) { $issues.Add('the CPU lacks AVX2 (needed by the CPU worker and the build)') }
    $cores = [KtCpu]::Cores()
    $top = ($cores | Measure-Object Eff -Maximum).Maximum
    $fast = @($cores | Where-Object { $_.Eff -eq $top })
    $smt = @($cores | Where-Object { $_.Lps.Count -ge 2 })
    $mask = [uint64]0
    foreach ($c in $smt) { $mask = $mask -bor ([uint64]1 -shl $c.Lps[1]) }
    $threads = [math]::Max(2, [math]::Min(12, $fast.Count - 1))
    $cpu = (Get-CimInstance Win32_Processor | Select-Object -First 1).Name.Trim()
    $notes.Add(("CPU: {0}; {1} cores ({2} of the fastest class), {3} logical processors" -f $cpu, $cores.Count, $fast.Count, (($cores | ForEach-Object { $_.Lps.Count }) | Measure-Object -Sum).Sum))
    if ($fast.Count -lt 4) { $issues.Add('at least 4 fast cores are needed for the CPU corrections') }
    $ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
    $notes.Add("RAM: $ramGB GB")
    if ($ramGB -lt 24) { $issues.Add("RAM is $ramGB GB: the 4-bit experts alone take about 18 GB") }
    elseif ($ramGB -lt 31) { $notes.Add('under 32 GB of RAM: corrections may not fit; tune falls back to the 2-bit tier alone') }
    if ($P.Embed -and $ramGB -lt 48) {
        $notes.Add("Qwen4 with corrections fills about 24-26 GB of RAM (its 11.5 GB embedding plus the 4-bit experts): with $ramGB GB, close other programs while it runs")
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = if (Test-Path $vswhere) { & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath } else { $null }
    if (-not $vs) { $issues.Add('Visual Studio 2022 Build Tools with "Desktop development with C++" are not installed') }
    $sdk = Get-ChildItem 'C:\VulkanSDK' -Directory -ErrorAction SilentlyContinue | Where-Object { Test-Path (Join-Path $_.FullName 'Bin\glslc.exe') }
    if (-not $sdk) { $issues.Add('the Vulkan SDK (C:\VulkanSDK, with glslc) is not installed: https://vulkan.lunarg.com') }
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { $issues.Add('git is not installed') }
    $py = Get-Python
    if (-not $py) { $issues.Add('no Python 3 with numpy (install Python 3, then: py -3 -m pip install numpy)') }
    else { $notes.Add("Python and numpy: $($py.Version) ($($py.Exe) $($py.Args -join ' '))") }
    $gpus = Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name }
    $notes.Add('Display adapters: ' + ($gpus -join '; ') + ' (VRAM is read after the build)')
    $needModels = 0
    if (-not (Test-Path $Coarse)) { $needModels += $P.CoarseBytes / 1GB }
    if (-not (Test-Path $Q4)) { $needModels += $P.Q4Bytes / 1GB }
    if ($Embed -and -not (Test-Path $Embed)) { $needModels += $P.EmbedBytes / 1GB }
    # Qwen3-30B: a 17 GB requant plus two 10 GB steps; qwen35: a 17 GB requant; Qwen4 needs none
    $tempGB = switch ($P.Recipe) { 'q4-attn' { 37.0 } 'q2k-downs' { 17.0 } default { 0.0 } }
    $outGB = if ($P.Recipe -eq 'none' -or (Test-Path $Merged)) { 0 } else { $P.OutGB }
    $needGB = $needModels + $outGB + $tempGB   # the corrected file, plus temporary files during derive
    $free = [math]::Round((Get-PSDrive ($ModelDir.Substring(0, 1))).Free / 1GB, 1)
    $notes.Add("Free on the model drive: $free GB; needed about $([math]::Round($needGB, 1)) GB ($tempGB GB of it only during derive)")
    if ($free -lt $needGB) { $issues.Add("not enough space on the model drive ($free GB free, about $([math]::Round($needGB, 1)) GB needed)") }
    $notes | ForEach-Object { Write-Host "  $_" }
    Set-StateValue 'cpu' ([pscustomobject]@{ name = $cpu; cores = $cores.Count; fastCores = $fast.Count; ktThreads = $threads
                                             cpuMask = $(if ($mask) { '0x{0:X}' -f $mask } else { '' }); ramGB = $ramGB })
    if ($issues.Count) {
        $issues | ForEach-Object { Write-Host "  MISSING: $_" -ForegroundColor Yellow }
        throw "check: $($issues.Count) problem(s) to fix first"
    }
    Write-Step ("check: OK; CPU worker threads {0}, llama.cpp CPU mask {1}" -f $threads, $(if ($mask) { '0x{0:X}' -f $mask } else { 'none (no SMT)' }))
}

# ---------------------------------------------------------------- source
function Invoke-Source {
    $patch = Join-Path $here $L.Patch
    if (-not (Test-Path $patch)) { throw "Not found: $patch" }
    if (Test-Path (Join-Path $Src '.git')) {
        $head = (& git -C $Src rev-parse HEAD).Trim()
        & git -C $Src apply --reverse --check $patch 2>$null
        if ($head -eq $LlamaCommit -and $LASTEXITCODE -eq 0) { Write-Step 'source: already at the base commit with the patch applied'; return }
        throw "source: $Src exists but is not the patched base commit; move it away or pick another -InstallDir"
    }
    Write-Step "source: llama.cpp $($LlamaCommit.Substring(0, 9)) from $LlamaRepo"
    & git init -q $Src
    & git -C $Src remote add origin $LlamaRepo
    $code = Invoke-Logged 'git' @('-C', "`"$Src`"", 'fetch', '--depth', '1', 'origin', $LlamaCommit) (Join-Path $InstallDir 'git-fetch')
    if ($code -ne 0) { throw "source: git fetch failed (see $InstallDir\git-fetch.err)" }
    & git -C $Src -c advice.detachedHead=false checkout -q FETCH_HEAD
    & git -C $Src -c core.safecrlf=false apply --whitespace=nowarn $patch
    if ($LASTEXITCODE -ne 0) { throw 'source: the patch did not apply' }
    Write-Step 'source: patched'
}

# ---------------------------------------------------------------- build
function Get-VulkanDevices {
    $log = Join-Path $InstallDir 'list-devices'
    # llama-bench also prints ggml-vulkan's device lines, which flag integrated GPUs (llama-server's listing does not)
    Invoke-Logged (Join-Path $Bin 'llama-bench.exe') @('--list-devices') $log | Out-Null
    $text = (Get-Content "$log.out", "$log.err" -ErrorAction SilentlyContinue) -join "`n"
    # "ggml_vulkan: 1 = Intel(R) UHD Graphics 630 (...) | uma: 1 |": integrated GPUs report shared system RAM as memory
    $uma = @{}
    foreach ($m in [regex]::Matches($text, 'ggml_vulkan: (\d+) = .*?\| uma: (\d)')) { $uma["Vulkan$($m.Groups[1].Value)"] = $m.Groups[2].Value -eq '1' }
    $devs = foreach ($m in [regex]::Matches($text, '(?m)^\s*(Vulkan\d+):\s*(.+?)\s*\((\d+) MiB, (\d+) MiB free\)')) {
        $id = $m.Groups[1].Value; $nm = $m.Groups[2].Value
        # without the flag, fall back on the names integrated GPUs use
        $integ = if ($uma.ContainsKey($id)) { $uma[$id] } else { $nm -match 'UHD|Iris|Intel\(R\) (HD )?Graphics|Radeon\(TM\) Graphics|Vega \d|Radeon \d{3}M' }
        [pscustomobject]@{ id = $id; name = $nm; totalMiB = [int]$m.Groups[3].Value; freeMiB = [int]$m.Groups[4].Value; integrated = [bool]$integ }
    }
    return @($devs)
}
function Invoke-Build {
    Write-Step 'build: llama.cpp with the Vulkan backend (10-20 minutes the first time)'
    $log = Join-Path $InstallDir 'build'
    $code = Invoke-Logged 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$here\build-llama.ps1`"", '-Src', "`"$Src`"", '-Build', "`"$Build`"",
                                         '-Targets', '"llama-server llama-bench llama-imatrix llama-quantize"') $log
    if (-not (Test-Path (Join-Path $Bin 'llama-server.exe'))) { throw "build: failed (exit $code; see $log.out and $log.err)" }
    $devs = Get-VulkanDevices
    if (-not $devs) { throw 'build: no Vulkan GPU found (llama-server --list-devices)' }
    $devs | ForEach-Object { Write-Host ("  {0}: {1}, {2} MiB, {3} MiB free{4}" -f $_.id, $_.name, $_.totalMiB, $_.freeMiB, $(if ($_.integrated) { ' (integrated, not used)' } else { '' })) }
    $dev = $devs | Where-Object { -not $_.integrated } | Sort-Object totalMiB -Descending | Select-Object -First 1
    if (-not $dev) { throw 'build: only integrated GPUs found; this setup needs a discrete GPU with its own VRAM' }
    if ($dev.totalMiB -lt 7500) { Write-Warning "$($dev.name) has $($dev.totalMiB) MiB: many layers will stay on the CPU" }
    Set-StateValue 'gpu' $dev
    Write-Step "build: done; using $($dev.id), $($dev.name)"
}

# ---------------------------------------------------------------- models
function Invoke-Models {
    $want = @(@($Coarse, $P.CoarseBytes), @($Q4, $P.Q4Bytes))
    if ($Embed) { $want += , @($Embed, $P.EmbedBytes) }
    $have = @($want | Where-Object { (Test-Path $_[0]) -and (Get-Item $_[0]).Length -eq $_[1] })
    if ($have.Count -eq $want.Count) { Write-Step "models: the GGUFs are already in $ModelDir"; return }
    $total = ($want | ForEach-Object { $_[1] } | Measure-Object -Sum).Sum
    Write-Step ("models: downloading into {0} (about {1:N1} GB from huggingface.co/{2}; rerun to resume)" -f $ModelDir, ($total / 1e9), $P.Repo)
    if ($Model -eq 'qwen35') { & (Join-Path $here 'download-models.ps1') -Dest $ModelDir }
    else {
        $files = if ($P.DownloadFiles) { $P.DownloadFiles } else { @('UD-IQ2_XXS.gguf', 'Q4_K_M.gguf') }
        & (Join-Path $here 'download-models.ps1') -Dest $ModelDir -Repo $P.Repo -Files $files
    }
    if (@($want | Where-Object { -not (Test-Path $_[0]) }).Count) { throw 'models: the download did not finish; run this stage again to resume' }
}

# ---------------------------------------------------------------- derive
function Invoke-Derive {
    if ($P.Recipe -eq 'none') { Write-Step "derive: not needed, $($P.Title) runs on Unsloth's 2-bit file as it is"; return }
    if ((Test-Path $Merged) -and -not $Force) { Write-Step 'derive: the corrected 2-bit file already exists'; return }
    New-Item -ItemType Directory -Force $Work | Out-Null
    $py = Get-Python
    if ($P.Recipe -eq 'hybrid') {
        # Qwen4: the 2-bit routed experts, Q4_K_M's tensors everywhere else; part 2 (the embedding) is the same file
        New-Item -ItemType Directory -Force (Split-Path $Merged -Parent) | Out-Null
        Write-Step 'derive: Q4_K_M''s non-expert weights into the 2-bit file (about 5 minutes)'
        & $py.Exe @($py.Args + @('-I', "$here\tools\gguf_hybrid.py", $Coarse, $Q4, $Merged, '--gguf-py', (Join-Path $Src 'gguf-py')))
        if ($LASTEXITCODE -ne 0) { throw 'derive: tools\gguf_hybrid.py failed' }
        $part2 = $Merged -replace '-00001-of-(\d+)\.gguf$', '-00002-of-$1.gguf'
        if (-not (Test-Path $part2)) {
            try { New-Item -ItemType HardLink -Path $part2 -Target $Embed | Out-Null }
            catch { Write-Step 'derive: copying the embedding part (no hard link on this drive)'; Copy-Item $Embed $part2 }
        }
        Write-Step "derive: wrote $Merged"
        return
    }
    $gpu = $state.gpu
    $freeGB = $gpu.freeMiB / 1024.0
    # Q4_K_M's experts per layer and other weights from the profile; leave 1.5 GB for buffers
    $q4cpu = [int][math]::Min($P.Layers, [math]::Max(0, [math]::Ceiling($P.Layers - ($freeGB - $P.Q4OtherGB - 1.5) / $P.Q4ExpertGB)))
    $calib = Join-Path $Work 'calib.txt'
    Write-Step 'derive 1/5: calibration text from local documentation and code'
    & $py.Exe @($py.Args + @('-I', "$here\tools\make_calib.py", $calib, '--llama', $Src))
    $imat = Join-Path $Work "imatrix-q4km-$Model.gguf"
    if (-not (Test-Path $imat)) {
        foreach ($n in @($q4cpu, $P.Layers) | Select-Object -Unique) {
            Write-Step "derive 2/5: importance matrix from Q4_K_M, $n layers' experts on the CPU (5-20 minutes)"
            $code = Invoke-Logged (Join-Path $Bin 'llama-imatrix.exe') @('-m', "`"$Q4`"", '-f', "`"$calib`"", '-o', "`"$imat`"", '-c', '512', '-b', '512', '-ub', '512',
                '-dev', (Resolve-KtDevice $Bin $gpu.name), '-ngl', '99', '--n-cpu-moe', "$n", '-fa', 'on', '--chunks', '100', '--no-ppl') (Join-Path $Work 'imatrix')
            if (Test-Path $imat) { break }
            Write-Warning "llama-imatrix failed with $n CPU layers (exit $code)"
        }
        if (-not (Test-Path $imat)) { throw "derive: llama-imatrix failed (see $Work\imatrix.err)" }
    }
    $threads = [Environment]::ProcessorCount
    $gp = @('--gguf-py', (Join-Path $Src 'gguf-py'))
    $env:PYTHONIOENCODING = 'utf-8'
    if ($P.Recipe -eq 'q2k-downs') {
        $tmp = Join-Path $Work 'tmp-q2k-downs.gguf'
        Write-Step 'derive 3/5: Q2_K down projections from Q4_K_M''s (5-10 minutes)'
        $code = Invoke-Logged (Join-Path $Bin 'llama-quantize.exe') @('--allow-requantize', '--pure', '--imatrix', "`"$imat`"", '--tensor-type', 'ffn_down_exps=q2_K',
            "`"$Q4`"", "`"$tmp`"", 'Q4_K', "$threads") (Join-Path $Work 'quantize')
        if (-not (Test-Path $tmp)) { throw "derive: llama-quantize failed (exit $code; see $Work\quantize.err)" }
        $downs = Join-Path $Work 'downs.gguf'
        Write-Step 'derive 4/5: splicing them into the 2-bit file'
        & $py.Exe @($py.Args + @('-I', "$here\tools\gguf_splice.py", $Coarse, '--donor', $tmp, '--match', 'ffn_down_exps', '--out', $downs) + $gp)
        if ($LASTEXITCODE -ne 0) { throw 'derive: splicing failed' }
        $temps = @($tmp, $downs)
    } else {
        # Qwen3-30B: Unsloth's IQ4_XS attention and IQ4_XS down projections are slow on the GPU; Q4_K_M's attention and Q4_K
        # down projections (Q4_K_M's own where it has Q4_K, a pure Q4_K requant where it has Q6_K) are faster and closer
        $tmp = Join-Path $Work "tmp-q4k-pure-$Model.gguf"
        Write-Step 'derive 3/5: a pure Q4_K requant of Q4_K_M (5-10 minutes)'
        if (-not (Test-Path $tmp)) {
            $code = Invoke-Logged (Join-Path $Bin 'llama-quantize.exe') @('--allow-requantize', '--pure', '--imatrix', "`"$imat`"", "`"$Q4`"", "`"$tmp`"", 'Q4_K', "$threads") (Join-Path $Work 'quantize')
            if (-not (Test-Path $tmp)) { throw "derive: llama-quantize failed (exit $code; see $Work\quantize.err)" }
        }
        $step1 = Join-Path $Work "step1-$Model.gguf"; $downs = Join-Path $Work "step2-$Model.gguf"
        Write-Step 'derive 4/5: splicing Q4_K_M''s attention and the Q4_K down projections into the 2-bit file'
        & $py.Exe @($py.Args + @('-I', "$here\tools\gguf_splice.py", $Coarse, '--donor', $Q4, '--match',
            "^blk\.\d+\.attn_(q|k|v|output)\.weight`$|^blk\.($($P.DownsQ4KM))\.ffn_down_exps\.weight`$", '--out', $step1) + $gp)
        if ($LASTEXITCODE -ne 0) { throw 'derive: splicing failed' }
        & $py.Exe @($py.Args + @('-I', "$here\tools\gguf_splice.py", $step1, '--donor', $tmp, '--match', "^blk\.($($P.DownsPure))\.ffn_down_exps\.weight`$", '--out', $downs) + $gp)
        if ($LASTEXITCODE -ne 0) { throw 'derive: splicing failed' }
        $temps = @($tmp, $step1, $downs)
    }
    Write-Step 'derive 5/5: merging same-input tensors'
    & $py.Exe @($py.Args + @('-I', "$here\tools\gguf_fuse_gate_up.py", $downs, $Merged) + $gp)
    if ($LASTEXITCODE -ne 0) { throw 'derive: merging failed' }
    if (-not $KeepTemp) { Remove-Item -LiteralPath $temps -Force -ErrorAction SilentlyContinue }
    Write-Step "derive: wrote $Merged"
}

# ---------------------------------------------------------------- tune
function Measure-Server([int]$cpuMoe, [int]$r) {
    # starts the launcher with explicit settings, asks for a few hundred tokens twice, returns the second reply's speed
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force; $_.WaitForExit(30000) | Out-Null }
    $cpu = $state.cpu
    $a = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$here\run-kt-server.ps1`"", '-Bin', "`"$Bin`"", '-Model', "`"$Merged`"", '-Q4', "`"$Q4`"",
           '-CpuMoe', "$cpuMoe", '-R', "$r", '-Threads', "$($cpu.ktThreads)", '-Context', "$Context", '-Port', '8091', '-Device', "`"$($state.gpu.name)`"")
    if ($cpu.cpuMask) { $a += @('-CpuMask', $cpu.cpuMask) } else { $a += '-NoMask' }
    # given explicitly, so a kt-config.json written for another model cannot fill them in
    $a += @('-CacheType', $(if ($P.CacheType) { $P.CacheType } else { 'f16' }), '-LoadMode', $(if ($P.LoadMode) { $P.LoadMode } else { 'dio' }),
            '-TensorOverride', $(if ($P.TensorOverride) { $P.TensorOverride } else { '""' }))
    $log = Join-Path $InstallDir "tune-$Model-c$cpuMoe-r$r"
    $p = Start-Process powershell -ArgumentList $a -WindowStyle Hidden -PassThru -RedirectStandardOutput "$log.out" -RedirectStandardError "$log.err"
    $ok = $false
    for ($i = 0; $i -lt 240 -and -not $ok; $i++) {
        Start-Sleep -Seconds 2
        try { $ok = (Invoke-WebRequest http://127.0.0.1:8091/health -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200 } catch { }
        if (-not $ok -and $p.HasExited) { break }
    }
    $speed = 0.0
    if ($ok) {
        $body = [Text.Encoding]::UTF8.GetBytes((@{ messages = @(@{ role = 'user'; content = 'Write about 300 words on how rivers shape valleys.' }); max_tokens = 300
                                                   temperature = 0; chat_template_kwargs = @{ enable_thinking = $false } } | ConvertTo-Json -Depth 5))
        foreach ($k in 1, 2) {
            try {
                $res = Invoke-RestMethod -Uri http://127.0.0.1:8091/v1/chat/completions -Method Post -ContentType 'application/json; charset=utf-8' -Body $body -TimeoutSec 900
                $speed = [double]$res.timings.predicted_per_second
            } catch { $speed = 0.0 }
        }
    }
    Get-Process llama-server -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force; $_.WaitForExit(30000) | Out-Null }
    if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue }
    Write-Host ("  {0,2} CPU layers, r = {1}: {2}" -f $cpuMoe, $r, $(if ($ok) { '{0:F1} tokens/s' -f $speed } else { 'did not start' }))
    return $speed
}
function Invoke-Tune {
    if (Get-Process -Name 'LM Studio' -ErrorAction SilentlyContinue) { throw 'tune: close LM Studio first (it holds VRAM)' }
    $gpu = $state.gpu
    $freeGB = $gpu.freeMiB / 1024.0
    # the corrected file, its experts per layer and context cache per token from the profile; 1.2 GB of buffers
    $need = $GpuGB + $Context * $P.KvKB * 1KB / 1GB + 1.2
    $est = [int][math]::Min($P.Layers, [math]::Max(0, [math]::Ceiling(($need - $freeGB) / $P.ExpertGB)))
    $n = [math]::Max(0, $est - 4)   # the estimate is cautious and the search below only moves up
    Write-Step "tune: CPU layers, starting at $n (estimate $est; each step starts the server, about a minute)"
    $s = Measure-Server $n 0
    while ($n -lt $P.Layers) {
        $s2 = Measure-Server ([math]::Min($P.Layers, $n + 2)) 0
        if ($s -gt 0 -and $s -ge 0.85 * $s2) { break }   # more CPU layers would not be faster: nothing spilled
        $n = [math]::Min($P.Layers, $n + 2); $s = $s2
    }
    $coarse = $s
    $r = 0; $s3 = 0.0; $s2r = 0.0
    if ($state.cpu.ramGB -ge 30) {
        Write-Step 'tune: corrections (the server first reads the 4-bit experts into RAM)'
        $s3 = Measure-Server $n 3
        $s2r = Measure-Server $n 2
        $r = if ($s3 -ge 0.75 * $coarse) { 3 } elseif ($s2r -ge 0.6 * $coarse) { 2 } elseif ($s2r -gt 0) { 2 } else { 0 }
    } else { Write-Warning 'tune: under 30 GB of RAM, corrections are off (r = 0)' }
    Set-StateValue (Get-StageKey 'tune') ([pscustomobject]@{ cpuMoe = $n; r = $r; context = $Context; coarseTokS = [math]::Round($coarse, 1); r2TokS = [math]::Round($s2r, 1); r3TokS = [math]::Round($s3, 1) })
    Write-Step ("tune: {0} CPU layers, r = {1} (2-bit tier alone {2:F1}, r = 2 {3:F1}, r = 3 {4:F1} tokens/s)" -f $n, $r, $coarse, $s2r, $s3)
}

# ---------------------------------------------------------------- configure
function Invoke-Configure {
    $t = $state.(Get-StageKey 'tune'); $cpu = $state.cpu
    if (-not $t) { throw 'configure: run the tune stage first' }
    $cfg = [ordered]@{ Bin = $Bin; Model = $Merged; Q4 = $Q4; Device = $state.gpu.name; CpuMoe = $t.cpuMoe; R = $t.r; Threads = $cpu.ktThreads; Context = $t.context
                       CpuMask = $(if ($cpu.cpuMask) { $cpu.cpuMask } else { '0x0' }); NoMask = (-not $cpu.cpuMask) }
    if ($P.Think -eq 'never') { $cfg.NoThinking = $true }   # Instruct-2507 has no thinking mode
    if ($P.CacheType) { $cfg.CacheType = $P.CacheType }
    if ($P.TensorOverride) { $cfg.TensorOverride = $P.TensorOverride }
    if ($P.LoadMode) { $cfg.LoadMode = $P.LoadMode }
    if ($P.NoExact) { $cfg.NoExact = $true }   # Qwen4 has no exact-Q4 prompt path yet
    if ($P.CanMtp) {
        $cfg.CanMtp = $true     # the model's MTP layer works with run-kt-server.ps1 -Mtp
        # with -Mtp the block and its draft context take MtpGB of VRAM, so that many more layers' experts move to the CPU
        $cfg.CpuMoeMtp = [int][math]::Min($P.Layers, $t.cpuMoe + [math]::Ceiling($P.MtpGB / $P.ExpertGB))
    }
    # kt-config-<model>.json for this model (run-kt-server.ps1 -Config), and kt-config.json, the launcher's default: the last configured
    $path = Join-Path $here "kt-config-$Model.json"
    $cfg | ConvertTo-Json | Set-Content -Path $path -Encoding UTF8
    Copy-Item $path (Join-Path $here 'kt-config.json') -Force
    Write-Step "configure: wrote $path and kt-config.json; start the server with: & '$here\run-kt-server.ps1' (or -Config '$path')"
}

# ---------------------------------------------------------------- bionic
function Invoke-Bionic {
    $f = Join-Path $env:USERPROFILE '.lmstudio\apps\bionic\external-api-models.json'
    if (-not (Test-Path $f)) { Write-Warning "bionic: $f not found (install LM Studio Bionic and start it once)"; return }
    Copy-Item $f ($f + '.bak-' + (Get-Date -Format 'yyyyMMdd-HHmmss')) -Force
    $j = Get-Content $f -Raw | ConvertFrom-Json
    $name = "$($P.Title) corrected (local llama-server)"
    $note = switch ($P.Think) { 'both' { 'Thinking is on at any level; -NoThinking on the server turns it off.' } 'never' { 'This model does not think.' } default { 'This model always thinks.' } }
    $entry = [pscustomobject][ordered]@{ enabled = $true; comments = "Start $here\run-kt-server.ps1 -Config $here\kt-config-$Model.json first. $note"
        apiStyle = 'chatCompletions'; baseUrl = 'http://127.0.0.1:8080/v1'; apiKey = $null; model = $P.Title
        maxContextLength = $(if ($state.(Get-StageKey 'tune')) { $state.(Get-StageKey 'tune').context } else { $Context }); maxOutputTokens = 8192; vision = $false; reasoningLevels = $(if ($P.Think -eq 'never') { @() } else { @('low', 'high') }) }
    if ($j.models.PSObject.Properties[$name]) { $j.models.$name = $entry } else { $j.models | Add-Member -NotePropertyName $name -NotePropertyValue $entry }
    if ($AcceptBionicExternalModelTerms) { $j.CONSENT = $true }
    [IO.File]::WriteAllText($f, ($j | ConvertTo-Json -Depth 10), (New-Object Text.UTF8Encoding $false))
    Write-Step "bionic: added '$name'; restart Bionic to see it"
    if (-not $j.CONSENT) { Write-Warning 'bionic: CONSENT is still false in that file: read its terms, then set it to true yourself or rerun with -AcceptBionicExternalModelTerms' }
}

$order = 'scan', 'check', 'source', 'build', 'models', 'derive', 'tune', 'configure', 'bionic'
$want = @($Stages.Split(',') | ForEach-Object { $_.Trim().ToLower() } | Where-Object { $_ })
if ($Bionic -and $want -notcontains 'bionic') { $want += 'bionic' }
foreach ($s in $want) { if ($order -notcontains $s) { throw "Unknown stage '$s' (want $($order -join ', '))" } }
foreach ($s in $order) {
    if ($want -notcontains $s) { continue }
    if ($s -eq 'scan') { Invoke-Scan; continue }
    if ($s -ne 'check' -and $s -ne 'bionic' -and (Test-StageDone $s)) { Write-Step "$s`: done earlier (-Force reruns it)"; continue }
    if ($s -ne 'check' -and -not $state.cpu) { Invoke-Check; Complete-Stage 'check' }
    switch ($s) {
        'check' { Invoke-Check } 'source' { Invoke-Source } 'build' { Invoke-Build } 'models' { Invoke-Models }
        'derive' { Invoke-Derive } 'tune' { Invoke-Tune } 'configure' { Invoke-Configure } 'bionic' { Invoke-Bionic }
    }
    Complete-Stage $s
}
Write-Step "setup: finished ($($want -join ', ')); state in $statePath"
