<#
.SYNOPSIS
Week-4 quality check of the synchronous-correction prototype: KL divergence from Q4_K_M, real decode on the GPU.

.DESCRIPTION
Runs KillTests moe-proto: the hybrid model (Q4_K_M with coarse routed experts) on the B580 through the prototype build
of llama.cpp, decoding the moe-capture documents one token at a time. For each r, the backend's CPU worker corrects the
top-r gated experts of every GPU layer from the Q4_K_M file. Scored against the same reference logits as moe-emulate,
so it reuses the emulator's work folder (run run-moe-emulator.ps1 once first).
With -NCpuMoe N the routed experts of layers 0..N-1 run on the CPU and stay coarse, because they are not on the GPU;
all 40 layers on the GPU do not fit this PC's VRAM, and the overflow plus the Q4 experts do not fit its RAM.
-Echo corrects with the hybrid's own coarse experts instead: every swap is then a no-op up to rounding, which checks
the hand-off and indexing independently of quality.

.EXAMPLE
.\run-kt-quality.ps1
.\run-kt-quality.ps1 -Configs '0,8' -Docs 1 -Steps 256 -Echo
#>
param(
    [string]$Bin = 'E:\llama.cpp-killtests\build-vulkan\bin',
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf',
    [string]$Hybrid = 'E:\llm-models\killtests\Qwen3.5-35B-A3B-Q4_K_M-experts-UD-IQ2_XXS.gguf',
    [string]$Configs = '0,2,3,8',
    [int]$NCpuMoe = 8,
    [int]$Docs = 0,
    [int]$Steps = 0,
    [int]$KtThreads = 8,
    [ValidateSet('none', 'mmap', 'dio')][string]$LoadMode = 'dio',
    [int]$Prefix = 0,        # first N tokens of each document run as a prompt and are not scored
    [int]$PrefixChunk = 0,   # prompt batch size (0: one batch); batches of <= 16 tokens are corrected, larger ones are not
    [switch]$ExactPrompt,    # prompt batches of >= 32 tokens use all of -Q4's experts, copied to the GPU (LLAMA_KT_PREFILL)
    [switch]$Echo,
    [string]$Out = '',
    [string]$Work = 'E:\llama.cpp-killtests\kt-work'   # moe-capture's output (ref-logits.bin, capture.json)
)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
if (-not $Out) { $Out = Join-Path (Split-Path $here -Parent) ('results\' + (Get-Date -Format 'yyyyMMdd-HHmmss') + $(if ($Echo) { '-kt-echo' } else { '-kt-quality' })) }
New-Item -ItemType Directory -Force $Out | Out-Null
foreach ($p in (Join-Path $Bin 'llama.dll'), $Q4, $Hybrid, (Join-Path $Work 'ref-logits.bin')) { if (-not (Test-Path $p)) { throw "Not found: $p" } }
if (Get-Process -Name 'LM Studio', 'llama-server', 'llama-bench' -ErrorAction SilentlyContinue) { throw "Close LM Studio and other llama.cpp processes first" }

Write-Host "Building ..."
& dotnet build (Join-Path $here 'KillTests.csproj') -c Release -nologo -v q | Out-Null
if ($LASTEXITCODE -ne 0) { throw "build failed" }
$exe = Join-Path $here 'bin\Release\net8.0\KillTests.exe'
$source = if ($Echo) { $Hybrid } else { $Q4 }
foreach ($v in 'LLAMA_KT_PREFILL', 'LLAMA_KT_PREFILL_Q4', 'KILLTESTS_OP_OFFLOAD') { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
if ($ExactPrompt) { $env:LLAMA_KT_PREFILL = '1'; $env:LLAMA_KT_PREFILL_Q4 = $source; $env:KILLTESTS_OP_OFFLOAD = '1' }
# Direct I/O keeps the model out of the file cache, so reading the Q4 experts cannot push the CPU layers' pages out.
# The prototype prints its stats to stderr at exit; if a caller redirects this script's output, Windows PowerShell wraps
# that line in an error record, so errors from here on are judged by the exit code alone.
$ErrorActionPreference = 'Continue'
& $exe moe-proto --engine $Bin --coarse $Hybrid --model $source --work $Work --out $Out --configs $Configs `
    --ncmoe $NCpuMoe --docs $Docs --steps $Steps --threads 8 --kt-threads $KtThreads --load-mode $LoadMode `
    --prefix $Prefix --prefix-chunk $PrefixChunk
if ($LASTEXITCODE -ne 0) { throw "moe-proto failed" }
Write-Host "Done: $Out"
