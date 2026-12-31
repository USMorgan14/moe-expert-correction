<#
.SYNOPSIS
Starts llama-server with the synchronous expert correction prototype, for everyday chat.

.DESCRIPTION
Runs Qwen3.5-35B-A3B from its 2-bit coarse GGUF on the B580, with the experts of the first -CpuMoe layers (default 4) on the CPU, and
corrects the top -R experts (default 3) of every other layer at Q4 on the CPU. Open http://127.0.0.1:<Port> in a browser for
the chat UI, or point any OpenAI-compatible client at http://127.0.0.1:<Port>/v1.
The first start reads about 25 GB from disk (model plus Q4 experts); the server answers once that is done.
Close LM Studio first. Stop the server with Ctrl+C.

.EXAMPLE
.\run-kt-server.ps1
.\run-kt-server.ps1 -ExactPrompt   # long prompts with the Q4 experts: best quality, ~600 prompt tokens/s
.\run-kt-server.ps1 -R 2 -Context 65536   # ~3% faster decode, KL 0.026 instead of r = 3's 0.021
.\run-kt-server.ps1 -R 0      # the coarse model alone, no corrections
.\run-kt-server.ps1 -Config .\kt-config-qwen3-instruct.json   # another model's tuned settings (setup-kt.ps1 -Model)
.\run-kt-server.ps1 -Ubatch 2048   # prompts ~1.8x faster, ~0.4 GB more VRAM
.\run-kt-server.ps1 -Ubatch 16     # prompts corrected too, but only ~130 prompt tokens/s
.\run-kt-server.ps1 -Config .\kt-config-qwen4.json -Mtp -R 0   # Qwen4 with MTP drafts: ~6% faster on code, slower prose
.\run-kt-server.ps1 -Config .\kt-config-qwen4.json -RLayers '28-39:2'   # r = 2 in the last 12 layers: ~3% faster, KL +2%
.\run-kt-server.ps1 -Config .\kt-config-qwen4.json -TwoGpu   # full Q4 on the B580 + B50, 128K context, no corrections

.NOTES
Prompts are processed in batches of -Ubatch tokens. The prototype corrects batches of up to 16 tokens (48 with
-Ubatch 48), so with 512 a prompt ran on the coarse tier at about 1,270 tokens/s. Measured on 30 Nov,
the tokens generated after a coarse prompt keep about 87% of the correction's gain.
The default is 256 since 14 Dec: at 512 the B580's power peaks while reading long prompts made a USB dock on this PC
drop out (B580 alone and both GPUs; the B50 alone and both GPUs at 256 were clean). 256 cost about 5% of prompt speed
(740 against 790 tokens/s on both GPUs) and does not change the answers. Pass -Ubatch 512 where that does not matter.
-ExactPrompt gives every prompt batch of at least -ExactMin tokens the Q4_K_M experts instead, copied to the GPU for
each batch (LLAMA_KT_PREFILL). That lowers the KL of the tokens generated after a prompt by a third against a coarse
prompt, but each such batch spends 1-3 s copying experts (2 s at 256 tokens, 0.3 s on the coarse tier), so shorter
batches stay coarse. A 23K-token prompt took 50 s instead of 13 s. Follow-up turns re-process the previous answer
(this model resumes from a checkpoint at the end of the last prompt), so most chat turns cross 256 tokens.
It raises -Ubatch to 2048 unless you set it: a batch's copies cost about the same whatever its size, so bigger
batches go faster.
Between layers the CPU worker prefetches the experts the next layer's router is likely to pick (LLAMA_KT_PREDICT,
4 by default in the build) and runs its own AVX2 down-projection kernel, so r = 3 decodes within about 3% of r = 2
(57.0 against 58.7 tokens/s in llama-bench, 1 Dec) at 20% lower KL; hence the default. Keep -Threads at 7 or below:
an 8th worker thread shares a logical processor with llama.cpp's main thread under the CPU mask, and decode fell to
21 tokens/s.
The default model is UD-IQ2_XXS with Q2_K down projections (README, "Q2_K down projections, 1 Dec"): the B580 runs
them about 3x faster than IQ2_S (77.0 against 62.6 tokens/s for the coarse tier) at 3-6% lower KL, for 0.08 GB more
VRAM. Its expert gate/up, shared-expert gate/up and linear-attention beta/alpha weights are each merged into one tensor per layer (tools\gguf_fuse_gate_up.py), one GPU job instead
of two, at identical KL. Pass -Model with the original UD-IQ2_XXS file to go back.
-Mtp (Qwen4) drafts the next token with the model's own MTP layer (blk.40, Q4_K in Unsloth's file) and checks it together
with the current one. Measured 4 Dec on the B580 at 32K, 400 greedy tokens: code 56.2 -> 69.1 tokens/s with corrections off
(90% of drafts accepted), 38.1 -> 41.2-41.8 with r = 3; prose 56.7 -> 57.3 and 43.3 -> 41.8. Each token of the checked pair
gets its own CPU corrections, which takes back most of the gain at r = 3. Drafting 2-3 tokens was no faster (the GPU reads
the experts of every drafted token), and --spec-draft-p-min slowed decoding at every threshold tried.
Those were at 4 CPU layers. Qwen4's settings files now keep 1 CPU layer (hybrid 4), and the MTP block's 0.75 GB moves
3 more layers to the CPU (CpuMoeMtp), so against the default -Mtp gives code +6% and prose -12% with corrections off,
and -15% at r = 3: leave it off unless you run uncorrected code generation.
-RLayers sets r per layer (LLAMA_KT_R_LAYERS, the Qwen4 build only; the Qwen3.5 build ignores it). On Qwen4, moving
corrections from late to early layers at the same total did not lower KL; fewer in the late layers trades a little:
'28-39:2' KL +2% for ~3% speed, '24-39:1' KL +7% for ~5%.
-TwoGpu runs the -Q4 file itself, split over -Device and -Device2 by -TensorSplit, with every expert on the GPUs and no
corrections. Measured 14 Dec with Qwen4 on the B580 + Arc Pro B50 (11,15): 42-43 tokens/s decode, ~800 prompt tokens/s
(517 on a 116K-token prompt), 128K context with ~1 GB free on each card, exact Q4 quality. It defaults to 128K context,
no CPU layers and -LoadMode dio: with mmap the whole 33 GB file stayed mapped and free RAM fell to 0.9 GB (23 GB with
dio). -Mtp adds ~6% but spilled 223 MB at 128K; use it with -Context 65536.
With two discrete GPUs, -Device auto picks the one with the most memory, which may be the slower card (the B50): the
settings files name the B580.
#>
param(
    [int]$R = 3,
    [int]$Threads = 7,  # at most 7 with the CPU mask (see .NOTES)
    [int]$Context = 32768,
    [int]$Parallel = 1,
    [int]$CpuMoe = 4,   # 2 is ~8% faster but leaves under 1 GB of VRAM free at 32k; use 6-8 for 64k contexts
    [int]$Ubatch = 256, # prompt batch size: 16 corrects prompts (slow), 2048 is the fastest (more VRAM); 256 since 14 Dec (see .NOTES)
    [switch]$ExactPrompt,   # prompt batches of at least -ExactMin tokens use the Q4 experts, copied to the GPU
    [int]$ExactMin = 256,
    [int]$Port = 8080,
    [string]$ListenHost = '127.0.0.1',   # e.g. the WSL adapter's address, for agents in a WSL sandbox (pair with -ApiKeyFile)
    [string]$ApiKeyFile = '',   # file holding an API key the server then requires (kept off the command line and out of logs)
    [switch]$NoMask,
    [string]$Device = 'auto',   # auto: the discrete GPU with the most memory; or part of its name (B580), or Vulkan0 etc. (kt-device.ps1)
    [switch]$TwoGpu,   # full Q4 model (-Q4) split over -Device and -Device2, all experts on the GPUs, no corrections (see .NOTES)
    [string]$Device2 = 'B50',   # the second GPU for -TwoGpu, named like -Device
    [string]$TensorSplit = '11,15',   # -ts for -TwoGpu, in -Device, -Device2 order (B580 11 : B50 15 leaves ~1 GB on each at 128K)
    [string]$CpuMask = '0xAAAA',   # llama.cpp's own threads: each core's second logical processor (setup-kt.ps1 works it out)
    [double]$GateMin = 0,   # > 0: correct the 3rd+ experts only if their gate is at least this (0.15: ~2.2 experts, KL between r = 2 and 3)
    [switch]$NoThinking,   # start with --reasoning off: no thinking block, whatever the client asks (Bionic cannot send 'none')
    [string]$McpConfig = '',   # MCP servers for the model's tools, e.g. E:\llama.cpp-killtests\mcp-search.json (DuckDuckGo search)
    [string]$Config = '',   # settings file; default kt-config.json beside this script (setup-kt.ps1 -Model writes kt-config-<model>.json)
    [string]$CacheType = 'f16',   # KV cache type; q8_0 halves it (Qwen3-30B-A3B: 3 GB at 32K in f16, all 48 layers attend)
    [string]$TensorOverride = '',   # llama-server -ot, e.g. 'per_layer_token_embd=CPU' (Qwen4's 11.5 GB embedding stays in RAM)
    [string]$Lora = '',   # adapter (GGUF) applied to the model as it loads, e.g. an abliteration; untested with corrections, so use it with -R 0 or -TwoGpu
    [string]$LoadMode = 'dio',   # -lm: dio reads the file once; mmap lets Windows drop unused pages when RAM is short (Qwen4)
    [switch]$NoExact,   # the model has no exact-Q4 prompt path (Qwen4): -ExactPrompt is ignored
    [switch]$Mtp,   # speculative decoding with the model's own MTP layer (Qwen4; see .NOTES)
    [int]$MtpDraft = 1,   # tokens drafted per step: 1 is fastest on the B580 (2-3 make the GPU read too many experts)
    [switch]$CanMtp,   # set by the settings file when the model has an MTP layer and its llama.cpp supports it
    [string]$RLayers = '',   # r per layer, e.g. '4-11:4,12-39:3' (LLAMA_KT_R_LAYERS); -R still sets the rest and must be > 0
    [int]$CpuMoeMtp = -1,   # the settings file's CPU layers with -Mtp (its block takes ~0.75 GB of VRAM); -CpuMoe on the command line wins
    [string]$Rpc = '',   # host:port of ggml-rpc-server on another PC: its GPU takes the last -RpcLayers layers
    [int]$RpcLayers = 0,   # layers on that GPU, uncorrected: give them Q4 experts (tools\gguf_hybrid.py --high-expert-layers)
    [int]$Layers = 40,   # the model's repeating layers (Qwen4 and Qwen3.5: 40, Qwen3-30B: 48), for -RpcLayers
    [int]$NextN = 0,   # MTP layers after them, which llama.cpp also counts when it splits layers (Qwen4: 1)
    [string]$Bin = 'E:\llama.cpp-killtests\build-vulkan\bin',
    [string]$MtpModel = '',   # separate MTP head (-md) for -TwoGpu -Mtp, run on -Device2: Unsloth's 7 Dec head, 47 -> 68 tokens/s at 3 drafts (28 Dec)
    [int]$TwoGpuMtpDraft = 3,   # -MtpDraft for -TwoGpu with -MtpModel: 1 = 58, 2 = 66, 3 = 68.4, 4 = 65 tokens/s (28 Dec)
    [string]$TwoGpuBin = '',   # the settings file's llama.cpp build for -TwoGpu, when it differs from -Bin (Qwen4: release b13525, 19 Dec)
    [string]$Model = 'D:\llm-models\killtests\Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs-merged.gguf',
    [string]$Q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf'
)
$ErrorActionPreference = 'Stop'
# kt-config.json beside this script (written by setup-kt.ps1) supplies this machine's defaults; parameters given on the
# command line win
$cfgPath = if ($Config) { $Config } else { Join-Path $PSScriptRoot 'kt-config.json' }
if ($Config -and -not (Test-Path $cfgPath)) { throw "Not found: $cfgPath" }
if (Test-Path $cfgPath) {
    $cfg = Get-Content $cfgPath -Raw | ConvertFrom-Json
    foreach ($prop in $cfg.PSObject.Properties) {
        if (-not $PSBoundParameters.ContainsKey($prop.Name) -and (Get-Variable -Name $prop.Name -Scope Local -ErrorAction SilentlyContinue)) {
            if ($prop.Name -eq 'NoMask') { if (-not $PSBoundParameters.ContainsKey('CpuMask')) { $NoMask = [switch][bool]$prop.Value } }
            else { Set-Variable -Name $prop.Name -Value $prop.Value }
        }
    }
}
# Qwen4 on both GPUs: the official b13525 Vulkan release decoded 49 vs 44 tokens/s short and 44 vs 32 at 16K with
# an f16 cache, against this folder's 4 Dec build with q8_0 (19 Dec). It has no corrections, which -TwoGpu does not use.
# With that build -Ubatch 256 decoded at 39 tokens/s and 512 at 47 (Qwen4, 64K, f16; 19 Dec), so it gets 512.
if ($TwoGpu -and $TwoGpuBin -and -not $PSBoundParameters.ContainsKey('Bin')) {
    $Bin = $TwoGpuBin
    if (-not $PSBoundParameters.ContainsKey('Ubatch')) { $Ubatch = 512 }
}
foreach ($p in (Join-Path $Bin 'llama-server.exe'), $Model, $Q4) { if (-not (Test-Path $p)) { throw "Not found: $p" } }
if ($Lora -and -not (Test-Path $Lora)) { throw "Not found: $Lora" }
if ($R -le 0) { $RLayers = '' }
if ($Mtp -and -not $CanMtp) {
    Write-Warning 'This model has no MTP layer (or its llama.cpp cannot use it): -Mtp is ignored'
    $Mtp = $false
}
# the MTP block needs room on the GPU: past ~11.25 GB the B580 decoded at half speed (4 Dec)
if ($Mtp -and $CpuMoeMtp -gt $CpuMoe -and -not $PSBoundParameters.ContainsKey('CpuMoe')) { $CpuMoe = $CpuMoeMtp }
if ($TwoGpu) {
    if ($Rpc) { throw '-TwoGpu and -Rpc cannot be combined' }
    # the Q4 file runs as it is: nothing to correct, so no CPU worker and no 2-bit model
    $Model = $Q4; $R = 0; $RLayers = ''; $ExactPrompt = $false
    if (-not $PSBoundParameters.ContainsKey('CpuMoe')) { $CpuMoe = 0 }
    if (-not $PSBoundParameters.ContainsKey('Context')) { $Context = 131072 }
    if (-not $PSBoundParameters.ContainsKey('LoadMode')) { $LoadMode = 'dio' }
    if ($Mtp -and $MtpModel) {
        if (-not (Test-Path $MtpModel)) { throw "Not found: $MtpModel" }
        if (-not $PSBoundParameters.ContainsKey('MtpDraft')) { $MtpDraft = $TwoGpuMtpDraft }
    }
}
if (Get-Process -Name 'LM Studio' -ErrorAction SilentlyContinue) { throw "Close LM Studio first: it holds VRAM" }
. (Join-Path $PSScriptRoot 'kt-device.ps1')
$Device = Resolve-KtDevice $Bin $Device   # by name, not position: Windows can renumber the GPUs
if ($TwoGpu) {
    $dev2 = Resolve-KtDevice $Bin $Device2
    if ($dev2 -eq $Device) { throw "-Device and -Device2 are the same GPU ($Device); name both, e.g. -Device B580 -Device2 B50" }
}
if ($R -gt 0 -and $Threads -gt 7 -and -not $NoMask) {
    Write-Warning "-Threads $Threads puts a worker thread on llama.cpp's main thread's logical processor; decode fell to 21 tokens/s with 8"
}

if ($R -gt 0) {
    $env:LLAMA_KT_Q4 = $Q4
    $env:LLAMA_KT_R = "$R"
    $env:LLAMA_KT_THREADS = "$Threads"
    # layers 0..CpuMoe-1 run their experts on the CPU and stay coarse; the other PC's layers are not corrected
    $env:LLAMA_KT_LAYERS = if ($Rpc -and $RpcLayers -gt 0) { "$CpuMoe-$($Layers - $RpcLayers - 1)" } else { "$CpuMoe-1023" }
    $env:LLAMA_KT_PREFETCH = '2'        # read the Q4 experts into RAM before serving
    if ($RLayers) { $env:LLAMA_KT_R_LAYERS = $RLayers } else { Remove-Item Env:LLAMA_KT_R_LAYERS -ErrorAction SilentlyContinue }
    if ($GateMin -gt 0) { $env:LLAMA_KT_R_MIN = '2'; $env:LLAMA_KT_GATE_MIN = "$GateMin" }
    else { Remove-Item Env:LLAMA_KT_R_MIN, Env:LLAMA_KT_GATE_MIN -ErrorAction SilentlyContinue }
    if ($Ubatch -gt 16 -and $Ubatch -le 48) { $env:LLAMA_KT_MAX_T = "$Ubatch" }   # correct prompt batches up to 48 tokens
    else { Remove-Item Env:LLAMA_KT_MAX_T -ErrorAction SilentlyContinue }
} else {
    Remove-Item Env:LLAMA_KT_Q4 -ErrorAction SilentlyContinue
}
if ($ExactPrompt -and $NoExact) {
    Write-Warning 'This model has no exact-Q4 prompt path; prompts use the corrected 2-bit experts'
    $ExactPrompt = $false
}
if ($ExactPrompt) {
    if (-not $PSBoundParameters.ContainsKey('Ubatch')) { $Ubatch = 2048 }
    if ($Ubatch -lt $ExactMin) { throw "-ExactPrompt needs -Ubatch of at least -ExactMin ($ExactMin)" }
    $env:LLAMA_KT_PREFILL = '1'
    $env:LLAMA_KT_PREFILL_Q4 = $Q4
    $env:LLAMA_KT_PREFILL_MIN = "$([math]::Max($ExactMin, 49))"   # above the largest batch the CPU worker corrects
} else {
    foreach ($v in 'LLAMA_KT_PREFILL', 'LLAMA_KT_PREFILL_Q4', 'LLAMA_KT_PREFILL_MIN') { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }
}
$srvArgs = @('-m', $Model, '-dev', $Device, '-ngl', '99', '--n-cpu-moe', "$CpuMoe", '-lm', $LoadMode,
          '-c', "$Context", '-np', "$Parallel", '-fa', 'on', '-ub', "$Ubatch", '-b', "$([math]::Max(2048, $Ubatch))",
          '--port', "$Port", '--host', $ListenHost)
if ($ApiKeyFile) {
    if (-not (Test-Path $ApiKeyFile)) { throw "Not found: $ApiKeyFile" }
    $srvArgs += @('--api-key-file', $ApiKeyFile)
}
# One slot gets the whole context and its own cache. With several slots llama-server shares one cache between them,
# and Vulkan lacks the fused attention over each slot's rows, so every request attends over the whole shared cache.
# Several sequences in one batch also crashed this hybrid model on Vulkan in testing.
if (-not $NoMask) { $srvArgs += @('--cpu-mask', $CpuMask, '--cpu-strict', '1') }  # llama.cpp's threads on each core's 2nd logical CPU
if ($NoThinking) { $srvArgs += @('--reasoning', 'off') }
if ($CacheType -ne 'f16') { $srvArgs += @('-ctk', $CacheType, '-ctv', $CacheType) }
if ($TensorOverride) { $srvArgs += @('-ot', $TensorOverride) }
if ($Lora) { $srvArgs += @('--lora', $Lora) }
if ($Mtp) { $srvArgs += @('--spec-type', 'draft-mtp', '--spec-draft-n-max', "$MtpDraft") }
# both GPUs: the updated head from its own file, on the second GPU (the B50 has the room; ~2 GB). Answers can differ from
# no drafts only at near-ties, from rounding when several tokens are checked at once (28 Dec)
if ($Mtp -and $TwoGpu -and $MtpModel) { $srvArgs += @('-md', $MtpModel, '-devd', $dev2, '-ngld', '99') }
if ($TwoGpu) {
    $srvArgs[3] = "$Device,$dev2"
    $srvArgs += @('-ts', $TensorSplit)
}
if ($Rpc -and $RpcLayers -gt 0) {
    # the remote GPU (RPC0) gets the last layers; only the hidden state crosses the network, twice per token
    # --rpc must come before -dev, which is checked against the devices known when it is read
    $srvArgs[3] = "$Device,RPC0"
    # -ts divides S = Layers + NextN + 1 slots (MTP layers and the output head count) and gives layer i the second
    # device once i / S reaches the first share. A first share of Layers-N-0.5 puts exactly layers Layers-N..
    # Layers-1 there, with half a layer of margin against rounding ('Layers-N, N' put 1-2 layers fewer; 5 Dec)
    $s0 = $Layers - $RpcLayers - 0.5
    $s1 = $RpcLayers + $NextN + 1.5
    $srvArgs = @('--rpc', $Rpc) + $srvArgs + @('-ts', ("{0},{1}" -f $s0.ToString([cultureinfo]::InvariantCulture), $s1.ToString([cultureinfo]::InvariantCulture)))
    # the output head would follow the last layer to the remote GPU, and every token's logits (Qwen4: 248K floats,
    # ~1 MB) would cross the network: 29 -> 44 tokens/s with it kept here (Qwen4, gigabit, 5 Dec)
    $ot = if ($TensorOverride) { "$TensorOverride,^output=$Device" } else { "^output=$Device" }
    $i = [array]::IndexOf($srvArgs, '-ot')
    if ($i -ge 0) { $srvArgs[$i + 1] = $ot } else { $srvArgs += @('-ot', $ot) }
}
if ($McpConfig) {
    if (-not (Test-Path $McpConfig)) { throw "Not found: $McpConfig" }
    $srvArgs += @('--mcp-servers-config', $McpConfig)   # tools reach the web; llama-server then allows only localhost pages
}
$exact = if ($ExactPrompt) { "; prompt batches of $ExactMin+ tokens use the Q4 experts" } else { '' }
if ($Mtp) { $exact += "; MTP drafts $MtpDraft token(s) ahead" }
if ($RLayers) { $exact += "; per-layer r $RLayers" }
$exact += "; $CpuMoe CPU layers"
if ($Rpc -and $RpcLayers -gt 0) { $exact += "; layers $($Layers - $RpcLayers)-$($Layers - 1) on $Rpc, uncorrected" }
if ($TwoGpu) {
    $mtpNote = if ($Mtp) { "; MTP drafts $MtpDraft token(s) ahead" } else { '' }
    Write-Host "Full Q4 on $Device + $dev2 (split $TensorSplit), $Context context, no corrections$mtpNote; chat at http://${ListenHost}:$Port once the model has loaded"
} else {
    Write-Host "Correcting r = $R experts per layer$exact; chat at http://${ListenHost}:$Port once the model has loaded"
}
& (Join-Path $Bin 'llama-server.exe') @srvArgs

