> **About this file.** This is the project's lab notebook, kept while the idea was tested and built on one PC (Arc B580, i7-10700K, 32 GB DDR4). It records every experiment, including the ones that failed. Paths such as `E:\llama.cpp-killtests` and `D:\llm-models` are that PC's, and the raw result folders it links to (`..\results\...`) are not included in this repository. For an overview, start with [README.md](README.md).

# Week-1 kill tests

These are the cheap kill tests from Step 4 of the research brief *Cutting VRAM for Local LLM Inference*. They check whether the "defer the correction, not the expert" thesis can survive on the reference box: Arc B580, i7-10700K, 2 x 16 GB DDR4-3200, Z490, Windows 11.

Everything here runs without installing anything new. It uses the .NET 8 SDK, the GPU driver's `vulkan-1.dll`, Python 3, and LM Studio's bundled Vulkan `llama-server` (llama.cpp b12720, commit 33aeb17).

## Run

Close LM Studio first so it doesn't hold VRAM. A full run takes 3-4 minutes.

```powershell
.\run-killtests.ps1
```

Options: `-Quick` (fewer samples), `-SkipLlama` (microbenchmarks only), `-Model <gguf>` and `-ServerDir <llama.cpp bin folder>` (probe a different model or build). Results land in `..\results\<timestamp>\`: `killtests-report.md`, `results.json`, `llama-probe.json`, and one server log per probe run.

You can also run the parts separately:

```powershell
.\bin\Release\net8.0\KillTests.exe all --out ..\results\mine
```

```powershell
.\llama-sync-probe.ps1 -Out ..\results\mine
```

```powershell
.\bin\Release\net8.0\KillTests.exe report --out ..\results\mine
```

## What each test measures

| Test | Measures | Why it matters to the thesis |
| --- | --- | --- |
| Vulkan hand-off latency | Time for an 8 KB activation to go GPU to CPU to GPU, five ways: fence waits, a host-memory flag the GPU writes, pre-submitted batches gated by a host-signaled timeline semaphore, raw `vkQueueSubmit` cost, and a CPU write into mapped VRAM | Kill line K1: if a round trip costs 10 us or less, synchronous correction is cheap and the lag is unnecessary |
| llama.cpp probe | Decode speed of a local model with 0, 1 and 2 tiny CPU "islands" per layer (norm weights forced to the CPU with `-ot`) | The same question inside the real llama.cpp scheduler, with the GPU busy |
| PCIe bandwidth | Host-to-GPU and GPU-to-host copies of 256 MB, upload time of one 1.93 MB expert, CPU writes into mapped VRAM | K2: is moving weights more expensive than computing where they live? |
| DRAM bandwidth | AVX2 streaming reads with 1-16 threads | Sets how many experts per layer the CPU can correct |
| CPU expert jobs | Spinning worker pool streaming r experts (1.93 MB each) per layer | K3: does the CPU finish each layer's correction within L layers of GPU time? |

## Results on this PC, 28 Nov 2026

| Test | Result | Verdict |
| --- | --- | --- |
| K1 microbenchmark round trip | 118 us (pre-submitted timeline), 217 us (synchronous) | Premise survives |
| K1b llama.cpp, per hand-off | 111 us (103-117 us across 3 runs), 222 us per round trip | Premise survives, by about 20x |
| K1c synchronous correction, 40 layers, r = 2 | Adds 12.4 ms per token, versus about 5.3 ms for the coarse 35B model alone | 3.3x slower: synchronous (RapidMoE-style) correction is not viable here |
| K2 one expert: PCIe upload vs CPU stream | 544 us vs 44 us | 12x: compute where the weights live |
| K2b DRAM vs PCIe | 43.2 GB/s vs 4.57 GB/s | 9.4x, more lopsided than the brief's 6.5x peak-rate estimate |
| K3a lag with pre-submitted semaphore waits | 206 us chain vs about 133 us per coarse layer | Feasible with L >= 2 |
| K3b lag with in-shader polling of mapped VRAM | 93 us chain: a 4.9 us polling round trip (measured later, K1e below) + the 88 us job | Feasible with L >= 1 |

Other facts the run surfaced:

- **Resizable BAR is on:** 12.7 GB of VRAM is CPU-visible, so the CPU can write corrections straight into VRAM (8 KB in 1.6 us).
- **Every queue submission costs about 50-230 us end to end on this driver stack**, even for a 4-byte write. Once batches are queued, the GPU works through them in 0.5-13 us each. So a deferred design must not add per-layer submissions; it should use pre-queued semaphore waits or in-shader polling.
- **Stock llama.cpp offload pays the same tax.** By the probe's numbers, each layer whose MoE weights sit on the CPU (`--n-cpu-moe`) adds about 0.22 ms of pure hand-off per token, before any CPU compute. That is an inference from a dense model, not yet measured with an MoE model.
- **llama.cpp streams the probe model's weights at about 313 GB/s**, 69% of the B580's 456 GB/s peak.

## Caveats

- Microbenchmark latencies are bimodal across runs: one-way times of 50-90 us in some runs and 200-230 us in others, probably GPU power states. The llama.cpp probe was steady, so prefer K1b.
- K3 here estimates the coarse 35B layer time by scaling the probe model's achieved bandwidth. The MoE tests below measured it: 285 us, not 133 us.
- The CPU jobs only stream bytes; real Q4 dot products add work, so treat them as lower bounds.
- The 1.93 MB expert size is an estimate for a Qwen3.5-35B-A3B Q4_K_M expert (3 x 2048 x 512 weights at about 4.9 bits). Override it with `--expert-bytes`.
- The probe model is the dense Qwen3.5-9B (UD-Q4_K_XL, 32 layers per token; its MTP block is excluded from the counts).

## MoE tests on Qwen3.5-35B-A3B

These need the real model. `download-models.ps1` fetches the two GGUFs from Hugging Face (unsloth/Qwen3.5-35B-A3B-GGUF) into `D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF`: Q4_K_M (22.0 GB, the reference and Q4 tier) and UD-IQ2_XXS (10.7 GB, the coarse tier). It resumes, uses several connections, and checks SHA-256. Then, with LM Studio closed:

```powershell
.\run-moe-tests.ps1
```

That takes 35-45 minutes: 14 llama-server configurations (the ones that spill out of VRAM decode slowly on purpose), then about 8 minutes for the capture, analysis and KL run. Each first load of the 22 GB file from a hard disk adds about 3 minutes. `-SkipSpeed` or `-SkipCapture` runs one half. It writes `..\results\<timestamp>-moe\`, with the combined report reusing the newest week-1 `results.json`.

| Step | Measures | Why it matters to the thesis |
| --- | --- | --- |
| `moe-speed-probe.ps1` | llama-server decode speed of the coarse model (all on the GPU, `--fit`, and with N layers' experts on the CPU, plus a CPU island per layer) and of stock Q4_K_M offload (`--fit`, `--n-cpu-moe N`, `--cpu-moe`, `--moe-cache-mib`). Records each run's VRAM and shared-memory use from Windows' GPU counters | K7: does the coarse tier fit. K3: real per-layer GPU time. K1d: the hand-off cost in an MoE graph. K3d: llama.cpp's CPU cost per expert. K6: headroom over stock offload |
| `KillTests moe-capture` | Runs Q4_K_M on the CPU through LM Studio's `llama.dll` with an eval callback. Keeps each MoE layer's expert input, router probabilities, top-8 experts and gates for a corpus of about 3.6K tokens: this README, Python and C# from this project, and a chat reply the model writes itself | The inputs for K4 and K5 |
| `KillTests moe-analyze` | Recomputes every selected expert from the GGUF files, with Q4 and with coarse weights, using ggml's own dequantizers | K4: gate weight in the top 2 experts. K5: how much of the coarse error the top-2 correction removes, and its size next to the expert output and the residual stream |
| `KillTests moe-kl` | Runs the coarse model on the same tokens and compares next-token distributions with Q4_K_M | How big a gap the correction has to close (a preview of baseline B3) |

The bindings in `Llama.cs` follow `llama.h` and `ggml.h` at llama.cpp commit 33aeb17, saved in `..\vendor\llama.cpp-33aeb17`. They check the struct layouts against the DLL's own defaults before use.

### MoE results on this PC, 28 Nov 2026

The full report is `..\results\20261128-210404-moe-novel\killtests-report.md`. A first run on a corpus with memorized public text is in `..\results\20261128-200329-moe\`.

Routing and correction size, from 3,669 tokens through all 40 MoE layers (reference Q4_K_M, coarse tier UD-IQ2_XXS). The first run's figures are in brackets:

| Test | Result | Verdict |
| --- | --- | --- |
| K4 gate weight in the top 2 of 8 experts | 40.3% on average, 37-44% by layer [41.0%]; top 1: 24%, top 3: 54%, top 4: 65% | Routing is flat: below my 50% early-warning line (the brief sets none) |
| K5a coarse error removed by correcting the top 2 | 70% of the squared error, 63-85% by layer [73%]; top 1: 50%, top 3: 82%, top 4: 89%. Equal-size errors would give 56% | Most of the error is fixable at r = 2: the top experts carry larger errors than their gate share |
| K5b correction size | The top-2 correction is 31% of the routed expert output and 5.8% of the residual stream. Per expert, IQ2 and Q4 outputs differ by 47% | Context for the lag test |
| K5c routed error | 39% of the routed output uncorrected; 24% after correcting the top 2, 19% after the top 3, 16% after the top 4 | Context |
| K5c quality of the coarse tier alone | Mean KL 0.069 nats from Q4_K_M (median 0.018), 90.3% top-1 agreement, perplexity 3.55 -> 3.79. By document, KL is 0.08 (README), 0.09 (Python), 0.06 (C#) and 0.02 (the model's own chat reply) [0.17 overall, inflated by memorized text] | The gap the correction has to close |

All four documents agree within a few points on K4 and K5. The tool's Q4 expert outputs match llama.cpp's own within 2.4%, the size of llama.cpp's 8-bit activation rounding on the CPU, and the routed outputs' norms agree within 0.02%.

Real decode speeds on the B580 (llama-server, Vulkan, greedy decoding, 192 tokens, median of 3). "Shared" is GPU memory that Windows placed in system RAM:

| Configuration | Tokens/s | VRAM / shared (GiB) |
| --- | --- | --- |
| Coarse tier, all experts on the GPU | 14.8 | 8.07 / 1.96 (spills) |
| Coarse tier, experts of 4 / 8 / 12 / 16 layers on the CPU | 22.6 / 49.8 / 42.8 / 37.9 | 4 spills 1.02; 8, 12 and 16 do not spill |
| Q4_K_M, llama.cpp's default `--fit` | 4.6 | 8.22 / 2.02 (spills) |
| Q4_K_M, `--n-cpu-moe` 26 / 28 / 32 | 29.8 / 26.6 / 26.8 | 8.78, 7.87, 6.02 / none |
| Q4_K_M, `--cpu-moe` (all experts on the CPU) | 23.1 | 2.39 / none |
| Q4_K_M, `--cpu-moe --moe-cache-mib 5120` (stock PCIe expert cache) | 8.5 | 5.53 / 1.98 |

| Test | Result | Verdict |
| --- | --- | --- |
| K7 does the coarse tier fit in VRAM? | Fully resident it allocates 10.0 GiB. The largest spill-free run kept 8.8 GiB in VRAM; above that, Windows moves the excess to system RAM and the GPU reads it over PCIe. All on the GPU, 2.0 GiB spilled and decode fell to 14.8 tokens/s | Does not fit on this desktop: about 1.3 GiB over |
| K1d hand-off inside the MoE graph | 111 us per hand-off (a CPU island per layer adds 8.9 ms per token over 80 hand-offs, on a spill-free configuration) | Premise survives, same as the dense probe |
| K3 with the real per-layer time | 285 us of GPU time per coarse layer: 13.8 ms per token fully resident, extrapolated from the spill-free runs with 8, 12 and 16 layers' experts on the CPU (20.1, 23.4, 26.4 ms; +0.79 ms per layer), minus the output head | The lag needs only L >= 1, even with semaphores |
| K3d CPU cost per Q4 expert in llama.cpp | Decode grows 0.62 ms per Q4 layer moved to the CPU. Net of GPU expert time and two hand-offs, that is about 65 us per expert, against 44 us to stream its bytes | r up to 4 fits in a 285 us layer |
| K1c synchronous correction | Adds 12.4 ms per token to a 13.8 ms token | 1.9x slower if synchronous, so the brief's H4 (at least 25%) should hold |
| K6 headroom over stock offload | Coarse tier alone: 72.6 tokens/s if it fit, 49.8 as it fits today, against 29.8 for the best stock Q4_K_M offload (B1, `--n-cpu-moe 26`) | 2.44x if it fit, 1.67x today, before the corrections' CPU work. The brief's bar is 1.5x |

What this changes:

- **The 12 GB budget is about 9 GB here.** With the Windows desktop on the B580, llama-server kept at most 8.8 GiB resident. The coarse tier needs about 1.3 GiB less, or the display moved to the CPU's integrated graphics (untested). The brief's memory math also ran low: the coarse experts take 8.98 GB (IQ2_S down projections) against 8.31 GB planned, and Q4_K_M's non-expert tensors 2.0 GB on the GPU against 1.4 GB.
- **llama.cpp's automatic `--fit` is a trap on this PC.** It sees 11.3 GiB free, spills 2 GiB, and runs at 4.6 tokens/s, 6.5x slower than `--n-cpu-moe 26`.
- **Routing is flatter than the thesis assumed, but the errors are not.** The top 2 of 8 experts carry 40% of the gate weight, yet 70% of the squared error, because higher-gated experts have larger outputs. Since the CPU keeps pace up to r = 3 or 4 (82% or 89% of the error), r = 3 looks like a better default than r = 2.
- **The lag is cheap to hide in time, but not in quality.** A coarse layer takes 285 us on the GPU, more than twice the 133 us the bandwidth estimate gave, so one layer of lag covers the 206 us semaphore chain. The lag emulator below shows that this delay costs too much quality.
- **The stock expert cache (B2) is the slow path, as K2 predicted.** Uploading missed experts over PCIe makes it 3.5x slower than plain `--n-cpu-moe`. This build also has `--moe-cache-cpu-share`, which computes a share of the misses on the CPU, a close relative of this design worth testing as a baseline.

## Lag emulator (weeks 2-3)

The emulator answers the brief's H1: does a correction that arrives L layers late still work? It does not. At r = 2, a one-layer lag raises KL by 68% over synchronous correction, against H1's +10% and the +25% falsification line.

```powershell
.\run-moe-emulator.ps1
```

That builds the hybrid model once and captures reference logits, then sweeps the settings. Each pass takes about 2.5 minutes, and the default 12 settings take about 35 minutes. `-Configs '0:0,2:0,2:1'` picks others.

| Step | What it does |
| --- | --- |
| `KillTests moe-hybrid` | Writes Q4_K_M with only its routed experts replaced by the coarse ones (`E:\llm-models\killtests\Qwen3.5-35B-A3B-Q4_K_M-experts-UD-IQ2_XXS.gguf`, 11.5 GB: 8.98 GB of experts, 2.54 GB of the rest). The only difference from the reference is then the experts, as the brief's design specifies |
| `KillTests moe-capture --chat-tokens 960` | Q4_K_M reference logits on four documents of exactly 1024 tokens, so each pass is one batch and the Q4 experts are read once per pass |
| `KillTests moe-emulate` | Runs the hybrid on the CPU. At each MoE layer, the eval callback takes llama.cpp's own coarse expert outputs and computes the Q4 outputs of the r highest-gated experts from the Q4_K_M file. It writes the gate-weighted difference into the routed output L layers later; corrections still pending at the last layer are added there. Each setting is scored by KL against the reference |

Results, 28 Nov 2026 (4,096 tokens, reference perplexity 3.162; full table in `..\results\20261128-223212-moe-emulate\killtests-report.md`). Mean KL divergence from Q4_K_M, in nats:

| Experts corrected (r) | L = 0 | L = 1 | L = 2 |
| --- | --- | --- | --- |
| 0 (coarse tier alone) | 0.0617 | | |
| 1 | 0.0291 | | |
| 2 | 0.0187 | 0.0313 (+68%) | 0.0399 (+113%) |
| 3 | 0.0128 | 0.0267 (+108%) | 0.0371 (+190%) |
| 4 | 0.0087 | 0.0228 (+161%) | |
| 8 | 0.0022 | 0.0205 | |

- **The emulator checks out.** With every expert corrected on time it lands within 0.0022 nats of the reference: perplexity 3.161 against 3.162, 98% top-1 agreement. That residual is its own floor, 32-bit Q4 experts against llama.cpp's 8-bit activations.
- **Synchronous correction recovers what K5 predicted.** It closes 53%, 70%, 79% and 86% of the coarse tier's gap at r = 1 to 4, against 50%, 70%, 82% and 89% of the squared error in K5a.
- **The lag costs a roughly fixed 0.013-0.018 nats per layer of delay, whatever r is.** All 8 experts one layer late are no better than 2 on time, and the pattern holds in each of the four documents.
- **So the deferral as designed fails.** Synchronous correction is the quality route, and at today's 222 us round trips it costs 1.9x in speed. In-shader polling, below, cuts the round trip to 4.9 us.

## In-shader polling (K1e, K3b)

The polling test answers whether a CPU-GPU round trip on Arc can get under the 10 us kill line. It can: 4.9 us for the brief's 8 KB round trip, 45x less than llama.cpp's 222 us. A compute shader is already running and spins, with atomic loads, on a flag the CPU writes into VRAM through Resizable BAR. It answers by writing a flag the CPU spins on. No queue submission is on the critical path.

```powershell
.\bin\Release\net8.0\KillTests.exe poll --out ..\results\20261128-182754
```

The shader is assembled by hand in `SpirV.cs`, since this PC has no shader compiler. Each wait gives up after 200,000 polls, so a missed write ends the dispatch long before Windows' 2-second GPU timeout. The run takes about a second, and `poll` merges into an existing `results.json`.

| Placement (2,000 round trips each) | Median | p99 |
| --- | --- | --- |
| 8 KB payload and flag in VRAM, answer in system RAM | 4.9 us | 5.4 us |
| Same, buffers decorated Coherent | 5.0 us | 5.6 us |
| Flag only, CPU flag in VRAM, GPU flag in system RAM | 2.9 us | 3.5 us |
| Flag only, both flags in VRAM | 2.7 us | 2.8 us |
| CPU flag in cached or uncached system RAM | failed | |

- **The data arrives intact.** In all 4,000 payload round trips, the three payload words the GPU read back after each flag were fresh, with or without the Coherent decoration.
- **The CPU's flag must live in VRAM.** Written to system RAM, cached or not, the GPU never saw the update, or stopped seeing it after a few waits; the GPU apparently caches system memory reads. The GPU's answer can go to system RAM, where the CPU polls its own cache.
- **This meets the brief's own falsifier.** Its premise was that an 8 KB round trip costs more than 10 us. With polling, the lag is not needed for speed, and the emulator showed it hurts quality.
- **Projection (K1f):** synchronous correction at r = 2 with polling hand-offs and llama.cpp's CPU expert cost (about 65 us per Q4 expert) would add 1.4 ms to a 13.8 ms token. That assumes the CPU works alongside the GPU's roughly 100 us of coarse experts in each layer, and gives 91% of lag-free speed, past the brief's 90% test for "the lag is unnecessary". If the CPU only starts after them, it adds 5.4 ms and gives 72%. This is not built or measured end to end.

The design therefore turns into synchronous correction, close to RapidMoE, with polling hand-offs and CPU work overlapped inside each layer. The week-4 prototype below builds that in llama.cpp and measures it.

## Building llama.cpp for the prototype

The source is at `E:\llama.cpp-killtests`, at commit 33aeb17, the same commit LM Studio's engine is built from. It sits at a short path because llama.cpp's tree runs past Windows' 260-character path limit under deep folders. Building it needs Visual Studio 2022 Build Tools (C++ workload) and the Vulkan SDK, both installed with winget on 29 Nov 2026.

```powershell
.\build-llama.ps1
```

That takes under 4 minutes. It builds `llama-server`, `llama-bench` and `llama-cli` into `E:\llama.cpp-killtests\build-vulkan\bin`, with MSVC, Ninja, the Vulkan backend and native CPU flags. It runs Visual Studio's `vcvars64.bat` from a minimal PATH, because a PATH entry with a stray quote breaks that script.

Checked against LM Studio's engine with the same probes, 29 Nov 2026 (`..\results\20261129-115514-own-build`):

| Measurement | LM Studio engine | This build |
| --- | --- | --- |
| Qwen3.5-9B decode | 17.25 ms per token | 17.43 ms per token |
| CPU-GPU hand-off in the graph | 111 us | 114 us |
| Coarse 35B, 8 layers' experts on the CPU | 20.08 ms per token | 20.49 ms per token |

All three agree within about 2%, so a prototype built from this tree can be compared directly with the earlier measurements. Every probe script takes `-ServerDir E:\llama.cpp-killtests\build-vulkan\bin`.

## Synchronous-correction prototype (week 4)

The prototype puts the design inside llama.cpp's Vulkan backend. The GPU runs every routed expert from the coarse 2-bit copy. In each MoE layer of a decode step:

1. Right after the router, a small shader (`kt_export.comp`) copies the layer's expert input, its 8 chosen experts and their gates (8.3 KB) into host memory. Each of its 64 invocations then stores a sequence number into its own trailer word, so the CPU knows the whole request has landed.
2. A CPU worker spinning on that memory picks the r highest-gated experts. It computes them at Q4 from the memory-mapped Q4_K_M file with ggml-cpu's own dot-product kernels, and writes their gated sum into VRAM through Resizable BAR.
3. Meanwhile the GPU runs the coarse experts and the shared expert. Just before the routed output is used, a second shader (`kt_apply.comp`) spins on the answer's sequence number in VRAM, then swaps the coarse contributions of those r experts for the CPU's Q4 ones. If no answer comes within its poll budget (about 25 ms), the layer keeps its coarse output.

No queue submission or fence is on the path, so the hand-off is the in-shader polling of K1e. The hooks find each layer's tensors by name (`attn_post_norm`, `ffn_moe_topk`, `ffn_moe_weights_norm`, `ffn_moe_weighted`, `ffn_moe_out`), so llama.cpp's graph and op set are untouched. Layers whose experts run on the CPU backend (`--n-cpu-moe`) are skipped, and so is any ubatch above 16 tokens (prompt processing stays coarse, unless `LLAMA_KT_PREFILL` gives it the Q4 experts: see *Exact-Q4 prompts* below).

The code is `ggml-vulkan-kt.cpp` and the two shaders in `E:\llama.cpp-killtests\ggml\src\ggml-vulkan`, plus about 30 lines of hooks; `prototype\llama-kt.patch` holds all of it against commit 33aeb17. It is switched on by environment variables, so `llama-server`, `llama-bench` and `llama-cli` all run it unchanged:

| Variable | Meaning |
| --- | --- |
| `LLAMA_KT_Q4` | GGUF whose `blk.N.ffn_{gate,up,down}_exps` correct the coarse experts (required) |
| `LLAMA_KT_R` | experts corrected per token and layer (default 2; 0 turns the hooks off) |
| `LLAMA_KT_THREADS` | CPU threads computing them (default 8; 7 is best for r = 3 on this PC) |
| `LLAMA_KT_LAYERS` | layers to correct, e.g. `8-39` (default all) |
| `LLAMA_KT_PREFETCH` | 1 reads those layers' Q4 experts into RAM in the background at start-up, 2 before the first token, 0 never |
| `LLAMA_KT_DRY` | 1 runs every hand-off but corrects nothing, which measures the overhead |
| `LLAMA_KT_POLLS`, `LLAMA_KT_MAX_T`, `LLAMA_KT_SPIN_US`, `LLAMA_KT_LOCK`, `LLAMA_KT_AFFINITY` | poll budget, largest corrected ubatch, idle spin before CPU threads sleep, locking the Q4 experts in RAM, pinning the CPU threads one per physical core |
| `LLAMA_KT_PREFILL`, `LLAMA_KT_PREFILL_Q4`, `LLAMA_KT_PREFILL_MIN` | 1 gives ubatches of at least `_MIN` tokens (default 32) the routed experts of the `_Q4` GGUF (default `LLAMA_KT_Q4`), copied to the GPU for each batch |
| `LLAMA_KT_PREDICT` | after each one-token request, prefetch the K experts the next layer's router predicts into the CPU caches (default 4; 0 turns it off) |
| `LLAMA_KT_FAST_DOWN` | 1 (default) runs Q5_K down projections on the worker's own AVX2 kernel, 0 on ggml-cpu's |

At exit it prints its counters: requests, CPU time per request, GPU polls and timeouts.

```powershell
.\run-kt-quality.ps1
```

```powershell
.\run-kt-speed.ps1
```

`run-kt-quality.ps1` runs `KillTests moe-proto`: the hybrid model on the GPU through this build, decoding the emulator's four documents one token at a time, and scoring each r by KL against the same Q4_K_M reference. `-Echo` corrects with the hybrid's own coarse experts instead, so every swap should be a no-op up to rounding. `run-kt-speed.ps1` runs llama-bench decode on the coarse model with the prototype off, dry, and at r = 1 to 4.

### Prototype quality, 29 Nov 2026

All 40 layers on the GPU do not fit this PC. The hybrid spills out of VRAM into system RAM, and that spill plus 19.5 GB of Q4 experts overflows 32 GB, so requests took 17 ms each. The runs therefore keep the routed experts of layers 0-7 on the CPU (`--n-cpu-moe 8`), and the prototype corrects layers 8-39. The emulator was rerun correcting the same 32 layers. Both decode the same 4,096 tokens. Mean KL from Q4_K_M, in nats (`..\results\20261129-130224-kt-quality`, `..\results\20261129-emulate-layers8-39`):

| r | Prototype, on the GPU | Emulator, same layers | Layers answered in time | CPU time per request, median (p99) |
| --- | --- | --- | --- | --- |
| 0 | 0.0611 | 0.0617 | | |
| 2 | 0.0249 | 0.0247 | 97.4% | 138 us (302 us) |
| 3 | 0.0201 | 0.0197 | 99.2% | 200 us (252 us) |
| 8 | 0.0120 | 0.0117 | 98.0% | 517 us (609 us) |

- **The prototype reproduces the emulator.** Every r agrees within 0.0004 nats, and every document within 0.0011, although one runs on the GPU and the other on the CPU. Top-1 agreement is 93.8, 94.7 and 96.1%, against 93.9, 94.5 and 96.3%.
- **The echo check passes.** Correcting all 8 experts per layer with the hybrid's own coarse weights (256 tokens) moved KL from 0.0689 to 0.0694 and perplexity from 18.05 to 17.99. The swap is a no-op up to rounding, as it should be, and all 8,128 hand-offs were answered.
- **Leaving 8 layers coarse costs 0.006-0.010 nats.** On all 40 layers the emulator gave 0.0187, 0.0128 and 0.0022. Here r = 2 closes 59% of the coarse tier's gap, against 70% when every layer is corrected.
- **A typical request is fast; a few are not.** At r = 2 a request takes 138 us at the median, close to K3d's 2 x 65 us, and the GPU waited a median of 216 polls for the answer. Rare stalls of up to 0.17 s ran past the 25 ms poll budget on 1-3% of layers, which kept their coarse output. They were page faults: this run memory-mapped the model, and the model and the 15.6 GB of Q4 experts did not both fit in RAM. With the model loaded by direct I/O (the UD-IQ2_XXS run below) no request timed out.

### Prototype speed, 29 Nov 2026

llama-bench decode of 128 tokens, mean of 3 runs. The model is the coarse UD-IQ2_XXS with the experts of layers 0-7 on the CPU, the configuration the speed table above ran at 49.8 tokens/s; the prototype corrects the other 32 layers from Q4_K_M, with 6 CPU threads unless noted. The model is read into memory rather than memory-mapped (`-lm none` or `-lm dio`, see below). Every row answered 100% of its 12,288 layer hand-offs in time (`..\results\20261129-kt-speed-nommap`, `..\results\20261129-kt-speed-pool`, `..\results\20261129-kt-speed-b1`):

| Configuration | Tokens/s | vs coarse tier alone | CPU time per request | GPU wait per layer (mean polls) |
| --- | --- | --- | --- | --- |
| Coarse tier alone (prototype off) | 49.87 | 100% | | |
| Hand-off only, nothing corrected | 47.93 | 96.1% | 0.5 us | 9 |
| r = 1 | 48.92 | 98.1% | 81 us | 2 |
| r = 2 | 46.46 | 93.2% | 141 us | 203 |
| r = 2, 8 threads | 47.57 | 95.4% | 132 us | 133 |
| r = 3 | 42.68 | 85.6% | 204 us | 613 |
| r = 3, 8 threads | 43.69 | 87.6% | 188 us | 504 |
| r = 3, 8 threads pinned one per core | 45.19 | 90.6% | 189 us | 509 |
| r = 4 | 39.28 | 78.8% | 266 us | 1,025 |
| Stock Q4_K_M offload, `--n-cpu-moe 26` (B1) | 28.65 | 57.5% | | |

Quality in the same configuration (UD-IQ2_XXS, layers 8-39 corrected, the same 4,096 tokens, model read with direct I/O; `..\results\20261129-kt-quality-ud`):

| r | Mean KL from Q4_K_M | Top-1 agreement | Perplexity (reference 3.162) |
| --- | --- | --- | --- |
| 0 | 0.0655 | 90.9% | 3.363 |
| 2 | 0.0285 | 93.3% | 3.226 |
| 3 | 0.0243 | 93.7% | 3.201 |
| 8 | 0.0162 | 94.7% | 3.168 |

All 393,024 hand-offs of the three corrected passes were answered in time: with the model out of the file cache, the stalls of the hybrid run did not recur (worst request 1.4 ms). UD-IQ2_XXS's non-expert tensors are not Q4_K_M's, so even r = 8 stays above the hybrid's 0.0120.

- **Synchronous correction is cheap while the CPU keeps up.** After each hand-off the GPU still has about 100 us of work: the coarse experts and the shared expert. A request that finishes inside that window costs only the hand-off. So r = 2 keeps 93-95% of the coarse tier's speed, past K1f's 91% projection and the brief's 90% test for "the lag is unnecessary". H4 (synchronous at least 25% slower than the lag) is falsified.
- **Past the window, each expert adds its CPU time.** A Q4 expert takes about 70 us on 6 threads, about 28 GB/s of DRAM reads, two-thirds of what K2b measured. r = 3 waits about 100 us per layer and keeps 86-91%; r = 4 keeps 79%.
- **The hand-off itself costs 12-25 us per layer**, 0.4-0.8 ms per token over 32 layers (export, apply and their two barriers), against 222 us per round trip through llama.cpp's own CPU-GPU split.
- **Against stock offload, the prototype is 1.6x faster at r = 2** (46.5-47.6 against 28.65 tokens/s, at KL 0.029) and 1.5-1.6x at r = 3 (KL 0.024). B1 is the reference itself, so its KL is 0. Without corrections the coarse tier is 1.7x faster at KL 0.066, so r = 2 removes 56% of that gap for 5-7% of the speed.
- **Thread placement matters.** llama.cpp's own CPU pool spinning between graphs (`--poll 50`, its default) helps more than it competes: r = 2 ran at 44.8 tokens/s with `--poll 0`. Pinning the worker's 8 threads one per physical core lifted r = 3 from 43.7 to 45.2.
- **Memory is the binding constraint on this PC.** The Q4 experts of the corrected layers must sit in RAM: 15.6 GB for 32 layers. With the model memory-mapped from this PC's hard disk, reading them pushed the CPU layers' pages out and decode fell to 7.5 tokens/s; reading the model into memory fixed it. The hybrid, whose non-expert tensors are Q4_K_M, takes 10.2 GB of VRAM at `--n-cpu-moe 8` and still paged with the prototype (0.8 tokens/s), so its corrected speed is not measured (45.37 tokens/s with the prototype off). Locking the experts in RAM (`LLAMA_KT_LOCK=1`) failed: Windows refused the 16 GB minimum working set it needs.

### Tuning the CPU side, 30 Nov 2026

```powershell
.\bin\Release\net8.0\KillTests.exe moe-kt-bench --engine E:\llama.cpp-killtests\build-vulkan\bin --model D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf --out ..\results\mine --ncmoe 8 --configs 1,2,3,4 --sweep 0:0:0:6,1024:0:1:8
```

`moe-kt-bench` times the CPU work alone, with no model and no GPU: 3,000 one-token requests per setting on random layers and experts, so the weights stream from DRAM as they do in decode. Each `--sweep` entry is prefetch bytes, merged phases, pinning and threads. Mean us per request (`..\results\20261130-kt-cpu-bench`; repeat runs vary by about 10 us):

| Setting | r = 1 | r = 2 | r = 3 | r = 4 |
| --- | --- | --- | --- | --- |
| 6 threads, unpinned (the runs above) | 73 | 141 | 198 | 280 |
| 8 threads, unpinned, 2 KB prefetch | 77 | 142 | 196 | 252 |
| 8 threads pinned one per core, 2 KB prefetch | 63 | 105-110 | 157-168 | 245 |
| **8 threads pinned, 1 KB prefetch (now the default)** | **58** | **112** | **154** | **207** |
| 10 threads pinned, 2 KB prefetch | 66 | 123 | 178 | 234 |
| 12 threads pinned, 2 KB prefetch | 63 | 114 | 168 | 219 |
| 16 threads pinned, 2 KB prefetch | 64 | 121 | 193 | 269 |

- **Pinning one thread per physical core is the big win.** Unpinned, Windows often lets two worker threads share a core while another core idles; pinned, r = 3 drops from 196 to 154-168 us.
- **A software prefetch 1-2 KB ahead adds about 10%.** The hardware prefetcher stops at each 4 KB page, and the file mapping cannot use large pages.
- **More threads than cores only add contention.** All eight cores already stream weights at 37-40 GB/s in the gate/up and down passes, near the 43 GB/s this PC's DRAM delivers.
- **Small fixed costs mostly go.** Quantizing the input once for both gate and up halved that step to 2.5 us. Folding the activation into the gate/up pass (`LLAMA_KT_FUSE=1`) gained nothing.
- **r = 3 cannot fit the GPU's window on this RAM.** Its 5.8 MB of Q4 weights take 135 us even at the full 43 GB/s, against about 100 us of GPU work to hide behind. Tuning shrinks the wait; it cannot remove it.
- **A start-up race in the worker's thread pool is fixed.** A job posted before a new thread first ran was missed by that thread, which would hang the request; the benchmark hit it at 12 threads.

Decode with the tuned worker, the same llama-bench setup as the table above (`..\results\20261130-kt-speed-tuned`):

| Configuration | 29 Nov, 6 free threads | 30 Nov, 8 pinned threads, 1 KB prefetch | vs coarse tier alone | CPU time per request |
| --- | --- | --- | --- | --- |
| Coarse tier alone (prototype off) | 49.87 | 50.24 | 100% | |
| Hand-off only, nothing corrected | 47.93 | 49.06 | 97.7% | 0.5 us |
| r = 1 | 48.92 | 49.58 | 98.7% | 65 us (was 81) |
| r = 2 | 46.46 | 49.25 | 98.0% | 118 us (was 141) |
| r = 3 | 42.68 | 44.38; 45.12 with 7 threads | 88.3%; 89.8% | 181 us; 169 us (was 204) |
| r = 4 | 39.28 | 40.98 | 81.6% | 232 us (was 266) |

- **r = 2 now costs 2%.** Its CPU time dropped to about the GPU's window, so the GPU barely waits (93 polls per layer on average, against 203). That is 1.7x the stock offload's 28.65 tokens/s at KL 0.029.
- **r = 3 gains 4-6 points and stops at about 90%.** Inside a real decode it runs 15-25 us slower than in the CPU-only benchmark. With 8 worker threads, the core llama.cpp's main thread and its own CPU pool use is contended: the short activation step took 10 us instead of 3. Leaving core 0 alone (7 threads) is faster and steadier.

- **llama.cpp's own pool setting no longer matters.** With `--poll 0` (`..\results\20261130-kt-speed-poll0`) the coarse tier ran at 49.83, r = 2 at 49.21 (98.8%), r = 3 with 7 threads at 44.73 (89.8%) and with 8 at 44.44: the same ratios as the default `--poll 50`. 
- **Confining llama.cpp's threads to each core's second logical processor (`--cpu-mask 0xAAAA --cpu-strict 1`) speeds up the coarse tier, and in the steadier runs the prototype too, but masked runs swing more.** Masked, the coarse tier ran at 53.4-55.4 tokens/s (`..\results\20261130-kt-speed-mask`, `..\results\20261130-kt-speed-mask2`). With 7 worker threads, r = 2 ran at 51.35 (+-0.06) in one run and 47.3 (+-4.8) in another, r = 3 at 46.5-47.5 (the best absolute r = 3 so far) and r = 4 at 44.1; masked stock offload (B1) ran at 29.4 (`..\results\20261130-kt-speed-b1-mask`). The dry hand-off and r = 1 measured 48.2, below that r = 2, so the slow runs are noise of the setup rather than a fixed cost of the hand-off. A likely cause of the slow runs is the worker's idle threads spinning for 3 ms after each token's last layer, on the sibling logical processors of llama.cpp's pinned CPU-layer threads. Untested fixes: `LLAMA_KT_SPIN_US=500`, or putting the worker to sleep after the last corrected layer of each token. The server launcher uses the mask, because its steady runs are the fastest.

### More layers, prompts and long context, 30 Nov

```powershell
$ud = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf'
.\run-kt-quality.ps1 -Hybrid $ud -NCpuMoe 4 -Configs 0,2,3
.\run-kt-quality.ps1 -Hybrid $ud -NCpuMoe 4 -Configs 0,2 -Prefix 512 -PrefixChunk 16
```

The reference capture was rebuilt in `E:\llama.cpp-killtests\kt-work`, outside `%TEMP%`, where the first one had been cleaned away: `KillTests moe-capture` with `--engine E:\llama.cpp-killtests\build-vulkan\bin` on the same four documents (`..\results\20261130-kt-capture`). At 8 CPU layers it reproduces the earlier KL: 0.0285 and 0.0244 at r = 2 and 3, against 0.0285 and 0.0243.

`moe-proto --prefix P --prefix-chunk N` runs the first P tokens of each document as a prompt, in batches of N, and scores only the tokens decoded after them. The prototype corrects batches of up to 16 tokens (`LLAMA_KT_MAX_T`, at most 48); larger batches run coarse, as a server's prompt does.

Corrected layers. KL over all 4,096 positions decoded one at a time (`..\results\20261130-kt-e1-ncmoe8`, `-ncmoe4`, `-ncmoe2`); speeds from llama-server at 32K context after a 19K-token prompt, r = 2:

| Expert layers on the CPU | Layers corrected | KL, r = 0 | KL, r = 2 | KL, r = 3 | Tokens/s | GPU memory at 32K |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 32 | | 0.0285 | 0.0244 | 44.4 | 9.86 GB |
| 6 | 34 | | | | 49.0 | 10.28 GB |
| 4 (launcher default) | 36 | 0.0659 | 0.0264 | 0.0211 | 53.0 | 10.69 GB |
| 2 | 38 | | 0.0235 | 0.0178 | 57.5 | 11.06 GB |

Prompt processing, 4 CPU layers: a 512-token prompt, then the next 512 tokens of each document scored (`..\results\20261130-kt-e2-prompt-t1`, `-ub16`, `-batch`). Mean KL, then KL by distance from the prompt's end:

| Prompt processed as | r | Mean KL | 0-15 | 16-63 | 64-255 | 256-511 |
| --- | --- | --- | --- | --- | --- | --- |
| One token at a time (corrected) | 0 | 0.0726 | 0.0501 | 0.0578 | 0.0812 | 0.0704 |
| One token at a time (corrected) | 2 | 0.0293 | 0.0326 | 0.0354 | 0.0254 | 0.0308 |
| 16-token batches (corrected) | 2 | 0.0293 | 0.0324 | 0.0351 | 0.0249 | 0.0313 |
| One 512-token batch (coarse) | 0 | 0.0729 | 0.0493 | 0.0593 | 0.0821 | 0.0700 |
| One 512-token batch (coarse) | 2 | 0.0351 | 0.0284 | 0.0447 | 0.0345 | 0.0341 |

Prefill speed, llama-bench with `-lm dio -fa 1`, a 4,096-token prompt unless noted (`..\results\20261130-kt-prefill`):

| Configuration | Batch | Tokens/s |
| --- | --- | --- |
| Coarse tier, 4 CPU layers | 512 | 1,269 |
| Coarse tier, 4 CPU layers | 2,048 | 2,238 |
| Corrected, r = 2, 4 CPU layers | 16 | 133 |
| Corrected, r = 2, `LLAMA_KT_MAX_T=48` | 48 | 181 |
| B1, stock Q4_K_M, `--n-cpu-moe 26` | 512 | 260 |
| B1, stock Q4_K_M, `--n-cpu-moe 26` | 2,048 | 707 |
| B1, stock Q4_K_M, `--n-cpu-moe 30` | 2,048 | 663 |
| Coarse tier, 32K prompt | 2,048 | 1,810 |
| B1, `--n-cpu-moe 30`, 32K prompt | 2,048 | 608 |

- **More corrected layers help, the first ones most.** Correcting layers 2-3 cut r = 2's KL by 11%, layers 4-7 together by 7%. Each layer moved back to the GPU also saves about 0.65 ms per token, so 4 CPU layers is both faster and closer to Q4 than 8. Two leave under 1 GB of VRAM free at 32K.
- **A coarse prompt keeps 87% of the correction's gain** on the tokens that follow (0.0729 to 0.0351, against 0.0726 to 0.0293 with a corrected prompt). The loss does not wash out: 36% above the corrected prompt's KL 64-255 tokens later, 11% at 256-511. The 10 full-attention layers keep reading the prompt's coarse keys and values.
- **Corrected 16-token batches are exact but slow.** They match one-token decoding (0.0293), so the multi-token path is right. But 16-48 tokens touch 30-80 different experts per layer, each read from RAM at Q4, so prefill drops to 133-181 tokens/s.
- **H5's speed half passes:** at a 32K prompt the coarse tier prefills 3.0x faster than B1 (1,810 against 608 tokens/s). B1's 707 tokens/s at 4K shows what streaming Q4 experts over PCIe in 2,048-token batches achieves on this PC, the obvious route to corrected long prompts.
- **2,048-token prompt batches are 1.8x the server default's 512** (2,238 against 1,269 tokens/s) but peaked at 11.1 GB of VRAM at a 32K prompt with 4 CPU layers.
- **llama-bench must read the model with `-lm dio` when the prototype is on.** Memory-mapped, the model plus 15.6 GB of Q4 experts (8 CPU layers) left under 1 GB of RAM free and r = 2 fell to 26 tokens/s.

### Exact-Q4 prompts, 30 Nov

```powershell
$ud = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-UD-IQ2_XXS.gguf'
.\run-kt-quality.ps1 -Hybrid $ud -NCpuMoe 4 -Configs 0,2 -Prefix 512 -PrefixChunk 512 -ExactPrompt
```

With `LLAMA_KT_PREFILL=1`, every ubatch of at least 32 tokens takes its routed experts from the Q4_K_M file instead of the 2-bit copy. The file is mapped read-only (18.12 GiB for 40 layers) and its experts become host weights, so llama.cpp's op offload copies the experts each batch uses to the GPU, as stock CPU offload does. Decoding is unchanged: one-token steps keep the 2-bit experts and the CPU correction. The code is `load_tensors_kt_hq` in `llama-model.cpp` and a switch in `qwen35moe.cpp`.

Quality, 4 CPU layers: a 512-token prompt in one batch, then the next 512 tokens of each document scored as above (`..\results\20261130-kt-e2-prompt-exact`). Q4_K_M's own perplexity here is 2.917:

| Prompt processed as | KL, r = 0 | KL, r = 2 | Top-1 agreement, r = 2 | Perplexity, r = 2 |
| --- | --- | --- | --- | --- |
| One batch, 2-bit experts | 0.0729 | 0.0351 | 93.1% | 3.006 |
| One token at a time, corrected | 0.0726 | 0.0293 | 93.5% | 2.993 |
| One batch, Q4 experts | 0.0581 | 0.0233 | 93.9% | 2.972 |

The same holds for prompts alone. llama-perplexity over the moe-capture corpus scores 8 chunks of 512 tokens, each processed as one batch, with 4 CPU layers (`..\results\20261130-kt-prefill-pipelined`, `ppl-*`):
- 2-bit experts: 8.607
- Q4 experts: 8.023
- Q4_K_M itself, `--n-cpu-moe 26`: 7.930

So Q4 experts close 86% of the gap. The rest comes from UD-IQ2_XXS's non-expert tensors.

Prefill speed, llama-bench with `-lm dio -fa 1`, 4 CPU layers, a 4,096-token prompt (8,192 for the 4,096-token batch). Rows other than Q4 experts are from the table above (`..\results\20261130-kt-prefill-exact`, `..\results\20261130-kt-prefill-pipelined`):

| Prompt path | Batch 512 | Batch 2,048 | Batch 4,096 |
| --- | --- | --- | --- |
| 2-bit experts | 1,269 | 2,238 | |
| Q4 experts, single staging buffer | 123 | 391 | 620 |
| Q4 experts, staging ring | 208 | 597 | 935 |
| B1, stock Q4_K_M, `--n-cpu-moe 26` | 260 | 707 | |
| 2-bit, corrected, 16- and 48-token batches | 133 and 181 | | |

The expert copies set the speed. llama.cpp's copy callback uploads each run of consecutive experts a batch uses separately. At 2,048 tokens that is about 4,900 uploads per batch, of 1-3 MB each, 14.6 GB in all, 75% of the Q4 experts; at 512 tokens it is 11.9 GB. A file mapping is not pinned memory, so ggml-vulkan sent every upload through its single staging buffer: memcpy, submit, wait for the GPU, at 3.0 GB/s. `ggml_vk_upload_staged` now packs the uploads into a ring of four 16 MB pinned buffers. It submits a slot once it is half full, and waits only when the backend next uses the device: before computing a graph, synchronizing or recording an event. On the B580's copy engine, its separate transfer queue, uploads reach 5.0-5.5 GB/s, against 4.35 GB/s from the compute queue (4.4 GB/s in the 4,096-token run, with RAM short). memcpy runs at 9-10 GB/s, so the PCIe link is the limit. Per-chunk perplexities match the single staging buffer's to the last digit on both queues.

- **Q4 prompts beat even a corrected one.** KL at r = 2 falls 34% from a 2-bit prompt's 0.0351, to 0.0233, below the 0.0293 of a prompt decoded one token at a time with correction, because every expert of every prompt token is Q4, not only the top two.
- **4,096-token batches run at 935 tokens/s,** above stock offload's 707 at 2,048 and two-fifths of the 2-bit tier's 2,238. At 2,048 the staging ring gives 597, 1.5x the single buffer.
- **Short batches pay most of the copy.** 512 tokens already use 61% of the Q4 experts (11.9 GB, about 2.4 s of uploads), 2,048 use 75%. Up to roughly 500 tokens the corrected path's 181 tokens/s is faster (an estimate), but a server only corrects batches of up to 16-48 tokens. Timed below.
- **Memory:** the GPU peaked at 10.4 GB for the 4K prompt in 2,048-token batches and at 10.9 GB for 8K in 4,096-token batches (whole adapter, Windows' counters, no long context). The 18 GiB of mapped Q4 experts must stay in RAM; free RAM fell to 2.5 GB in the 4,096-token run.
- **Settings:** `GGML_VK_STAGED_UPLOAD=0` restores the single staging buffer; `GGML_VK_STAGED_QUEUE=compute` uses the compute queue; `GGML_VK_STAGED_CHUNK_MB`, `GGML_VK_STAGED_SLOTS` and `GGML_VK_STAGED_SUBMIT_KB` size the ring (a 4 MB submit size changed nothing); `GGML_VK_UPLOAD_STATS=1` prints the upload totals when the backend is freed.

In the server:

```powershell
.\run-kt-server.ps1 -ExactPrompt
```

`-ExactPrompt` sets the three variables, raises `-Ubatch` to 2,048 unless it is given, and leaves batches under `-ExactMin` tokens (default 256) on the 2-bit path. One prompt batch at `-ub 2048`, llama-bench, Q4 file in RAM (`..\results\20261130-kt-server-exact`, `short-exact-warm`, `coarse-short`):

| Prompt tokens | 32 | 64 | 128 | 256 | 512 | 1,024 |
| --- | --- | --- | --- | --- | --- | --- |
| Q4 experts, seconds | 1.2 | 1.4 | 1.6 | 2.0 | 2.3 | 2.8 |
| 2-bit experts, seconds | 0.19 | 0.21 | 0.24 | 0.30 | 0.39 | 0.56 |
| Q4 experts copied, GB | 4.8 | 6.4 | 7.7 | 9.7 | 11.2 | 13.0 |

The first run of that table came after the Q4_K_M reference had pushed the Q4 file out of RAM: re-read from the D: SSD, 32 tokens took 3.3 s. Smoke test of the launcher at 32K context, r = 2: real text from this folder, then two follow-up turns in the same chat. The 2-bit column ran with `-Ubatch 2048` (`srv-exact`, `srv-coarse-ub2048`):

| Turn | Tokens processed | Q4 prompts | 2-bit prompts |
| --- | --- | --- | --- |
| Five project files and a question | 23,485 | 50.5 s (466 tokens/s) | 12.8 s (1,830 tokens/s) |
| A one-line question | 291 | 2.9 s | 0.7 s |
| Two scripts and a question | 3,229 | 10.6 s (304 tokens/s) | 2.6 s (1,226 tokens/s) |
| Generation after each turn | | 47.3, 50.6, 51.1 tokens/s | 51.2, 51.1, 50.2 tokens/s |
| GPU memory peak | | 11.13 GB | 11.05 GB |

- **Follow-up turns re-process the previous answer.** The one-line question cost 291 tokens: the 256-token answer before it plus the question. llama-server resumes this model from a checkpoint at the end of the last prompt, as its recurrent layers cannot be rolled back. So most chat turns cross the 256-token threshold and pay 2-3 s with `-ExactPrompt`.
- **Generation is unchanged:** 50-51 tokens/s after both follow-ups. The first answer, right after the long Q4 prompt, ran at 47.3. Both runs' answers were coherent and similar.
- **Memory:** the Q4 prompts add 0.08 GB at the GPU's peak, 11.13 GB of 12. Free RAM fell to 3.5 GB, against 5.2 GB with 2-bit prompts.

### Long prompts, 30 Nov

```powershell
$q4 = 'D:\llm-models\unsloth\Qwen3.5-35B-A3B-GGUF\Qwen3.5-35B-A3B-Q4_K_M.gguf'
$long = 'E:\llama.cpp-killtests\kt-work-long'
$corpus = 'readme', 'probe', 'report', 'vk' | ForEach-Object { '--corpus'; "$long\corpus\long-$_.txt" }
.\bin\Release\net8.0\KillTests.exe moe-capture --engine E:\llama.cpp-killtests\build-vulkan\bin --model $q4 --work $long `
    --max-doc-tokens 16896 --logits-only --score-at 1024,4096,16384 --score-len 512 @corpus
.\run-kt-quality.ps1 -Hybrid $ud -NCpuMoe 4 -Configs 0,2 -Work $long -Prefix 16384 -Steps 16896 -PrefixChunk 2048 -ExactPrompt
```

Every KL above comes from documents of at most 1,024 tokens. `moe-capture --logits-only` keeps only the reference's top-40 logits, and with `--score-at` only in 512-token windows, so documents of any length fit; the per-layer capture would need about 11 GB per 17K tokens. The reference still runs on the CPU: 62 tokens/s, 18 minutes for 67,584 tokens. Four documents of 16,896 tokens were assembled from this folder's README, scripts and C# sources (`E:\llama.cpp-killtests\kt-work-long\corpus`) and scored in windows 1K, 4K and 16K tokens deep. Each run prompts with everything before the window in 2,048-token batches, then decodes its 512 tokens one at a time, 4 CPU layers (`..\results\20261130-kt-long-*`):

| Prompt depth | Prompt run on | KL, r = 0 | KL, r = 2 | r = 2, first 64 tokens | r = 2, tokens 64-511 | Perplexity, r = 2 (reference) |
| --- | --- | --- | --- | --- | --- | --- |
| 1K | 2-bit experts | 0.0598 | 0.0334 | 0.0312 | 0.0337 | 2.894 (2.843) |
| 1K | Q4 experts | 0.0478 | 0.0213 | 0.0181 | 0.0218 | 2.877 |
| 4K | 2-bit experts | 0.0545 | 0.0322 | 0.0413 | 0.0309 | 2.749 (2.670) |
| 4K | Q4 experts | 0.0431 | 0.0222 | 0.0222 | 0.0222 | 2.736 |
| 16K | 2-bit experts | 0.0438 | 0.0274 | 0.0489 | 0.0244 | 2.400 (2.359) |
| 16K | Q4 experts | 0.0356 | 0.0172 | 0.0253 | 0.0160 | 2.401 |

- **A 2-bit prompt costs no more when it is long.** At r = 2 it adds 0.0121, 0.0100 and 0.0102 to the KL at 1K, 4K and 16K: 45-59% above a Q4 prompt at every depth. The full-attention layers do not pile up the coarse keys and values, at least to 16K.
- **The cost lands on the first tokens after the prompt, and that part grows with depth.** In the first 64 tokens the 2-bit prompt adds 0.013, 0.019 and 0.024; over tokens 64-511 it adds 0.012, 0.009 and 0.008. Those first tokens are the start of the reply.
- **Correction keeps working at depth.** After Q4 prompts r = 2 cuts KL by 55%, 48% and 52% at 1K, 4K and 16K; after 2-bit prompts by 44%, 41% and 37%.
- **The floor is small.** Q4_K_M itself on the GPU (`--n-cpu-moe 30`, prototype off) scores 0.0026 at 1K and 0.0046 at 16K against the CPU reference, 0.0212 in the first 64 tokens at 16K, mostly from one document. GPU arithmetic is thus about a tenth of the r = 2 KL at 1K and a quarter at 16K.
- **Compare prompts at one depth, not depths.** KL falls with depth here because the deeper windows are easier code: the reference's perplexity drops from 2.84 to 2.36. Perplexity is too blunt for this test: at 16K the two prompts tie, at 2.400 and 2.401, while their KL differs by 59%.

### Predicted prefetch and a faster down kernel, 1 Dec

```powershell
.\run-kt-speed.ps1 -NCpuMoe 4 -Threads 7 -Reps 5 -Configs 'off,dryt7,r2t7,r2t7k4f,r3t7,r3t7k4f' -Extra '"-lm dio --cpu-mask 0xAAAA --cpu-strict 1"'
```

Faster arithmetic alone could not hide r = 3. In decode the worker already streamed its Q4 experts at 37-38 GB/s, close to this PC's 43 GB/s, and r = 3 reads 5.7 MB per layer: at least 133 us, against the GPU's window of about 100 us. But between layers the worker sat idle for about 195 us while the GPU finished the layer and ran the next attention.

`LLAMA_KT_PREDICT=K` (default 4) spends that time. After answering a one-token request for layer l, the worker applies layer l+1's router to layer l's expert input. It then prefetches the K experts that rank highest into L2 and L3, gate and up first, so the next request reads most of its weights from cache. A request that arrives early stops the prefetch where it is. The router rows are rescaled by the two layers' norm weights, since both inputs are RMS-normed residuals times a per-layer norm, and stored in Q8_0: 0.56 MB per layer, 18 us to read. Prefetching only moves data into the caches, so the results do not change.

How good the guess is, measured on the reference capture (4,096 tokens, layers 5-39):

| Experts prefetched (K) | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | --- | --- | --- | --- | --- | --- |
| Share of the actual top 2 found | 77% | 88% | 93% | 95% | 96% | 97% |
| Share of the actual top 3 found | 59% | 79% | 87% | 91% | 93% | 96% |

- The norm rescaling adds 0.3 points.
- The previous token's experts at the same layer are a poor guess: 32-45% of the top 3 at K = 3-6.
- The router two layers ahead finds 80% of the top 3 at K = 4.

With the weights in cache the work stops being bound by RAM. Then ggml-cpu's Q5_K dot product shows its cost on the down projection's 512-value rows: one call per row, a variable-count shift for each 32 values' fifth bit, and two horizontal adds per 256 values. `ggml-vulkan-kt-avx2.cpp` runs a thread's whole slice of rows in one call instead, with constant shifts and the mins summed in a vector. It is built with AVX2 and used when the CPU has AVX2, FMA and F16C (`LLAMA_KT_FAST_DOWN`, default 1). Its outputs differ from ggml-cpu's by at most 2.2e-7 of the largest value.

The CPU-only benchmark, 7 pinned threads, in us per one-token request (`..\results\20261201-kt-cpu-bench-*`). `LLAMA_KT_BENCH_WARM=1` loads each request's experts into the caches before timing it, the case of a perfect guess:

| Experts read from | Down kernel | r = 1 | r = 2 | r = 3 | r = 4 | Down pass at r = 3 |
| --- | --- | --- | --- | --- | --- | --- |
| RAM | ggml-cpu | 54 | 100 | 148 | 198 | 54 |
| RAM | own | 53 | 99 | 147 | 197 | 53 |
| Caches | ggml-cpu | 31 | 55 | 81 | 111 | 33 |
| Caches | own | 28 | 53 | 75 | 105 | 27 |

Decode, llama-bench as in the tables above but with 4 CPU layers, 7 worker threads and llama.cpp's threads on each core's second logical processor (the server launcher's setting), mean of 5 runs of 128 tokens (`..\results\20261201-kt-speed-predict3`):

| Configuration | Tokens/s | vs coarse tier alone | CPU time per request | GPU wait per layer (mean polls) |
| --- | --- | --- | --- | --- |
| Coarse tier alone (prototype off) | 62.93 | 100% | | |
| Hand-off only, nothing corrected | 61.45 | 97.6% | 0.6 us | 1 |
| r = 2 | 57.34 (+-2.49) | 91.1% | 112 us | 44 |
| r = 2, prediction and own down kernel | 58.69 | 93.3% | 83 us | 8 |
| r = 3 | 53.72 | 85.4% | 161 us | 312 |
| r = 3, prediction | 56.10 | 89.1% | 135 us | 149 |
| r = 3, prediction and own down kernel | 56.97 | 90.5% | 126 us | 94 |
| r = 4 (an earlier run the same day) | 47.66 (+-1.71) | | 217 us | 672 |
| r = 4, prediction and own down kernel | 51.88 | 82.4% | 173 us | 388 |

The r = 4 row without prediction comes from `..\results\20261201-kt-speed-predict2`, where r = 3 without prediction ran 1.5% slower than here. That run's plain r = 2 was disturbed by an analysis running at the same time and is not used. `..\results\20261201-kt-speed-predict4` ran while the PC was in use (even the coarse tier fell to 55 tokens/s) and is not reported.

Quality, `run-kt-quality.ps1 -Hybrid $ud -NCpuMoe 4 -KtThreads 7 -Configs 0,2,3` (`..\results\20261201-kt-quality-predict`, `-ggmldown`):

| r | 30 Nov | Prediction, ggml-cpu's down kernel | Prediction and own down kernel |
| --- | --- | --- | --- |
| 0 | 0.065927 | | 0.065927 |
| 2 | 0.026447 (1 hand-off timed out) | 0.026566 (2 timed out) | 0.026664 (3 timed out) |
| 3 | 0.021110 | 0.021110 | 0.021005 (3 timed out) |

- **The prefetch changes nothing.** With ggml-cpu's kernel and no timeouts, r = 3's KL equals 30 Nov's to every digit (0.021110241171974).
- **The own kernel's rounding moves KL by 0.5%.** Its outputs differ in the last bits, which can flip a few near-tied expert choices downstream; the GPU prototype and the CPU emulator, which also round differently, differed by up to 0.0004.
- **Timeouts make r = 2's runs differ.** A layer whose answer misses the 25 ms poll budget keeps its coarse output. 1-3 of 147,384 did in each run, 30 Nov's without prediction included. Today's worst requests took 36-68 ms against 4.5 ms on 30 Nov, and the 99th percentile at r = 2 ranged from 193 to 581 us across runs (145 us on 30 Nov). Whether prediction or today's other load on the PC caused that was not separated.

- **r = 3 now decodes 2.9% slower than r = 2, against 8.5% without prediction and the kernel.** They cut r = 3's CPU time from 161 to 126 us, and its extra time over the predicted r = 2 from 1.6 to 0.5 ms per token. r = 3's KL is 20% below r = 2's (0.0211 against 0.0264), so the server launcher now defaults to r = 3.
- **The guess finds the experts the worker computes:** 93.8% of them at r = 2 and 88.1% at r = 3, as the capture predicted.
- **Most prefetches are cut short.** Four experts are 7.6 MB, 173 us at full speed, and after the 18 us guess the next request usually arrives first: 63-65% of prefetches at r = 3 were stopped before they finished. Larger K only cuts more of them short. K = 5 and 6 were slower than K = 4 (55.7 and 56.4 against 57.2 tokens/s, in the first run).
- **At r = 2 the speed was already set elsewhere.** Its CPU work fit the GPU's window before (44 polls). Of r = 2's 6.7% below the coarse tier, the hand-off itself takes 2.4%, and the rest comes with the CPU work even when the GPU does not wait: the worker's streaming may slow llama.cpp's own CPU threads.
- **Prefetching the down rows during the gate/up pass hurt** (r = 3: 48.9 against 52.9 tokens/s, `..\results\20261201-kt-speed-predict2`): it slowed gate/up far more than it sped up down. Having each thread prefetch exactly the rows it computes gained nothing at 7 threads in the CPU-only benchmark (75.5 against 74.5 us at r = 3), so the worker does not do that either.
- **Never give the worker 8 threads with the server's CPU mask.** Its eighth thread lands on the logical processor of llama.cpp's main thread, and with prediction it stays busy: r = 3 fell to 21 tokens/s.

MoE caveats:

- K4 and K5 measure each layer in isolation, on the inputs the Q4_K_M model itself produced. They say how big the correction is, not what delaying it does.
- The corpus is small: four documents, about 3.6K tokens. The first run used Python's LICENSE.txt and heapq.py, which the model has memorized (reference perplexity 1.08 and 1.11). Those inflated the coarse tier's KL to 0.38 and 0.14 nats. The script now uses text written in this project.
- UD-IQ2_XXS is close to, not exactly, the brief's coarse tier. Its down projections are IQ2_S, and its non-expert tensors are not Q4_K_M's. That changes the sizes and the KL, but not K4 or K5, which use only the expert weights.
- The VRAM limit was measured with the Windows desktop running on the B580. Why Windows keeps no more than about 8.8 GiB resident was not established: dedicated use across the adapter stayed well under 12 GiB.
- The fully resident coarse time is extrapolated from three spill-free runs that fit a straight line well. K3d also assumes the GPU's Q4 expert time from the coarse model's achieved bandwidth.
- GPU memory figures are GiB, read from Windows' performance counters.

- The emulator's KL comes from 4,096 tokens of local text, the long-prompt KL from 6,144 tokens in windows up to 16K deep; the brief's benchmarks (MMLU-Pro, GPQA Diamond, LiveCodeBench) were not run.

### MMLU-Pro, stopped early, 1 Dec

`run-mmlu-pro.ps1` asked 1,400 of MMLU-Pro's 12,032 questions (100 per subject, seed 1) through llama-server: zero-shot, non-thinking, an instruction to keep the reasoning to a few sentences and end with "the answer is (X)", greedy decoding, at most 1,024 tokens, answers extracted as MMLU-Pro's own script does. Prompts ran on the 2-bit experts, the server's default without `-ExactPrompt`. The planned order was r = 3, the coarse tier, Q4_K_M offload and r = 2; the run was stopped at 13:08 after r = 3 had finished and the coarse tier had answered 392 (`..\results\20261201-mmlu-pro`, scores in `partial-score.txt`).

| Configuration | Questions | Accuracy | 95% interval | No answer | Cut off at 1,024 | Tokens per answer | s per question |
| --- | --- | --- | --- | --- | --- | --- | --- |
| r = 3 | 1,400 | 76.2% | 74.0-78.4% | 6 | 77 | 217 | 5.08 |
| r = 3, the 392 both answered | 392 | 76.5% | 72.2-80.6% | 0 | 19 | 208 | 5.58 |
| Coarse tier alone, the same 392 | 392 | 78.3% | 74.2-82.4% | 1 | 16 | 196 | 3.64 |

- **There is no reference yet.** Q4_K_M and r = 2 did not run, so neither the brief's 2% bar nor its "no practical gain" test can be judged. The runner resumes where it stopped: `.\run-mmlu-pro.ps1 -Configs coarse,q4km,r2 -Out ..\results\20261201-mmlu-pro`.
- **On the shared 392 questions the coarse tier scored 1.8 points higher than r = 3**, inside the noise (paired 95% interval -1.0 to +4.9 points; 20 questions right only without corrections, 13 only with them). Nothing yet shows the corrections' KL gain (0.066 to 0.021) in MMLU-Pro answers at this sample size.
- **Late corrections were rare.** The r = 3 server logged 1,000 corrections that missed their layer by the time it had applied 7.95 million, and fewer than 1,000 more over the rest of the run (the log keeps every late one up to 1,000, then every 1,000th): under 0.02%.
- **Speed in this run means little.** Other use of the PC slowed it: r = 3 decoded at 47.6 tokens/s on average and 51-54 in quiet stretches.
- **Deviations from the brief's plan:** 1,400 questions instead of 12,032, short non-thinking answers, zero-shot, 2-bit prompts. GPQA Diamond and LiveCodeBench were not run: only MMLU-Pro was downloaded.

### MMLU-Pro, all configurations, 2 Dec

The 2 Dec run finished the coarse tier and added Q4_K_M offload (`--n-cpu-moe 26`) and r = 2 on the same file and questions, then r = 3 on the current default file (Q2_K downs, merged gate/up) in `..\results\20261202-mmlu-pro-default-file`. Scores in `..\results\20261201-mmlu-pro\score-20261202.txt` and `score-20261202-vs-coarse.txt`:

| Configuration | Accuracy | 95% interval | Against Q4_K_M, points | Relative | Against the coarse tier, points | s per question |
| --- | --- | --- | --- | --- | --- | --- |
| Q4_K_M offload (B1) | 78.1% | 76.0-80.3% | | | | 9.08 |
| Coarse tier alone (B3) | 76.2% | 74.1-78.4% | -1.9 (-3.7 to -0.2) | -2.5% | | 3.78 |
| r = 2 | 75.9% | 73.6-78.1% | -2.3 (-3.9 to -0.7) | -2.9% | -0.4 (-1.8 to +1.1) | 4.29 |
| r = 3 | 76.2% | 74.0-78.4% | -1.9 (-3.6 to -0.3) | -2.5% | 0.0 (-1.6 to +1.5) | 5.08 |
| r = 3, default file | 75.9% | 73.6-78.1% | -2.2 (-3.9 to -0.5) | -2.8% | -0.3 (-2.1 to +1.4) | 4.11 |
| r = 3, default file, exact prompts (`r3x`) | 76.9% | 74.6-79.0% | -1.3 (-2.8 to +0.1) | -1.6% | +0.6 | 7.54 |

- **Every 2-bit configuration loses about 2 points to Q4_K_M, and the corrections win none of it back.** r = 3 and the coarse tier tie exactly (60 questions right only with corrections, 60 only without). The intervals against the coarse tier rule out a gain above 1.5 points, so at most three quarters of the 1.9-point gap; the point estimate is none.
- **H2 fails on this test:** r = 2 is 2.9% below Q4_K_M (relative), past the 2% bar, though its interval (0.9-5.0%) does not exclude it. The coarse tier alone is no worse.
- **KL and MMLU-Pro disagree.** r = 3 cuts KL from 0.066 to 0.021 (to 0.020 on the default file), yet the answers do not move. One difference between the runs: Q4_K_M read each question with Q4 experts, the others with 2-bit ones (median prompt 225 tokens, below `-ExactPrompt`'s 256 minimum), and a coarse prompt keeps its error in the cache.
- **Exact prompts close about 40% of the gap, but not provably.** `r3x` (`run-mmlu-pro.ps1 -Configs r3x`: r = 3, every prompt of 49+ tokens on the Q4 experts, `-ub 2048`) scores 0.9 points above the same file with 2-bit prompts (-0.7 to +2.6; 75 questions right only with exact prompts, 62 only without) and 1.3 below Q4_K_M. It is the only 2-bit configuration whose interval against Q4_K_M reaches zero, and its 1.6% relative drop is inside the brief's 2% bar, though the interval (up to 3.6%) cannot prove it. Reading a question takes about 2.5 s instead of 0.4 s (the Q4 experts are copied to the GPU for every prompt): 7.5 against 4.1 s per question (`..\results\20261202-mmlu-pro-default-file\score-r3x*.txt`).
- **On short-answer tasks the prompt matters more than the decode.** Corrections during decode alone do nothing measurable here; exact prompts recover part of the gap, and the decode corrections may add to it on top. Telling these apart needs about 4x the questions (MMLU-Pro has 12,032) or a task with longer answers.
- By subject, Q4_K_M leads most in engineering (+5 to +8 points), economics and philosophy, and trails in business and psychology; no subject separates the corrected runs from the coarse tier beyond 100-question noise (about Â±6 points).
- Late corrections stayed under 0.01% of those applied (643-1,012 logged per run).

### Where the B580's decode time goes, 1 Dec

`run-b580-profile.ps1` runs llama-bench's 64-token decode test on the coarse model (4 CPU layers, the server's CPU mask), once plainly and once with llama.cpp's Vulkan per-operation timer (`GGML_VK_PERF_LOGGER=1`), which puts a timestamp and a barrier after every GPU operation; `tools\vk_perf_summary.py` sums the timings per token (`..\results\20261201-b580-profile`). The coarse tier alone decoded at 62.6 tokens/s, 15.98 ms per token. Its timed GPU operations came to 13.98 ms per token, 1,387 of them:

| Part of each token | ms per token | Bandwidth | Note |
| --- | --- | --- | --- |
| Expert down projections, IQ2_S, 36 calls | 2.23 | 43 GB/s | 62 us per call for 2.7 MB |
| Expert gate and up projections, IQ2_XXS, 72 calls | 1.52 | 102 GB/s | 21 us per call for 2.2 MB |
| Other matrix products: attention, shared experts, router, output head | 6.21 | 222 GB/s | The output head reaches 413 GB/s, 90% of the B580's peak |
| About 900 other operations: norms, routing, adds, copies, activations, linear attention | 4.01 | - | 2.3-7 us each |

`test-backend-ops perf` times the one-token kernels on their own (`tools\vk_kernel_bw.py`, `kernels-n1-summary.txt`). Its perf cases now include this model's expert shapes: 256 experts, 8 used, 2,048 to 512 and 512 to 2,048 (`tests\test-backend-ops.cpp` in the fork, not in the patch). Microseconds per call, and GB/s on a large dense matrix:

| Weight type | Bits per weight | Gate/up, us | Down, us | Dense 14,336 x 4,096, GB/s |
| --- | --- | --- | --- | --- |
| IQ2_XXS | 2.06 | 17.8 | 24.4 | 210 |
| IQ2_S | 2.56 | 34.0 | 55.4 | 182 |
| Q2_K | 2.62 | 7.5 | 9.2 | 405 |
| IQ3_XXS | 3.06 | 16.4 | 19.5 | 272 |
| Q3_K | 3.44 | 15.1 | 18.5 | 251 |
| IQ4_XS | 4.25 | 23.8 | 23.4 | 205 |
| Q4_0 | 4.50 | 10.0 | 9.7 | 409 |
| Q4_K | 4.50 | 14.2 | 13.7 | 412 |
| Q8_0 | 8.50 | 15.2 | 13.9 | 370 |

- **The 2-bit expert formats have the slowest kernels on this card.** The IQ formats unpack weights through lookup tables. On a large one-token matrix IQ2_XXS reaches 210 GB/s and IQ2_S 182, against 405-412 for Q2_K and Q4_K. Per weight, an IQ2_S matrix takes longer than a Q4_K one.
- **Short rows make it worse.** A down projection has 512 inputs per row. There IQ2_S takes 55 us per call where Q2_K takes 9. In the model the 36 down projections cost 2.23 ms per token, 16% of the GPU's time.
- **Q2_K downs would be nearly free in VRAM.** At 2.62 against 2.56 bits per weight they add about 0.07 GB, and by the kernel times they would save about 1.7-1.9 ms per token, 10-12% of the coarse tier's time. Their quality needs a KL check: the corrections fix only the top 3 experts of each layer.
- **Small operations add up.** About 900 operations per token are not matrix products, and matrix products with 1 or 32 rows cost 3.6-4.9 us for almost no data. The timer's barriers inflate these somewhat: its 13.98 ms are 87% of the real 15.98 ms per token, which also include the 4 CPU layers' experts.
- **Large matrices are fine.** The output head (248,320 x 2,048, Q4_K) runs at 90% of the peak, so the card and driver stream weights well; the losses are in the expert kernels and in per-operation overhead.
- The kernel test repeats each operation with the same experts, so expert cases smaller than the B580's L2 cache run partly from it (a few exceed the 456 GB/s peak). Compare their times, not their bandwidth.
- Vulkan reports Resizable BAR on, and lists the CPU's UHD 630 as a second device: the integrated graphics are enabled, so moving the display there needs only the cable.
- Under the timer, r = 3's wait for the CPU lands in the fused add that applies the correction (about 280 us per corrected layer with every operation serialized), so the timer cannot show r = 3's real overlap. Plainly, r = 3 ran at 51.7 tokens/s (+-1.7) in these 64-token runs, below 1 Dec's 57.0 in 128-token runs.

### Q2_K down projections, 1 Dec

`D:\llm-models\killtests\Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs.gguf` is UD-IQ2_XXS with its 40 IQ2_S down projections replaced by Q2_K ones (3.44 to 3.52 GB, file 10.74 GB). They were quantized from Q4_K_M's Q5_K downs with an importance matrix from Q4_K_M over 100 chunks of 512 tokens of local text (llama.cpp's documentation, Python's standard library and llama.cpp's C++; `tools\make_calib.py`, no benchmark data), then spliced in with `tools\gguf_splice.py`. Work files are in `E:\llama.cpp-killtests\q2k-downs`.

| Down projections | Coarse tier, tokens/s | KL r = 0 | KL r = 2 | KL r = 3 |
| --- | --- | --- | --- | --- |
| IQ2_S (Unsloth) | 62.6 (+-3.0) | 0.0659 | 0.0264 | 0.0211 |
| Q2_K (own imatrix) | 77.0 (+-0.2) | 0.0636 | 0.0256 | 0.0199 |

- **Faster and no worse.** Decode is 23% faster (12.99 against 15.98 ms per token; the downs went from 62 to 19 us per call), and KL is 3-6% lower at every r. r = 3 reaches top-1 agreement 94.8% and perplexity 3.218 against Q4_K_M's 3.185.
- About half the speed gain is the down projections (1.55 ms per token); the IQ2_S baseline run was noisy (+-3.0), so the rest needs a same-session rerun of both files.
- Speed with the corrections on (r = 3) and with the server launcher was not measured yet; the KL run decoded at 55.7 positions per second at r = 3.
- `run-kt-server.ps1` now loads this file by default; `-Model` with the original UD-IQ2_XXS path goes back.

### IQ2 kernels and a merged gate/up tensor, 1 Dec

**Why the IQ2 expert kernels are slow here.** Llama.cpp's one-token kernels for the IQ formats start every workgroup by copying the format's lookup grid into shared memory: 2 KB for IQ2_XXS, 8 KB for IQ2_S. On Intel each workgroup then computes only 4 rows, and an expert matrix of this model is small (512 or 2,048 rows of 2,048 or 512 weights), so the copy costs about as much as the work, and several times more for IQ2_S. Q2_K needs no grid and, on Xe2, uses the integer-dot path. Microseconds per call in `test-backend-ops perf` (256 experts, 8 used, one token):

| Rows per workgroup | IQ2_XXS gate/up | IQ2_XXS 512 -> 2,048 | IQ2_S gate/up | IQ2_S down |
| --- | --- | --- | --- | --- |
| 4 (llama.cpp's Intel default) | 18.1 | 24.7 | 34.2 | 56.0 |
| 8 | 15.1 | 18.5 | 24.9 | 39.8 |
| 16 | 16.9 | 18.5 | 22.5 | 30.6 |
| 32 | 23.3 | 19.2 | 28.1 | 42.4 |

- **Shipped:** on Intel Xe2, the MUL_MAT_ID kernels use 8 rows for IQ2_XXS and 16 for IQ2_S (`ggml-vulkan.cpp`; `GGML_VK_RM_IQ_ID` overrides it for all IQ types, and `GGML_VK_DMMV_ID_WG=s|l` forces the workgroup size, for experiments). `test-backend-ops` passes for both types.
- **Two other fixes made it worse, and were reverted.** Reading the grid from the constant table instead of shared memory doubled the time (72 to 136 us on a large dense IQ2_XXS matrix): this driver handles indexed constant arrays badly. Rewriting the IQ2_XXS kernel to load activations once and apply signs as multipliers was correct but slower (72 to 90 us); the compiler already handled the original well.
- In the model the gain is smaller: the gate/up projections went from 21.1 to 19.1 us per call, 0.15 ms per token, inside the noise of whole-token speed.

**Merged gate/up.** `tools\gguf_fuse_gate_up.py` concatenates each expert's IQ2_XXS gate and up rows into one `ffn_gate_up_exps` tensor per layer, which llama.cpp's MoE code already supports: one matrix product of 1,024 rows instead of two of 512. Nothing is requantized, and KL is identical to four digits (r = 0 and r = 3, 256 tokens; and with Q4 prompts, 0.0654 in both files against 0.0819 without them). The prototype needed one fix for it: Q4 prompts (`LLAMA_KT_PREFILL`) now match their experts against the merged tensor's shape and keep the separate Q4 gate and up projections (`llama-model.cpp`, `qwen35moe.cpp`). The file is `D:\llm-models\killtests\Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs-gateup.gguf`, and `run-kt-server.ps1` now uses it by default.

llama-bench, 64 tokens, 4 CPU layers (`..\results\20261201-b580-profile-rows`, `-gateup`):

| File | Coarse tier | r = 2 | r = 3 | GPU operations per token |
| --- | --- | --- | --- | --- |
| UD-IQ2_XXS (IQ2_S downs), llama.cpp's rows | 62.6 | - | 51.7 | 1,387 |
| Q2_K downs, 8/16 rows | 77.3 | - | 60.6 | 1,387 |
| Q2_K downs, merged gate/up | 77.7 | 66.6 | 60.7 | 1,351 |

- **The merged tensor saves 0.24 ms of GPU time per token** (one 31.5 us product instead of two of 19.1 us), about 0.5% of whole-token speed.
- **r = 3 is now set by the CPU.** It costs 3.6 ms per token over the coarse tier (16.5 against 12.9 ms): with the GPU faster, the worker's 127-146 us per layer no longer hides in the GPU's window. More GPU savings would not speed r = 3; r = 2 now runs 10% faster than r = 3 (66.6 against 60.7 tokens/s) at 29% more KL (0.0256 against 0.0199).
- Not done: merging the other small same-input products (the router with the shared expert's 1-row gate, the shared expert's gate and up, the two 32-row linear-attention projections). By the profile they would save about 0.3-0.4 ms per token, which helps the coarse tier and r = 2 but not r = 3.

### Cheaper r = 3 on the faster GPU, 1 Dec

With the B580 kernels faster, r = 3's CPU work no longer hides in the GPU's window. llama-bench, 128 tokens, 3 runs, the merged gate/up file, 4 CPU layers (`..\results\20261201-kt-speed-gpufast`, `-iq4xs`):

| Setting | tokens/s | Worker per layer | Note |
| --- | --- | --- | --- |
| Coarse tier | 76.4 | - | |
| r = 3, no prediction | 57.7 | 158 us | |
| r = 3, predict 2 | 60.5 | 132 us | 59% of corrected experts predicted |
| r = 3, predict 3 | **61.6** | 125 us | 79% predicted; 73% of prefetches finish |
| r = 3, predict 4 (the old default) | 60.4 | 129 us | 88% predicted, but nearly every prefetch is cut short |
| r = 3, predict 6 | 58.9 | 138 us | |
| r = 2, predict 4 | 66.7 | 86 us | |

- **Prediction now defaults to 3 experts** (`LLAMA_KT_PREDICT`, in the build): the gap between layers shrank to about 174 us, and a fourth expert's prefetch no longer finishes in it.
- **Correcting the third expert only when it weighs enough** (`LLAMA_KT_R_MIN=2`, `LLAMA_KT_GATE_MIN`; `run-kt-server.ps1 -GateMin`) gives a middle setting, not a cheaper r = 3: nearly all third experts carry a normalized gate between 0.10 and 0.15. KL over the 4,096 tokens (`..\results\20261201-kt-quality-gatemin`): at 0.10, 2.95 experts per layer and 0.0201; at 0.15, 2.19 experts and 0.0238; at 0.20, 2.0 and 0.0255 (r = 2: 0.0256, r = 3: 0.0199). At 0.15 it keeps a third of r = 3's gain for a fifth of its extra experts.
- **An IQ4_XS copy of the Q4 experts loses on both counts.** It is 12% smaller (17.1 against 19.5 GB), but ggml-cpu's IQ4_XS kernel is slower than Q4_K plus the own Q5_K down kernel (180 against 125 us per layer at r = 3; r = 2 at 62.9 against 66.7 tokens/s), and its KL is higher (r = 2: 0.0267 against 0.0256; r = 3: 0.0221 against 0.0199), as it was requantized from Q4_K. The worker stays on Q4_K_M.

### The other same-input merges, 1 Dec

`tools\gguf_fuse_gate_up.py` now also merges the shared expert's gate and up projections (`ffn_gate_up_shexp`, a new tensor kind in the fork's `llama-arch` and `qwen35moe.cpp`, gate first) and the linear-attention beta and alpha projections (`ssm_beta_alpha`, as upstream's dense `qwen35.cpp` already loads it, beta first): `D:\llm-models\killtests\Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs-merged.gguf`, the launcher's default now. The router is left alone: merging it with the shared expert's 1-row gate would turn the router's logits into a view, risking Vulkan's fused top-k and the router's F32 precision setting, for about 0.15 ms.

- **KL is unchanged within rounding** over the 4,096 tokens: 0.0633 and 0.0203 at r = 0 and 3, against 0.0636 and 0.0199 (top-1 94.8% both, perplexity 3.213 against 3.218). The merged products have other shapes and take slightly different kernel paths, which flips a few near-ties.
- **Only the coarse tier gains, about 1%**: llama-bench, both files alternated twice (`..\results\20261201-kt-speed-merged-*`): coarse 78.7/78.8 against 78.2/77.5 tokens/s; r = 2 67.7/67.4 against 67.7/67.8; r = 3 61.7/61.3 against 61.5/61.3. r = 2 and 3 are set by the CPU.

### LM Studio Bionic on the corrected server, 1 Dec

Bionic (LM Studio's agent app, 1.2.3) can use an OpenAI-compatible server through an experimental, undocumented file: `%USERPROFILE%\.lmstudio\apps\bionic\external-api-models.json` (backup of the original beside it, `.bak-20261201`). It needs `"CONSENT": true` and a model entry; ours is "Qwen3.5-35B-A3B corrected (local llama-server)": `apiStyle` `chatCompletions`, `baseUrl` `http://127.0.0.1:8080/v1`, no key, 32,768 context, 8,192 output tokens, reasoning levels `low` and `high`. Bionic reads the file only when it starts.

- **It works end to end.** A chat went to our server (Bionic adds about 7,300 tokens of its own instructions: read at 935 tokens/s, then 43 tokens/s generated), and a web-search task called Bionic's tool and answered correctly. llama-server was the only process holding GPU memory: Bionic loads no model of its own for an external one.
- **Tool calls** come back in OpenAI's format (`tool_calls`, `finish_reason` `tool_calls`), checked directly against the server as well.
- **Reasoning levels:** llama-server turns thinking off only for `reasoning_effort` `none`, and Qwen3.5's template has no levels, so `low` and `high` both mean thinking on. Bionic drops its reasoning control when `none` is listed, so the entry keeps `low`/`high`, and `run-kt-server.ps1 -NoThinking` (`--reasoning off`) turns thinking off on the server side.
- Start the server first (`run-kt-server.ps1`); Bionic's model list shows the entry either way.

### Setting it up on other PCs, 1 Dec

`pack-kt.ps1` zips what another Windows PC needs (66 KB: scripts, the patch, the tools and `SETUP.md`); there, `setup-kt.ps1` scans, checks, fetches llama.cpp at the base commit and patches it, builds, downloads the models, derives the corrected file, tunes and writes `kt-config.json`, which `run-kt-server.ps1` now reads (`-Device`, `-CpuMask` and the paths, instead of this PC's fixed values). The worker's thread pinning now follows Windows' core layout (`GetLogicalProcessorInformationEx`: fastest cores first, with or without SMT) instead of assuming hyper-threading pairs; on this PC it assigns the same processors as before.

Tested end to end on this PC in a fresh folder (`E:\kt-setup-test`, llama.cpp fetched from the local clone, the models reused): the derived file is byte-identical to the hand-made one, and tuning reached the hand-tuned settings (4 CPU layers, r = 3, 7 worker threads, mask 0xAAAA; 75.7, 66.2 and 60.2 tokens/s for the coarse tier, r = 2 and r = 3). The run found and fixed two bugs that would have hit other PCs: Windows PowerShell's missing exit codes, and an integrated GPU (it reports shared RAM as memory) picked over the discrete one. The scan stage's estimates for this PC: 44 GB/s of RAM bandwidth, 5 CPU layers and r = 3, against 43 GB/s, 4 and 3 measured. No other PC has been tried.

### Q8_0 always-used weights, 1 Dec

The coarse file's attention, linear-attention, shared-expert and output weights are Q5_K/Q6_K/Q4_K (1.38 GB read per token); Unsloth's Q4_K_M keeps them at Q8_0/Q6_K (2.00 GB). `tools\gguf_splice.py --match '^(?!token_embd)(?!.*_exps).*\.weight$'` copies Q4_K_M's into the merged file: `D:\llm-models\killtests\Qwen3.5-35B-A3B-UD-IQ2_XXS-Q2_K-downs-gateup-q8rest.gguf` (552 tensors). Same harness and settings as above (`..\results\20261201-kt-quality-q8rest`, `-kt-speed-q8rest`):

| Coarse file | Coarse tier | r = 3 | KL r = 0 | KL r = 3 | Top-1 r = 3 | Perplexity r = 3 |
| --- | --- | --- | --- | --- | --- | --- |
| Default (Q5_K/Q6_K rest) | 76.4 | 61.6 | 0.0636 | 0.0199 | 94.8% | 3.218 |
| Q8_0 rest | 69.4 | 56.5 | 0.0596 | 0.0160 | 95.4% | 3.215 |

- **20% lower KL at r = 3 for 8% less speed**: a bigger quality step than r = 2 to r = 3 costs (29% KL for 8% speed), so it is a good trade where quality matters.
- **In the server at 32K it loses.** With 4 CPU layers it overflows VRAM into shared system memory: 11.7 tokens/s (300-token reply, r = 3). It needs 6 CPU layers, which leaves layers 4-5 uncorrected: 50.9 tokens/s against the default file's 59.5 with 4 (-14%), at KL 0.0180 against 0.0199 (-10%; `..\results\20261201-kt-quality-q8rest-c6`). That is a worse trade than r = 2 to r = 3, so the default stays; the file helps only where VRAM is free, such as at short contexts or with the display on the integrated GPU.
- A cheaper middle would upgrade only some of these tensors (by size: attention QKV, gates, linear-attention output, output head); not measured.

### Qwen3-30B-A3B-2507, 1-2 Dec

The prototype now also runs Qwen3-30B-A3B (`qwen3moe`: 48 layers, 128 experts of 768, top 8, no shared expert, every layer full attention). The hooks find its expert input under `ffn_norm` instead of `attn_post_norm`; `qwen3moe.cpp` gained the merged gate/up tensor and the exact-Q4 prompt path. Both 2507 models are downloaded (`D:\llm-models\unsloth\Qwen3-30B-A3B-{Instruct,Thinking}-2507-GGUF`, UD-IQ2_XXS and Q4_K_M).

**Coarse file.** Unsloth's UD-IQ2_XXS keeps attention and ten layers' down projections at IQ4_XS, which the B580 runs at about half the speed of Q4_K (23 against 13 us for a 4096 x 2048 product). `D:\llm-models\killtests\Qwen3-30B-A3B-Instruct-2507-kt.gguf` (10.41 GB, +64 MB) takes Q4_K_M's attention, Q4_K_M's down projection where it is Q4_K (layer 28) and a pure Q4_K requant's where Q4_K_M has Q6_K (layers 1-3, 41-43, 45-47), and merges gate/up. The Thinking file is built the same way (its IQ4_XS downs sit at layer 44 instead of 43; `E:\llama.cpp-killtests\q3t-derive\derive.ps1`, 31 minutes). Decode at 4 CPU layers, short context: 80.0 against Unsloth's 74.5 tokens/s.

**The hook needed one fix.** In `qwen3moe` the expert sum feeds the residual add directly, and the Vulkan backend fused the two into one multi-add, so the correction had no point to land: every layer stayed coarse ("fused into its consumer"). `ggml_vk_fuse_multi_add` now ends a fused chain at a corrected layer's `ffn_moe_out`. Qwen3.5 is unaffected (its shared expert's add comes between).

KL against Q4_K_M, 4 documents x 948 positions, 4 CPU layers (`..\results\20261201-q3i-kl-stock`, `20261202-q3i-kl-kt-fixed`); speed from llama-bench at 6 CPU layers, short context (`20261202-q3i-kt-speed-c6`):

| Instruct-2507 | KL | Top-1 | Perplexity (Q4_K_M 3.853) | Decode |
| --- | --- | --- | --- | --- |
| Unsloth UD-IQ2_XXS | 0.0699 | 90.8% | 4.043 | |
| kt file, r = 0 | 0.0571 | 91.5% | 4.023 | 65.2 |
| kt file, r = 2 | 0.0239 | 94.4% | 3.924 | 36.6 |
| kt file, r = 3 | 0.0171 | 95.1% | 3.888 | 32.9 |

- **The corrections cut KL by 70% at r = 3**, more than on Qwen3.5 (68%), but cost more: decode falls about 45% against Qwen3.5's 26%. The worker spends 208 us per layer at r = 3 (its experts are 1.5x Qwen3.5's, its Q4_K/Q6_K downs miss the AVX2 Q5_K kernel) on 44 layers.

**At 32K context** all 48 layers keep a cache: 3 GB in f16. Server, 18K-token prompt, f16 cache (`E:\llama.cpp-killtests\tune-q3i-32k-c.log`, `server-q3i-*.log`; KL at 18 CPU layers in `..\results\20261202-q3i-kl-c18`):

| Cache, CPU layers | r | Decode, short | Prompt tokens/s | Decode after 17K prompt | KL |
| --- | --- | --- | --- | --- | --- |
| f16, 18 | 0 | 41.7 | 609 | 32.5 | 0.0571 |
| f16, 18 | 2 | 29.7 | 609 | 28.0 | 0.0305 |
| f16, 18 | 3 | 30.3 | 609 | 26.5 | 0.0257 |
| q8_0, 8 | 0 | 58.5 | 318 | 17.9 | |

- **18 CPU layers with an f16 cache** is the 32K setting (`E:\llama.cpp-killtests\kt-config-qwen3-instruct.json`, `-thinking.json`: r = 3). Fewer layers spill; 20 gains nothing.
- **A q8_0 cache frees 10 layers but halves decode once the context fills.** The B580's flash attention is slow on q8_0: 15.8 against 31.5 tokens/s at 16K deep in llama-bench, same layers.
- **Against Qwen3.5 at 32K** (53-58 tokens/s at KL 0.021), Qwen3-30B is slower and further from its reference on this GPU. It suits short contexts, where it needs few CPU layers.
- The Thinking file answers and reasons correctly in the server (30.6 tokens/s at r = 3, 32K). Its KL was not measured: that needs its own Q4_K_M reference capture.

### 1 GB buffer blocks in slow memory, 2 Dec

After a restart on 2 Dec the B580 ran some allocations from system memory. Qwen3.5's coarse tier decoded at 24.2 tokens/s instead of 70 in llama-bench, and Qwen3-30B fell from 31.5 to 2.7 tokens/s between 16K and 24K deep, with flash attention 60x slower in the layers whose cache came later. ggml-vulkan groups buffers into 1 GB blocks (`GGML_VK_SUBALLOCATION_BLOCK_SIZE`): with 256 MB blocks the same runs gave 70.1 and 27.4, with 4 GB blocks 1.3. It was repeatable within the session (24.2/70.1 twice, alternating), but on 1 Dec the defaults ran at full speed, so it depends on the driver's state. No other process held more than 0.6 GB of the card.

The backend now uses 256 MB blocks on discrete Intel GPUs (`ggml-vulkan.cpp`, in the patch). The slow runs earlier on 2 Dec, then put down to the desktop's 2 GB, most likely had this cause: they recovered with more CPU layers, which also changes the block layout.

### Qwen3.5 at 64K, 2 Dec

Server at 64K context, 300 tokens after a short prompt and after a 55,840-token prompt (`E:\llama.cpp-killtests\test-q35-64k.log`, r = 3):

| Cache, CPU layers | Decode, short | Prompt tokens/s | Decode after 56K prompt |
| --- | --- | --- | --- |
| f16, 4 | 56.4 | 107 | 6.4 |
| f16, 6 | 11.7 (11.8 rerun) | 39 | 11.0 |
| q8_0, 4 | 59.4 | 279 | 26.2 |

- **Use `-Context 65536 -CacheType q8_0`** with the default 4 CPU layers. The f16 cache (1.3 GB) slows down once filled with 4 CPU layers, and with 6 it is slow from the first token, repeatably: unexplained, likely another allocation placed in system memory.
- Decode after 56K is half that after 18K at 32K (46 tokens/s), from attention over the longer cache and q8_0's slower flash attention.

### Start and stop window, 2 Dec

`E:\llama.cpp-killtests\LLM Server.exe` starts and stops the server without a console. It runs `run-kt-server.ps1` from its own folder, so keep the two together.

- **Settings:** the model (Qwen3.5, or the Qwen3-30B Instruct or Thinking, or Qwen4 plain or hybrid settings files when present; the Qwen4 files, `kt-config-qwen4.json` and `kt-config-qwen4-hybrid.json`, point at the `E:\llama.cpp-qwen4` build, keep the per-layer embedding on the CPU, load with mmap and turn off exact prompts; through the launcher's script Qwen4 decoded at 39.7 tokens/s at r = 3 on 4 Dec), corrections (r = 3, r = 2 or off), context (16K, 32K or 64K), the KV cache type (Auto picks f16 up to 16K, q8_0 at 32K and q4_0 at 64K: on 3 Dec, 32K with f16 went past the ~10 GB the driver gives the server, spilled into system memory and decoded at 12 tok/s instead of 58; the window now warns when more than 200 MB of the server's GPU memory is in system RAM), exact prompts with their minimum length (49 tokens by default, the MMLU-Pro r3x setting), thinking off (Qwen3.5 only), MTP drafts (Qwen4 only, 4 Dec; see "MTP drafts on Qwen4"), web search (`mcp-search.json`) and the port.
- **The GPU is picked by name (3 Dec).** With the B580's monitor switched off ("Second screen only"), Windows listed the CPU's UHD 630 first, so `-dev Vulkan0` ran the server on the integrated GPU at 1.7 tokens/s. `kt-device.ps1` now resolves `-Device` (default `auto`: the discrete GPU with the most memory; or part of a name, which `setup-kt.ps1` now saves; or an id, overridden with a warning when it points at an integrated GPU while a discrete one exists). `run-kt-server.ps1`, `run-kt-speed.ps1`, `run-mmlu-pro.ps1` and the setup's imatrix and tuning steps use it. Switching that monitor off freed only 88 MB of the B580's memory (open programs keep theirs), and two CPU layers still spilled, so it gave no speed.
- **Agent preset (4 Dec):** sets Qwen3.5, r = 3, 64K context with a q8_0 cache, thinking off, no exact prompts and no web search, for tool-using programs; changing any setting by hand returns it to Custom. *Open Qwen Code* runs `Start-QwenCode.ps1` (beside the exe, or `E:\agents`), which opens Qwen Code 0.29.4 in a chosen folder against the server, with its telemetry off. On Qwen4 at 16K, tool calls worked first time: a 4-step file task with 6 calls, and Qwen Code fixed a planted bug in 57 s (one of its 11 tests asserted the wrong answer). The server reuses the cached prompt across agent steps and new conversations: a 7,342-token system prompt took 10.6 s once, then 0.1 s.
- **Buttons:** *Start server*, *Stop server*, *Open chat* (the browser UI) and *Open Qwen Code*. The status line polls `/health` and reads Stopped, Starting, Loading or Running; the server's output fills the window and goes to `LLM Server.log`. Settings are kept in `LLM Server.ini`.
- **Stop** ends the script's process tree and any other `llama-server` started from `E:\llama.cpp-killtests`, such as a benchmark's. Closing the window while a server runs asks whether to stop it.
- **Build:** `launcher\build-launcher.ps1` compiles `launcher\LlmServerApp.cs` with the C# compiler that ships with Windows; a copy of both sits in `E:\llama.cpp-killtests\launcher-src`. Close the window before rebuilding: the running exe cannot be replaced.

### Qwen4-35B-A3B, 4 Dec

Qwen4-35B-A3B (`qwen4exp`) keeps Qwen3.5's expert layout: 256 experts of 512, top 8 plus a shared expert, separate `ffn_{gate,up,down}_exps` tensors. New are 4-stream hyper-connections (`dsv4_hc` ops) around every block, a 3:1 mix of Gated DeltaNet and attention layers over 40 blocks (plus one MTP block), and an 11.52 GB per-layer token embedding (`per_layer_token_embd`, IQ4_NL) that is only looked up, so it stays in RAM (`-ot per_layer_token_embd=CPU`).

**Build.** `E:\llama.cpp-qwen4` is a worktree of `E:\llama.cpp-killtests` on branch `kt-qwen4`, at upstream master 7a7142b (4 Dec), with `llama-kt.patch` ported by hand: the hooks also accept `hc_mixed` as the expert input (it appears twice per layer, attention then FFN; the later one is taken), the IQ2 `mul_mat_vec_id` pipelines moved, and `qwen35moe.cpp` follows upstream's merged beta/alpha and gate/up shared-expert tensors. The exact-Q4 prompt path is not ported to `qwen4exp.cpp`. `test-backend-ops` passes every op on the B580; the only unsupported cases are hyper-connection counts other than 4 and fp8 caches. The port is `prototype\llama-kt-qwen4.patch` (it applies cleanly to a fresh 7a7142b checkout and reproduces the worktree): fetch llama.cpp 7a7142b, `git apply prototype\llama-kt-qwen4.patch`, then `build-llama.ps1 -Src <that folder>`. `setup-kt.ps1 -Model qwen4` and `qwen4-hybrid` build it this way (the other models stay on `llama-kt.patch` at 33aeb17, which cannot load Qwen4).

**Files** (`D:\llm-models\unsloth\Qwen4-35B-A3B-GGUF`): UD-IQ2_XXS (11.88 GB + the 11.52 GB embedding part) and part 1 of UD-Q4_K_M (23.66 GB). Its part 2 is byte-identical to the IQ2 file's (same SHA-256), so it is a hard link. The correction reads the Q4 experts from part 1 alone.

**Speed and memory**, server at 32K context, q8_0 cache, 4 CPU layers (llama-bench, short context: 60.4 tokens/s at 4 CPU layers, 50.2 at 8):

| | Decode | Prompt | GPU | Server RAM |
| --- | --- | --- | --- | --- |
| UD-IQ2_XXS, r = 0 | 57.8 | | 10,512 MB, 89 MB spilled | 11 GB |
| UD-IQ2_XXS, r = 3 | 36.8 (23.6 on the first request) | 51 | same | 23.8 GB, 0.1 GB free |

- **RAM is the limit on 32 GB.** The embedding (11.5 GB) and the Q4 experts (18.8 GB) together leave nothing for other programs. The first request is slow while the embedding pages in.
- No correction timed out; 4 arrived late at start-up. Answers were correct (riddle, Fibonacci).

**KL against UD-Q4_K_M** (`E:\llama.cpp-qwen4\kl`: three of the corpus documents, 13 chunks of 512 tokens, `-ub 1`, reference perplexity 3.655):

| | Mean KL | Median | 99% | Top-1 | Perplexity |
| --- | --- | --- | --- | --- | --- |
| UD-IQ2_XXS, r = 0 | 0.128 | 0.034 | 1.25 | 87.3% | 3.737 |
| UD-IQ2_XXS, r = 3 | 0.082 | 0.019 | 0.75 | 90.0% | 3.629 |
| UD-IQ2_XXS, r = 8 | 0.063 | 0.015 | 0.55 | 90.6% | 3.588 |
| hybrid, r = 0 (8 CPU layers) | 0.142 | 0.033 | 1.34 | 87.2% | 3.835 |
| hybrid, r = 3 (8 CPU layers) | 0.071 | 0.014 | 0.74 | 90.2% | 3.703 |

- **r = 3 cuts KL by 36%, against 68% on Qwen3.5,** and Qwen4 starts twice as far from its reference. Correcting all 8 experts still leaves 0.063: the floor comes from what corrections do not touch, the 4 CPU layers' experts and the non-expert weights. The IQ2 file keeps attention input and the hyper-connection weights at Q4_K (Q8_0 in Q4_K_M), `ssm_out` and the attention projections at Q6_K (Q8_0), the output at Q5_K (Q8_0) and the token embedding at IQ4_NL (Q5_K).
- **r = 3 gets about 70% of what r = 8 does**, at 180 against 429 us per layer on the CPU. Prediction covered 60% of the corrected experts.
- **The hybrid file** (`hybrid\Qwen4-35B-A3B-KT-hybrid-*.gguf`, 12.71 GB) takes all 196 non-expert tensors that differ from UD-Q4_K_M (+0.85 GB) and keeps the IQ2 experts. It needs 8 CPU layers to fit (10,401 MB, 41 MB spilled). At r = 3 it lowers KL by 13% (0.071) and decodes at 34.0 tokens/s (23.0 on the first request, prompt 37), with 26.1 GB of server RAM and 0.3 GB free. Uncorrected it is worse than the plain file: the Q4 non-expert weights only pay off together with corrections. Built by `tools\gguf_hybrid.py` from part 1 of each file (4 minutes); part 2, the embedding, is a hard link to the IQ2 file's.
- The hybrid KL runs ran with a forgotten test server holding the GPU, so they took 20-26 minutes instead of 3-5, and 24 of 210,000 corrections timed out. The KL values stand; their timings do not.
- **Next, with more RAM:** storing Q4 experts in the hybrid's 8 CPU layers would remove the uncorrected layers, for about 2 GB more RAM, which 32 GB does not have while the server runs.

### MTP drafts on Qwen4, 4 Dec

Qwen4's MTP block (`blk.40`, Q4_K in both the IQ2 and the hybrid file, 0.49 GB) drafts the next token from the last hidden state; llama-server checks it together with the current token in one pass (`--spec-type draft-mtp`, built into the 7a7142b build: no separate draft model). `run-kt-server.ps1 -Mtp` and the launcher's *MTP drafts* box turn it on for settings files with `CanMtp`. Server at 32K, q8_0 cache, 4 CPU layers (hybrid 8), thinking off, greedy, 400-token answers to one coding and one story prompt, tokens/s:

| | Code | Story | Drafts accepted (code / story) |
| --- | --- | --- | --- |
| r = 0 | 56.2 | 56.7 | |
| r = 0, 3 drafted | 56.5 | 45.1 | 46% / 28% |
| r = 0, 2 drafted | 69.0 | 53.6 | 66% / 40% |
| r = 0, 1 drafted | **69.1** | 57.3 | 90% / 60% |
| r = 3 | 38.1, 38.5 | 43.3, 39.4 | |
| r = 3, 1 drafted | **41.2, 41.8, 41.6** | 41.8, 41.7, 41.8 | 93% / 67% |
| r = 3, 1 drafted, `--spec-draft-p-min 0.8` | 38.5 | 35.9 | 98% / 95% |
| hybrid, r = 3 | 29.0 | 34.3 | |
| hybrid, r = 3, 1 drafted | **32.5** | 35.6 | 93% / 66% |

- **One drafted token is best.** Checking 2 tokens costs much less than 2 passes, but every extra drafted token adds its own 8 experts per layer for the GPU to read, so 3 drafts were no faster than none.
- **Corrections take back most of the gain:** each token of the checked pair gets its own CPU corrections, so r = 3 gains 8-12% on code where r = 0 gains 23%. Stories, with fewer accepted drafts, stay about level.
- **`--spec-draft-p-min`** (skip drafts the MTP head is unsure of) slowed decoding at 0.6 and 0.8 although almost every remaining draft was accepted; a control run without it reproduced 41.8, so the slowdown is the option's own.
- **Memory:** the MTP block and its draft context add about 0.75 GB of VRAM (10,542 -> 11,279 MB dedicated, 162 -> 264 MB spilled; hybrid 10,455 -> 11,214 MB, 178 -> 279 MB) and load 15-30 s slower. Both still decoded at full speed at 32K; the setup's tune stage does not count it.
- Answers can differ slightly from runs without MTP: a pair of tokens is computed in one batch, which rounds differently than one at a time.
- **Superseded the same day:** these ran at 4 CPU layers. At the new default of 1 (next section) the MTP block no longer fits beside the experts: it needs 4 CPU layers (`CpuMoeMtp`), and against 1 CPU layer without MTP it gives code +6% and stories -12% with corrections off (69.1 / 57.3 against 65.2 / 65.1), and -15% at r = 3 (41.6 / 41.8 against 48.8 / 50.1). The option stays, off by default.

### Qwen4: CPU layers, prediction, per-layer r and the GPU, 4 Dec

Four follow-ups to the first Qwen4 runs, on the plain UD-IQ2_XXS file unless noted, at 32K with a q8_0 cache. Decode speeds are the second of two server requests (`refrigerator` prompt, 400 tokens, greedy); KL as in "Qwen4-35B-A3B".

**Fewer CPU layers (the largest gain).** Qwen4's context cache is small (10 attention layers, 2 KV heads), so 16K with f16 and 32K with q8_0 need about the same VRAM, and both leave room for more expert layers than the 4 used so far. On the B580 the server stayed at full speed up to about 11.25 GB of dedicated VRAM; past that decode fell by a third to a half.

| r = 3 | GPU | Decode | KL |
| --- | --- | --- | --- |
| 4 CPU layers | 10,514 MB | 43.4-43.6 | 0.0818 |
| 2 CPU layers | 10,927 MB | 47.5 | |
| 1 CPU layer | 11,150 MB | **50.1** | **0.0775** |
| 0 CPU layers (16K, f16) | 11,277 MB | 42.6 | |
| hybrid, 8 CPU layers | 10,455 MB | 34.3 | 0.071 |
| hybrid, 4 CPU layers | 11,258 MB | **39.8** | |
| hybrid, 3 CPU layers | 11,465 MB | 37.0 | |

At 16K with an f16 cache: 43.8 (4 layers), 46.0 (3), 48.3 (2), 51.2 (1). Through `run-kt-server.ps1` with a 7K prompt, then a 21K context, then a short question, 1 CPU layer against 4 decoded 43.8 / 37.9 / 51.0 against 40.1 / 35.0 / 45.6 tokens/s, and took prompts at 892 against 543 tokens/s; the hybrid at 4 against 8 layers 36.8 / 32.3 / 41.2 against 33.0 / 29.6 / 36.5. One CPU layer also corrects three more layers, so KL falls 5%. Uncorrected, llama-bench decoded 72 tokens/s at 1 CPU layer (60.4 at 4). `kt-config-qwen4.json` now has `CpuMoe` 1 and `kt-config-qwen4-hybrid.json` 4; the setup's tune stage starts its search at 1 for the plain file, so it finds this on its own. With the MTP block (0.75 GB) the server needs `CpuMoeMtp`: 4 and 8 (1 or 2 layers with MTP took 11.7-11.9 GB and decoded at 18-35).

**Prediction and IQ4_XS correction experts (no gain).**

- Qwen4 has no plain norm in front of its router (its input is a gated mix of 4 hyper-connection streams), so the predictor ran without the norm rescaling it uses on Qwen3.5. Rescaling by the streams' mean `hc_ffn_norm` (`LLAMA_KT_HC_NORM`, on by default) raised the predicted share from 59.8% to 60.4%; predicting 4 or 5 experts instead of 3 changed nothing (43.6 and 43.4 tokens/s). The CPU idles 232 us between layers, so prefetch has time; the limit is the CPU's gate/up and down work itself (90-106 and 49-66 us per layer).
- Q4_K_M's experts requantized to IQ4_XS (`llama-quantize --allow-requantize --tensor-type ffn_*_exps=iq4_xs`, 19.5 instead of 23.7 GB) cut the RAM they take from 18.8 to 15.8 GB, but decoded slower (41.5 against 43.6: the IQ4_XS CPU kernel does more work per byte) at higher KL (0.0865 against 0.0818). Not used.

**Per-layer r (small).** `LLAMA_KT_R_LAYERS` (`run-kt-server.ps1 -RLayers`, Qwen4 build only) sets r per layer:

| r per layer | Corrections per token | KL | Decode |
| --- | --- | --- | --- |
| 3 everywhere (layers 4-39) | 108 | 0.0818 | 43.4-43.6 |
| 4 in 4-11, 3 in 12-31, 2 in 32-39 | 108 | 0.0818 | |
| 4 in 4-15, 3 in 16-27, 2 in 28-39 | 108 | 0.0803 | |
| 5 in 4-9, 3 in 10-33, 1 in 34-39 | 108 | 0.0823 | |
| 2 in 28-39 | 96 | 0.0832 | 44.6 |
| 1 in 24-39 | 76 | 0.0877 | 45.7 |

Moving corrections to the early layers at the same total is within noise (the KL error is about 0.003). Fewer in the late layers trades evenly: 2% more KL for 3% speed, 7% for 5%. The default stays r = 3 everywhere.

**The GPU (no gain).** The Vulkan timer (`run-b580-profile.ps1`, 1 CPU layer, uncorrected) counted 2,207 GPU operations and 15.5 ms per token: dense matrix products 6.9 ms (Q6_K at 54% of the card's bandwidth, the Q8_0 hyper-connection products at 33-41%), expert products 2.5 ms (IQ2_S downs 32 us per call), and about 1,200 small operations 4.5 ms. The hyper-connection ops already run fused (`DSV4_HC_PRE`, `DSV4_HC_POST`, 3.3-3.5 us each). Three things were tried:

- **The hc_post gate fusion did not fire:** Unsloth's file merges each block's `hc_*_down` and `hc_*_inject` into one tensor, so the graph scaled the merged product and the scale -> sigmoid -> scale -> hc_post pattern the Vulkan backend fuses was broken, leaving 80 sigmoids and 80 scales per token. Scaling the inject rows in `build_hc_combine` instead made it fire (2,047 operations), but decode was the same, 71.7-72.0 against 71.7-71.9 tokens/s: without the timer's barriers these small operations overlap. Reverted.
- **Rows per workgroup** of the one-token K-quant and legacy-quant kernels (1, 2 or 4 instead of Intel's defaults): 70.5-71.7 against 71.6-71.9. The defaults stay.
- **Q2_K in place of the IQ2_XS/IQ2_S experts** would save about 0.7 ms per token in layers 24-39 by the kernel times, but adds about 0.2 GB of VRAM, one more CPU layer, which costs about as much. Not built.

### Qwen4 across two PCs (RTX 4060 over RPC), 5 Dec

A second PC (Ryzen 5 7600, 16 GB DDR5-5200, RTX 4060 8 GB, Windows 11) on the same wired gigabit switch runs `ggml-rpc-server` from the same 7a7142b tree, built with Vulkan (`build-llama.ps1 -CMakeArgs '-DGGML_RPC=ON'`; `rpc\make-rpc-package.ps1` and `rpc\start-rpc-server.ps1`). The main PC's llama-server takes the last `-RpcLayers` layers there; the expert correction stays on the B580's layers (it needs the GPU and the correcting CPU in one PC: the shader waits on the answer in BAR memory), so those layers get Q4_K experts instead (`tools\gguf_hybrid.py --high-expert-layers 28-39 --experts-only`: part 1 grows from 11.1 to 14.3 GB). MTP drafts and corrections both work with the split.

Three things had to be fixed first:

- **Stack overflow (0xC00000FD)** loading Qwen4 with `--rpc`: Windows' 1 MB main-thread stack. The build now links with `/STACK:16777216`.
- **The output head followed the last layer** to the 4060, so every token's 248K logits (about 1 MB) crossed the network: 29 tokens/s uncorrected. `run-kt-server.ps1` pins `^output` to the B580: 44.
- **`-ts` counts Qwen4's MTP layer and the output head** (42 slots), so `-ts 39,1` put no layer on the 4060 and `28,12` put 11. The script now gives `Layers-N-0.5, N+NextN+1.5` (`NextN` 1 for Qwen4); the load log confirmed 298 MB (1 layer) and 3,412 MB (12) on RPC0.

Decode, code prompt, 300 tokens, after the first request (uncorrected runs use the plain IQ2 file):

| Setup | Interrupt moderation on | Off on both PCs |
| --- | --- | --- |
| B580 alone, uncorrected | 68 | |
| 1 layer on the 4060, uncorrected | 41.3 | 45.8 |
| 12 layers on the 4060, uncorrected | 45 | |
| 12 Q4 layers on the 4060, r = 3, 0 CPU layers | 34-39 | 39 (prose 36) |
| B580 alone, r = 3, 1 CPU layer | 50-53 | |
| 12 Q4 layers, r = 3, with `-Mtp` (11 layers on RPC) | 27-33 | |

**The cost is a fixed price per token for crossing the network**, not the 4060's work: one remote layer added 9.5 ms per token (7 ms with interrupt moderation off on both Intel I219-V and the other PC's adapter), and moving 11 more layers there made decode slightly faster, so the 4060 runs a layer at least as fast as the B580 under Vulkan. A CUDA rpc-server would therefore gain little. The two GPUs run one after the other, so the split cannot beat the B580 alone; what it buys is 12 exact Q4 layers (KL not measured) and VRAM on the B580. One 10-minute window measured 14 tokens/s on the B580 alone with both builds; a control afterwards gave 68, so those runs were discarded as disturbed.

### local-team: Claude as project manager, 6 Dec

`team/local_team_mcp.py` is a standard-library MCP server that gives Claude Code `list_workers`, `delegate` and `delegate_parallel` over the workers' OpenAI-compatible APIs (see `team/README.md`). Against mock servers it ran four 1-second jobs on a 2-slot worker in 2.0 s, queued the rest per slot, flagged a cut-off answer, reported a wrong key (HTTP 401), a down worker and an unknown worker as tool errors, and kept the key out of its log. Against Qwen4 on the B580 (`kt-config-qwen4.json`, r = 3) two parallel jobs came back correct.

**Speed was 13.5 tokens/s with one slot or two**, because the server's GPU memory overflowed into system RAM: 743 MB with `-Parallel 2 -Context 32768`, 411 MB with two slots at 16K and 503 MB with one slot at 32K (the GPU Process Memory counters' shared usage). The KV cache barely matters (90 MB between those runs); the overflow comes from the other programs holding the B580's memory that day (Windows' compositor 1.2 GB, plus the browser and Steam), the same failure as the 12 tok/s run on 3 Dec. The 4 Dec speeds (50-53 at r = 3) need roughly 0.5 GB more free VRAM than this desktop left; the B50's 16 GB removes the problem for the senior worker. The 4060 worker was not running, so the junior was only seen as `down`.

### Magnitude 0.3.28 against llama.cpp on the B580, 12 Dec

Magnitude (github.com/magnitudedev/magnitude, Apache-2.0) is a Rust engine that keeps the most-used experts in VRAM, the next tier in RAM and the rest on the SSD. It found the B580 through Vulkan and lists `qwen4exp` as supported, and it read the existing Unsloth files in place (`models folders add`). Installed from the signed CLI-only archive (SHA-256 checked) into `%USERPROFILE%\.magnitude` and `%LOCALAPPDATA%\Programs\Magnitude CLI`, without touching PATH; automatic updates off. 32K context, no drafter, thinking off, greedy, two 400-token answers (code and story) per run through the same client script, decode tokens/s:

| Engine | File | Decode | Magnitude's own estimate |
| --- | --- | --- | --- |
| Magnitude | UD-Q4_K_M (38% of experts in VRAM, rest from RAM) | 1.7 | ~20 |
| Magnitude | UD-IQ2_XXS | 4.9 (one 120-token answer) | ~17 |
| llama.cpp + correction, r = 3 | UD-IQ2_XXS + Q4 experts | 13.4-14.0 | |
| llama.cpp, r = 0 | UD-IQ2_XXS | 14.4-14.6 | |

- **A disturbed run.** dwm.exe reported 6.2 GB of the B580 (1.2 GB on 6 Dec), with Sunshine running, and llama.cpp spilled 0.25 GB with 1 CPU layer: it ran at the 13-14 tokens/s of the 6 Dec spill instead of 37-58. Both engines ran under the same conditions, one after the other, with the PC otherwise idle.
- **Magnitude was 3-8x slower than llama.cpp and 4-12x below its own estimate.** During its decode the GPU's compute engine sat at about 5%, the CPU at 3%, and nothing was read from disk: its 15 GB of experts in shared (host) memory were read by the GPU over PCIe 3.0 x8, which looks like the bottleneck. Prompt reading was also slow (3-11 tokens/s against 14-33).
- Not tested: its DFlash2 drafter (a separate 790 MB download) and an undisturbed B580. On this hardware it gives no reason to leave llama.cpp; it could be retried once it supports two GPUs, where the B50 would hold what it now streams.

### Agent harnesses in a WSL sandbox: Hermes Agent and OpenCode, 12-13 Dec

Both ran in `hermes-sandbox`, a separate WSL2 distro imported from Microsoft's Ubuntu 24.04 image (SHA-256 checked) into `E:\wsl\hermes-sandbox`. Its `/etc/wsl.conf` turns off drive mounting and Windows interop, and the agents run as user `agent`, who cannot use sudo, so they see no Windows drives and cannot start Windows programs. The model was Qwen3.5-9B UD-Q4_K_XL (LM Studio folder) on the B580 through the Qwen4 build's llama-server: 64K context, one slot, `--jinja`, flash attention, listening only on the WSL adapter (172.21.0.1:8081) with an API key; a Windows firewall rule (`hermes-sandbox-llama`) allows only 172.21.0.0/20 to that port. Inside the sandbox both agents could run any command without asking: the sandbox is the boundary.

Same task, same wording, fresh folder, 30-minute limit: write `roman.py` (`to_roman`, `from_roman`, 1-3999, ValueError for out-of-range or non-canonical numerals), write unittest tests (known values, round trip over 1-3999, invalid inputs), run them and fix the code until they pass. Afterwards the tests were rerun independently.

| | Hermes Agent (installer script, 12 Dec) | OpenCode 2.5.1 (13 Dec) |
| --- | --- | --- |
| Result | Hit the 30-minute limit: 12 tests, 1 failure, 2 errors | All 9 of its tests pass |
| Time | 1,916 s | about 630 s of model time |
| Model calls | 42 | 33 |
| Prompt tokens read (rest from the server's cache) | 70,366 at about 1,400 tokens/s | 24,688 at 1,128 tokens/s |
| Tokens generated | 39,979 at 49.2 tokens/s | 31,796 at 52.6 tokens/s |
| Edits that failed to apply | 2 | 1 |

- **Hermes drifted.** It kept adding hand-written validation rules; each fix broke another case, and its last edits rejected valid numerals (`XLIV`, `XLI`) while still accepting a non-canonical one.
- **OpenCode started the same way, then probed failures with small `python3 -c` snippets** and added the round-trip check (convert the result back and compare it with the input), which makes `from_roman` correct whatever the rules above it do. Independent checks: no mismatches over 1-3999; `XLIV`, `XLI`, `MCMXCIV` and `MMMCMXCIX` convert correctly; all 18 invalid strings tried (`IIII`, `IC`, `IXI`, `VV`, `MMMM`, `IL`, lowercase, empty and others) and 0, 4000 and -1 raise ValueError. Its own tests are thinner than Hermes's (9 against 12).
- **Speed was not the limit** for either: a 9B model on the B580 reads prompts at over 1,000 tokens/s and generates at about 50. OpenCode's lighter prompt meant about a third as many fresh prompt tokens.
- **Setup notes.** Hermes's installer needed `libatomic1` installed as root for its Node.js; it adds 43 skills and four messaging plugins. Hermes's approval modes only prompt for commands on its dangerous list, so outside a sandbox it would not ask before every command. OpenCode is one 128 MB binary (`opencode-linux-x64.tar.gz`, SHA-256 checked), configured in `~/.config/opencode/opencode.json` with an `@ai-sdk/openai-compatible` provider (bundled, nothing downloaded), auto-update, sharing and LSP off, and run with `opencode run --standalone --auto --archived --format json`; it can also set each tool to ask, allow or deny.
- One run each with a 9B model: a strong hint, not a ranking. Not tried yet: more tasks, and Qwen4 on the B580 + B50.

**LM Studio Bionic on the same task, 13 Dec.** Bionic is a Windows app, so it ran on the host, not in the sandbox: a new project on an empty folder (`E:\harness-test\roman-bionic`), the same model file served by a second llama-server on 127.0.0.1:8082 (no key, added to `external-api-models.json` as "Qwen3.5-9B (local llama-server, harness test)"; backup `.bak-20261213`), the same task wording except "the folder E:\harness-test\roman-bionic" for "the current directory" and `python` for `python3`. A new session's command approval defaults to **Auto Review** ("Agent reviews commands for you"); it was switched to **Ask every time** before sending, yet the first `python -m unittest -v` ran without a prompt, so the run was stopped and finished by the user by hand.

| | Bionic 1.2.x |
| --- | --- |
| Result | All 36 of its own tests pass, but `from_roman` is wrong (below) |
| Time | 12:59 to 13:22 (stopped once, finished by hand); about 1,280 s of model time |
| Model calls | 81 |
| Prompt tokens read | 111,922 at 1,460 tokens/s (its own instructions are about 7,750 tokens) |
| Tokens generated | 58,855 at 48.9 tokens/s |

- **It passes its own tests but accepts invalid numerals.** Like the others it hand-wrote validation rules; unlike OpenCode it never added the round-trip check. Valid numerals all convert (no mismatches over 1-3999; `XLIV`, `XLI`, `MCMXCIV` correct), but `IXI`, `VV`, `IIV`, `XM`, `LL`, `DD`, `XCX`, `CMC` and `IVI` are accepted. Of all 19,607 strings of 1-5 Roman letters, it accepts 5,795, of which 5,060 are not canonical; OpenCode's version accepts 735, all canonical.
- **Its tests miss exactly those cases**: 36 tests, mostly listing invalid pairs (`IC`, `ID`, `VD`, ...) one by one, with none for repeated V/L/D or a pair followed by a larger letter.
- Most expensive of the three: about 4.5 times OpenCode's fresh prompt tokens and almost twice its generated tokens, for a wrong answer.

Ranking on this one task, same 9B model: OpenCode (correct, about 10 minutes), Bionic (tests pass but the code is wrong), Hermes (tests fail at the 30-minute limit). The checks that separated OpenCode from Bionic were mine, not the agents': a harness that only reports "tests pass" can hide a wrong answer, so local runs still need an independent check or a reviewer.

**OpenCode with Qwen4 on the B580, 13 Dec.** Same sandbox, task, wording and checks; the server was `run-kt-server.ps1` with `kt-config-qwen4.json` (IQ2_XXS + Q4 correction, r = 3) at 32K, reached from the sandbox through two new options, `-ListenHost 172.21.0.1` and `-ApiKeyFile`. With the config's 1 CPU layer it spilled 503 MB into shared memory (Windows' compositor 0.93 GB and Chrome 0.24 GB of the B580) and decoded at 13.2 tokens/s; with `-CpuMoe 4` nothing spilled and a 250-token answer took 23 tokens/s, with about 0.3 GB of system RAM free. 60-minute limit (it was not needed).

| | Qwen3.5-9B | Qwen4-35B-A3B, corrected |
| --- | --- | --- |
| Result | 9 of 9 tests pass, code correct | 9 of 9 tests pass, code correct |
| Time | about 630 s of model time | about 2 minutes (events span 97 s) |
| Model calls | 33 | 7 |
| Prompt tokens read | 24,688 at 1,128 tokens/s | about 5,800 at 357 tokens/s |
| Tokens generated | 31,796 at 52.6 tokens/s | about 3,400 at 34.9 tokens/s |
| Edits that failed to apply | 1 | 0 |

- **Qwen4 got it right first time.** It wrote `from_roman` around a single regular expression for canonical numerals (`^(M{0,3})(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$`), so there were no hand-written rules to patch. Its only failure was its own test data (1984 written as `MCMXCIV`, which is 1994), which it spotted and fixed. Independent checks: no mismatches over 1-3999; of all 19,607 strings of 1-5 Roman letters it accepts exactly the 735 canonical ones; empty, lowercase, spaces, `MMMM`, 0, 4000, -1, `True` and `2.0` are rejected. One small bug: `$` also matches before a final newline, so `from_roman('X\n')` raises KeyError instead of ValueError (`\Z` would fix it).
- **The 9x lower token count, not the speed, is what made it fast.** Qwen4 generates about a third slower here, but it needed a ninth of the tokens and a fifth of the calls. Decode was 35 tokens/s over the run against 23 for the first short answer.
- One easy task: it shows Qwen4 at 32K on the B580 alone is usable with OpenCode when nothing else holds the GPU, not how it does on harder work.

**Hermes with Qwen4 on the B580, 13 Dec.** Hermes refuses less than 64K of context (`MINIMUM_CONTEXT_LENGTH = 64_000` in `agent/model_metadata.py`), so the server ran at 65,536 with `-CpuMoe 6`: no spill (llama-server 10.6 GB of the B580, Windows' compositor 0.97 GB, Chrome 0.23 GB), two 250-token answers at 29 and 38 tokens/s, about 0.5 GB of system RAM free. Hermes's `model.default` was switched to `qwen4` (backup `~/.hermes/config.yaml.bak-9b`); same task and wording, 60-minute limit.

| | Hermes + Qwen3.5-9B | Hermes + Qwen4 | OpenCode + Qwen4 (32K) |
| --- | --- | --- | --- |
| Result | 30-minute limit, tests failing | All 9 tests pass, code correct | All 9 tests pass, code correct |
| Time | 1,916 s | 237 s | about 2 minutes |
| Model calls | 42 | about 12 (23 tool calls) | 7 |
| Prompt tokens read | 70,366 | about 12,400 at 411 tokens/s | about 5,800 |
| Tokens generated | 39,979 | about 5,400 at 33.8 tokens/s | about 3,400 |

- **Qwen4 used the round-trip check from the start** (parse, then `to_roman(total) != s` raises), the fix the 9B never found under Hermes. Independent checks: no mismatches over 1-3999; of all 19,607 strings of 1-5 Roman letters it accepts exactly the 735 canonical ones; `IIII`, `MMMM`, empty, lowercase, 0, 4000, -1, `True` and `2.0` are rejected. **One spec deviation:** it calls `s.strip()` first, so `' X'`, `'X '`, `'X\n'` and `'\tX'` return 10 instead of raising ValueError.
- **The model mattered far more than the harness.** With the 9B, Hermes failed and OpenCode passed; with Qwen4 both pass, Hermes in about twice OpenCode's time and tokens (its larger prompt and more, smaller tool rounds).
- Both Qwen4 runs fit on the B580 alone only with extra CPU expert layers (4 at 32K, 6 at 64K) and with system RAM nearly full; the B50 would remove both limits.

**Bionic with Qwen4, 13 Dec.** Same server settings as the Hermes run (64K, `-CpuMoe 6`) but on 127.0.0.1:8083 without a key, a new Bionic entry "Qwen4-35B-A3B corrected (local llama-server, harness test)" (backup `.bak-20261213-qwen4`), a new session in the existing project (working folder `E:\harness-test`), and the task pointed at `E:\harness-test\roman-bionic-qwen4`. The session again defaulted to Auto Review; it was set to Ask every time, and the user watched and approved the commands.

| | Bionic + 9B | Bionic + Qwen4 | Hermes + Qwen4 | OpenCode + Qwen4 |
| --- | --- | --- | --- | --- |
| Result | Tests pass, code wrong | All 7 tests pass, code correct | Correct (strips spaces) | Correct (KeyError on `'X\n'`) |
| Time | about 21 min of model time | about 3.5 min (sent 14:09, last write 14:12:40) | 237 s | about 2 min |
| Model calls | 81 | about 11 | about 12 | 7 |
| Prompt tokens read | 111,922 | about 9,000 at 336 tokens/s | about 12,400 | about 5,800 |
| Tokens generated | 58,855 | about 5,000 at 28 tokens/s | about 5,400 | about 3,400 |

- **The cleanest of the three Qwen4 answers.** It parses, then converts back and compares (`to_roman(value) != t` raises), with no stripping. Independent checks: no mismatches over 1-3999; exactly the 735 canonical strings of 1-5 letters accepted; empty, lowercase, `' X'`, `'X '`, `'X\n'`, `'\tX'`, `MMMM`, 0, 4000, -1, `True` and `2.0` all rejected with ValueError. Its own tests are the thinnest (7).
- **With Qwen4 all three harnesses solved the task in 2-4 minutes**, against 10 minutes, a wrong answer and a failure with the 9B. On this task the model decided the outcome; the harnesses differed only in tokens and time, OpenCode the leanest.

**A harder task with Qwen4, 13 Dec.** A safe expression calculator: `evaluate(expr, variables)` with a given grammar (`+ - * / % ^`, right-associative `^` binding tighter than unary minus, int/float rules, `abs`/`sqrt`/`min`/`max`, variables) and a `CalcError` whose `pos` must point at the exact offending character for nine kinds of error; no `eval`/`exec`/`compile`/`ast`. The spec is in `TASK.md` in each folder; the prompt was only "Read TASK.md in <folder> and complete the task it describes. Work only in that folder." Grading is a hidden checker of 65 cases (37 values with result types, 27 error positions, the exception class) that the agents never saw; a reference implementation passes all 65. Server: Qwen4 corrected at 64K, `-CpuMoe 6`, 36-40 tokens/s once warm, nothing else holding the B580 beyond the compositor's 1.2 GB. OpenCode's model limit was raised to 64K/16K to match (backup `opencode.json.bak-32k`). Limit 60 minutes each.

| | OpenCode + Qwen4 | Hermes + Qwen4 | Bionic + Qwen4 |
| --- | --- | --- | --- |
| Hidden tests | **65/65** | **65/65** | **65/65** |
| Own tests | 38, all pass | 76, all pass | 29, all pass |
| Time | 942 s (about 16 min) | 1,185 s (about 20 min) | about 9.5 min wall clock including approvals (sent 21:59, last write 22:08); about 7 min of model time |
| Model calls | 14 | 16 | 10 |
| Prompt tokens read | 9,867 | 42,102 | 10,171 |
| Tokens generated | 29,808 at 32 tokens/s | 36,615 at 35 tokens/s | 12,650 at 33 tokens/s |
| Banned constructs | none | none | none |

- **All three got everything right**, including the traps (`-2^2`, `2^-2^2`, `-7%3`, `1e3`, `1.2.3`, `min(1,)`, `0^-1`). Hermes reported fixing four wrong expectations in its own tests, not in the code.
- **Bionic was the leanest this time**: 10 calls and well under half the generated tokens of either sandbox harness. Why is not known: thinking stays on at our server whatever reasoning level Bionic sends, so it is more likely Bionic's prompt and tools, or chance in a single run. Not tested further.
- **OpenCode beat Hermes again** on time and tokens (20% less time, a quarter of the prompt tokens). The order of the three is not stable across tasks: on the Roman numerals OpenCode was leanest. With one run each, the differences are cost, not correctness.
- **Bionic asked before every command** on both Qwen4 runs (user's report), unlike the 9B run.

## Arc Pro B50 added: full Q4 Qwen4 on two GPUs, 14 Dec

The B50 (16 GB, 224 GB/s) went in beside the B580 (12 GB, 456 GB/s). llama.cpp sees both: Vulkan0 = B580 (11.3 GB free), Vulkan1 = B50 (15.4 GB free); same driver 32.0.101.9261. Windows reports both links as x1, which for Arc means the card's internal bridge, not the slot, so it says nothing about the real link.

No correction is needed any more: the full Q4_K_M experts fit on the two cards, with only the 11.5 GB per-layer embedding in RAM. Stock llama-server from the Qwen4 build, no kill-test environment:

```
llama-server -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf -dev Vulkan0,Vulkan1 -ts 11,15 -ngl 99
  -ot per_layer_token_embd=CPU -c 131072 -ctk q8_0 -ctv q8_0 -fa on --jinja -np 1 -t 7 -lm dio
```

`--no-mmap` does not exist in this build; `-lm dio` (read once) is the equivalent. With the default mmap the whole 33 GB file stays mapped and free RAM fell to 0.9 GB; with `-lm dio` it stays at 23 GB. Load takes about 55-65 s.

| Setup | Decode, short context | Prompt reading | Memory |
| --- | --- | --- | --- |
| B580 alone, IQ2 + correction r=3 (`-CpuMoe 6`, 64K) | 36-40 tok/s | 340-410 tok/s | RAM 0.3-0.5 GB free; KL 0.082 from Q4 |
| **B580 + B50, full Q4, 32K, mmap** | **41.9** | 805 tok/s (23K prompt), decode after it 29.7 | B580 10.1 GB, B50 13.1 GB; RAM 0.9 GB free |
| **B580 + B50, full Q4, 128K, dio** | **43.0** | 517 tok/s on a 116,621-token prompt (3.8 min), decode after it 33.1 | B580 11.0 GB, B50 14.4 GB; RAM 22.9 GB free; no spill |
| same + MTP draft 1 | 45.3-46.6 (+6%), acceptance 61-66% | 810 tok/s (11.6K) | spills 223 MB at 128K; use at 64K or not at all |

- **Exact Q4 quality, faster than the corrected setup, four times the context, and the RAM back.** Correction is no longer needed for Qwen4 on this PC.
- **Calculator task with OpenCode on two GPUs (64K):** 65/65 hidden tests, 40 own tests, 896 s, 18 calls, 28,483 tokens generated at 32.5 tok/s on average. That matches the corrected B580 run (942 s, 32.3 tok/s): over an agent run the context grows to 30K+, where decode drops to about 33-36 tok/s on either setup. The gain in agent work is the quality and the room, not the time.
- Not tried: other `-ts` splits (the B580 has about 1 GB left at 128K, so little room to move layers onto the faster card), larger MTP drafts.
- **`run-kt-server.ps1 -Config kt-config-qwen4.json -TwoGpu`** now starts this (new `-TwoGpu`, `-Device2` default B50, `-TensorSplit` default 11,15; 128K, no CPU layers and `-lm dio` unless given). Through the script, with its CPU mask: 43.0-43.1 tok/s decode, 1,075 prompt tok/s on 11.6K tokens, 23 GB RAM free.
- **Context cache in system RAM (`-nkvo`), 128K: 3.2 tok/s decode** (against 43), 412 prompt tok/s (against 1,075), 2.8 tok/s after an 11.6K prompt. It freed only ~1.4 GB of VRAM (10.3 + 13.3 GB against 10.9 + 14.1): Qwen4's q8_0 cache is small. Not worth it.
- **Harnesses on two GPUs (calculator task, 64K, `-TwoGpu`, 14 Dec):**

| | OpenCode | Hermes | Bionic |
| --- | --- | --- | --- |
| Hidden tests | 65/65 | 65/65 | 65/65 |
| Own tests | 60 | 62 | 43 |
| Time | 898 s | 1,424 s | about 12 min of model time (715 s); about 14 min wall clock with approvals |
| Model calls | 24 | 12 | 11 |
| Prompt tokens read | 12,916 | 66,568 | 9,802 |
| Tokens generated | 28,283 at 32.4 tok/s | 43,562 at 33.9 tok/s | 17,160 at 24.8 tok/s |

  OpenCode's time matched its first two-GPU run (896 s). Hermes thought longer per call (54% more tokens than OpenCode). Bionic again wrote the fewest tokens, but its decode averaged only 24.8 tok/s (the others 32-34); the user was at the PC during its run and the dock was blipping, so that figure may be disturbed. With one run each, the order OpenCode < Bionic (model time) < Hermes is a hint, not a ranking.
- **USB dock blips during prompt reading (user report, 14 Dec).** The dock on the PC drops briefly when the GPUs read long prompts; an external power supply for the dock did not help; Windows logged nothing (no WHEA, Kernel-Power or USB events; USB selective suspend already off). PSU: EVGA 750 GQ (80 Plus Gold). Timed test, two ~27K-token prompts per phase, user watching the dock:

| Phase | Prompt speed | Dock |
| --- | --- | --- |
| 1. B580 alone, 2-bit, `-Ubatch 512` | 771-788 tok/s | **blipped** |
| 2. B50 alone, 2-bit, 512 | 463-487 tok/s | clean |
| 3. Both, full Q4, `-Ubatch 256` | 734-747 tok/s | clean |
| 4. Both, full Q4, 512 | 785-792 tok/s | **blipped** |

  The trigger is the B580 at full prompt-reading load, not the B50: smaller batches (lower power peaks) stopped it at a cost of about 5% prompt speed. Two runs per phase, so a strong hint rather than proof.
- **Fix: `run-kt-server.ps1` now defaults to `-Ubatch 256`** (all modes; `-Ubatch 512` still available), and `LLM Server.exe` has a "Qwen4-35B-A3B full Q4 on both GPUs (B580 + B50)" entry (passes `-TwoGpu`, greys out Corrections, adds a 128K context choice for it only, Auto cache = q8_0 on both GPUs). Old exe kept as `LLM Server.exe.bak-20261214`. Started from the exe at 128K: 43.3-43.4 tok/s decode, 977 prompt tok/s on 11.6K tokens, 125 MB in system RAM, 22.8 GB RAM free. Not yet re-checked against the dock.
- **OpenCode agent team on the calculator task (14 Dec).** A `lead` primary agent plus planner / researcher / coder / reviewer / tester / writer / critic sub-agents (`~/.config/opencode/agent/*.md`, roles copied from the Companion app) and a global `AGENTS.md`, run in the sandbox with `--agent lead`, Qwen4 full Q4 on both GPUs at 64K, one slot. Result: **65/65 hidden tests**, 32 of its own tests, but **~60 min (hit the limit), 68 calls, ~96,200 prompt and ~114,100 generated tokens** at 33.2 tok/s, against solo OpenCode's ~15 min, 24 calls, ~12,900 / ~28,300. Hand-offs: coder (implement + tests), tester (edge cases), reviewer (spec), coder again (harden: nesting-depth limit, ValueError for huge literals, OverflowError handling); the lead was waiting on a final tester pass when time ran out. About 4x the time for the same hidden-test score; the extra hardening goes beyond what the hidden tests check.
- **Dock blips are not only prompt reading.** During this run they happened while the server was generating (batch size does not matter there), Windows logged the dock's devices re-connecting (17:38), a B580 power limit of 160 W (decode 37 -> 35.5 tok/s) did not stop them, nor did moving the cable. The PC has one USB controller (the chipset's Intel xHCI, 06ED); the dock is a Genesys hub (05E3:0610) on it. PCIe ASPM and USB selective suspend are already off; BIOS L1.53 (Dec 2020). Next steps: a device plugged straight into the PC during load (dock hub vs the PC's USB), a powered PCIe USB card, a BIOS update.
- **Gemma 4 26B-A4B in `LLM Server.exe` (14 Dec).** `kt-config-gemma4-26b.json` (the Huihui abliterated i1-Q4_K_M, 15.6 GB; `R: 0` = a plain model, never corrected; Qwen4 build; q8_0; dio; 64K) and an entry "Gemma 4 26B-A4B abliterated (roleplay)". A settings file with `"R": 0` now greys out Corrections and the exe passes no `-R`, so single-GPU starts run it plain (it does not fit one card, and the list says so). Started from the exe on Both at 128K with thinking off: 56.4-56.7 tok/s, no reasoning text, 9.6 + 10.3 GB (estimate ~8.7 + 11.6).
- **`LLM Server.exe` GPU selector (14 Dec, replaces the separate two-GPU entry).** At start-up and after each Stop it runs `llama-server --list-devices` and offers each discrete card (with total and free memory) and "Both" (passes `-TwoGpu -Device <name> -Device2 <name> -TensorSplit <free GB, rounded>`, i.e. 11,15). Every model in the list shows an estimate for the chosen GPU, context and cache: fits / tight (margin under 0.75 GB) / does not fit, from the file sizes (one card: 2-bit file less the 11.5 GB Qwen4 embedding, less ~90% of the CPU layers' share; both: the Q4 file less the embedding, split like `-ts`), the KV cache (per 32K in f16: 0.66 GB Qwen3.5/Qwen4, 3.0 GB Qwen3-30B; q8_0 x0.53, q4_0 x0.28) and 0.6 GB of buffers per card. Starting a model that does not fit asks first; 128K is refused on one card. Checks: Qwen4 on the B580 at 32K estimated ~11.0 of 11.1 GB free ("tight", and it did spill with the desktop holding 1.2 GB); both GPUs at 128K ~10.2 + 13.7 GB (measured ~10.1 + 13.4-13.7 for the server), 41.8-42.1 tok/s from the exe; Qwen4 corrected (r = 3) on the B50 alone at 32K estimated ~11.0 GB, measured 11.07 GB, **26.9 tok/s** (B580: 36-40). The estimates for the Qwen3 and Qwen3.5 models on both GPUs are untested.
- **`LLM Server.exe` "Share on my network" (14 Dec).** A checkbox beside Port passes `-ListenHost 0.0.0.0 -ApiKeyFile %USERPROFILE%\llm-key.txt`; the key (32 random hex characters) is made on first use, never logged, and "Copy key" puts it on the clipboard. The log lists the addresses other devices use (adapters with a gateway, then Tailscale's 100.64.0.0/10), and the status line shows the first. While sharing, programs on this PC need the key too. Checked on the B50 with Qwen3.5-9B at 192.168.8.121:8090: /health and the chat page answer, a request with no key or a wrong key gets 401, the right key gets a reply; the Tailscale address answers too. Only the Qwen4 build's llama-server has a firewall rule, so Qwen3 and Qwen3.5 models (the killtests build) may raise a Windows firewall prompt the first time.
- **Abliterated Qwen4 as an add-on (16 Dec, not run yet).** `run-kt-server.ps1 -Lora <gguf>` passes `--lora`, and `kt-config-qwen4-abliterated.json` plus the exe's "Qwen4-35B-A3B abliterated (Heretic v3 add-on)" entry load the stock UD-Q4_K_M with OS-Software's Heretic v3 LoRA (199,645,536 bytes, SHA-256 checked) on both GPUs, no corrections, no MTP. Headers only: all 44 targets (22 shared-expert down, 16 linear-attention output, 6 attention output; no routed experts) match the base file by name and shape. Dry run through the exe with a stand-in llama-server: the arguments are right and plain Qwen4's are unchanged; estimate 10.0 + 13.4 GB at 64K. The publisher measured the LoRA on UD-Q4_K_XL only (KL 0.047 / 0.056). To do when the GPUs are free: speed, spill, refusals, KL against plain Q4, the calculator task.
- **The B50 broke `-Device auto`**: it picks the GPU with the most memory, now the B50 (Vulkan1). All `kt-config*.json` now say `"Device": "B580"` (backups `*.bak-b50`), so the single-card corrected setups stay on the B580.
- **Qwen4 on both GPUs: official llama.cpp b13525 and Unsloth's updated MTP head (19-28 Dec).** `-TwoGpu` uses the official b13525 Vulkan release (`TwoGpuBin` in the settings file; ub 512, f16 cache up to 64K): 47.3 tok/s with no drafts (this folder's 4 Dec build: 44). The updated MTP head as a separate draft model (`-MtpModel`, `-md` on the second GPU, ~2 GB on the B50), server decode with thinking off over 4 prompts: 1 draft 58.3, 2 drafts 66.0, **3 drafts 68.4** (code 66-75, prose 59), 4 drafts 65.0. Answers differ from no drafts only at near-tie wordings (rounding when several tokens are checked at once). At 64K the launcher splits 11,13 with MTP (11,15 put the B50 at 15.7 GB and was slower): 68.4 code, 59.3 prose, 55.4 with thinking. Not better: the DFlash drafter (15-27% accepted, 46 tok/s) and the official SYCL build b13755 (42.1 decode, 534 prompt tok/s against Vulkan's 47.4 and 772).
- **xe-serve v0.19.0 in WSL (Ubuntu 26.04, both Arc cards, 29-30 Dec).** WSL2 has no `xe` driver, but Intel's Level Zero runtime in WSL sees both cards (copies at 87-88% of rated bandwidth). Needed: `OverrideMaxMemAllocSizeMb=4095` (12000 gave garbage router IDs), memory locking (started as root, then `setpriv` to the normal user), and for the two-card pipeline (`--devices all --pp auto`: 19 layers on the B580, 21 on the B50) `XE_NO_PP_REPLAY=1` (graph replay crashes in Intel's WDDM memory manager) and `XE_HOST_PIN_HEADROOM_MB=1024`. Its 1:1 tensor split refuses mismatched cards. Qwen4 EXL3 4.17-bit, int8 cache, MTP 4: **98.7 tok/s** (code 95-119, prose 83), 90 with thinking, ~4,400 prompt tok/s, and 124K-token prompts read in ~35 s with 55-60 tok/s decode after them; no drafts it is slower than llama.cpp (41.4). Six Roblox tasks against llama.cpp Q4_K_M: about equal (each had one flaw). The Heretic EXL3 (catonooka, 4.08-bit) runs at the same speed and refused none of six edgy game-writing prompts (stock: one), but wrote two broken scripts on the Roblox tasks. Two failures found in use: (1) `--ngram-residency ram` locks the 9.5 GB table and, with WSL's GPU allocations counted against Windows' commit (11 -> 43 GB), left Windows 1.1 GB free, then "!!!!" output and a Level Zero 0x70000001 (device lost); `nvme` with a 1 GB cache runs at the same speed. (2) After ~2.5 min idle the next long (42K-token) request fails the same way even with 14 GB free (10 s idle is fine; the prefix cache is not the cause); `run-xe-serve.sh` now sends a 1-token request every 30 s while idle (`XE_KEEPALIVE_SEC`), which passed a 4-minute pause. `.wslconfig` `[experimental] autoMemoryReclaim=dropCache` hands Linux's file cache (~4.3 GB of model reads) back to Windows.
- **`LLM Server.exe` additions (19-30 Dec).** MTP on both GPUs uses the updated head (3 drafts). Two xe-serve entries (stock 4.17-bit and Heretic 4.08-bit) start `xe-serve\run-xe-serve.ps1`, which refuses to start a second xe-serve or to use a port already in use (a second one had broken the running server's GPUs). A ComfyUI row starts, stops and opens `D:\ComfyUI` on the B50 or the B580; closing the window leaves ComfyUI running.
- **ComfyUI on the B50 with ComfyUI-Intel-Arc-XPU (30 Dec).** The add-on's hand-written int8/SDPA/norm kernels need exactly torch 2.13.0+xpu and comfy-kitchen 0.2.41. 1024x1024, second runs: Qwen-Image 2.1 int8 convrot 25 steps 89.4 -> **34.5 s**, with the 8-step LoRA 30.5 -> **12.2 s**, and the images match stock (mean pixel difference 1.1 of 255 at 25 steps). It does nothing for GGUF (Qwen-Image Q4_K_M + Lightning 4-step: 44.2 vs 46.2 s; 20 steps at cfg 2.5: 249 s). Stock ComfyUI filled the B50 on a repeat LoRA run (151 s per step); `--reserve-vram 1.5` fixed it.

## Not covered yet

- **All 40 layers corrected:** the prototype covers 36 by default and 38 at `-CpuMoe 2`, because the rest of the coarse tier does not fit in VRAM at 32K context. The early layers matter most (layers 2-3 alone cut KL by 11%), so the last CPU layers are worth winning back: the display on the integrated GPU might free the room.
- **r = 3 fully hidden:** with prediction r = 3 still makes the GPU wait about 15 us per layer, mostly for experts whose prefetch was cut short. A cheaper guess (18 us of the 195 us gap), prefetching during the down pass when its rows are already cached, or a faster gate/up kernel for cached rows could close the last 3%.
- **Exact prompts beyond 32K:** `-ExactPrompt` was tested at 32K context with 4 CPU layers only. At 64K the launcher suggests 6-8 CPU layers, and the GPU's peak at 32K is already 11.13 GB.
- **Uploads alongside compute:** each layer's expert copies finish before its compute starts. Copying the next layer's experts during compute would hide most of the GPU's 0.8 s per 2,048-token batch, but llama.cpp's scheduler reuses the memory of one layer's copies for the next.
- **Several sequences per ubatch:** the harness decodes one sequence at a time. Four sequences in one ubatch crashed this llama.cpp build on Vulkan with the prototype off as well.
- **Benchmarks:** MMLU-Pro ran on all configurations (1,400 questions); separating exact prompts with and without decode corrections needs the full 12,032 questions (about 25 hours per configuration at r3x's pace). GPQA Diamond and LiveCodeBench are not downloaded; longer answers (code, reasoning) may show what MMLU-Pro does not.
- **r = 3 on the faster GPU:** the CPU's corrections now cost 3.6 ms per token at r = 3. Per-layer r (more corrections in the early layers), a cheaper prediction, or IQ4_XS Q4 experts (13% fewer bytes) are the levers; more GPU work does not help r = 3. On Qwen4 none of the three helped (4 Dec, "Qwen4: CPU layers, prediction, per-layer r and the GPU").
- **Fewer small GPU operations:** merging the router with the shared expert's gate, the shared expert's gate and up, and the two 32-row linear-attention projections (about 0.3-0.4 ms per token, for the coarse tier and r = 2).
- **SYCL events:** no SYCL runtime is installed.

## Files

| File | Role |
| --- | --- |
| `run-killtests.ps1` | Builds the tool, runs everything, writes the report |
| `Program.cs`, `Model.cs`, `Report.cs` | Command line, results model, verdict logic |
| `Vk.cs`, `VkBench.cs` | Vulkan interop (no SDK) and the GPU tests |
| `CpuBench.cs` | DRAM and expert-job tests |
| `llama-sync-probe.ps1` | llama.cpp hand-off probe |
| `tools/gguf_info.py` | Dependency-free GGUF reader: layer counts, MTP blocks, tensor matches, bytes per token |
| `tools/fetch_mmlu_pro.py` | Downloads MMLU-Pro's 12,032 test questions as JSON through Hugging Face's datasets-server (standard library only) |
| `tools/mmlu_pro_bench.py`, `run-mmlu-pro.ps1` | MMLU-Pro against llama-server: question selection, a resumable runner, and scoring with paired-bootstrap intervals; the script starts one server per configuration |
| `tools/predict_experts.py` | How well the next layer's router, applied to this layer's expert input, finds the next layer's top experts in a `moe-capture` file (numpy and llama.cpp's `gguf-py`) |
| `download-models.ps1` | Fetches the two 35B GGUFs with resume, parallel ranges and SHA-256 checks; `-Repo` and `-Files` fetch other Hugging Face GGUFs (sizes and SHA-256 from the repo's listing) |
| `run-moe-tests.ps1` | Runs the MoE tests and writes the combined report |
| `moe-speed-probe.ps1` | Decode speeds of the 35B model: coarse tier and stock offload |
| `Llama.cs`, `Gguf.cs` | llama.cpp C API through function pointers; GGUF reader with memory-mapped weights |
| `MoeProbe.cs` | Capture, expert recomputation, KL; reference logits alone for long documents (`--logits-only`, `--score-at`) |
| `run-moe-emulator.ps1` | Runs the lag emulator: hybrid model, reference capture, sweep, report |
| `MoeEmulate.cs` | Hybrid GGUF writer and the lag emulator |
| `SpirV.cs`, `PollBench.cs` | Hand-assembled polling shader and the in-shader polling round trips |
| `build-llama.ps1` | Builds llama.cpp with the Vulkan backend from `E:\llama.cpp-killtests`; `-Tests` adds the test programs, such as `test-backend-ops` |
| `run-b580-profile.ps1`, `tools/vk_perf_summary.py` | Where the B580's decode time goes: llama-bench with and without the Vulkan per-operation timer, summed per token, with the bandwidth of each matrix product |
| `tools/gguf_splice.py`, `tools/gguf_fuse_gate_up.py`, `tools/make_calib.py` | Swap matching tensors between GGUFs; merge each layer's expert gate and up tensors into `ffn_gate_up_exps`; local calibration text for `llama-imatrix` |
| `tools/gguf_hybrid.py` | Low-bit routed experts plus a Q4 file's other tensors wherever their type differs: the Qwen4 hybrid file |
| `tools/vk_kernel_bw.py` | Bandwidth of the one-token matrix kernels per weight type, from `test-backend-ops perf` output |
| `prototype\llama-kt.patch` | The synchronous-correction prototype against llama.cpp 33aeb17: `ggml-vulkan-kt.cpp` (with the predicted prefetch), `ggml-vulkan-kt-avx2.cpp` (the down kernel), `kt_export.comp`, `kt_apply.comp` and the hooks; the exact-Q4 prompt path (`llama-model.cpp`, `qwen35moe.cpp`) and the staging ring (`ggml-vulkan.cpp`) |
| `prototype\llama-kt-qwen4.patch` | The same prototype ported to llama.cpp 7a7142b for Qwen4-35B-A3B: the hooks also take `hc_mixed` as the expert input, the moved IQ2 pipelines, and `qwen35moe.cpp` on upstream's merged tensors; no exact-Q4 prompt path in `qwen4exp.cpp` |
| `run-kt-quality.ps1`, `MoeProto.cs` | The prototype's KL run (`KillTests moe-proto`) on the GPU, its echo check, and prompt runs (`-Prefix`, `-PrefixChunk`, `-ExactPrompt`, `-Work` for the long documents) |
| `run-kt-speed.ps1` | The prototype's decode speed with llama-bench, per configuration (`kK` predicts and prefetches K experts, `f` uses the own down kernel; both are off unless named) |
| `E:\llama.cpp-killtests\mcp-search.json` | Web search for the server's model: `run-kt-server.ps1 -McpConfig E:\llama.cpp-killtests\mcp-search.json` starts `duckduckgo-mcp-server` 0.7.0 (a `uv tool` with the `[browser]` extra) for its search, page-fetch and link tools. `--search-backend curl` is needed: DuckDuckGo blocks the default client as a bot |
| `test-kt-server.ps1` | Starts the server in the background and times a reply after a short and after a ~18K-token prompt (default file, 4 CPU layers, 32K: 1,106 prompt tokens/s; 45.9 tokens/s generated after the long prompt); `-Q4`, `-R` and `-CacheType` for other models and settings, and it reports the GPU's use of system memory after the long prompt |
| `run-kt-server.ps1` | llama-server with the prototype, for everyday chat; `-ExactPrompt` gives prompt batches of 256+ tokens the Q4 experts; `-CacheType q8_0` for 64K contexts; `-Config` picks a settings file, such as `E:\llama.cpp-killtests\kt-config-qwen3-instruct.json` (a copy sits in `E:\llama.cpp-killtests`) |
| `launcher\LlmServerApp.cs`, `launcher\build-launcher.ps1` | `E:\llama.cpp-killtests\LLM Server.exe`: a window that starts and stops `run-kt-server.ps1` with its main settings |
| `xe-serve\run-xe-serve.ps1`, `xe-serve\run-xe-serve.sh` | xe-serve (Intel Arc) in WSL on both cards for the launcher's xe-serve entries: start (`-Model`, `-Context`, `-Port`), `-Stop`, the one-server and port checks, and the idle keep-alive |
| `setup-kt.ps1`, `SETUP.md`, `pack-kt.ps1` | The portable setup for other PCs; `-Model qwen35`, `qwen3-instruct` or `qwen3-thinking` (per-model download, derive recipe, tuning and `kt-config-<model>.json`) |
