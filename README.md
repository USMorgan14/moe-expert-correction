# MoE expert correction: a 35B model on a 12 GB GPU, at about twice the speed

This project runs **Qwen3.5-35B-A3B** (and Qwen3-30B-A3B-2507) on a 12 GB graphics card at about **60 tokens per second**, close to the quality of the standard 4-bit version. Ordinary llama.cpp offloading runs the same 4-bit model at about **29 tokens per second** on the same PC.

It is a small patch to [llama.cpp](https://github.com/ggml-org/llama.cpp)'s Vulkan backend, plus Windows scripts that build everything, download the models, tune the settings for your PC and start a chat server. A small window (`LLM Server.exe`) starts and stops the server.

> **Status: research prototype.** It was built and measured on one PC: an Intel Arc B580 (12 GB), an Intel i7-10700K and 32 GB of DDR4, on Windows 11. Other GPUs and CPUs should work if they meet the requirements below, but they are untested.

---

## How it works, in plain terms

**The problem.** Qwen3.5-35B-A3B is a *mixture-of-experts* model. Each of its 40 layers holds 256 small sub-networks called *experts*, and for every word it writes, a *router* picks the 8 experts that suit that word best. At 4 bits per weight (the usual "Q4_K_M" quality level) the model is 22 GB, which is far more than a 12 GB card holds.

**The usual fix is slow.** llama.cpp can keep some layers' experts in system RAM and run them on the CPU (`--n-cpu-moe`). The CPU is much slower than the GPU at this, so every word waits for the CPU's share of the work. On the test PC that gives about 29 tokens/s.

**This project's idea: two copies of the experts, and the CPU fixes only the ones that matter.**

1. **A small copy on the GPU.** Every expert is also stored at about 2 bits per weight. That version of the model is about 11 GB, so almost all of it fits on the GPU, which runs it fast (about 76 tokens/s). On its own it is noticeably less accurate than the 4-bit model.
2. **The full-quality copy in RAM.** The CPU keeps the 4-bit experts in system memory.
3. **Fix the experts that count most.** For every word, in every layer, the router gives each of its 8 chosen experts a weight. The CPU takes the **3 most heavily weighted** ones and recomputes them at 4 bits **while the GPU is busy with the rest of the layer**. Just before the layer's result is used, the GPU swaps the CPU's accurate results in for its own rough ones.
4. **No waiting on the driver.** The GPU and CPU talk through shared memory. The GPU writes the request and the CPU sees it within microseconds, and the GPU watches memory for the answer. If an answer is ever late (more than about 25 ms), the GPU simply keeps its own 2-bit result, so a slow moment can never stall the model.
5. **Guess ahead.** While one layer is computing, the CPU already loads the experts the *next* layer will probably pick into its caches, so most corrections finish inside the time the GPU needs anyway.

The result: the GPU does nearly all the work at full speed, and the CPU quietly upgrades the few results that matter most. Three corrected experts out of eight recover most of the gap between the 2-bit and 4-bit models, because the router's top picks carry most of the weight.

```
  each layer, each word
  ─────────────────────────────────────────────────────────────────
  GPU:  router ─► picks 8 experts ─► runs all 8 at 2-bit ─► swap in ─► next layer
                      │                                       ▲
                      ▼ (shared memory)                       │ (shared memory)
  CPU:           top 3 experts ──► recompute at 4-bit ────────┘
```

**Exact prompts (optional).** When the model *reads* your message, it processes many words at once, and the CPU can't keep up with that. By default prompts are read with the 2-bit experts. With *exact prompts* on, the 4-bit experts are copied to the GPU batch by batch while it reads. That costs about 2 seconds per message and improves the answers a little (see the results).

---

## Results on the test PC

Qwen3.5-35B-A3B with the experts of 4 of the 40 layers kept on the CPU (the rest of the model fills the GPU at 32K context). Speeds are for generating a short reply; after an 18,000-token prompt the default setup still writes about 46 tokens/s.

| Setup | Speed (tokens/s) | Difference from the 4-bit model (KL, lower is better) |
| --- | --- | --- |
| Standard 4-bit (Q4_K_M) with llama.cpp offload | 29 | 0 (it *is* the reference) |
| 2-bit only, no corrections | 76 | 0.064 |
| **This project, 2 experts corrected** | **67** | **0.026** |
| **This project, 3 experts corrected (default)** | **60** | **0.020** |

*KL divergence* measures how far the model's word-by-word predictions are from the 4-bit model's. With 3 corrections the model picks the same next word as the 4-bit model 94.8% of the time.

**MMLU-Pro** (1,400 questions, 100 from each of 14 subjects, no thinking):

| Setup | Accuracy |
| --- | --- |
| Standard 4-bit (Q4_K_M) | 78.1% |
| 2-bit only (Unsloth's UD-IQ2_XXS file) | 76.2% |
| 3 experts corrected | 75.9% |
| 3 experts corrected + exact prompts | 76.9% |

Every 2-bit setup scores 1-2 points below the 4-bit model. With 1,400 questions the differences between the 2-bit setups are within the noise; exact prompts look like the best option but are not proven better.

The full measurements, including what didn't work, are in [LAB-NOTES.md](LAB-NOTES.md).

---

## What you need

| | |
| --- | --- |
| OS | Windows 10 or 11, 64-bit |
| GPU | A discrete GPU with a Vulkan driver and **Resizable BAR turned on** (in the BIOS). 12 GB of VRAM was tested; with less, more layers stay on the CPU, uncorrected |
| CPU | x86 with AVX2 and at least 4 fast cores. Faster RAM makes the corrections cheaper |
| RAM | 32 GB. The CPU keeps about 18 GB of 4-bit experts in memory; with under 30 GB the setup turns corrections off |
| Disk | About 60-75 GB per model (downloads, the built 2-bit file, and temporary files while it is built) |
| Software | [Visual Studio 2022 Build Tools](https://visualstudio.microsoft.com/downloads/) with "Desktop development with C++", the [Vulkan SDK](https://vulkan.lunarg.com/), [git](https://git-scm.com/), and Python 3 with numpy (`py -3 -m pip install numpy`) |

## Setup

**1. Get the code.**

```powershell
git clone https://github.com/USMorgan14/moe-expert-correction.git
cd moe-expert-correction
```

**2. Check your PC.** This changes nothing. It reports your CPU, RAM speed, GPUs and build tools, and recommends a setup:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-kt.ps1 -Stages scan
```

**3. Install.** Pick a folder with plenty of space for the models:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-kt.ps1 -ModelDir D:\models\qwen35
```

This runs these steps; if one stops, rerun the same command and it carries on where it left off:

| Step | What it does | Time |
| --- | --- | --- |
| check | Checks the requirements above | seconds |
| source | Downloads llama.cpp at the tested version and applies `prototype\llama-kt.patch` | a minute |
| build | Builds llama.cpp with Vulkan | 10-20 min |
| models | Downloads the 2-bit and 4-bit model files from Hugging Face (Unsloth's GGUFs, ~33 GB) | depends on your connection |
| derive | Builds the improved 2-bit file | ~30 min |
| tune | Finds how many layers must stay on the CPU and whether 3 or 2 corrections suit your CPU | 5-10 min |
| configure | Saves your settings to `kt-config.json` | seconds |

Close LM Studio and other GPU-heavy programs before the tune step.

For the other models, run it again with `-Model qwen3-instruct`, `-Model qwen3-thinking`, `-Model qwen4` or `-Model qwen4-hybrid`. More options are in [SETUP.md](SETUP.md).

**4. Build the start/stop window (optional).**

```powershell
powershell -ExecutionPolicy Bypass -File .\launcher\build-launcher.ps1
```

This creates `LLM Server.exe` next to `run-kt-server.ps1`, using the C# compiler built into Windows. You can make a desktop shortcut to it.

## Use

**With the window:** open `LLM Server.exe`, pick your options, click **Start server**, and click **Open chat** once the status says *Running*. The first start reads about 25 GB from disk, so it takes a while; later starts are faster. Click **Stop server** to free the GPU.

| Option | What it does |
| --- | --- |
| Model | Qwen3.5-35B-A3B, or Qwen3-30B-A3B Instruct / Thinking or Qwen4-35B-A3B (plain or hybrid) if you set them up |
| Corrections | r = 3 (best quality), r = 2 (a bit faster) or off (fastest, 2-bit only) |
| Context | How much conversation the model remembers: 16K, 32K or 64K tokens |
| KV cache | Auto picks a smaller cache format at 32K and 64K so everything stays on the GPU. If the server's memory spills into system RAM, replies get about 6x slower, and the window warns you |
| Exact prompts | Reads your messages with the 4-bit experts: better answers, about 2 s more per message |
| Turn off thinking | Qwen3.5 answers directly instead of reasoning first |
| Web search | Lets the model search the web (needs `mcp-search.json`; see below) |

**From PowerShell:**

```powershell
.\run-kt-server.ps1                    # chat at http://127.0.0.1:8080
.\run-kt-server.ps1 -NoThinking        # no thinking block
.\run-kt-server.ps1 -ExactPrompt -ExactMin 49    # exact prompts
.\run-kt-server.ps1 -Context 65536 -CacheType q8_0   # 64K context
```

The server speaks the OpenAI API at `http://127.0.0.1:8080/v1`, so most chat apps that accept a custom OpenAI endpoint can use it.

**Web search (optional).** Install the `duckduckgo-mcp-server` Python package (for example `uv tool install duckduckgo-mcp-server`), copy `mcp-search.example.json` to `mcp-search.json`, and put the path of `duckduckgo-mcp-server.exe` in it.

## Limits

- Tested on one PC (Arc B580, i7-10700K, 32 GB DDR4-3200, Windows 11). Some GPU kernel tuning in the patch applies only to Intel Arc (Xe2) GPUs.
- Windows and x86 CPUs with AVX2 only; no Linux or Arm support yet.
- Three models are supported. Other mixture-of-experts models need their tensor names checked and their own build recipe.
- If replies suddenly run at a fraction of the usual speed, part of the model has landed in system memory: close GPU-heavy apps, or retune with `.\setup-kt.ps1 -Stages tune,configure -Force`.
- The first 4 layers (Qwen3.5 at 32K) keep their experts on the CPU and are not corrected, because the rest of the model fills the 12 GB.

## What's in this repository

| Path | What it is |
| --- | --- |
| `setup-kt.ps1`, `SETUP.md` | The setup: scan, build, download, derive, tune, configure |
| `run-kt-server.ps1` | Starts llama-server with the corrections |
| `launcher\` | Source of `LLM Server.exe`, the start/stop window |
| `prototype\llama-kt.patch` | The llama.cpp changes, against commit [33aeb17](https://github.com/ggml-org/llama.cpp/commit/33aeb17f85869279e3821f746bc645357139bc2c). `test-backend-ops-perf.patch` adds benchmark cases only |
| `prototype\llama-kt-qwen4.patch` | The same changes ported to commit [7a7142b](https://github.com/ggml-org/llama.cpp/commit/7a7142b20f012d06e9a351e3ab0bc9b6553b9475) (4 Dec 2026), which runs Qwen4-35B-A3B (tested with Qwen4 only). No exact-Q4 prompts for Qwen4 yet; see LAB-NOTES, "Qwen4-35B-A3B" |
| `tools\` | Python helpers: GGUF inspection and editing, the MMLU-Pro runner, calibration text |
| `test-kt-server.ps1`, `run-kt-speed.ps1`, `run-kt-quality.ps1`, `run-mmlu-pro.ps1` | Speed, quality (KL) and MMLU-Pro measurements |
| `*.cs`, `KillTests.csproj`, `run-*.ps1` | The research harness used to test the idea before building it (GPU polling, memory bandwidth, the lag emulator) |
| `LAB-NOTES.md` | The full lab notebook: every experiment, number and dead end |

## Related work

Splitting mixture-of-experts models between a GPU and a CPU, and mixing expert precisions, are active areas. This project is a working prototype of one combination of those ideas; it does not claim to be first. How it compares with the projects closest to it:

| Project | What it does | How this project differs |
| --- | --- | --- |
| llama.cpp `--n-cpu-moe`, [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp) tensor overrides | Keep chosen layers' experts in system RAM and run them on the CPU at full precision | Here every expert also runs on the GPU at 2 bits; the CPU only adds corrections for the top 3, and the GPU never waits for a whole layer |
| [KTransformers](https://github.com/kvcache-ai/ktransformers) (SOSP '25) | Runs the experts on the CPU with optimized AMX/AVX-512 kernels, attention and shared experts on the GPU; frequently used experts can be placed on the GPU | Aimed at much larger models on machines with large RAM. Here the GPU holds a complete low-bit copy, and the CPU computes 3 of the 8 experts per layer as corrections |
| [HOBBIT](https://arxiv.org/abs/2411.01433) (2024, built on llama.cpp) | When an expert is not cached on the GPU, loads a low-precision version of it instead, if it is less important | HOBBIT moves expert weights over PCIe and picks precision on cache misses. Here no weights move while generating: the 2-bit copy stays in VRAM, the 4-bit copy in RAM, and the CPU computes |
| [RapidMoE](https://arxiv.org/abs/2610.01265) (EuroSys 2027) | "Residual offloading": splits each MoE layer's computation into two paths matched to the strengths of each processor | From its abstract, the closest published idea. Not yet compared in detail |
| [Low-rank compensation](https://arxiv.org/abs/2512.17073) (2025) | Low-bit experts plus small low-rank compensators sent to the GPU, restoring precision for the top-ranked expert | Also "fix the most important experts", but with an approximate correction on the GPU; here the CPU recomputes the top experts exactly at 4 bits |
| [DynaExq](https://arxiv.org/abs/2511.15015) (2025) | Gives the most frequently used experts higher precision within a fixed GPU memory budget | Chooses precision per expert ahead of time, by usage. Here the precision upgrade is chosen per token, by the router's weights, and computed on the CPU |
| [MoBiLE](https://arxiv.org/abs/2510.12357) (2025) | On consumer GPUs, runs half as many experts for less important tokens and the full set for important ones | Saves work by skipping experts. Here every token uses all 8 experts, and the top 3 are upgraded in precision |
| PowerInfer (2023) | Keeps frequently active ("hot") neurons on the GPU and the rest on the CPU, for dense models | Works per neuron in dense models; this works per expert in MoE models |

Two parts may be less common: the hand-off within a single layer, where a Vulkan shader waits on CPU results through shared memory with no driver calls, and running it all on a consumer Intel Arc GPU under Windows. If you know of closer work, please open an issue.

## License

MIT (see [LICENSE](LICENSE)), the same as llama.cpp. The models are downloaded separately and come under their own licenses (Qwen's models are Apache 2.0).
