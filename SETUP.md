# Corrected Qwen3.5-35B-A3B, Qwen3-30B-A3B or Qwen4-35B-A3B on another PC

These steps rebuild the setup on a Windows PC: llama.cpp with the synchronous-correction prototype (2-bit experts in VRAM, the top experts of each token corrected at 4 bits by the CPU), the corrected 2-bit model file, and a launcher tuned for that machine.

## Models

| `-Model` | Model | Downloads | Notes |
| --- | --- | --- | --- |
| `qwen35` (default) | Qwen3.5-35B-A3B | 32.7 GB | Thinking on or off (`-NoThinking`). Only 10 of its 40 layers keep a context cache, so long contexts are cheap |
| `qwen3-instruct` | Qwen3-30B-A3B-Instruct-2507 | 28.9 GB | Never thinks. All 48 layers keep a cache (3 GB at 32K), so more layers stay on the CPU at long contexts |
| `qwen3-thinking` | Qwen3-30B-A3B-Thinking-2507 | 28.9 GB | Always thinks; same layout as Instruct |
| `qwen4` | Qwen4-35B-A3B | 47.1 GB | Unsloth's 2-bit file as it is. Its 11.5 GB per-layer embedding stays in RAM, so with corrections the server fills about 24 GB of RAM. On the tested PC 1 CPU layer, r = 3: 49-51 tokens/s, KL 0.078 (Qwen3.5: 0.021) |
| `qwen4-hybrid` | Qwen4-35B-A3B | same files | The 2-bit experts with Q4_K_M's other weights: KL 0.071 (measured with 8 CPU layers), about 20% slower; 13 GB more on disk. The tested PC runs it at 4 CPU layers, r = 3, 40-41 tokens/s |

Source and build are shared by the Qwen3.5 and Qwen3 models; the Qwen4 models need a newer llama.cpp and get their own copy (`kt-install\llama.cpp-qwen4`, about 20 more minutes). Each model has its own download, derived file, tuning and settings file (`kt-config-<model>.json`). Run the setup once per model.

## What it needs

| | |
| --- | --- |
| OS | Windows 10 or 11, 64-bit |
| GPU | A discrete GPU with a Vulkan driver and Resizable BAR on; 12 GB of VRAM was tested (Intel Arc B580). Less VRAM keeps more layers on the CPU, uncorrected |
| CPU | AVX2, at least 4 fast cores; more memory bandwidth (DDR5, more channels) makes the corrections cheaper |
| RAM | 32 GB: the CPU keeps about 18 GB of 4-bit experts in memory. Under 30 GB the setup turns corrections off. Qwen4 also keeps its 11.5 GB embedding in RAM: on 32 GB, close other programs while it runs |
| Disk | Per model about 60-75 GB (Qwen3.5: 33 GB of downloads, 11 GB for the corrected file, 17 GB of temporary files while it is built; Qwen3-30B: 29 + 10 + 37 GB; Qwen4: 47 GB of downloads, plus 13 GB for the hybrid file) |
| Software | Visual Studio 2022 Build Tools with "Desktop development with C++", the Vulkan SDK (vulkan.lunarg.com), git, and Python 3 with numpy (`py -3 -m pip install numpy`) |

## Scan first

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-kt.ps1 -Stages scan
```

The scan changes nothing. It reads the CPU, RAM (type, speed and modules, for a bandwidth estimate), the GPUs and their VRAM, and the build tools, then recommends one of three setups:

1. **The full corrected setup** below, when the PC has AVX2, a discrete GPU with 6 GB or more, 30 GB of RAM and 4 fast cores. It estimates how many layers' experts will stay on the CPU and which r the RAM bandwidth supports (about 38 GB/s or more for r = 3, 70 GB/s for r = 4).
2. **The 2-bit file on stock llama.cpp or LM Studio** (no corrections), when the prototype cannot run but the GPU can hold most of the model.
3. **Stock Q4_K_M with `--n-cpu-moe`**: full 4-bit quality, slower.

On the tested PC it estimated 44 GB/s, 5 CPU layers and r = 3; tuning measured 43 GB/s, 4 and r = 3.

## Install

Clone the repository, open PowerShell in its folder and run:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup-kt.ps1 -ModelDir D:\models\qwen35
powershell -ExecutionPolicy Bypass -File .\setup-kt.ps1 -Model qwen3-instruct -ModelDir D:\models\qwen3   # another model, afterwards
powershell -ExecutionPolicy Bypass -File .\setup-kt.ps1 -Model qwen4-hybrid -ModelDir D:\models\qwen4
```

The setup runs in stages and can be rerun; finished stages are skipped:

1. **check:** reports anything missing from the list above, and works out the CPU's core layout.
2. **source:** fetches llama.cpp at the prototype's base commit and applies `prototype\llama-kt.patch` (Qwen4: commit 7a7142b and `prototype\llama-kt-qwen4.patch`).
3. **build:** builds llama.cpp with Vulkan (10-20 minutes) and picks the discrete GPU.
4. **models:** downloads the model's Unsloth GGUFs (UD-IQ2_XXS and Q4_K_M; for Qwen4 both parts of UD-IQ2_XXS and part 1 of UD-Q4_K_M) from Hugging Face, resumable. Files already in `-ModelDir` are reused.
5. **derive:** builds the corrected 2-bit file (about 30 minutes). Qwen3.5 gets Q2_K down projections; Qwen3-30B gets Q4_K_M's attention and Q4_K in place of Unsloth's IQ4_XS down projections, which the B580 runs slowly. `qwen4` needs none; `qwen4-hybrid` takes Q4_K_M's non-expert weights (`tools\gguf_hybrid.py`, about 5 minutes).
6. **tune:** finds how many layers' experts must stay on the CPU at 32K context without overflowing VRAM, and whether r = 3 or r = 2 corrections suit the CPU (5-10 minutes; close LM Studio first).
7. **configure:** writes `kt-config-<model>.json` and copies it to `kt-config.json`, which the launcher reads by default.

`-Stages check` only checks the PC. `-Stages tune,configure -Force` re-tunes after a GPU or driver change. `-Context 65536` tunes for a longer context.

## Use

```powershell
.\run-kt-server.ps1                 # chat at http://127.0.0.1:8080, with the last configured model's settings
.\run-kt-server.ps1 -Config .\kt-config-qwen3-instruct.json   # a particular model
.\run-kt-server.ps1 -NoThinking     # no thinking block
.\run-kt-server.ps1 -Config .\kt-config-qwen4.json -Mtp -R 0   # Qwen4: its MTP layer drafts the next token (needs 3 more CPU layers; code ~6% faster, prose slower, r = 3 slower)
.\run-kt-server.ps1 -Config .\kt-config-qwen4.json -RLayers '28-39:2'   # Qwen4: r = 2 in the last 12 layers, ~3% faster at 2% more KL
.\test-kt-server.ps1 -Stop          # speed after a short and a long prompt
```

LM Studio Bionic can use the server as a model (an experimental Bionic feature): run `.\setup-kt.ps1 -Stages bionic -Bionic`, read the terms at the top of `%USERPROFILE%\.lmstudio\apps\bionic\external-api-models.json`, set `CONSENT` to true (or rerun with `-AcceptBionicExternalModelTerms`), start the server, then restart Bionic.

## Limits

- Tested on one PC (Arc B580, i7-10700K, 32 GB DDR4-3200, Windows 11). Other GPUs and CPUs are untested; the B580-specific kernel tuning applies only to Intel Arc (Xe2) GPUs.
- The prototype needs Windows and an x86 CPU with AVX2; Linux and Arm are not supported.
- Four models (Qwen3.5-35B-A3B, Qwen3-30B-A3B Instruct-2507 and Thinking-2507, Qwen4-35B-A3B); each corrected file is built for its model. Qwen4 has no exact-Q4 prompts yet. Other MoE models need their tensor names checked and a derive recipe.
- If replies suddenly run at a fraction of the tuned speed, part of the model or cache is in system memory: close GPU-heavy apps or rerun `-Stages tune,configure -Force`. The patch already avoids one cause on Intel Arc (1 GB buffer blocks that the driver sometimes placed in system memory).
- 64K contexts: Qwen3.5 with `-Context 65536 -CacheType q8_0` (an f16 cache was slow at 64K on the tested PC). Qwen3-30B needs 18 CPU layers at 32K with an f16 cache; a q8_0 cache needs fewer but halves decode once the context fills.
