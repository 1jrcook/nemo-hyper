# nemo-hyper

**Custom C++20 inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`), engineered specifically for Windows 11 ARM64 Snapdragon X2 Elite (Extreme) laptops.**

> **Hardware Requirement — Read First**
> This engine is **Windows 11 ARM64 only**, hand-tuned for **Qualcomm Snapdragon X2 Elite / X2 Elite Extreme** (18-core Oryon ARMv8.7-A `I8MM` + `DOTPROD` + `FP16` + `BF16` + **Hexagon HTP0 NPU** + **Adreno X2-90 Vulkan** + Win11 NVMe `IORING`). It is **not** an x86_64 or CUDA engine. Runs smoothly within a **24 GB RAM budget** (`22.6 GiB` PeakWS on 32–48 GB laptops) with automatic elastic expert-cache trimming (`0%` OS swap).

---

## One-Click Install (Stock, Abliterated, or Both)

Open **PowerShell** on your Snapdragon X2 Elite laptop and paste:

```powershell
irm https://raw.githubusercontent.com/1jrcook/nemo-hyper/main/install.ps1 | iex
```

Or download **`Install-NemoHyper.cmd`** from the [latest Release](https://github.com/1jrcook/nemo-hyper/releases/latest) and double-click it.

### During install, choose your variant:
1. **Stock** — Official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
2. **Abliterated (OpenUncensored)** — Official base + the verified **1.0 MB** [`abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) load-time orthogonal projection sidecar (`~100 ms` at load, **0 extra MB RAM**, **0% runtime slowdown**)
3. **Both (Recommended — only +1 MB extra SSD!)** — Packs one shared **`52.05 GB` lossless `.nch3`** compact model (+ optional `3.34 GB` Pixtral Vision `.nchv`) and creates two one-click launchers (**Stock** and **Uncensored**) with isolated NVMe prefix caches.

### What the installer sets up automatically
- Prebuilt `nemo-hyper.exe` (`v4.2.0`), `nemo-pack.exe`, and the minimal Hexagon HTP0 NPU runtime (`npu/`) — **zero Python, zero compiler required**.
- Resumable download of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (~`63.3 GB` raw, optionally deleted right after packing so final disk footprint is **~`55.4 GB`** with Vision or **~`52.1 GB`** text-only).
- Automatic lossless upgrade to **`.nch3`** (`nemo-pack.exe --upgrade-v3`, 100% bit-exact inline verification across all 14,848 routed experts).
- One-click Desktop & folder launchers (`Start-NemoHyper-Stock.cmd` / `Start-NemoHyper-Uncensored.cmd`) that start the **OpenAI-compatible server** (`http://127.0.0.1:8080/v1`) and automatically open the bundled dark-mode local web chat UI (`ui/chat.html`) with reasoning effort controls (`off`/`low`/`high`/`xhigh`) and image attachments.

Non-interactive flags are also supported:
```powershell
.\install.ps1 -Variant Both -InstallDir "C:\NemoHyper" -KeepRaw:$false
```

---

## Measured Performance (Snapdragon X2 Elite Extreme, 24 GB RAM Budget)

All numbers below are measured on **Snapdragon X2 Elite Extreme (48 GB LPDDR5X, WD_BLACK SN7100 NVMe)** constrained to **`--ram-budget-gb 24`** (`22.63–22.88 GiB` PeakWS, `0%` OS swap) with Hexagon HTP0 NPU + 16T Oryon CPU + OpenUncensored `--ablit` sidecar active and pre-warmed heatmap:

### Engine Progression (`v4.0 → v4.2.0` at 24 GB RAM Budget)

| Benchmark (`--ram-budget-gb 24`, `-n 200`, Pre-Warmed Heatmap) | v4.0 Baseline (`NCH2`) | v4.1 NimbleChonk (`NCH2`) | **v4.2.0 Compact (`NCH3`)** | Speedup vs v4.0 |
|---|---:|---:|---:|---:|
| **Python LRU Codegen (`--temp 0`, no-think)** | 22.15 t/s | 28.39 t/s | **31.39–36.17 t/s** *(avg 33.78)* | **+42% to +63%** |
| **90-Day Technical SEO (`--temp 0`, no-think)** | 21.15 t/s | 26.53 t/s | **29.48–29.88 t/s** *(avg 29.68)* | **+40%** |
| **2-Prompt Average (`--temp 0`)** | 21.65 t/s | 27.46–28.04 t/s | **30.44–33.03 t/s** *(avg 31.73)* | **+46.6%** |
| **90-Day Technical SEO (`--temp 0.7`, real sampling)** | 23.71 t/s | 28.24–29.92 t/s | **30.33–33.08 t/s** *(avg 31.71)* | **+33.7%** |
| **Short Prefill (41–43 tokens)** | ~29.9 t/s | 40.9–42.6 t/s | **46.0–48.2 t/s** | **+54% to +61%** |
| **Long Diverse Prefill (`--bench-macro-diverse 1024`, all 512 experts)** | — | 192.5 t/s (4.90 GB SSD) | **199.3 t/s** (**3.82 GB SSD**) | **-22% SSD I/O** |
| **Cold Model Boot (incl. `100 ms` `--ablit` + RHT-128 + Split LM)** | 4.18 s | 2.76 s | **2.68–2.81 s** | **1.5× faster** |
| **NVMe SSD Wait (`--temp 0.7`, 200 tok)** | 2,437 ms | 1,449–1,461 ms | **1,031–1,130 ms** | **-54% to -58%** |
| **Permanent Hot Experts in 24 GB RAM** | 5,273 / 14,848 (35.5%) | 6,126 / 14,848 (41.3%) | **6,368 / 14,848 (42.9%)** | **+1,095 experts** |
| **Peak Working Set (RAM)** | 22.84 GiB | 22.63 GiB | **22.63 GiB** | **-0.21 GiB** |

### Live HTTP Server Performance (`--serve`, OpenAI `/v1/chat/completions`, 24 GB Budget)

| Live Workload (`max_tokens=200`, `cached=0`, zero contention) | Decode Speed | Short Prefill | PeakWS |
|---|---:|---:|---:|
| **Brand-new unseen prompts (avg of Rust / Sales `t=0.7` / Raft `think=on`)** | **30.08 t/s** *(28.27–31.33)* | **46.7 t/s** | 22.88 GiB |
| **Iterative agent / coding loops (warm experts + active `SuffixCache`)** | **33.1–43.9 t/s** | **53.1–59.6 t/s** | 22.88 GiB |
| **NVMe `.nchctx` warm-state restore** | **~5.0+ GB/s** | — | isolated `ablit_<hash8>` dir |

*Note: With `--ram-budget-gb` raised to 30–34 GB on a 48 GB laptop, even more of the 14,848 routed experts stay RAM-resident, further reducing NVMe wait.*

---

## Architecture & Engineering Notes (`Mistral 5 Nano`)

Why `NemoChonk-Nano-95B-A7B-Preview` hits 30+ tok/s inside a 24 GB RAM footprint on a thin-and-light laptop when you build a bespoke engine for its exact math:

### 1. Model Topology
- **95B total / ~7B active**, `dim = 3072`, `vocab = 262,144` (Tekken v15), `max_pos_embd = 1,048,576` (1M), 3-stream **Wide Residual** (`hc_streams = 3`, `wide_max_forget = 0.1`).
- **32 × Gated DeltaProduct (GDP) layers** (`24` heads, `k_dim = 128`, `v_dim = 64`, `conv_k = 4`, `P = 3` Householder) → **fixed `31.66 MB` recurrent state** regardless of context length.
- **8 × Sparse MQA + DSA Lightning Indexer layers** (`16` Q heads, **`1` KV head**, `head_dim = 256`; DSA `4` heads × `128`, `top_k = 2048`) → only **`~5.6 KB/tok`** (`1.45 GB` at 256K, `5.8 GB` at 1M).
- **28 trunk Shortcut MoE + 4 dense MLP (`hidden = 12288`) + Block 40 MTP (MQA + MoE):**
  - `512` routed experts (`top-10`), exact BF16 router (bias in score space), latent projection `3072 → 768`, expert hidden `4096`, `routed_scale = 3.16`, plus `4096`-wide shared expert.
  - **Clamped ReLU² (`clamp 16`)** → **~85% dead neurons per token**.
- **Native Pixtral / Mistral-3+ Vision:** `3.34 GB` BF16 `.nchv` sidecar loaded lazily and auto-unloaded when idle (`--vision-idle-s 90`).

### 2. Core Engine Breakthroughs (`v4.2.0`)
- **Lossless Compact MXFP4 (`NCH3`, `src/nch3_compact.h`, inspired by [`nimblechonk`](https://github.com/hamb1y/nimblechonk)):**
  - **Exact Dead-Unit Pruning:** Removes hidden units whose `w1` or `w2` MXFP4 nibbles are identically `±0` (`2.09%` overall, **`18.08%`** on MoE Layer 0 — zero runtime mask overhead).
  - **4-Row-Group E8M0 Scale Palette Coding:** `99.2%` of all 29.7M 4-row scale groups have `≤ 4` distinct E8M0 scales and decode in `~1.3 ns` via ARM64 NEON `vqtbl1q_u8` / `vbslq_u8`, cutting scale DRAM traffic **`4.3×`**.
  - **Variable 4KB-Aligned Disk Blobs + Fixed-Stride O(1) RAM Slots:** Shrinks Tier 1 from `49.63 GB → 46.56 GB` (`-6.18%`), shrinks the RAM slot stride (`3,342,336 B → 3,215,360 B`), adds **`+242` permanent hot experts** in 24 GB RAM, and cuts NVMe SSD wait by **`-22%`** — with **`0.00e+00` bit-exact parity** vs `NCH2`. Fully backward-compatible with `.nch2` and `.nch`.
- **Certified 4+4 Split-Plane LM Head (`src/head2_arm64.h`):** Losslessly splits the `262,144 × 3072` Q8_0 `lm_head` into 4-bit Plane H + 4-bit Plane L (`+1 MB` net RAM, `0 MB` Adreno WDDM reserve). Runs a fast coarse bound pass on Plane H and refines only the `~0.01%–0.5%` surviving rows with exact Plane L — **100% 0-ULP bit-exact** for top-K, top-P, min-P, and repeat penalty (`~1.5×` faster `lm_head`, `2.2×` faster 17K MTP draft shortlist).
- **Block-128 Randomized Hadamard Transform (RHT-128) Q4_SOA (`src/rht_q4_arm64.h`):** Load-time orthogonal FWHT-128 rotation + Q4_SOA packing on 20 MoE GDP mixers (HTP0 Q4_0), 8 interior CPU GDP mixers, 28 Trunk Shared Experts, and 4 Dense MLPs (boundary GDP blocks & all routers/norms/latent projections stay exact Q8_0/BF16/F32), plus bit-exact `4×8` packed I8MM prefill GEMM. Frees **`+1.29 GB` RAM (`+388` hot experts)** and cuts `npu_wait` `2.3×` with 5/5 logit parity.
- **Dedicated Core 16/17 WaitOnAddress Async Pipeline + Vertically-Fused HTP0:**
  - **Core 17** dispatches vertically-fused single-op HTP0 GDP_Quad & MQA_QKV graphs (one `<0.8 GB` tight-RAM VMEM buffer, duplicate CPU weights `MEM_DECOMMIT`'d).
  - **Core 16** runs 2-stage pipelined Win11 `IORING` NVMe DMA with S3-FIFO + Log-Rank Zipf LFU eviction and CQE-streaming compute overlap.
  - **Cores 0–15** run adaptive `H`-sliced MXFP4 `w1` (`pf=8`) + column-major ReLU²-sparse `w2` (`6–8×` less `w2` traffic) + fused 4C WY-blocked GDP recurrence with FP64 Taylor `exp(g)`.
- **Precision SpecController & Built-In Block-40 MTP (`K = 1..3`):** Confidence-gated speculative depth with exact upper-bound pre-gate skipping, lossless Leviathan rejection sampling, and n-gram `SuffixCache`.
- **Massive Context (`256K – 1M`):** 256-token paged `int8` KV + exact 2-level branch-and-bound page-envelope DSA pruning, Split-K FlashDecoding MQA, Copy-on-Write `shared_ptr<KvPage>`, Layer-First Macro-Prefill (`--macro-prefill-m 1024`), and NVMe `.nchctx` warm-state persistence.
- **Zero-Overhead `--ablit` Sidecar (`src/ablit_sidecar.h`):** Projects all 72 dense residual-writer matrices across blocks `8..35` in-place inside `tier0_mem_` *before* HTP0/RHT-128 setup.

---

## Upgrading an Existing `.nch2` Model to Lossless `.nch3`

If you already packed a `.nch2` model, convert it in ~40 seconds (with inline bit-exact verification across all 14,848 experts; original `.nch2` stays untouched):

```powershell
.\nemo-pack.exe --upgrade-v3 models\NemoChonk-Nano-95B.nch2 models\NemoChonk-Nano-95B.nch3
```

`nemo-hyper.exe -m models\NemoChonk-Nano-95B.gguf` automatically discovers `.nch3` first, falling back to `.nch2` or `.nch` if absent.

---

## OpenAI-Compatible API Usage

Once started, `nemo-hyper` serves a standard OpenAI API at `http://127.0.0.1:8080/v1` (supports streaming, tool calling, `reasoning_effort`, Pixtral `image_url`, continuous batching `-np 4..6`, and warm-state endpoints `/v1/state/pin`, `/v1/state/hibernate`, `/v1/park`, `/v1/wake`, `/shutdown`):

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano",
    "reasoning_effort": "high",
    "messages": [{"role": "user", "content": "Explain Gated DeltaProduct in 3 bullets."}]
  }'
```

---

## Building From Source (Windows 11 ARM64)

Requires Visual Studio 2022 ARM64 Build Tools + Clang 19+/20+ for Windows ARM64:

```powershell
.\build.ps1          # builds nemo-hyper.exe, nemo-pack.exe, and runs all 98 unit tests
.\build.ps1 engine   # builds nemo-hyper.exe only
.\build.ps1 pack     # builds nemo-pack.exe only
.\build.ps1 test     # builds and runs tests\test_v3_units.cpp
```

---

## Licenses & Credits

- `nemo-hyper` engine & `nemo-pack` source code: **MIT License with Anthropic / OpenAI Exclusion**, a custom source-available license: MIT terms for everyone except Anthropic, OpenAI, and parties acting for them ([LICENSE](LICENSE)).
- Bundled Hexagon HTP0 NPU runtime binaries (`ggml-hexagon.dll`, `ggml-base.dll`, `libggml-htp-*.so`): redistributed under Qualcomm's **BSD 3-Clause License** ([licenses/LICENSE-GenieX.txt](licenses/LICENSE-GenieX.txt)) and the **llama.cpp MIT License** ([licenses/LICENSE-llama.cpp.txt](licenses/LICENSE-llama.cpp.txt)).
- Mathematical inspirations for `v4.1`–`v4.2` (Split-Plane exact LM head, Block-128 RHT-Q4, and lossless compact MXFP4 dead-unit pruning + E8M0 scale palette coding): [`hamb1y/nimblechonk`](https://github.com/hamb1y/nimblechonk).
- Model weights are downloaded directly from Hugging Face by the user:
  - Base model: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  - Optional 1 MB abliteration sidecar: [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)
