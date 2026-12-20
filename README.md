# nemo-hyper

**Custom C++20 inference engine for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`), engineered specifically for Windows 11 ARM64 Snapdragon X2 Elite (Extreme) laptops.**

> **Hardware Requirement — Read First**
> This engine is **Windows 11 ARM64 only**, hand-tuned for **Qualcomm Snapdragon X2 Elite / X2 Elite Extreme** (18-core Oryon ARMv8.7-A `I8MM` + `DOTPROD` + `FP16` + `BF16` + **Hexagon HTP0 NPU** + NVMe `IORING`). It is **not** an x86_64 or CUDA engine. Recommended RAM: **48 GB** (runs on 32 GB+ with automatic elastic expert-cache trimming).

---

## One-Click Install (Stock, Abliterated, or Both)

Open **PowerShell** on your Snapdragon X2 Elite laptop and paste:

```powershell
irm https://raw.githubusercontent.com/1jrcook/nemo-hyper/main/install.ps1 | iex
```

Or download **`Install-NemoHyper.cmd`** from the [latest Release](https://github.com/1jrcook/nemo-hyper/releases/latest) and double-click it.

### During install, choose your variant:
1. **Stock** — Official [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
2. **Abliterated (OpenUncensored)** — Official base + the verified **1.0 MB** [`abliteration_edit.safetensors`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) load-time orthogonal projection sidecar (`116 ms` at load, **0 extra MB RAM**, **0% runtime slowdown**)
3. **Both (Recommended — only +1 MB extra SSD!)** — Packs one shared `55.11 GB` `.nch2` model (+ optional `3.34 GB` Pixtral Vision `.nchv`) and creates two one-click launchers (**Stock** and **Uncensored**) with isolated NVMe prefix caches.

### What the installer sets up automatically
- Prebuilt `nemo-hyper.exe` (`v3.5`), `nemo-pack.exe`, and the minimal Hexagon HTP0 NPU runtime (`npu/`) — **zero Python, zero compiler required**.
- Resumable download of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (~`63.3 GB` raw, optionally deleted right after packing so final disk footprint is **~`58.5 GB`** with Vision or **~`55.1 GB`** text-only).
- One-click Desktop & folder launchers (`Start-NemoHyper-Stock.cmd` / `Start-NemoHyper-Uncensored.cmd`) that start the **OpenAI-compatible server** (`http://127.0.0.1:8080/v1`) and automatically open the bundled dark-mode local web chat UI (`ui/chat.html`) with reasoning effort controls (`off`/`low`/`high`/`xhigh`) and image attachments.

Non-interactive flags are also supported:
```powershell
.\install.ps1 -Variant Both -InstallDir "C:\NemoHyper" -KeepRaw:$false
```

---

## Measured Performance (Snapdragon X2 Elite Extreme, 48 GB RAM)

Zero additional weight quantization: routed MoE stays native **MXFP4**, dense trunk stays **Q8_0**, routers stay exact **BF16**, vision stays **BF16**, and KV uses 4-subblock symmetric **`int8`** (5× higher mantissa precision than FP8 E4M3).

| Benchmark (HTP0 NPU + 16T Oryon CPU) | Stock NemoChonk-Nano-95B | OpenUncensored (`--ablit` 1 MB Sidecar) |
|---|---|---|
| Load-time sidecar projection | — | **116.1 ms** (72 dense residual writers, exact `0.150` ratio) |
| Cold model load | 6.00 s | **5.03 s** |
| Coding prompt 1 (220 tok, temp 0.6) | 25.8 t/s (51.6 t/s prefill) | **25.3 t/s** (**53.1 t/s** prefill) |
| Coding prompt 2 (220 tok, temp 0.6) | 26.9 t/s (45.2 t/s prefill) | **26.7 t/s** (**44.6 t/s** prefill) |
| LRU Cache codegen (thinking off) | — | **31.1 t/s** |
| Long prompt prefill (NPU+CPU hybrid) | up to **~162 t/s** | up to **~162 t/s** |
| Active expert RAM footprint | 26.54 GB | **26.72 GB** (0.00 MB sidecar overhead) |
| NVMe `.nchctx` warm-state restore | **~5.01 GB/s** | **~5.01 GB/s** (isolated `ablit_<hash8>` dir) |

---

## Architecture & Engineering Notes (`Mistral 5 Nano`)

Why `NemoChonk-Nano-95B-A7B-Preview` flies on a 48 GB thin-and-light laptop when you build a bespoke engine for its exact math:

### 1. Model Topology
- **95B total / ~7B active**, `dim = 3072`, `vocab = 262,144` (Tekken v15), `max_pos_embd = 1,048,576` (1M), 3-stream **Wide Residual** (`hc_streams = 3`, `wide_max_forget = 0.1`).
- **32 × Gated DeltaProduct (GDP) layers** (`24` heads, `k_dim = 128`, `v_dim = 64`, `conv_k = 4`, `P = 3` Householder) → **fixed `31.66 MB` recurrent state** regardless of context length.
- **8 × Sparse MQA + DSA Lightning Indexer layers** (`16` Q heads, **`1` KV head**, `head_dim = 256`; DSA `4` heads × `128`, `top_k = 2048`) → only **`~5.6 KB/tok`** (`1.45 GB` at 256K, `5.8 GB` at 1M).
- **28 trunk Shortcut MoE + 4 dense MLP (`hidden = 12288`) + Block 40 MTP (MQA + MoE):**
  - `512` routed experts (`top-10`), exact BF16 router (bias in score space), latent projection `3072 → 768`, expert hidden `4096`, `routed_scale = 3.16`, plus `4096`-wide shared expert.
  - **Clamped ReLU² (`clamp 16`)** → **~85% dead neurons per token**.
- **Native Pixtral / Mistral-3+ Vision:** `3.34 GB` BF16 `.nchv` sidecar loaded lazily and auto-unloaded when idle (`--vision-idle-s 90`).

### 2. Core Engine Breakthroughs
- **Column-Major ReLU²-Sparse `w2` (`NCH2`):** Repacks MXFP4 routed `w2` (`[4096, 768]`) and load-time transposes Q8_0 shared/dense `w2` into column-major order, skipping ~85% zero neurons losslessly (~6–8× less `w2` DRAM bandwidth).
- **3-Tier Memory + Windows `IORING` NVMe Streaming:**
  - Tier 0 (`4.55 GB`): Dense trunk, shared experts, LM head, MTP dense pinned in RAM.
  - Tier 1 (`49.63 GB`): `14,848` page-aligned native MXFP4 experts (`3,342,336 B` = exact `816 × 4KB` pages) streamed via `NO_BUFFERING` `IORING` with an elastic LRU pool that cleanly `MEM_DECOMMIT`s slabs to Windows under KV/Vision pressure (**0% OS swap**).
  - **Layer-First Macro-Prefill (`--macro-prefill-m 1024`):** Reads cold NVMe experts once sequentially per layer and batches them through ARM64 `vmmlaq_s32` (I8MM).
  - **Persistent Hot-Expert Heatmap (`nemo_heat.bin`):** Pre-warms the hottest routed experts on startup.
- **1-Buffer Hexagon HTP0 NPU + Concurrent CPU Overlap:** Packs all 40 mixers + 4 dense MLPs + shared experts into **one single `<3.35 GB` pinned VMEM buffer** (no FastRPC 64-FD thrashing) with fused 4-way GDP QKV+Gate and 3-way MQA QKV graphs. Because Shortcut MoE is mathematically independent of the mixer/shared path, HTP0 runs dense projections asynchronously while 16 Oryon cores compute routed MXFP4 experts + NVMe fills misses.
- **Massive Context (`256K – 1M`):** 256-token paged `int8` KV + exact 2-level branch-and-bound page-envelope DSA pruning (prunes 65–85% of pages with **100% mathematically identical top-2048 selection**), Split-K FlashDecoding MQA, algebraic 2-pass fused P=3 Householder GDP + chunkwise WY prefill, Copy-on-Write `shared_ptr<KvPage>`, and NVMe `.nchctx` warm-state persistence.
- **Built-In Block-40 MTP Speculative Decoding:** Adaptive throughput-bandit depth (`K = 1..3`) + staged lazy `lm_head` verification.
- **Zero-Overhead `--ablit` Sidecar (`src/ablit_sidecar.h`):** Projects all 72 dense residual-writer matrices across blocks `8..35` (`28 × attn_out`, `22 × ffn_down_shexp`, `22 × ffn_latent_up`) in-place inside `tier0_mem_` *before* HTP0/GPU upload.

---

## OpenAI-Compatible API Usage

Once started, `nemo-hyper` serves a standard OpenAI API at `http://127.0.0.1:8080/v1` (supports streaming, tool calling, `reasoning_effort`, Pixtral `image_url`, continuous batching `-np 4`, and warm-state endpoints `/v1/state/pin`, `/v1/state/hibernate`, `/v1/park`, `/v1/wake`, `/shutdown`):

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
.\build.ps1          # builds nemo-hyper.exe, nemo-pack.exe, and runs 56 unit tests
.\build.ps1 engine   # builds nemo-hyper.exe only
.\build.ps1 pack     # builds nemo-pack.exe only
.\build.ps1 test     # builds and runs tests\test_v3_units.cpp
```

---

## Licenses & Credits

- `nemo-hyper` engine & `nemo-pack` source code: **MIT License with Anthropic / OpenAI Exclusion**, a custom source-available license: MIT terms for everyone except Anthropic, OpenAI, and parties acting for them ([LICENSE](LICENSE)).
- Bundled Hexagon HTP0 NPU runtime binaries (`ggml-hexagon.dll`, `ggml-base.dll`, `libggml-htp-*.so`): redistributed under Qualcomm's **BSD 3-Clause License** ([licenses/LICENSE-GenieX.txt](licenses/LICENSE-GenieX.txt)) and the **llama.cpp MIT License** ([licenses/LICENSE-llama.cpp.txt](licenses/LICENSE-llama.cpp.txt)).
- Model weights are downloaded directly from Hugging Face by the user:
  - Base model: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  - Optional 1 MB abliteration sidecar: [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)
