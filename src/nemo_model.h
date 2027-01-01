#pragma once
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <functional>
#include <mutex>
#include "nch_format.h"
#include "ablit_sidecar.h"
#include "thread_pool.h"
#include "kernels_arm64.h"
#include "nch3_compact.h"
#include "rht_q4_arm64.h"
#include "paged_kv.h"
#include "expert_cache.h"
#include "npu_htp.h"
#include "gpu_adreno.h"
#include "head2_arm64.h"
#include "tekken_tokenizer.h"

// ============================================================================
// NemoChonk-Nano-95B-A7B-Preview v2 ARM64 + Hexagon HTP0 NPU + NVMe Engine
//
// v2 Breakthroughs:
//   - Backward-compatible NCH1 + NCH2 Column-Major Neuron-Sparse MXFP4 w2
//     (exploits ~85% Clamped ReLU^2 sparsity -> ~6-8x less w2 bandwidth!)
//   - Dynamic 256-Token Paged FP8 E4M3 KV Cache & DSA Lightning Indexer
//     (reclaims ~1.40 GB upfront RAM -> +420 extra hot MoE experts!)
//   - Algebraic 2-Pass Fused P=3 Householder GDP Recurrence (3.3x less L1 traffic)
//   - Windows 11 Native IORING Prefetch + Cross-Layer Wide-Residual Lookahead
//   - Full-Trunk Hexagon HTP0 NPU (40 Mixers Q8_0 + 4 Dense MLPs & 28 Shared
//     Experts Q4_0 in 1 single 2.88 GB VMEM buffer) + Dual-Phase Async Overlap!
//   - Native Multimodal Vision Embedding Injection (negative pseudo-ID spans)
//   - True Multi-Slot Batched Forward (`forward_batch_multi`) for -np 4..8!
// ============================================================================

namespace nch {

struct Q8Mat {
    const int8_t*   qs   = nullptr;
    const uint16_t* d    = nullptr;
    int             rows = 0;
    int             cols = 0;
    mutable bool    cpu_decommitted = false;
};

struct Q4Mat {
    const uint8_t*  qs     = nullptr;
    const uint16_t* d      = nullptr;
    int             rows   = 0;
    int             cols   = 0;
    bool            rht128 = false;
};

struct Bf16Mat {
    const uint16_t* w    = nullptr;
    int             rows = 0;
    int             cols = 0;
};

struct F32Mat {
    const float*    w    = nullptr;
    int             rows = 0;
    int             cols = 0;
};

// Optional multimodal vision embedding override: negative pseudo-ID -> float[3072]
struct VisEmbLookup {
    std::unordered_map<int32_t, const float*> by_id;

    inline const float* find(int32_t tok_id) const {
        if (tok_id >= 0 || by_id.empty()) return nullptr;
        auto it = by_id.find(tok_id);
        return (it != by_id.end()) ? it->second : nullptr;
    }
};

struct NemoBlockWeights {
    BlockMeta    meta{};
    const float* attn_norm      = nullptr;
    const float* hc_attn_read   = nullptr; // [3]
    const float* hc_attn_write  = nullptr; // [3]
    const float* hc_attn_retain = nullptr; // [3]

    // Mixer: GDP or MQA
    Q8Mat        attn_q, attn_k, attn_v, attn_out;
    // GDP-only
    Q8Mat        attn_gate;       // [1536, 3072]
    Q4Mat        gdp_q4_wqkvg;    // optional fused [18432, 3072] RHT-128 Q4_SOA for CPU non-MoE GDP!
    const float* ssm_conv1d = nullptr; // [16896, 4]
    F32Mat       ssm_alpha;       // [24, 3072]
    F32Mat       ssm_beta;        // [72, 3072]
    const float* ssm_a    = nullptr;   // [24] (-exp(A_log))
    const float* ssm_dt_b = nullptr;   // [24]
    const float* ssm_norm = nullptr;   // [1536]

    // MQA + DSA Indexer-only
    const float* idx_q_norm   = nullptr; // [3072]
    const float* idx_q_norm_b = nullptr; // [3072]
    const float* idx_k_norm   = nullptr; // [128]
    const float* idx_k_norm_b = nullptr; // [128]
    Q8Mat        idx_wq_b;        // [512, 3072]
    F32Mat       idx_wk;          // [128, 3072]
    F32Mat       idx_proj;        // [4, 3072]

    // FFN
    const float* ffn_norm      = nullptr;
    const float* hc_ffn_read   = nullptr;
    const float* hc_ffn_write  = nullptr;
    const float* hc_ffn_retain = nullptr;

    // Dense MLP
    Q8Mat        ffn_up, ffn_down, ffn_down_col;
    Q4Mat        ffn_up_q4, ffn_down_q4; // Exp 5e: RHT-128 Q4_SOA for 4 Dense MLPs!

    // Shortcut MoE
    const float* hc_moe_read      = nullptr;
    const float* ffn_pre_exp_norm = nullptr;
    Bf16Mat      ffn_gate_inp;    // [512, 3072] exact BF16 router!
    const float* ffn_exp_probs_b  = nullptr; // [512]
    Q8Mat        ffn_latent_down; // [768, 3072]
    Q8Mat        ffn_latent_up;   // [3072, 768]
    const float* ffn_routed_norm  = nullptr; // [768]
    Q8Mat        ffn_up_shexp;    // [4096, 3072]
    Q8Mat        ffn_down_shexp;  // [3072, 4096] (row-major key for HTP0 VMEM)
    Q8Mat        ffn_down_shexp_col; // [4096, 3072] (v3 column-major ReLU^2-sparse Q8_0!)
    Q4Mat        ffn_up_shexp_q4;    // Exp 4c: RHT-128 Q4_SOA [4096, 3072]
    Q4Mat        ffn_down_shexp_q4;  // Exp 4c: RHT-128 Q4_SOA [3072, 4096]
    bool         shexp_npu_only   = false;
};

// Runtime recurrent + Paged FP8 KV + DSA indexer state for one active conversation slot
struct NemoState {
    int max_ctx = 0;
    int cur_pos = 0;

    // 32 GDP layers: S_T[32][24 * 64 * 128] (25.17 MB) + conv[32][3 * 16896] (6.49 MB)
    std::vector<float> gdp_state;
    std::vector<float> gdp_conv;

    // 8 trunk Sparse MQA layers: Dynamic 256-token Paged FP8 E4M3 KV + Indexer K (5.17 KB/tok!)
    PagedKvLayer kv[8];

    // Lazily allocated speculative rollback snapshot buffers (allocated only when slot uses MTP/spec!)
    int  spec_saved_m = 0;
    bool spec_bufs_ready = false;
    std::vector<float> snap_gdp_state;
    std::vector<float> snap_gdp_conv;
    std::vector<float> spec_conv_in; // [32][8][16896]
    std::vector<float> spec_k;       // [32][8][9216]
    std::vector<float> spec_v;       // [32][8][4608]
    std::vector<float> spec_g;       // [32][8][24]
    std::vector<float> spec_beta;    // [32][8][72]

    void init(int ctx_len, int n_gdp = 32, int n_mqa = 8) {
        max_ctx = ctx_len;
        cur_pos = 0;
        gdp_state.assign((size_t)n_gdp * 24 * 64 * 128, 0.0f);
        gdp_conv.assign((size_t)n_gdp * 3 * 16896, 0.0f);
        for (int a = 0; a < std::min(n_mqa, 8); ++a) kv[a].init(ctx_len);
        spec_bufs_ready = false;
    }

    void ensure_spec_buffers(int n_gdp = 32) {
        if (spec_bufs_ready) return;
        snap_gdp_state.resize(gdp_state.size());
        snap_gdp_conv.resize(gdp_conv.size());
        spec_conv_in.resize((size_t)n_gdp * 8 * 16896);
        spec_k.resize((size_t)n_gdp * 8 * 9216);
        spec_v.resize((size_t)n_gdp * 8 * 4608);
        spec_g.resize((size_t)n_gdp * 8 * 24);
        spec_beta.resize((size_t)n_gdp * 8 * 72);
        spec_bufs_ready = true;
    }

    void reset(bool release_extra_pages = false) {
        cur_pos = 0;
        std::fill(gdp_state.begin(), gdp_state.end(), 0.0f);
        std::fill(gdp_conv.begin(), gdp_conv.end(), 0.0f);
        for (int a = 0; a < 8; ++a) kv[a].reset(release_extra_pages);
    }

    float* gdp_s_ptr(int g) { return gdp_state.data() + (size_t)g * (24 * 64 * 128); }
    float* gdp_c_ptr(int g) { return gdp_conv.data()  + (size_t)g * (3 * 16896); }
};

// One slot's contribution to a multi-slot continuous-batching forward pass
struct BatchSlotReq {
    NemoState*          st                 = nullptr;
    const int32_t*      tokens             = nullptr;
    int                 count              = 0;
    int                 compute_logits     = 0;       // last `compute_logits` tokens of this slot
    float*              out_logits         = nullptr; // [compute_logits * V]
    float*              out_h              = nullptr; // [count * 3072] (optional)
    bool                save_spec_rollback = false;   // requires count <= 8
    const VisEmbLookup* vis                = nullptr; // optional negative pseudo-ID vision embeddings
    int                 lm_top_k           = 0;       // 0 = default (128), <0 = full exact, >0 = exact top-K
    const int32_t*      lm_force_ids       = nullptr; // optional recent token IDs for repeat_penalty
    int                 lm_force_n         = 0;
    float               lm_repeat_penalty  = 1.0f;
    float               lm_delta_floor     = -1e30f;  // certified top_p/min_p logit cutoff (z_max + delta)
};

class NemoModel {
public:
    NchHeader        hdr{};
    ExpertBlobLayout exp_layout{};
    bool             is_v2_col_w2  = false; // true if NCH2/NCH3 (column-major ReLU^2 sparse w2!)
    bool             is_v3_compact = false; // true if NCH3 (lossless compact MXFP4: dead-unit prune + grp4 E8M0 scale palette!)
    TekkenTokenizer  tokenizer;
    ExpertStore      store;
    HexagonNpu       npu;

    // Global weights
    const float* output_norm          = nullptr;
    const float* hc_head_read         = nullptr;
    Q8Mat        output; // [262144, 3072]
    SplitLmHead  split_lm; // Certified 4+4 split-plane lm_head (0.53x bandwidth, 100% bit-exact!)

    // MTP global weights
    Q8Mat        mtp_eh_proj; // [3072, 6144]
    const float* mtp_enorm            = nullptr;
    const float* mtp_hnorm            = nullptr;
    const float* mtp_shared_head_norm = nullptr;

    // Blocks 0..39 (trunk) + 40 (MTP)
    NemoBlockWeights blocks[41]{};

    // NPU, GPU & runtime controls
    AdrenoGpu gpu;
    bool use_gpu             = false;
    bool use_gpu_nonmoe_m1   = false; // true if CPU+Adreno (K50%) beats CPU+HTP0 (q*) on non-MoE GDP
    bool use_gpu_nonmoe_m4   = false;
    bool use_npu             = false;
    bool         enable_lookahead = true;
    uint64_t     ablit_hash       = 0;
    std::string  ablit_path;
    int          ablit_matrices   = 0;
    double lookahead_miss_ewma = 1.0; // Adaptive lookahead gating: skips 5.4 GB BF16 router work when RAM hit > 98.5%!
    int  npu_split           = -1;   // -1 = auto q* live calibration, else 0 / 25 / 33
    int  q_star_m1           = 0;    // calibrated non-MoE GDP HTP0 split % for M=1
    int  q_star_m4           = 0;    // calibrated non-MoE GDP HTP0 split % for M=2..15
    int  npu_sync_min_m      = 8;    // Synchronous HTP0 beats 14-core Oryon CPU from M=8+ (multi-slot & prefill!)
    int  prefill_chunk       = 128;  // Standard interleaved prefill chunk
    int  macro_prefill_m     = 1024; // FreeToken Full-Layer Macro-Prefill chunk size (512..2048)

    struct ProfStats {
        bool   enabled = false;
        double gdp_proj_ms = 0, gdp_rec_ms = 0, gdp_wo_ms = 0;
        double mqa_proj_ms = 0, mqa_attn_ms = 0, mqa_wo_ms = 0;
        double dense_ffn_ms = 0, shared_exp_ms = 0;
        double router_ms = 0, prefetch_ms = 0, routed_lat_ms = 0, routed_exp_ms = 0, npu_wait_ms = 0;
        double lm_head_ms = 0, rollback_ms = 0;
        double mtp_draft_ms = 0, mtp_lmhead_ms = 0, mtp_commit_ms = 0;
        uint64_t dsa_pages_total  = 0;
        uint64_t dsa_pages_pruned = 0;
        void reset() {
            gdp_proj_ms = gdp_rec_ms = gdp_wo_ms = 0;
            mqa_proj_ms = mqa_attn_ms = mqa_wo_ms = 0;
            dense_ffn_ms = shared_exp_ms = 0;
            router_ms = prefetch_ms = routed_lat_ms = routed_exp_ms = npu_wait_ms = 0;
            lm_head_ms = rollback_ms = 0;
            mtp_draft_ms = mtp_lmhead_ms = mtp_commit_ms = 0;
            dsa_pages_total = dsa_pages_pruned = 0;
        }
    };
    ProfStats prof{};

    ~NemoModel() { close(); }

    void close() {
        split_lm.close();
        gpu.shutdown();
        npu.shutdown();
        store.close();
        if (dense_q4_mem_) { VirtualFree(dense_q4_mem_, 0, MEM_RELEASE); dense_q4_mem_ = nullptr; }
        if (shexp_q4_mem_) { VirtualFree(shexp_q4_mem_, 0, MEM_RELEASE); shexp_q4_mem_ = nullptr; }
        if (gdp_q4_mem_) { VirtualFree(gdp_q4_mem_, 0, MEM_RELEASE); gdp_q4_mem_ = nullptr; }
        if (col_w2_mem_) { VirtualFree(col_w2_mem_, 0, MEM_RELEASE); col_w2_mem_ = nullptr; }
        if (tier0_mem_)  { VirtualFree(tier0_mem_,  0, MEM_RELEASE); tier0_mem_  = nullptr; }
        tier0_q8_ranges_.clear();
        nch_path_.clear();
    }

    // Self-healing safety guard: if a Tier-0 Q8_SOA matrix was MEM_DECOMMIT'd after HTP0 upload
    // and CPU fallback is ever triggered (e.g. CDSP driver reset), re-commit its 4KB pages and
    // re-hydrate exact bytes from the .nch/.nch2 file instead of dereferencing uncommitted memory!
    bool ensure_cpu_committed(const Q8Mat& m) const {
        if (!m.cpu_decommitted) return true;
        std::lock_guard<std::mutex> lk(recommit_mu_);
        if (!m.cpu_decommitted) return true;
        auto it = tier0_q8_ranges_.find(m.qs);
        if (it == tier0_q8_ranges_.end() || !tier0_mem_) return false;
        uintptr_t p0 = (uintptr_t)(tier0_mem_ + it->second.first);
        uintptr_t p1 = p0 + (uintptr_t)it->second.second;
        uintptr_t a0 = (p0 + 4095ULL) & ~4095ULL;
        uintptr_t a1 = p1 & ~4095ULL;
        if (a1 > a0) {
            SIZE_T len = (SIZE_T)(a1 - a0);
            if (!VirtualAlloc((void*)a0, len, MEM_COMMIT, PAGE_READWRITE)) {
                fprintf(stderr, "[nemo-hyper] ERROR: VirtualAlloc(MEM_COMMIT) failed for %zu B Tier-0 recovery!\n", (size_t)len);
                return false;
            }
            uint64_t rel_off  = (uint64_t)(a0 - (uintptr_t)tier0_mem_);
            uint64_t file_off = hdr.tier0_offset + rel_off;
            bool read_ok = false;
            if (!nch_path_.empty()) {
                HANDLE hr = CreateFileA(nch_path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (hr != INVALID_HANDLE_VALUE) {
                    LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)file_off;
                    if (SetFilePointerEx(hr, li, nullptr, FILE_BEGIN)) {
                        uint8_t* dst = (uint8_t*)a0;
                        uint64_t rem = (uint64_t)len;
                        read_ok = true;
                        while (rem > 0) {
                            DWORD chunk = (rem > (1ULL << 27)) ? (1U << 27) : (DWORD)rem;
                            DWORD got = 0;
                            if (!ReadFile(hr, dst, chunk, &got, nullptr) || got == 0) { read_ok = false; break; }
                            dst += got; rem -= got;
                        }
                    }
                    CloseHandle(hr);
                }
            }
            fprintf(stderr, "[nemo-hyper] Re-committed %.1f MB Tier-0 Q8_SOA pages from NVMe after NPU fallback (read=%s)\n",
                    (double)len / 1e6, read_ok ? "ok" : "zeroed");
        }
        m.cpu_decommitted = false;
        return true;
    }

    bool load(const std::string& path_in, double ram_budget_gb, const std::string& run_in,
              bool enable_npu, const std::string& npu_dir, int npu_min_m = 1, int split_pct = -1,
              double reserve_extra_gb = 0.0, bool enable_gpu = false, const std::string& ablit_path_in = "", float ablit_scale_in = 1.0f)
    {
        close();
        std::string nch_path = path_in;
        if (nch_path.size() >= 5 && _stricmp(nch_path.c_str() + nch_path.size() - 5, ".gguf") == 0) {
            // Prefer .nch3 if sibling exists, else .nch2, else .nch
            std::string base = nch_path.substr(0, nch_path.size() - 5);
            if (GetFileAttributesA((base + ".nch3").c_str()) != INVALID_FILE_ATTRIBUTES) {
                nch_path = base + ".nch3";
            } else if (GetFileAttributesA((base + ".nch2").c_str()) != INVALID_FILE_ATTRIBUTES) {
                nch_path = base + ".nch2";
            } else {
                nch_path = base + ".nch";
            }
        }
        nch_path_ = nch_path;
        auto t0 = std::chrono::steady_clock::now();

        HANDLE h = CreateFileA(nch_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[nemo-hyper] ERROR: Cannot open %s (err=%lu)\n", nch_path.c_str(), GetLastError());
            return false;
        }

        auto read_exact = [&](uint64_t off, void* dst, uint64_t sz) -> bool {
            LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)off;
            if (!SetFilePointerEx(h, li, nullptr, FILE_BEGIN)) return false;
            uint8_t* p = (uint8_t*)dst;
            uint64_t rem = sz;
            while (rem > 0) {
                DWORD chunk = (rem > (1ULL << 27)) ? (1U << 27) : (DWORD)rem;
                DWORD got = 0;
                if (!ReadFile(h, p, chunk, &got, nullptr) || got == 0) return false;
                p += got; rem -= got;
            }
            return true;
        };

        if (!read_exact(0, &hdr, sizeof(hdr)) || hdr.magic != NCH_MAGIC) {
            fprintf(stderr, "[nemo-hyper] ERROR: Invalid NCH1 magic in %s\n", nch_path.c_str());
            CloseHandle(h);
            return false;
        }
        is_v2_col_w2  = (hdr.version >= NCH_VERSION_V2);
        is_v3_compact = (hdr.version >= NCH_VERSION_V3);
        exp_layout = compute_expert_layout(hdr.cfg.expert_latent_dim, hdr.cfg.expert_hidden_dim);

        // 1. Load compact Tekken v15 tokenizer
        std::vector<uint8_t> tok_blob(hdr.tok_size);
        if (!read_exact(hdr.tok_offset, tok_blob.data(), hdr.tok_size) ||
            !tokenizer.load_from_blob(tok_blob.data(), hdr.tok_size)) {
            fprintf(stderr, "[nemo-hyper] ERROR: Failed loading Tekken v15 tokenizer\n");
            CloseHandle(h);
            return false;
        }

        // 2. Load Tier 0 tensor directory & dense trunk (~4.63 GB)
        std::vector<NchTensorDesc> dir(hdr.n_tier0_tensors);
        if (!read_exact(hdr.dir_offset, dir.data(), dir.size() * sizeof(NchTensorDesc))) {
            CloseHandle(h);
            return false;
        }
        tier0_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)hdr.tier0_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!tier0_mem_) {
            fprintf(stderr, "[nemo-hyper] ERROR: VirtualAlloc failed for %.2f GB Tier 0\n", hdr.tier0_size / 1e9);
            CloseHandle(h);
            return false;
        }
        if (!read_exact(hdr.tier0_offset, tier0_mem_, hdr.tier0_size)) {
            fprintf(stderr, "[nemo-hyper] ERROR: Failed reading Tier 0\n");
            CloseHandle(h);
            return false;
        }
        CloseHandle(h);

        std::unordered_map<std::string, const NchTensorDesc*> tmap;
        tmap.reserve(dir.size() * 2);
        for (const auto& d : dir) tmap[d.name] = &d;

        auto get_f32 = [&](const std::string& name) -> const float* {
            auto it = tmap.find(name);
            if (it == tmap.end()) { fprintf(stderr, "FATAL: Missing tensor %s\n", name.c_str()); exit(1); }
            return (const float*)(tier0_mem_ + it->second->offset);
        };
        auto get_f32_mat = [&](const std::string& name) -> F32Mat {
            auto it = tmap.find(name);
            if (it == tmap.end()) { fprintf(stderr, "FATAL: Missing tensor %s\n", name.c_str()); exit(1); }
            return { (const float*)(tier0_mem_ + it->second->offset), (int)it->second->rows, (int)it->second->cols };
        };
        auto get_bf16_mat = [&](const std::string& name) -> Bf16Mat {
            auto it = tmap.find(name);
            if (it == tmap.end()) { fprintf(stderr, "FATAL: Missing tensor %s\n", name.c_str()); exit(1); }
            return { (const uint16_t*)(tier0_mem_ + it->second->offset), (int)it->second->rows, (int)it->second->cols };
        };
        auto get_q8_mat = [&](const std::string& name) -> Q8Mat {
            auto it = tmap.find(name);
            if (it == tmap.end()) { fprintf(stderr, "FATAL: Missing tensor %s\n", name.c_str()); exit(1); }
            const uint8_t* base = tier0_mem_ + it->second->offset;
            return { (const int8_t*)base, (const uint16_t*)(base + it->second->scales_off),
                     (int)it->second->rows, (int)it->second->cols };
        };

        output_norm          = get_f32("output_norm");
        hc_head_read         = get_f32("hc_head_read");
        output               = get_q8_mat("output");
        mtp_eh_proj          = get_q8_mat("mtp_eh_proj");
        mtp_enorm            = get_f32("mtp_enorm");
        mtp_hnorm            = get_f32("mtp_hnorm");
        mtp_shared_head_norm = get_f32("mtp_shared_head_norm");

        for (uint32_t bid = 0; bid <= hdr.cfg.n_blocks; ++bid) {
            const bool draft = (bid == hdr.cfg.n_blocks);
            auto& b = blocks[bid];
            b.meta = hdr.cfg.blocks[bid];
            b.shexp_npu_only = false;
            std::string p = "blk." + std::to_string(bid) + ".";
            b.attn_norm = get_f32(p + "attn_norm");
            if (!draft) {
                b.hc_attn_read   = get_f32(p + "hc_attn_read");
                b.hc_attn_write  = get_f32(p + "hc_attn_write");
                b.hc_attn_retain = get_f32(p + "hc_attn_retain");
            }
            if (b.meta.is_gdp) {
                b.attn_q     = get_q8_mat(p + "attn_q");
                b.attn_k     = get_q8_mat(p + "attn_k");
                b.attn_v     = get_q8_mat(p + "attn_v");
                b.attn_out   = get_q8_mat(p + "attn_out");
                b.attn_gate  = get_q8_mat(p + "attn_gate");
                b.ssm_conv1d = get_f32(p + "ssm_conv1d");
                b.ssm_alpha  = get_f32_mat(p + "ssm_alpha");
                b.ssm_beta   = get_f32_mat(p + "ssm_beta");
                b.ssm_a      = get_f32(p + "ssm_a");
                b.ssm_dt_b   = get_f32(p + "ssm_dt_b");
                b.ssm_norm   = get_f32(p + "ssm_norm");
            } else {
                b.attn_q       = get_q8_mat(p + "attn_q");
                b.attn_k       = get_q8_mat(p + "attn_k");
                b.attn_v       = get_q8_mat(p + "attn_v");
                b.attn_out     = get_q8_mat(p + "attn_out");
                b.idx_q_norm   = get_f32(p + "idx_q_norm");
                b.idx_q_norm_b = get_f32(p + "idx_q_norm_b");
                b.idx_k_norm   = get_f32(p + "idx_k_norm");
                b.idx_k_norm_b = get_f32(p + "idx_k_norm_b");
                b.idx_wq_b     = get_q8_mat(p + "idx_wq_b");
                b.idx_wk       = get_f32_mat(p + "idx_wk");
                b.idx_proj     = get_f32_mat(p + "idx_proj");
            }
            if (b.meta.ffn_type != FFN_NONE) {
                b.ffn_norm = get_f32(p + "ffn_norm");
                if (!draft) {
                    b.hc_ffn_read   = get_f32(p + "hc_ffn_read");
                    b.hc_ffn_write  = get_f32(p + "hc_ffn_write");
                    b.hc_ffn_retain = get_f32(p + "hc_ffn_retain");
                }
                if (b.meta.ffn_type == FFN_DENSE) {
                    b.ffn_up   = get_q8_mat(p + "ffn_up");
                    b.ffn_down = get_q8_mat(p + "ffn_down");
                } else {
                    if (!draft) b.hc_moe_read = get_f32(p + "hc_moe_read");
                    b.ffn_pre_exp_norm = get_f32(p + "ffn_pre_exp_norm");
                    b.ffn_gate_inp     = get_bf16_mat(p + "ffn_gate_inp");
                    b.ffn_exp_probs_b  = get_f32(p + "ffn_exp_probs_b");
                    b.ffn_latent_down  = get_q8_mat(p + "ffn_latent_down");
                    b.ffn_latent_up    = get_q8_mat(p + "ffn_latent_up");
                    b.ffn_routed_norm  = get_f32(p + "ffn_routed_norm");
                    b.ffn_up_shexp     = get_q8_mat(p + "ffn_up_shexp");
                    b.ffn_down_shexp   = get_q8_mat(p + "ffn_down_shexp");
                }
            }
        }

        std::unordered_map<const int8_t*, std::pair<uint64_t, uint64_t>> q8_ranges;
        for (const auto& d : dir) {
            if (d.dtype == DTYPE_Q8_SOA) {
                const int8_t* qs_ptr = (const int8_t*)(tier0_mem_ + d.offset);
                q8_ranges[qs_ptr] = { d.offset, q8_soa_total_bytes(d.rows, d.cols) };
            }
        }

        // 2a-bis. Zero-Overhead Load-Time Directional Ablation Sidecar (--ablit)
        //         Projects B.<bid> [3072, R] with strength s.<bid> IN-PLACE onto the dense
        //         residual-writer Q8_SOA weights in tier0_mem_ BEFORE GPU/NPU/MTP setup ->
        //         0.00% runtime overhead, 0 MB extra RAM, 1.0 MB sidecar on disk!
        ablit_hash = 0;
        ablit_path.clear();
        ablit_matrices = 0;
        if (!ablit_path_in.empty()) {
            auto t_ab0 = std::chrono::steady_clock::now();
            AblitSidecar sc_ab;
            if (!sc_ab.load(ablit_path_in)) {
                fprintf(stderr, "[ablit] FATAL: failed to load abliteration sidecar '%s'\n", ablit_path_in.c_str());
                return false;
            }
            struct AblitJob { Q8Mat* mat; const AblitBlock* ab; };
            std::vector<AblitJob> ab_jobs;
            for (const auto& kv : sc_ab.blocks) {
                int bid = kv.first;
                const AblitBlock& ab = kv.second;
                if (bid < 0 || (uint32_t)bid >= hdr.cfg.n_blocks) continue;
                auto& b = blocks[bid];
                auto maybe_add = [&](Q8Mat& m) {
                    if (m.qs && m.d && m.rows == ab.rows && (m.cols & 31) == 0) {
                        ab_jobs.push_back({ &m, &ab });
                    }
                };
                maybe_add(b.attn_out);
                if (b.meta.ffn_type == FFN_DENSE) {
                    maybe_add(b.ffn_down);
                } else if (b.meta.ffn_type == FFN_MOE) {
                    maybe_add(b.ffn_down_shexp);
                    maybe_add(b.ffn_latent_up);
                }
            }
            std::vector<double> ratios(ab_jobs.size(), 0.0);
            if (!ab_jobs.empty()) {
                ThreadPool apool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
                apool.parallel_for((int)ab_jobs.size(), [&](int j0, int j1, int) {
                    for (int ji = j0; ji < j1; ++ji) {
                        Q8Mat* m = ab_jobs[ji].mat;
                        ratios[ji] = AblitSidecar::project_q8_soa_inplace(
                            const_cast<int8_t*>(m->qs), const_cast<uint16_t*>(m->d),
                            m->rows, m->cols, *ab_jobs[ji].ab, ablit_scale_in);
                    }
                }, 1);
            }
            double sum_r = 0.0;
            for (double v : ratios) if (v >= 0.0) sum_r += v;
            double mean_r = ab_jobs.empty() ? 0.0 : (sum_r / (double)ab_jobs.size());
            double ms_ab = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ab0).count();
            ablit_hash = sc_ab.file_hash;
            ablit_path = ablit_path_in;
            ablit_matrices = (int)ab_jobs.size();
            printf("[ablit] Applied sidecar '%s': %d residual-writer matrices across %zu blocks in %.1f ms (mean residual ratio=%.3f, hash=%016llx, 0.00 MB extra RAM, 0.00%% runtime overhead)\n",
                   ablit_path_in.c_str(), ablit_matrices, sc_ab.blocks.size(), ms_ab, mean_r, (unsigned long long)ablit_hash);
        }

        // 2b. Build Certified 4+4 Split-Plane LM Head (ARM64 NEON + I8MM, 100% Bit-Exact!)
        //     Losslessly splits output.qs (805.3 MB) into 4-bit Plane H (402.7 MB) + 4-bit Plane L (402.7 MB)
        //     sharing output.d (50.3 MB) in-place, then MEM_DECOMMITs output.qs (+1.05 MB net RAM, saves 120 MB
        //     Adreno WDDM reserve = +36 MoE experts, ~1.8x faster lm_head with ZERO WDDM stalls!).
        //     Adreno Vulkan still initializes when --gpu is set so Macro-Prefill macro_w1 remains 100% active!
        use_gpu = false;
        use_gpu_nonmoe_m1 = false;
        use_gpu_nonmoe_m4 = false;
        const int8_t* orig_output_qs = output.qs;
        bool output_moved_native_vk = false;
        bool output_split_ready = false;
        if (output.qs && output.d && output.rows >= 65536 && (output.cols & 127) == 0) {
            auto tsh0 = std::chrono::steady_clock::now();
            ThreadPool sp_pool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
            if (split_lm.build(sp_pool, output.qs, output.d, output.rows, output.cols)) {
                output_split_ready = true;
                uintptr_t p0 = (uintptr_t)orig_output_qs;
                uintptr_t p1 = p0 + (uintptr_t)q8_soa_qs_bytes((uint32_t)output.rows, (uint32_t)output.cols);
                if ((uintptr_t)output.d >= p1) {
                    uintptr_t a0 = (p0 + 4095ULL) & ~4095ULL;
                    uintptr_t a1 = p1 & ~4095ULL;
                    if (a1 > a0 && VirtualFree((void*)a0, (SIZE_T)(a1 - a0), MEM_DECOMMIT)) {
                        output.cpu_decommitted = true;
                    }
                }
                double sh_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tsh0).count();
                printf("[head2-arm64] Certified 4+4 Split-Plane lm_head [%dx%d] built in %.1f ms (Plane H=%.1f MB, 100%% bit-exact, +1.0 MB net RAM, saves 120 MB WDDM!)\n",
                       output.rows, output.cols, sh_ms, ((double)output.rows * (output.cols / 2)) / 1e6);
            }
        }
        if (enable_gpu && gpu.init()) {
            if (output_split_ready) {
                use_gpu = true;
                printf("[gpu-adreno] Adreno X2-90 ready for Macro-Prefill (lm_head served by CPU Split-Plane Head2, 0 MB WDDM reserve!)\n");
            } else {
                const int8_t* vk_qs = nullptr;
                const uint16_t* vk_d = nullptr;
                if (gpu.alloc_q8_mat_native(output.qs, output.d, output.rows, output.cols, vk_qs, vk_d)) {
                    output.qs = vk_qs;
                    output.d  = vk_d;
                    output_moved_native_vk = true;
                    use_gpu = true;
                    printf("[gpu-adreno] Native UMA-mapped lm_head [262144x3072] (855.6 MB, DEVICE_LOCAL|HOST_CACHED, q8_v3-sg64, 0 MB net extra RAM!)\n");
                } else if (gpu.register_q8_mat(output.qs, output.d, output.rows, output.cols)) {
                    use_gpu = true;
                    printf("[gpu-adreno] Zero-copy ext_host mapped lm_head [262144x3072] (855.6 MB fallback)\n");
                }
            }
        }

        // 3. Init Hexagon HTP0 NPU FIRST & upload full dense trunk (2.88 GB hybrid Q8_0 + Q4_0!):
        //    Priority 1 (exact Q8_0): All 32 GDP + 8 MQA mixers = 2.31 GB
        //    Priority 2 (native HMX Q4_0): All 4 Dense MLPs (0.17 GB) + ALL 28 Shared Experts (0.40 GB)
        //    Total = 2.88 GB in 1 single HTP0 VMEM buffer -> 470 MB headroom for M=1..128 graphs!
        use_npu = false;
        npu_split = split_pct;
        q_star_m1 = 0;
        q_star_m4 = 0;
        double reclaimed_gb = 0.0;
        uint64_t reclaimed_bytes = 0;

        auto decommit_tier0_q8 = [&](Q8Mat& m) {
            if (!m.qs) return;
            auto it = q8_ranges.find(m.qs);
            if (it == q8_ranges.end()) return;
            uintptr_t p0 = (uintptr_t)(tier0_mem_ + it->second.first);
            uintptr_t p1 = p0 + (uintptr_t)it->second.second;
            uintptr_t a0 = (p0 + 4095ULL) & ~4095ULL;
            uintptr_t a1 = p1 & ~4095ULL;
            if (a1 > a0) {
                if (VirtualFree((void*)a0, (SIZE_T)(a1 - a0), MEM_DECOMMIT)) {
                    m.cpu_decommitted = true;
                    reclaimed_bytes += (uint64_t)(a1 - a0);
                }
            }
        };

        // Immediately MEM_DECOMMIT original tier0_mem_ copy of lm_head (now owned by native Vulkan UMA buffer!)
        // Do NOT add to reclaimed_gb (total physical RAM stayed identical: -855 MB tier0, +855 MB Vulkan UMA!).
        if (output_moved_native_vk && orig_output_qs) {
            auto it = q8_ranges.find(orig_output_qs);
            if (it != q8_ranges.end()) {
                uintptr_t p0 = (uintptr_t)(tier0_mem_ + it->second.first);
                uintptr_t p1 = p0 + (uintptr_t)it->second.second;
                uintptr_t a0 = (p0 + 4095ULL) & ~4095ULL;
                uintptr_t a1 = p1 & ~4095ULL;
                if (a1 > a0) VirtualFree((void*)a0, (SIZE_T)(a1 - a0), MEM_DECOMMIT);
            }
        }

        const bool tight_npu_ram = (ram_budget_gb > 0.0 && ram_budget_gb <= 28.0 && npu_min_m <= 1);
        if (enable_npu && npu.init(npu_dir, npu_min_m)) {
            auto qmat_q8 = [&](const Q8Mat& m) {
                if (m.qs) npu.queue_q8_soa(m.qs, m.d, m.rows, m.cols);
            };
            auto qmat_q4 = [&](const Q8Mat& m) {
                if (m.qs) npu.queue_q4_0_from_q8_soa(m.qs, m.d, m.rows, m.cols);
            };
            if (tight_npu_ram) {
                // v4.0 True Tri-Engine Tight-RAM Zero-Loss Partition (18-22 GB, 0.00 GB net RAM increase!):
                //   - Hexagon HTP0 NPU: ALL 28 MoE Mixers vertically fused into 28 single Q8_0 tensors
                //     (20 fused GDP_Quad[18432x3072] + 8 fused MQA_QKV[4608x3072] = 1.32 GB VMEM, CPU copy decommitted!)
                //     -> 1 HVX/HMX op per layer (instead of 3-4!), zero small-tensor overhead, full 3.2x M=64 prefill!
                //   - Oryon 16T Packed I8MM CPU: ALL 28 MoE Shared Experts (0.17-0.19 ms = 4.4x faster than HTP0's 0.75 ms,
                //     executed inside Phase-B NVMe CQE wait!) + Routed MXFP4 MoE!
                //   - Adreno X2-90 Vulkan q8_v3 (zero-copy ext_host, 0.00 GB WDDM overhead!): lm_head (160-166 GB/s)!
                for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                    const auto& b = blocks[bid];
                    if (b.meta.ffn_type == FFN_MOE) {
                        if (b.meta.is_gdp && b.attn_q.qs && b.attn_k.qs && b.attn_v.qs && b.attn_gate.qs) {
                            HexagonNpu::Q8Part pts[4] = {
                                { b.attn_q.qs, b.attn_q.d, b.attn_q.rows },
                                { b.attn_k.qs, b.attn_k.d, b.attn_k.rows },
                                { b.attn_v.qs, b.attn_v.d, b.attn_v.rows },
                                { b.attn_gate.qs, b.attn_gate.d, b.attn_gate.rows },
                            };
                            // Exp 3: RHT-128 native HMX Q4_0 on 20 MoE GDP wqkvg (1.20 GB -> 0.64 GB = +566 MB freed!)
                            npu.queue_q4_0_fused(pts, 4, b.attn_q.cols, true);
                        } else if (!b.meta.is_gdp && b.attn_q.qs && b.attn_k.qs && b.attn_v.qs) {
                            HexagonNpu::Q8Part pts[3] = {
                                { b.attn_q.qs, b.attn_q.d, b.attn_q.rows },
                                { b.attn_k.qs, b.attn_k.d, b.attn_k.rows },
                                { b.attn_v.qs, b.attn_v.d, b.attn_v.rows },
                            };
                            npu.queue_q8_soa_fused(pts, 3, b.attn_q.cols);
                        }
                    }
                }
            } else {
                for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                    const auto& b = blocks[bid];
                    if (b.meta.ffn_type == FFN_MOE && b.meta.is_gdp && b.attn_q.qs && b.attn_k.qs && b.attn_v.qs && b.attn_gate.qs) {
                        HexagonNpu::Q8Part pts[4] = {
                            { b.attn_q.qs, b.attn_q.d, b.attn_q.rows },
                            { b.attn_k.qs, b.attn_k.d, b.attn_k.rows },
                            { b.attn_v.qs, b.attn_v.d, b.attn_v.rows },
                            { b.attn_gate.qs, b.attn_gate.d, b.attn_gate.rows },
                        };
                        npu.queue_q8_soa_fused(pts, 4, b.attn_q.cols);
                        qmat_q8(b.attn_out);
                    } else if (b.meta.ffn_type == FFN_MOE && !b.meta.is_gdp && b.attn_q.qs && b.attn_k.qs && b.attn_v.qs) {
                        HexagonNpu::Q8Part pts[3] = {
                            { b.attn_q.qs, b.attn_q.d, b.attn_q.rows },
                            { b.attn_k.qs, b.attn_k.d, b.attn_k.rows },
                            { b.attn_v.qs, b.attn_v.d, b.attn_v.rows },
                        };
                        npu.queue_q8_soa_fused(pts, 3, b.attn_q.cols);
                        qmat_q8(b.attn_out);
                    } else {
                        qmat_q8(b.attn_q); qmat_q8(b.attn_k); qmat_q8(b.attn_v); qmat_q8(b.attn_out);
                        if (b.meta.is_gdp) qmat_q8(b.attn_gate);
                    }
                }
                for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                    const auto& b = blocks[bid];
                    if (b.meta.ffn_type == FFN_DENSE) { qmat_q4(b.ffn_up); qmat_q4(b.ffn_down); }
                }
                for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                    const auto& b = blocks[bid];
                    if (b.meta.ffn_type == FFN_MOE) { qmat_q4(b.ffn_up_shexp); qmat_q4(b.ffn_down_shexp); }
                }
            }

            int pinned = npu.finalize_dense_weights();
            if (pinned > 0) {
                for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                    auto& b = blocks[bid];
                    if (b.meta.is_gdp) {
                        if (b.meta.ffn_type == FFN_MOE && npu.has_weight(b.attn_q.qs) && !npu.has_weight(b.attn_k.qs)) {
                            npu.register_gdp_quad_fused(b.attn_q.qs, b.attn_q.rows, b.attn_k.rows, b.attn_v.rows, b.attn_gate.rows);
                        } else {
                            npu.register_gdp_quad(b.attn_q.qs, b.attn_k.qs, b.attn_v.qs, b.attn_gate.qs);
                        }
                        if (b.meta.ffn_type != FFN_MOE) {
                            npu.register_gdp_split_vg(b.attn_q.qs, b.attn_v.qs, b.attn_gate.qs);
                        } else if (npu_min_m <= 1) {
                            if (npu.has_fused_quad(b.attn_q.qs)) {
                                decommit_tier0_q8(b.attn_q);
                                decommit_tier0_q8(b.attn_k);
                                decommit_tier0_q8(b.attn_v);
                                decommit_tier0_q8(b.attn_gate);
                            } else {
                                if (npu.has_weight(b.attn_q.qs))    decommit_tier0_q8(b.attn_q);
                                if (npu.has_weight(b.attn_k.qs))    decommit_tier0_q8(b.attn_k);
                                if (npu.has_weight(b.attn_v.qs))    decommit_tier0_q8(b.attn_v);
                                if (npu.has_weight(b.attn_gate.qs)) decommit_tier0_q8(b.attn_gate);
                            }
                        }
                    } else {
                        if (b.meta.ffn_type == FFN_MOE && npu.has_weight(b.attn_q.qs) && !npu.has_weight(b.attn_k.qs)) {
                            npu.register_qkv_triple_fused(b.attn_q.qs, b.attn_q.rows, b.attn_k.rows, b.attn_v.rows);
                        } else {
                            npu.register_qkv_triple(b.attn_q.qs, b.attn_k.qs, b.attn_v.qs);
                        }
                        if (npu_min_m <= 1 && b.meta.ffn_type == FFN_MOE) {
                            if (npu.has_fused_qkv(b.attn_q.qs)) {
                                decommit_tier0_q8(b.attn_q);
                                decommit_tier0_q8(b.attn_k);
                                decommit_tier0_q8(b.attn_v);
                            } else {
                                if (npu.has_weight(b.attn_q.qs)) decommit_tier0_q8(b.attn_q);
                                if (npu.has_weight(b.attn_k.qs)) decommit_tier0_q8(b.attn_k);
                                if (npu.has_weight(b.attn_v.qs)) decommit_tier0_q8(b.attn_v);
                            }
                        }
                    }
                    if (tight_npu_ram && b.meta.ffn_type == FFN_MOE &&
                        npu.has_weight(b.ffn_up_shexp.qs) && npu.has_weight(b.ffn_down_shexp.qs)) {
                        decommit_tier0_q8(b.ffn_up_shexp);
                        decommit_tier0_q8(b.ffn_down_shexp);
                        b.shexp_npu_only = true;
                    } else {
                        b.shexp_npu_only = false;
                    }
                }
                use_npu = true;
            }
        }

        // 3a-bis. Exp 3b: RHT-128 Q4_SOA on the 8 interior CPU M-only GDP blocks (2,6,11,16,21,26,31,35),
        //         keeping boundary FFN_DENSE GDP blocks (0, 1, 38, 39) in exact Q8_0 to protect
        //         input representations & final h_final / Block-40 MTP precision!
        //         (481.3 MB -> 254.8 MB = +226.5 MB CPU RAM + 566 MB HTP0 = +793 MB = +237 hot MoE experts!)
        if (tight_npu_ram) {
            std::vector<uint32_t> nm_gdp_bids;
            for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                const auto& b = blocks[bid];
                if (b.meta.is_gdp && b.meta.ffn_type == FFN_NONE &&
                    b.attn_q.qs && b.attn_k.qs && b.attn_v.qs && b.attn_gate.qs &&
                    !b.attn_q.cpu_decommitted) {
                    nm_gdp_bids.push_back(bid);
                }
            }
            if (!nm_gdp_bids.empty()) {
                auto tq40 = std::chrono::steady_clock::now();
                constexpr size_t Q4_QS_B = (size_t)18432 * 1536;
                constexpr size_t Q4_D_B  = (size_t)18432 * 96 * 2;
                constexpr size_t Q4_STRIDE = ((Q4_QS_B + Q4_D_B + 4095ULL) & ~4095ULL);
                const size_t arena_bytes = nm_gdp_bids.size() * Q4_STRIDE;
                gdp_q4_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)arena_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (gdp_q4_mem_) {
                    ThreadPool qpool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
                    uint64_t decomm_before = reclaimed_bytes;
                    for (size_t li = 0; li < nm_gdp_bids.size(); ++li) {
                        auto& b = blocks[nm_gdp_bids[li]];
                        uint8_t*  base_qs = gdp_q4_mem_ + li * Q4_STRIDE;
                        uint16_t* base_d  = (uint16_t*)(base_qs + Q4_QS_B);
                        const Q8Mat* mats[4] = { &b.attn_q, &b.attn_k, &b.attn_v, &b.attn_gate };
                        const int r_offs[4]  = { 0, 3072, 12288, 16896 };
                        const int r_cnts[4]  = { 3072, 9216, 4608, 1536 };
                        qpool.parallel_for(18432, [&](int r0, int r1, int) {
                            for (int gr = r0; gr < r1; ++gr) {
                                int pi = (gr < 3072) ? 0 : (gr < 12288) ? 1 : (gr < 16896) ? 2 : 3;
                                int lr = gr - r_offs[pi];
                                const Q8Mat& src = *mats[pi];
                                convert_q8_row_to_rht128_q4_soa(
                                    src.qs + (size_t)lr * 3072,
                                    src.d  + (size_t)lr * 96,
                                    3072,
                                    base_qs + (size_t)gr * 1536,
                                    base_d  + (size_t)gr * 96,
                                    true);
                            }
                        }, 64);
                        b.gdp_q4_wqkvg.qs     = base_qs;
                        b.gdp_q4_wqkvg.d      = base_d;
                        b.gdp_q4_wqkvg.rows   = 18432;
                        b.gdp_q4_wqkvg.cols   = 3072;
                        b.gdp_q4_wqkvg.rht128 = true;
                        decommit_tier0_q8(b.attn_q);
                        decommit_tier0_q8(b.attn_k);
                        decommit_tier0_q8(b.attn_v);
                        decommit_tier0_q8(b.attn_gate);
                    }
                    uint64_t decomm_got = reclaimed_bytes - decomm_before;
                    // Subtract our newly allocated Q4_SOA arena so reclaimed_bytes reflects exact NET physical RAM saved!
                    if (decomm_got >= arena_bytes) {
                        reclaimed_bytes = decomm_before + (decomm_got - arena_bytes);
                    } else {
                        reclaimed_bytes = decomm_before;
                    }
                    double q4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tq40).count();
                    printf("[rht128-q4] Converted %zu CPU non-MoE GDP wqkvg to fused RHT-128 Q4_SOA in %.1f ms (%.1f MB -> %.1f MB, net +%.1f MB RAM freed!)\n",
                           nm_gdp_bids.size(), q4_ms, decomm_got / 1e6, arena_bytes / 1e6,
                           (decomm_got > arena_bytes ? (decomm_got - arena_bytes) : 0) / 1e6);
                }
            }

            // 3a-ter. Exp 4c: RHT-128 Q4_SOA on all 28 Trunk MoE Shared Experts (ffn_up_shexp + ffn_down_shexp,
            //         after ablit projection!). Frees +352 MB CPU RAM (+105 hot MoE experts!) & cuts shared_exp ~1.7x!
            std::vector<uint32_t> sh_moe_bids;
            for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                const auto& b = blocks[bid];
                if (b.meta.ffn_type == FFN_MOE && !b.shexp_npu_only &&
                    b.ffn_up_shexp.qs && b.ffn_down_shexp.qs &&
                    !b.ffn_up_shexp.cpu_decommitted && !b.ffn_down_shexp.cpu_decommitted &&
                    b.ffn_up_shexp.rows == 4096 && b.ffn_up_shexp.cols == 3072 &&
                    b.ffn_down_shexp.rows == 3072 && b.ffn_down_shexp.cols == 4096) {
                    sh_moe_bids.push_back(bid);
                }
            }
            if (!sh_moe_bids.empty()) {
                auto tshq0 = std::chrono::steady_clock::now();
                constexpr size_t UP_QS_B = (size_t)4096 * 1536;
                constexpr size_t UP_D_B  = (size_t)4096 * 96 * 2;
                constexpr size_t DN_QS_B = (size_t)3072 * 2048;
                constexpr size_t DN_D_B  = (size_t)3072 * 128 * 2;
                constexpr size_t SH_STRIDE = ((UP_QS_B + UP_D_B + DN_QS_B + DN_D_B + 4095ULL) & ~4095ULL);
                const size_t sh_arena = sh_moe_bids.size() * SH_STRIDE;
                shexp_q4_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)sh_arena, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (shexp_q4_mem_) {
                    ThreadPool spool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
                    uint64_t decomm_before = reclaimed_bytes;
                    for (size_t li = 0; li < sh_moe_bids.size(); ++li) {
                        auto& b = blocks[sh_moe_bids[li]];
                        uint8_t*  up_qs = shexp_q4_mem_ + li * SH_STRIDE;
                        uint16_t* up_d  = (uint16_t*)(up_qs + UP_QS_B);
                        uint8_t*  dn_qs = up_qs + UP_QS_B + UP_D_B;
                        uint16_t* dn_d  = (uint16_t*)(dn_qs + DN_QS_B);
                        spool.parallel_for(4096 + 3072, [&](int r0, int r1, int) {
                            for (int gr = r0; gr < r1; ++gr) {
                                if (gr < 4096) {
                                    convert_q8_row_to_rht128_q4_soa(
                                        b.ffn_up_shexp.qs + (size_t)gr * 3072,
                                        b.ffn_up_shexp.d  + (size_t)gr * 96,
                                        3072, up_qs + (size_t)gr * 1536, up_d + (size_t)gr * 96, true);
                                } else {
                                    int lr = gr - 4096;
                                    convert_q8_row_to_rht128_q4_soa(
                                        b.ffn_down_shexp.qs + (size_t)lr * 4096,
                                        b.ffn_down_shexp.d  + (size_t)lr * 128,
                                        4096, dn_qs + (size_t)lr * 2048, dn_d + (size_t)lr * 128, true);
                                }
                            }
                        }, 64);
                        b.ffn_up_shexp_q4   = { up_qs, up_d, 4096, 3072, true };
                        b.ffn_down_shexp_q4 = { dn_qs, dn_d, 3072, 4096, true };
                        decommit_tier0_q8(b.ffn_up_shexp);
                        decommit_tier0_q8(b.ffn_down_shexp);
                    }
                    uint64_t decomm_got = reclaimed_bytes - decomm_before;
                    if (decomm_got >= sh_arena) {
                        reclaimed_bytes = decomm_before + (decomm_got - sh_arena);
                    } else {
                        reclaimed_bytes = decomm_before;
                    }
                    double sh_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tshq0).count();
                    printf("[rht128-q4] Converted %zu Trunk MoE Shared Experts to RHT-128 Q4_SOA in %.1f ms (%.1f MB -> %.1f MB, net +%.1f MB RAM freed!)\n",
                           sh_moe_bids.size(), sh_ms, decomm_got / 1e6, sh_arena / 1e6,
                           (decomm_got > sh_arena ? (decomm_got - sh_arena) : 0) / 1e6);
                }
            }

            // 3a-quater. Exp 5e: RHT-128 Q4_SOA on all 4 Dense MLPs (blocks 0, 1, 38, 39: ffn_up [12288x3072]
            //            + ffn_down [3072x12288], AFTER ablit projection!). Matches HTP0 Q4_0 mode with
            //            higher-precision RHT-128 -> frees +151 MB RAM (+45 hot experts) & halves dense_ffn!
            std::vector<uint32_t> dn_bids;
            for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
                const auto& b = blocks[bid];
                if (b.meta.ffn_type == FFN_DENSE &&
                    b.ffn_up.qs && b.ffn_down.qs &&
                    !b.ffn_up.cpu_decommitted && !b.ffn_down.cpu_decommitted &&
                    b.ffn_up.rows == 12288 && b.ffn_up.cols == 3072 &&
                    b.ffn_down.rows == 3072 && b.ffn_down.cols == 12288) {
                    dn_bids.push_back(bid);
                }
            }
            if (!dn_bids.empty()) {
                auto tdn0 = std::chrono::steady_clock::now();
                constexpr size_t UP_QS_B = (size_t)12288 * 1536;
                constexpr size_t UP_D_B  = (size_t)12288 * 96 * 2;
                constexpr size_t DN_QS_B = (size_t)3072  * 6144;
                constexpr size_t DN_D_B  = (size_t)3072  * 384 * 2;
                constexpr size_t DN_STRIDE = ((UP_QS_B + UP_D_B + DN_QS_B + DN_D_B + 4095ULL) & ~4095ULL);
                const size_t dn_arena = dn_bids.size() * DN_STRIDE;
                dense_q4_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)dn_arena, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (dense_q4_mem_) {
                    ThreadPool dpool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
                    uint64_t decomm_before = reclaimed_bytes;
                    for (size_t li = 0; li < dn_bids.size(); ++li) {
                        auto& b = blocks[dn_bids[li]];
                        uint8_t*  up_qs = dense_q4_mem_ + li * DN_STRIDE;
                        uint16_t* up_d  = (uint16_t*)(up_qs + UP_QS_B);
                        uint8_t*  dn_qs = up_qs + UP_QS_B + UP_D_B;
                        uint16_t* dn_d  = (uint16_t*)(dn_qs + DN_QS_B);
                        dpool.parallel_for(12288 + 3072, [&](int r0, int r1, int) {
                            for (int gr = r0; gr < r1; ++gr) {
                                if (gr < 12288) {
                                    convert_q8_row_to_rht128_q4_soa(
                                        b.ffn_up.qs + (size_t)gr * 3072,
                                        b.ffn_up.d  + (size_t)gr * 96,
                                        3072, up_qs + (size_t)gr * 1536, up_d + (size_t)gr * 96, true);
                                } else {
                                    int lr = gr - 12288;
                                    convert_q8_row_to_rht128_q4_soa(
                                        b.ffn_down.qs + (size_t)lr * 12288,
                                        b.ffn_down.d  + (size_t)lr * 384,
                                        12288, dn_qs + (size_t)lr * 6144, dn_d + (size_t)lr * 384, true);
                                }
                            }
                        }, 32);
                        b.ffn_up_q4   = { up_qs, up_d, 12288, 3072,  true };
                        b.ffn_down_q4 = { dn_qs, dn_d, 3072,  12288, true };
                        decommit_tier0_q8(b.ffn_up);
                        decommit_tier0_q8(b.ffn_down);
                    }
                    uint64_t decomm_got = reclaimed_bytes - decomm_before;
                    if (decomm_got >= dn_arena) {
                        reclaimed_bytes = decomm_before + (decomm_got - dn_arena);
                    } else {
                        reclaimed_bytes = decomm_before;
                    }
                    double dn_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tdn0).count();
                    printf("[rht128-q4] Converted %zu Dense MLPs to RHT-128 Q4_SOA in %.1f ms (%.1f MB -> %.1f MB, net +%.1f MB RAM freed!)\n",
                           dn_bids.size(), dn_ms, decomm_got / 1e6, dn_arena / 1e6,
                           (decomm_got > dn_arena ? (decomm_got - dn_arena) : 0) / 1e6);
                }
            }
        }

        if (reclaimed_bytes > 0) {
            reclaimed_gb = reclaimed_bytes / 1e9;
            printf("[npu-htp] Net reclaimed %.2f GB duplicate CPU RAM from NPU-pinned mixers!\n", reclaimed_gb);
        }

        // 3b. Zero-Extra-RAM Load-Time Column-Major ReLU^2-Sparse w2 for MTP Block 40 (M=1 ONLY!):
        //     At M=1, ~85% ReLU^2 sparsity cuts MTP Shared Expert down-proj by >3x (33% faster drafting!).
        //     Trunk blocks (M=3..4 verify) stay in dense row-major Q8_SOA where ARM64 I8MM vmmlaq_s32 wins!
        {
            const uint32_t mtp_bid = hdr.cfg.n_blocks;
            auto& mb = blocks[mtp_bid];
            if (mb.meta.ffn_type == FFN_MOE && mb.ffn_down_shexp.qs) {
                Q8Mat& src = mb.ffn_down_shexp;
                const size_t qs_b  = (size_t)src.cols * (size_t)src.rows;
                const size_t d_off = (qs_b + 63ULL) & ~63ULL;
                const size_t d_b   = (size_t)src.cols * (size_t)(src.rows >> 5) * 2ULL;
                const size_t sz    = (d_off + d_b + 63ULL) & ~63ULL;
                col_w2_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)sz, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (col_w2_mem_) {
                    ThreadPool cpool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
                    int8_t*   dq = (int8_t*)col_w2_mem_;
                    uint16_t* dd = (uint16_t*)(col_w2_mem_ + d_off);
                    transpose_q8_soa_to_col(cpool, src.qs, src.d, src.rows, src.cols, dq, dd);
                    mb.ffn_down_shexp_col.qs   = dq;
                    mb.ffn_down_shexp_col.d    = dd;
                    mb.ffn_down_shexp_col.rows = src.cols;
                    mb.ffn_down_shexp_col.cols = src.rows;
                    auto it = q8_ranges.find(src.qs);
                    if (it != q8_ranges.end()) {
                        uintptr_t p0 = (uintptr_t)(tier0_mem_ + it->second.first);
                        uintptr_t p1 = p0 + (uintptr_t)it->second.second;
                        uintptr_t a0 = (p0 + 4095ULL) & ~4095ULL;
                        uintptr_t a1 = p1 & ~4095ULL;
                        if (a1 > a0 && VirtualFree((void*)a0, (SIZE_T)(a1 - a0), MEM_DECOMMIT)) {
                            src.cpu_decommitted = true;
                        }
                    }
                }
            }
        }
        tier0_q8_ranges_ = std::move(q8_ranges);

        // 4. Init Tier 1/2 Elastic Expert Store (native UMA lm_head + MEM_DECOMMIT tier0 copy needs only 0.12 GB WDDM margin!)
        const double gpu_wddm_reserve = use_gpu ? (output_moved_native_vk ? 0.12 : 0.0) : 0.0;
        const double actual_npu_gb    = use_npu ? ((double)npu.uploaded_bytes / 1e9) : 0.0;
        if (!store.init(nch_path, hdr, ram_budget_gb, run_in, use_npu, reclaimed_gb, reserve_extra_gb + gpu_wddm_reserve, actual_npu_gb)) return false;

        // 4b. Post-Load Bandwidth-Adaptive Tri-Engine Calibration (measures TRUE steady-state RAM/WDDM speed!)
        if (use_npu || use_gpu) {
            ThreadPool tpool(std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2)));
            if (use_npu) {
                if (npu_split >= 0) {
                    q_star_m1 = (npu_split >= 80) ? 100 : ((npu_split >= 30) ? 33 : ((npu_split >= 15) ? 25 : 0));
                    q_star_m4 = q_star_m1;
                    printf("[npu-htp] Manual q* non-MoE GDP split: M=1 -> %d%%, M=4 -> %d%%\n", q_star_m1, q_star_m4);
                } else {
                    calibrate_q_star(tpool);
                }
                if (npu_min_m <= 1) npu.prewarm_decode_batches();
            }
            if (use_gpu) {
                calibrate_tri_engine(tpool);
            }
        }

        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[nemo-hyper] Loaded NemoChonk-Nano-95B v4.2 (%s) in %.2f s | npu=%s (q*=%d%%/%d%%) | gpu=%s (lm=%d%%/%d%%) | experts=%u/%u (virt=%u)\n",
               is_v3_compact ? "NCH3-compact" : (is_v2_col_w2 ? "NCH2-sparse-w2" : "NCH1"),
               load_s, use_npu ? "HTP0" : "off", q_star_m1, q_star_m4,
               use_gpu ? "Adreno" : "off", gpu.lm_pct_m1, gpu.lm_pct_m4,
               store.active_slots(), hdr.cfg.n_moe_layers * hdr.cfg.n_experts, store.num_slots());
        fflush(stdout);
        return true;
    }

    // ---- Shared Latent Shortcut MoE Routing Plan (heap-owned inside Scratch to keep stack tiny!) ----
    struct RoutePlan {
        static constexpr int MAX_TOK = 128;
        int n_unique = 0;
        int32_t unique_eids[512]{};
        int exp_tok_count[512]{};
        int exp_tok_idx[512][MAX_TOK]{};
        float exp_tok_w[512][MAX_TOK]{};
        int prefetched_cnt = 0;
    };

    // ---- Reusable Scratch Workspace (zero heap allocations during inference!) ----
    struct Scratch {
        int max_m = 0;
        int max_attn_ctx = 0;
        RoutePlan route;
        std::vector<uint8_t> emb_row;
        std::vector<float>   streams;        // [M, 3, 3072]
        std::vector<float>   cur;            // [M, 3072]
        std::vector<float>   cur_rht;        // [M, 3072] Block-128 RHT rotated input for Q4_0 GDP wqkvg!
        std::vector<float>   shortcut;       // [M, 3072]
        std::vector<float>   lookahead_in;   // [8, 3072]
        std::vector<float>   lookahead_rl;   // [8, 512]
        std::vector<int8_t>  qx_3072;        // [M, 3072]
        std::vector<float>   sx_3072;        // [M, 96]
        std::vector<float>   gdp_q;          // [M, 3072]
        std::vector<float>   gdp_k;          // [M, 9216]
        std::vector<float>   gdp_v;          // [M, 4608]
        std::vector<float>   gdp_gate;       // [M, 1536]
        std::vector<float>   gdp_alpha;      // [M, 24]
        std::vector<float>   gdp_beta;       // [M, 72]
        std::vector<float>   gdp_out;        // [M, 1536]
        std::vector<int8_t>  qx_1536;        // [M, 1536]
        std::vector<float>   sx_1536;        // [M, 48]
        std::vector<float>   mqa_q;          // [M, 4096]
        std::vector<float>   mqa_k;          // [M, 256]
        std::vector<float>   mqa_v;          // [M, 256]
        std::vector<float>   mqa_out;        // [M, 4096]
        std::vector<int8_t>  qx_4096;        // [M, 4096]
        std::vector<float>   sx_4096;        // [M, 128]
        std::vector<float>   idx_q_norm;     // [3072]
        std::vector<float>   idx_q;          // [512]
        std::vector<float>   idx_k_tmp;      // [128]
        std::vector<float>   idx_w;          // [4]
        std::vector<float>   idx_q_batch;    // [M * 512]
        std::vector<float>   idx_k_batch;    // [M * 128]
        std::vector<float>   idx_w_batch;    // [M * 4]
        std::vector<std::pair<float, int>> idx_scores;
        std::vector<float>   attn_scores;    // [16 * min(max_seq, 2048)]
        std::vector<float>   mixer_out;      // [M, 3072]
        std::vector<float>   ffn_h;          // [M, 12288]
        std::vector<int8_t>  qx_12288;       // [M, 12288]
        std::vector<float>   sx_12288;       // [M, 384]
        std::vector<float>   ffn_out;        // [M, 3072]
        std::vector<float>   sh_out;         // [M, 3072]
        std::vector<float>   router_logits;  // [M, 512]
        std::vector<int32_t> topk_ids;       // [M, 10]
        std::vector<float>   topk_w;         // [M, 10]
        std::vector<float>   latent_in;      // [M, 768]
        std::vector<int8_t>  qx_768;         // [M, 768]
        std::vector<float>   sx_768;         // [M, 24]
        std::vector<float>   latent_acc;     // [M, 768]
        std::vector<float>   latent_norm;    // [M, 768]
        std::vector<float>   routed_out;     // [M, 3072]
        std::vector<float>   exp_h;          // [8 * 4096]
        std::vector<int8_t>  exp_qx;         // [8 * 4096]
        std::vector<float>   exp_sx;         // [8 * 128]
        std::vector<float>   h_final;        // [M, 3072]
        std::vector<float>   lm_logits_tmp;  // temporary single-batch logits if multi-slot
        static constexpr int MAX_TL = 32;
        std::vector<float>   tl_latent_acc;  // [MAX_TL * M * 768]
        std::vector<float>   tl_exp_h;       // [MAX_TL * 8 * 4096]
        std::vector<int8_t>  tl_exp_qx;      // [MAX_TL * 8 * 4096]
        std::vector<float>   tl_exp_sx;      // [MAX_TL * 8 * 128]
        // v3 Exact Branch-and-Bound DSA & FlashDecoding Shared-KV MQA buffers
        struct PageUb { float ub; int page_idx; };
        std::vector<PageUb>                      dsa_page_ubs;
        std::vector<std::pair<float, int>>       dsa_top;
        std::vector<std::pair<float, int>>       tl_dsa_cands[MAX_TL];
        std::vector<std::pair<float, int>>       dsa_batch_top[4];
        std::vector<std::pair<float, int>>       tl_dsa_batch_cands[MAX_TL][4];
        alignas(64) int32_t                      dsa_sel_idx[2048]{};
        alignas(64) int32_t                      dsa_sel_batch[4][2048]{};
        alignas(64) float                        tl_mqa_m[MAX_TL][16]{};
        alignas(64) float                        tl_mqa_l[MAX_TL][16]{};
        std::vector<float>                       tl_mqa_o; // [MAX_TL * 16 * 256]

        void ensure(int M, int active_seq_len) {
            if (tl_mqa_o.empty()) tl_mqa_o.resize((size_t)MAX_TL * 16 * 256);
            if (M > max_m) {
                max_m = M;
                emb_row.resize(3264);
                streams.resize((size_t)M * 3 * 3072);
                cur.resize((size_t)M * 3072);
                cur_rht.resize((size_t)M * 3072);
                shortcut.resize((size_t)M * 3072);
                lookahead_in.resize(8 * 3072);
                lookahead_rl.resize(8 * 512);
                qx_3072.resize((size_t)M * 3072);
                sx_3072.resize((size_t)M * 96);
                gdp_q.resize((size_t)M * 3072);
                gdp_k.resize((size_t)M * 9216);
                gdp_v.resize((size_t)M * 4608);
                gdp_gate.resize((size_t)M * 1536);
                gdp_alpha.resize((size_t)M * 24);
                gdp_beta.resize((size_t)M * 72);
                gdp_out.resize((size_t)M * 1536);
                qx_1536.resize((size_t)M * 1536);
                sx_1536.resize((size_t)M * 48);
                mqa_q.resize((size_t)M * 4096);
                mqa_k.resize((size_t)M * 256);
                mqa_v.resize((size_t)M * 256);
                mqa_out.resize((size_t)M * 4096);
                qx_4096.resize((size_t)M * 4096);
                sx_4096.resize((size_t)M * 128);
                idx_q_norm.resize(3072);
                idx_q.resize(512);
                idx_k_tmp.resize(128);
                idx_w.resize(4);
                idx_q_batch.resize((size_t)M * 512);
                idx_k_batch.resize((size_t)M * 128);
                idx_w_batch.resize((size_t)M * 4);
                mixer_out.resize((size_t)M * 3072);
                ffn_h.resize((size_t)M * 12288);
                qx_12288.resize((size_t)M * 12288);
                sx_12288.resize((size_t)M * 384);
                ffn_out.resize((size_t)M * 3072);
                sh_out.resize((size_t)M * 3072);
                router_logits.resize((size_t)M * 512);
                topk_ids.resize((size_t)M * 10);
                topk_w.resize((size_t)M * 10);
                latent_in.resize((size_t)M * 768);
                qx_768.resize((size_t)M * 768);
                sx_768.resize((size_t)M * 24);
                latent_acc.resize((size_t)M * 768);
                latent_norm.resize((size_t)M * 768);
                routed_out.resize((size_t)M * 3072);
                exp_h.resize((size_t)std::max(M, 8) * 4096);
                exp_qx.resize((size_t)std::max(M, 8) * 4096);
                exp_sx.resize((size_t)std::max(M, 8) * 128);
                h_final.resize((size_t)M * 3072);
                tl_latent_acc.resize((size_t)MAX_TL * M * 768);
                if (tl_exp_h.empty()) {
                    tl_exp_h.resize((size_t)MAX_TL * 8 * 4096);
                    tl_exp_qx.resize((size_t)MAX_TL * 8 * 4096);
                    tl_exp_sx.resize((size_t)MAX_TL * 8 * 128);
                }
            }
            int need_seq = std::max(2048, active_seq_len);
            if (need_seq > max_attn_ctx) {
                max_attn_ctx = need_seq;
                int max_sbs = (max_attn_ctx + 63) >> 6;
                dsa_page_ubs.resize((size_t)max_sbs);
                dsa_top.reserve(16384);
            }
        }
    };

    // ---- v3 Exact 2-Wave Cauchy-Schwarz Sub-Sphere Branch-and-Bound int8 DSA Top-2048 ----
    //   - 4 x 64-token L2 spheres per KvPage -> >2.5x tighter than 128D boxes!
    //   - Runs in ONLY 2 parallel waves (zero 36-wave barrier overhead, zero single-threaded 256K nth_element!):
    //       Wave 1: Top ~128 highest-bound sub-blocks (8K tokens) -> exact sharp tau_2048 in ~0.15 ms!
    //       Wave 2: ALL surviving sub-blocks with ub >= tau_2048 in ONE parallel_for with inline filter!
    //   - 100.000% mathematically identical top-2048 indices to brute-force (EVEN on adversarial inputs)!
    static int select_dsa_top2048_exact(
        ThreadPool& pool,
        const PagedKvLayer& kv_layer,
        int seq_len,
        const float* idx_q_4x128,
        const float* idx_w4,
        int32_t* out_sel,
        Scratch& sc,
        uint64_t* out_pages_total = nullptr,
        uint64_t* out_pages_pruned = nullptr)
    {
        constexpr int TOPK = 2048;
        if (seq_len <= TOPK) {
            for (int t = 0; t < seq_len; ++t) out_sel[t] = t;
            return seq_len;
        }
        sc.ensure(std::max(1, sc.max_m), seq_len);

        alignas(64) int8_t q_i8[4 * 128];
        alignas(64) float  q_sc[4];
        alignas(64) float  q_deq[4 * 128];
        alignas(64) float  q_norm[4];
        for (int h = 0; h < 4; ++h) {
            q_sc[h] = quant_query_f32_to_i8_128(idx_q_4x128 + h * 128, q_i8 + h * 128, q_deq + h * 128);
            q_norm[h] = std::sqrt(dot_f32_128(q_deq + h * 128, q_deq + h * 128));
        }

        const int n_sbs = (seq_len + 63) >> 6; // 64-token sub-blocks (4,000 at 256K!)
        if ((int)sc.dsa_page_ubs.size() < n_sbs) sc.dsa_page_ubs.resize((size_t)n_sbs);

        // Level 1: Exact Cauchy-Schwarz L2 sphere upper bounds (< 0.08 ms at 256K!)
        if (n_sbs >= 256) {
            pool.parallel_for(n_sbs, [&](int s0, int s1, int) {
                for (int s = s0; s < s1; ++s) {
                    const KvPage* pg = kv_layer.get_page(s >> 2);
                    const int sb = s & 3;
                    float ub = 1e30f; // partial/unfinalized sub-block -> always visit!
                    if (pg && pg->sb_r[sb] >= 0.0f) {
                        ub = dsa_sphere_upper_bound_f32(q_deq, q_norm, idx_w4, pg->sb_mu[sb], pg->sb_r[sb]);
                    }
                    sc.dsa_page_ubs[s] = { ub, s };
                }
            }, 32);
        } else {
            for (int s = 0; s < n_sbs; ++s) {
                const KvPage* pg = kv_layer.get_page(s >> 2);
                const int sb = s & 3;
                float ub = 1e30f;
                if (pg && pg->sb_r[sb] >= 0.0f) {
                    ub = dsa_sphere_upper_bound_f32(q_deq, q_norm, idx_w4, pg->sb_mu[sb], pg->sb_r[sb]);
                }
                sc.dsa_page_ubs[s] = { ub, s };
            }
        }

        auto cmp_tok = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        const int n_threads = std::min(pool.num_threads(), Scratch::MAX_TL);

        // Wave 1: Pick the top W1 highest-bound sub-blocks (8,192 tokens -> 128 sub-blocks) via O(N) nth_element!
        const int w1_cnt = std::min(n_sbs, std::max(64, n_sbs / 16));
        if (w1_cnt < n_sbs) {
            std::nth_element(sc.dsa_page_ubs.begin(), sc.dsa_page_ubs.begin() + w1_cnt,
                             sc.dsa_page_ubs.begin() + n_sbs,
                             [](const Scratch::PageUb& a, const Scratch::PageUb& b) { return a.ub > b.ub; });
        }

        const int act_t1 = std::min(n_threads, w1_cnt);
        for (int t = 0; t < act_t1; ++t) sc.tl_dsa_cands[t].clear();
        pool.parallel_for(w1_cnt, [&](int i0, int i1, int tid) {
            if (tid >= Scratch::MAX_TL) return;
            auto& out_vec = sc.tl_dsa_cands[tid];
            alignas(64) float ps[64];
            for (int i = i0; i < i1; ++i) {
                const int s  = sc.dsa_page_ubs[i].page_idx;
                const KvPage* pg = kv_layer.get_page(s >> 2);
                if (!pg) continue;
                const int base = s << 6;
                const int off  = (s & 3) << 6;
                const int cnt  = std::min(64, seq_len - base);
                dsa_score_page_i8(q_i8, q_sc, idx_w4, pg->ik_q + (size_t)off * 128, pg->ik_s + off, cnt, ps);
                size_t old_sz = out_vec.size();
                out_vec.resize(old_sz + (size_t)cnt);
                for (int k = 0; k < cnt; ++k) out_vec[old_sz + (size_t)k] = { ps[k], base + k };
            }
        }, 4);

        sc.dsa_top.clear();
        for (int t = 0; t < act_t1; ++t) {
            sc.dsa_top.insert(sc.dsa_top.end(), sc.tl_dsa_cands[t].begin(), sc.tl_dsa_cands[t].end());
        }
        std::nth_element(sc.dsa_top.begin(), sc.dsa_top.begin() + (TOPK - 1), sc.dsa_top.end(), cmp_tok);
        sc.dsa_top.resize(TOPK);
        const float tau = sc.dsa_top[TOPK - 1].first;

        // Prune remaining sub-blocks in O(n_sbs) (< 0.01 ms!) -> compact surviving indices!
        int surv_cnt = 0;
        for (int i = w1_cnt; i < n_sbs; ++i) {
            if (sc.dsa_page_ubs[i].ub >= tau) {
                sc.dsa_page_ubs[w1_cnt + surv_cnt] = sc.dsa_page_ubs[i];
                ++surv_cnt;
            }
        }
        const int scored_sbs = w1_cnt + surv_cnt;

        // Wave 2: Score ALL surviving sub-blocks in ONE single parallel_for with inline `score >= tau` filter!
        if (surv_cnt > 0) {
            const int act_t2 = std::min(n_threads, surv_cnt);
            for (int t = 0; t < act_t2; ++t) sc.tl_dsa_cands[t].clear();
            pool.parallel_for(surv_cnt, [&](int i0, int i1, int tid) {
                if (tid >= Scratch::MAX_TL) return;
                auto& out_vec = sc.tl_dsa_cands[tid];
                alignas(64) float ps[64];
                for (int i = i0; i < i1; ++i) {
                    const int s  = sc.dsa_page_ubs[w1_cnt + i].page_idx;
                    const KvPage* pg = kv_layer.get_page(s >> 2);
                    if (!pg) continue;
                    const int base = s << 6;
                    const int off  = (s & 3) << 6;
                    const int cnt  = std::min(64, seq_len - base);
                    dsa_score_page_i8(q_i8, q_sc, idx_w4, pg->ik_q + (size_t)off * 128, pg->ik_s + off, cnt, ps);
                    for (int k = 0; k < cnt; ++k) {
                        if (ps[k] >= tau) out_vec.push_back({ ps[k], base + k });
                    }
                }
            }, 8);

            size_t extra = 0;
            for (int t = 0; t < act_t2; ++t) extra += sc.tl_dsa_cands[t].size();
            if (extra > 0) {
                for (int t = 0; t < act_t2; ++t) {
                    if (!sc.tl_dsa_cands[t].empty()) {
                        sc.dsa_top.insert(sc.dsa_top.end(), sc.tl_dsa_cands[t].begin(), sc.tl_dsa_cands[t].end());
                    }
                }
                std::nth_element(sc.dsa_top.begin(), sc.dsa_top.begin() + (TOPK - 1), sc.dsa_top.end(), cmp_tok);
                sc.dsa_top.resize(TOPK);
            }
        }

        if (out_pages_total)  *out_pages_total  += (uint64_t)n_sbs;
        if (out_pages_pruned) *out_pages_pruned += (uint64_t)(n_sbs - scored_sbs);

        int n_out = std::min<int>(TOPK, (int)sc.dsa_top.size());
        for (int j = 0; j < n_out; ++j) out_sel[j] = sc.dsa_top[j].second;
        std::sort(out_sel, out_sel + n_out);
        return n_out;
    }

    // ---- v3.2 100% Exact Multi-Token Batched int8 DSA Top-2048 (B = 1..4 Simultaneously!) ----
    //   - Loads each 128B int8 `ik_q[t]` ONCE into NEON registers for all B tokens (4x less DRAM traffic!)
    //   - Uses an exact 2-pass lower-bound threshold (`tau_est` from the latest >=8,192 tokens) so
    //     100% of earlier tokens are filtered inline at full memory bandwidth with ZERO sphere-bound waste
    //     on real LayerNorm'd keys AND 100.000% mathematically identical top-2048 indices to brute force!
    static void select_dsa_top2048_batch(
        ThreadPool& pool,
        const PagedKvLayer& kv_layer,
        int pos0,
        int B,
        const float* idx_q_batch, // [B * 512]
        const float* idx_w_batch, // [B * 4]
        int32_t out_sel[4][2048],
        Scratch& sc)
    {
        constexpr int TOPK = 2048;
        if (B <= 0 || B > 4) return;
        const int common_len = pos0 + 1; // guaranteed > TOPK by caller
        sc.ensure(std::max(B, sc.max_m), pos0 + B);

        alignas(64) int8_t q_i8[4][512]{};
        alignas(64) float  q_sc[4][4]{};
        alignas(64) float  w4[4][4]{};
        for (int b = 0; b < B; ++b) {
            const float* qb = idx_q_batch + (size_t)b * 512;
            const float* wb = idx_w_batch + (size_t)b * 4;
            for (int h = 0; h < 4; ++h) {
                q_sc[b][h] = quant_query_f32_to_i8_128(qb + h * 128, q_i8[b] + h * 128);
                w4[b][h]   = wb[h];
            }
        }

        auto cmp_tok = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };

        const int n_threads = std::min(pool.num_threads(), Scratch::MAX_TL);
        const int n_common_pages = (common_len + 255) >> 8;
        const int seed_start_page = (common_len > 8192) ? ((common_len - 8192) >> 8) : 0;
        const int seed_pages = n_common_pages - seed_start_page;

        auto score_page_dispatch = [&](const int8_t* ik_q, const uint16_t* ik_s, int cnt, float* out_p[4]) {
            switch (B) {
                case 4: dsa_score_page_i8_batch<4>(q_i8, q_sc, w4, ik_q, ik_s, cnt, out_p); break;
                case 3: dsa_score_page_i8_batch<3>(q_i8, q_sc, w4, ik_q, ik_s, cnt, out_p); break;
                case 2: dsa_score_page_i8_batch<2>(q_i8, q_sc, w4, ik_q, ik_s, cnt, out_p); break;
                default: dsa_score_page_i8(q_i8[0], q_sc[0], w4[0], ik_q, ik_s, cnt, out_p[0]); break;
            }
        };

        // Pass 1: Score seed window [seed_start_page .. n_common_pages - 1] (>=8,192 tokens or all if <=8,192)
        const int act_t1 = std::min(n_threads, std::max(1, seed_pages));
        for (int t = 0; t < act_t1; ++t) {
            for (int b = 0; b < B; ++b) sc.tl_dsa_batch_cands[t][b].clear();
        }
        pool.parallel_for(seed_pages, [&](int i0, int i1, int tid) {
            if (tid >= Scratch::MAX_TL) return;
            alignas(64) float ps_buf[4][256];
            float* ps_ptrs[4] = { ps_buf[0], ps_buf[1], ps_buf[2], ps_buf[3] };
            for (int i = i0; i < i1; ++i) {
                const int p = seed_start_page + i;
                const KvPage* pg = kv_layer.get_page(p);
                if (!pg) continue;
                const int base = p << 8;
                const int cnt  = std::min(256, common_len - base);
                score_page_dispatch(pg->ik_q, pg->ik_s, cnt, ps_ptrs);
                for (int b = 0; b < B; ++b) {
                    auto& vec = sc.tl_dsa_batch_cands[tid][b];
                    size_t old_sz = vec.size();
                    vec.resize(old_sz + (size_t)cnt);
                    for (int k = 0; k < cnt; ++k) vec[old_sz + (size_t)k] = { ps_buf[b][k], base + k };
                }
            }
        }, 1);

        // Merge seed window + exact causal tail tokens [common_len .. pos0 + b] and compute exact lower-bound tau!
        float tau_s[4]{};
        int   tau_p[4]{};
        auto finish_seed_for_b = [&](int b) {
            auto& top = sc.dsa_batch_top[b];
            top.clear();
            for (int t = 0; t < act_t1; ++t) {
                const auto& v = sc.tl_dsa_batch_cands[t][b];
                if (!v.empty()) top.insert(top.end(), v.begin(), v.end());
            }
            for (int j = 0; j < b; ++j) {
                int pos_e = common_len + j;
                const KvPage* pg = kv_layer.get_page(pos_e >> 8);
                if (!pg) continue;
                int off = pos_e & 255;
                float s1 = 0.0f;
                dsa_score_page_i8(q_i8[b], q_sc[b], w4[b], pg->ik_q + (size_t)off * 128, pg->ik_s + off, 1, &s1);
                top.push_back({ s1, pos_e });
            }
            if ((int)top.size() > TOPK) {
                std::nth_element(top.begin(), top.begin() + (TOPK - 1), top.end(), cmp_tok);
                top.resize(TOPK);
            }
            tau_s[b] = top[TOPK - 1].first;
            tau_p[b] = top[TOPK - 1].second;
        };
        if (B > 1) {
            pool.parallel_for(B, [&](int b0, int b1, int) {
                for (int b = b0; b < b1; ++b) finish_seed_for_b(b);
            }, 1);
        } else {
            finish_seed_for_b(0);
        }

        // Pass 2: Single-pass batched vdotq_s32 over all earlier pages [0 .. seed_start_page - 1] with exact tau filter!
        if (seed_start_page > 0) {
            const int act_t2 = std::min(n_threads, seed_start_page);
            for (int t = 0; t < act_t2; ++t) {
                for (int b = 0; b < B; ++b) sc.tl_dsa_batch_cands[t][b].clear();
            }
            pool.parallel_for(seed_start_page, [&](int p0, int p1, int tid) {
                if (tid >= Scratch::MAX_TL) return;
                alignas(64) float ps_buf[4][256];
                float* ps_ptrs[4] = { ps_buf[0], ps_buf[1], ps_buf[2], ps_buf[3] };
                for (int p = p0; p < p1; ++p) {
                    const KvPage* pg = kv_layer.get_page(p);
                    if (!pg) continue;
                    const int base = p << 8;
                    score_page_dispatch(pg->ik_q, pg->ik_s, 256, ps_ptrs);
                    for (int b = 0; b < B; ++b) {
                        const float ts = tau_s[b];
                        const int   tp = tau_p[b];
                        auto& vec = sc.tl_dsa_batch_cands[tid][b];
                        const float* scores = ps_buf[b];
                        for (int k = 0; k < 256; ++k) {
                            float sv = scores[k];
                            if (sv > ts || (sv == ts && (base + k) < tp)) {
                                vec.push_back({ sv, base + k });
                            }
                        }
                    }
                }
            }, 2);

            auto merge_final_for_b = [&](int b) {
                auto& top = sc.dsa_batch_top[b];
                size_t extra = 0;
                for (int t = 0; t < act_t2; ++t) extra += sc.tl_dsa_batch_cands[t][b].size();
                if (extra > 0) {
                    top.reserve(top.size() + extra);
                    for (int t = 0; t < act_t2; ++t) {
                        const auto& v = sc.tl_dsa_batch_cands[t][b];
                        if (!v.empty()) top.insert(top.end(), v.begin(), v.end());
                    }
                    std::nth_element(top.begin(), top.begin() + (TOPK - 1), top.end(), cmp_tok);
                    top.resize(TOPK);
                }
                for (int j = 0; j < TOPK; ++j) out_sel[b][j] = top[j].second;
                std::sort(out_sel[b], out_sel[b] + TOPK);
            };
            if (B > 1) {
                pool.parallel_for(B, [&](int b0, int b1, int) {
                    for (int b = b0; b < b1; ++b) merge_final_for_b(b);
                }, 1);
            } else {
                merge_final_for_b(0);
            }
        } else {
            auto extract_for_b = [&](int b) {
                const auto& top = sc.dsa_batch_top[b];
                for (int j = 0; j < TOPK; ++j) out_sel[b][j] = top[j].second;
                std::sort(out_sel[b], out_sel[b] + TOPK);
            };
            if (B > 1) {
                pool.parallel_for(B, [&](int b0, int b1, int) {
                    for (int b = b0; b < b1; ++b) extract_for_b(b);
                }, 1);
            } else {
                extract_for_b(0);
            }
        }
    }

    // ---- v3 FlashDecoding Shared-KV int8 4-Subblock Sparse MQA (16x Less K/V DRAM Traffic!) ----
    static void run_flash_mqa_i8(
        ThreadPool& pool,
        const PagedKvLayer& kv_layer,
        const float* q_all,      // [16 * 256]
        const int32_t* sel_idx,  // [n_sel] sorted positions (or nullptr for contiguous 0..n_sel-1)
        int n_sel,
        float* mqa_out_tok,      // [16 * 256]
        Scratch& sc)
    {
        if (n_sel <= 0) { std::memset(mqa_out_tok, 0, 4096 * sizeof(float)); return; }
        sc.ensure(std::max(1, sc.max_m), n_sel);
        constexpr float ATTN_SCALE = 0.0625f; // 1 / sqrt(256)

        // Quantize all 16 Q heads into 4-subblock int8 ONCE (4 KB in L1D!)
        alignas(64) int8_t q_i8[16][256];
        alignas(64) float  q_sc[16][4];
        for (int h = 0; h < 16; ++h) {
            const float* qh = q_all + h * 256;
            for (int sb = 0; sb < 4; ++sb) {
                q_sc[h][sb] = quant_query_f32_to_i8_64(qh + sb * 64, q_i8[h] + sb * 64) * ATTN_SCALE;
            }
        }

        const int n_parts = std::min(std::min(pool.num_threads(), Scratch::MAX_TL),
                                     std::max(1, (n_sel + 63) / 64));

        struct FlashCtx {
            const PagedKvLayer* kv;
            const int8_t (*q_i8)[256];
            const float  (*q_sc)[4];
            const int32_t* sel;
            int n_sel, n_parts;
            Scratch* sc;
        } fctx{ &kv_layer, q_i8, q_sc, sel_idx, n_sel, n_parts, &sc };

        pool.run([](void* raw, int tid, int) {
            auto* c = (FlashCtx*)raw;
            if (tid >= c->n_parts) return;
            const int j0 = (c->n_sel * tid) / c->n_parts;
            const int j1 = (c->n_sel * (tid + 1)) / c->n_parts;
            float* cur_m = c->sc->tl_mqa_m[tid];
            float* cur_l = c->sc->tl_mqa_l[tid];
            float* cur_o = c->sc->tl_mqa_o.data() + (size_t)tid * 4096;
            for (int h = 0; h < 16; ++h) { cur_m[h] = -1e30f; cur_l[h] = 0.0f; }
            std::memset(cur_o, 0, 4096 * sizeof(float));

            alignas(64) float tile_s[16][256];
            alignas(64) float vf[256];
            float tile_m[16];
            float thr[16];

            for (int tj0 = j0; tj0 < j1; tj0 += 256) {
                const int tj1 = std::min(tj0 + 256, j1);
                const int tlen = tj1 - tj0;
                for (int h = 0; h < 16; ++h) tile_m[h] = -1e30f;

                // Pass 1: Load each K[pos] ONCE and dot against all 16 Q heads via vdotq_s32!
                for (int k = 0; k < tlen; ++k) {
                    const int pos_t = c->sel ? c->sel[tj0 + k] : (tj0 + k);
                    if (k + 2 < tlen) {
                        const int p2 = c->sel ? c->sel[tj0 + k + 2] : (tj0 + k + 2);
                        const KvPage* pg2 = c->kv->pages[p2 >> 8].get();
                        const int8_t* kp2 = pg2->k_q + (size_t)(p2 & 255) * 256;
                        __builtin_prefetch(kp2 +   0, 0, 0); __builtin_prefetch(kp2 +  64, 0, 0);
                        __builtin_prefetch(kp2 + 128, 0, 0); __builtin_prefetch(kp2 + 192, 0, 0);
                    }
                    const KvPage* pg = c->kv->pages[pos_t >> 8].get();
                    const int off = pos_t & 255;
                    const int8_t* kq = pg->k_q + (size_t)off * 256;
                    float32x4_t vks = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(pg->k_s + (size_t)off * 4)));
                    for (int h = 0; h < 16; ++h) {
                        float s = dot_i8_256_4sb(c->q_i8[h], c->q_sc[h], kq, vks);
                        tile_s[h][k] = s;
                        if (s > tile_m[h]) tile_m[h] = s;
                    }
                }

                // Pass 2: Online softmax rescale + vectorized NEON vexpq_fast_f32!
                for (int h = 0; h < 16; ++h) {
                    float new_m = std::max(cur_m[h], tile_m[h]);
                    if (tj0 > j0 && cur_l[h] > 0.0f) {
                        float alpha = std::exp(cur_m[h] - new_m);
                        cur_l[h] *= alpha;
                        float* oh = cur_o + h * 256;
                        float32x4_t va = vdupq_n_f32(alpha);
                        for (int d = 0; d < 256; d += 16) {
                            vst1q_f32(oh + d +  0, vmulq_f32(vld1q_f32(oh + d +  0), va));
                            vst1q_f32(oh + d +  4, vmulq_f32(vld1q_f32(oh + d +  4), va));
                            vst1q_f32(oh + d +  8, vmulq_f32(vld1q_f32(oh + d +  8), va));
                            vst1q_f32(oh + d + 12, vmulq_f32(vld1q_f32(oh + d + 12), va));
                        }
                    }
                    cur_m[h] = new_m;
                    float32x4_t vm = vdupq_n_f32(new_m);
                    float32x4_t vsum = vdupq_n_f32(0.0f);
                    int k = 0;
                    for (; k + 3 < tlen; k += 4) {
                        float32x4_t ve = vexpq_fast_f32(vsubq_f32(vld1q_f32(&tile_s[h][k]), vm));
                        vst1q_f32(&tile_s[h][k], ve);
                        vsum = vaddq_f32(vsum, ve);
                    }
                    float tsum = vaddvq_f32(vsum);
                    for (; k < tlen; ++k) {
                        float e = std::exp(tile_s[h][k] - new_m);
                        tile_s[h][k] = e;
                        tsum += e;
                    }
                    cur_l[h] += tsum;
                    thr[h] = cur_l[h] * 1e-8f;
                }

                // Pass 3: Load & dequantize each non-negligible V[pos] ONCE for all 16 heads!
                for (int k = 0; k < tlen; ++k) {
                    uint16_t hmask = 0;
                    for (int h = 0; h < 16; ++h) {
                        if (tile_s[h][k] > thr[h]) hmask |= (uint16_t)(1u << h);
                    }
                    if (!hmask) continue;
                    const int pos_t = c->sel ? c->sel[tj0 + k] : (tj0 + k);
                    const KvPage* pg = c->kv->pages[pos_t >> 8].get();
                    const int off = pos_t & 255;
                    dequant_i8_256_4sb(pg->v_q + (size_t)off * 256, pg->v_s + (size_t)off * 4, vf);
                    while (hmask) {
                        int h = __builtin_ctz((unsigned)hmask);
                        hmask &= (uint16_t)(hmask - 1u);
                        fma_f32_256(cur_o + h * 256, vf, tile_s[h][k]);
                    }
                }
            }
        }, &fctx, n_parts);

        // Final exact LogSumExp merge across `n_parts` partitions (< 0.01 ms!)
        if (n_parts == 1) {
            const float* po = sc.tl_mqa_o.data();
            for (int h = 0; h < 16; ++h) {
                float inv = (sc.tl_mqa_l[0][h] > 0.0f) ? (1.0f / sc.tl_mqa_l[0][h]) : 0.0f;
                float32x4_t vi = vdupq_n_f32(inv);
                const float* src = po + h * 256;
                float* dst = mqa_out_tok + h * 256;
                for (int d = 0; d < 256; d += 16) {
                    vst1q_f32(dst + d +  0, vmulq_f32(vld1q_f32(src + d +  0), vi));
                    vst1q_f32(dst + d +  4, vmulq_f32(vld1q_f32(src + d +  4), vi));
                    vst1q_f32(dst + d +  8, vmulq_f32(vld1q_f32(src + d +  8), vi));
                    vst1q_f32(dst + d + 12, vmulq_f32(vld1q_f32(src + d + 12), vi));
                }
            }
            return;
        }

        for (int h = 0; h < 16; ++h) {
            float g_max = -1e30f;
            for (int p = 0; p < n_parts; ++p) {
                if (sc.tl_mqa_l[p][h] > 0.0f && sc.tl_mqa_m[p][h] > g_max) g_max = sc.tl_mqa_m[p][h];
            }
            float pw[Scratch::MAX_TL]{};
            float g_sum = 0.0f;
            for (int p = 0; p < n_parts; ++p) {
                if (sc.tl_mqa_l[p][h] > 0.0f) {
                    pw[p] = std::exp(sc.tl_mqa_m[p][h] - g_max);
                    g_sum += sc.tl_mqa_l[p][h] * pw[p];
                }
            }
            float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            float* dst = mqa_out_tok + h * 256;
            std::memset(dst, 0, 256 * sizeof(float));
            for (int p = 0; p < n_parts; ++p) {
                float w = pw[p] * inv_sum;
                if (w > 0.0f) {
                    fma_f32_256(dst, sc.tl_mqa_o.data() + (size_t)p * 4096 + h * 256, w);
                }
            }
        }
    }

    inline void run_q8_mm(ThreadPool& pool, const Q8Mat& W, const float* x_f32,
                          const int8_t* qx, const float* sx, float* out, int M)
    {
        if (use_npu && M >= npu_sync_min_m && npu.has_weight(W.qs)) {
            if (npu.matmul_f32(W.qs, x_f32, out, W.rows, W.cols, M)) return;
        }
        matmul_q8_soa(pool, W.qs, W.d, qx, sx, out, W.rows, W.cols, M);
    }

    // ---- Shared Sparse MQA + Exact Branch-and-Bound int8 DSA + FlashDecoding MQA ----
    static void run_sparse_mqa_token(
        ThreadPool& pool,
        const NemoBlockWeights& b,
        const float* cur_x,      // [3072]
        const float* q_all,      // [16 * 256]
        const float* k_cur,      // [256]
        const float* v_cur,      // [256]
        PagedKvLayer& kv_layer,
        int pos,
        float* mqa_out_tok,      // [16 * 256]
        Scratch& sc,
        bool commit_kv_only = false,
        ProfStats* prof_opt = nullptr)
    {
        // 1. Store K & V at `pos` into 4-subblock int8 Paged KV (NoPE)
        kv_layer.store_kv(pos, k_cur, v_cur);

        // 2. Compute & store DSA Indexer Key k_idx = LayerNorm(idx_wk @ cur_x) + exact page bounding box
        alignas(64) float k_idx_raw[128];
        gemv_f32_range(b.idx_wk.w, cur_x, k_idx_raw, 0, 128, 3072);
        layer_norm(k_idx_raw, b.idx_k_norm, b.idx_k_norm_b, sc.idx_k_tmp.data(), 128, 1e-6f);
        kv_layer.store_idx_k(pos, sc.idx_k_tmp.data());

        if (commit_kv_only) return;

        const int seq_len = pos + 1;
        if (seq_len <= 2048) {
            run_flash_mqa_i8(pool, kv_layer, q_all, nullptr, seq_len, mqa_out_tok, sc);
        } else {
            layer_norm(cur_x, b.idx_q_norm, b.idx_q_norm_b, sc.idx_q_norm.data(), 3072, 1e-6f);
            alignas(64) int8_t qn_q8[3072];
            alignas(64) float  qn_sx[96];
            quantize_f32_to_q8(sc.idx_q_norm.data(), qn_q8, qn_sx, 3072);
            matmul_q8_soa(pool, b.idx_wq_b.qs, b.idx_wq_b.d, qn_q8, qn_sx, sc.idx_q.data(), 512, 3072, 1);

            gemv_f32_range(b.idx_proj.w, cur_x, sc.idx_w.data(), 0, 4, 3072);
            const float inv_w = 1.0f / std::sqrt(512.0f);
            for (int h = 0; h < 4; ++h) sc.idx_w[h] *= inv_w;

            int n_sel = select_dsa_top2048_exact(
                pool, kv_layer, seq_len, sc.idx_q.data(), sc.idx_w.data(), sc.dsa_sel_idx, sc,
                prof_opt ? &prof_opt->dsa_pages_total  : nullptr,
                prof_opt ? &prof_opt->dsa_pages_pruned : nullptr);
            run_flash_mqa_i8(pool, kv_layer, q_all, sc.dsa_sel_idx, n_sel, mqa_out_tok, sc);
        }
    }

    // ---- v3.2 Batched Sparse MQA + 4-Token Batched Exact int8 DSA (4x Less Long-Context DRAM Traffic!) ----
    static void run_sparse_mqa_batch(
        ThreadPool& pool,
        const NemoBlockWeights& b,
        const float* cur_batch,      // [count * 3072]
        const float* q_batch,        // [count * 4096] (nullptr if commit_kv_only)
        const float* k_batch,        // [count * 256]
        const float* v_batch,        // [count * 256]
        PagedKvLayer& kv_layer,
        int pos0,
        int count,
        float* mqa_out_batch,        // [count * 4096] (nullptr if commit_kv_only)
        Scratch& sc,
        bool commit_kv_only = false)
    {
        if (count <= 0) return;
        sc.ensure(std::max(count, sc.max_m), pos0 + count);

        // 1. Store K & V for all `count` tokens into 4-subblock int8 Paged KV
        for (int lm = 0; lm < count; ++lm) {
            kv_layer.store_kv(pos0 + lm, k_batch + (size_t)lm * 256, v_batch + (size_t)lm * 256);
        }

        // 2. Batched `idx_wk` [128 x 3072] across all `count` tokens (reads idx_wk ONCE instead of `count` times!)
        if (count == 1) {
            gemv_f32_range(b.idx_wk.w, cur_batch, sc.idx_k_batch.data(), 0, 128, 3072);
        } else {
            pool.parallel_for(128, [&](int r0, int r1, int) {
                gemm_f32_range(b.idx_wk.w, cur_batch, sc.idx_k_batch.data(), r0, r1, 128, 3072, count);
            }, 8);
        }
        for (int lm = 0; lm < count; ++lm) {
            layer_norm(sc.idx_k_batch.data() + (size_t)lm * 128, b.idx_k_norm, b.idx_k_norm_b, sc.idx_k_tmp.data(), 128, 1e-6f);
            kv_layer.store_idx_k(pos0 + lm, sc.idx_k_tmp.data());
        }
        if (commit_kv_only) return;

        // 3. Tokens with seq_len <= 2048 go straight to FlashDecoding MQA (no DSA needed)
        const int first_long = std::min(count, std::max(0, 2048 - pos0));
        for (int lm = 0; lm < first_long; ++lm) {
            run_flash_mqa_i8(pool, kv_layer, q_batch + (size_t)lm * 4096, nullptr, pos0 + lm + 1,
                             mqa_out_batch + (size_t)lm * 4096, sc);
        }
        const int n_long = count - first_long;
        if (n_long <= 0) return;

        // 4. Batched DSA Indexer Q & Head-Weight projections across ALL `n_long` tokens in ONE I8MM GEMM!
        const float* cur_long = cur_batch + (size_t)first_long * 3072;
        if (n_long >= 4) {
            pool.parallel_for(n_long, [&](int m0, int m1, int) {
                alignas(64) float ln_tmp[3072];
                for (int m = m0; m < m1; ++m) {
                    layer_norm(cur_long + (size_t)m * 3072, b.idx_q_norm, b.idx_q_norm_b, ln_tmp, 3072, 1e-6f);
                    quantize_f32_to_q8(ln_tmp, sc.qx_3072.data() + (size_t)m * 3072, sc.sx_3072.data() + (size_t)m * 96, 3072);
                }
            }, 1);
        } else {
            for (int m = 0; m < n_long; ++m) {
                layer_norm(cur_long + (size_t)m * 3072, b.idx_q_norm, b.idx_q_norm_b, sc.idx_q_norm.data(), 3072, 1e-6f);
                quantize_f32_to_q8(sc.idx_q_norm.data(), sc.qx_3072.data() + (size_t)m * 3072, sc.sx_3072.data() + (size_t)m * 96, 3072);
            }
        }
        matmul_q8_soa(pool, b.idx_wq_b.qs, b.idx_wq_b.d, sc.qx_3072.data(), sc.sx_3072.data(),
                      sc.idx_q_batch.data(), 512, 3072, n_long);

        gemm_f32_range(b.idx_proj.w, cur_long, sc.idx_w_batch.data(), 0, 4, 4, 3072, n_long);
        const float inv_w = 1.0f / std::sqrt(512.0f);
        for (int i = 0; i < n_long * 4; ++i) sc.idx_w_batch[i] *= inv_w;

        // 5. Score 4 tokens per pass through `ik_q` (4x less DRAM traffic!) + FlashDecoding MQA
        for (int li = 0; li < n_long; li += 4) {
            const int B = std::min(4, n_long - li);
            select_dsa_top2048_batch(pool, kv_layer, pos0 + first_long + li, B,
                                     sc.idx_q_batch.data() + (size_t)li * 512,
                                     sc.idx_w_batch.data() + (size_t)li * 4,
                                     sc.dsa_sel_batch, sc);
            for (int bi = 0; bi < B; ++bi) {
                const int lm = first_long + li + bi;
                run_flash_mqa_i8(pool, kv_layer, q_batch + (size_t)lm * 4096,
                                 sc.dsa_sel_batch[bi], 2048, mqa_out_batch + (size_t)lm * 4096, sc);
            }
        }
    }

    // ---- Shared Latent Shortcut MoE Routing + IORING Prefetch Kickoff ----
    void route_and_prefetch_moe(
        ThreadPool& pool, const NemoBlockWeights& b,
        const float* shortcut_in, int M,
        Scratch& sc, RoutePlan& plan, ExpertStore::PrefetchBatch& pf_batch,
        bool insert_cache = true)
    {
        pool.parallel_for(512, [&](int r0, int r1, int) {
            gemm_bf16_range(b.ffn_gate_inp.w, shortcut_in, sc.router_logits.data(), r0, r1, 512, 3072, M);
        }, 16);

        int16_t eid_to_u[512];
        std::memset(eid_to_u, -1, sizeof(eid_to_u));
        plan.n_unique = 0;

        for (int m = 0; m < M; ++m) {
            const float* rl = sc.router_logits.data() + (size_t)m * 512;
            const float* rb = b.ffn_exp_probs_b;
            float probs[512];
            struct EScore { float sel; int32_t id; };
            EScore es[512];
            for (int e = 0; e < 512; ++e) {
                float p = fast_sigmoid(rl[e]);
                probs[e] = p;
                es[e] = { p + rb[e], e };
            }
            std::nth_element(es, es + 10, es + 512,
                             [](const EScore& a, const EScore& b) { return a.sel > b.sel; });
            float sum = 0.0f;
            for (int k = 0; k < 10; ++k) sum += probs[es[k].id];
            float inv = hdr.cfg.routed_scale / std::max(sum, 6.103515625e-5f);

            for (int k = 0; k < 10; ++k) {
                int32_t eid = es[k].id;
                float   w   = probs[eid] * inv;
                sc.topk_ids[m * 10 + k] = eid;
                sc.topk_w[m * 10 + k]   = w;
                int16_t u = eid_to_u[eid];
                if (u < 0) {
                    u = (int16_t)(plan.n_unique++);
                    eid_to_u[eid] = u;
                    plan.unique_eids[u] = eid;
                    plan.exp_tok_count[u] = 0;
                }
                int idx = plan.exp_tok_count[u]++;
                if (idx < RoutePlan::MAX_TOK) {
                    plan.exp_tok_idx[u][idx] = m;
                    plan.exp_tok_w[u][idx]   = w;
                }
            }
        }

        auto tpf0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        plan.prefetched_cnt = std::min(plan.n_unique, ExpertStore::MAX_IO);
        store.begin_prefetch((uint32_t)b.meta.moe_idx, plan.unique_eids, plan.prefetched_cnt, pf_batch, insert_cache, 0);
        if (prof.enabled) prof.prefetch_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tpf0).count();
    }

    // Speculative Cross-Layer Lookahead Router (fires NVMe DMA for bid+1 a full block early!)
    // Returns true if launched (or nothing needed), false if Bank 2 still busy with prior block's lookahead.
    bool launch_next_block_lookahead(ThreadPool& pool, uint32_t next_bid, int M, Scratch& sc, int max_miss = 10) {
        if (!enable_lookahead || store.full_in_ram() || M > 8 || next_bid >= hdr.cfg.n_blocks) return true;
        const auto& nb = blocks[next_bid];
        if (nb.meta.ffn_type != FFN_MOE || nb.meta.moe_idx < 0) return true;
        if (store.lookahead_busy_poll()) return false;

        const float eps = hdr.cfg.rms_eps;
        float32x4_t w0 = vdupq_n_f32(nb.hc_moe_read[0]);
        float32x4_t w1 = vdupq_n_f32(nb.hc_moe_read[1]);
        float32x4_t w2 = vdupq_n_f32(nb.hc_moe_read[2]);
        for (int m = 0; m < M; ++m) {
            const float* s0 = sc.streams.data() + ((size_t)m * 3 + 0) * 3072;
            const float* s1 = s0 + 3072;
            const float* s2 = s1 + 3072;
            float* d = sc.lookahead_in.data() + (size_t)m * 3072;
            for (int c = 0; c < 3072; c += 8) {
                vst1q_f32(d + c + 0, vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(s0 + c + 0), w0), vld1q_f32(s1 + c + 0), w1), vld1q_f32(s2 + c + 0), w2));
                vst1q_f32(d + c + 4, vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(s0 + c + 4), w0), vld1q_f32(s1 + c + 4), w1), vld1q_f32(s2 + c + 4), w2));
            }
            rms_norm(d, nb.ffn_pre_exp_norm, d, 3072, eps);
        }

        pool.parallel_for(512, [&](int r0, int r1, int) {
            gemm_bf16_range(nb.ffn_gate_inp.w, sc.lookahead_in.data(), sc.lookahead_rl.data(), r0, r1, 512, 3072, M);
        }, 32);

        // Priority-rank predicted next-block experts by (multi-token overlap count, max router score)
        // so Bank 2 always prefetches the highest-confidence misses first!
        int   tok_cnt[512]{};
        float best_sc[512];
        for (int e = 0; e < 512; ++e) best_sc[e] = -1e30f;
        int32_t uniq_eids[64];
        int n_uniq = 0;
        const float* rb = nb.ffn_exp_probs_b;
        for (int m = 0; m < M; ++m) {
            const float* rl = sc.lookahead_rl.data() + (size_t)m * 512;
            struct EScore { float sel; int32_t id; };
            EScore es[512];
            for (int e = 0; e < 512; ++e) es[e] = { fast_sigmoid(rl[e]) + rb[e], e };
            std::nth_element(es, es + 10, es + 512, [](const EScore& a, const EScore& b) { return a.sel > b.sel; });
            for (int k = 0; k < 10; ++k) {
                int32_t eid = es[k].id;
                if (tok_cnt[eid] == 0 && n_uniq < 64) uniq_eids[n_uniq++] = eid;
                tok_cnt[eid]++;
                if (es[k].sel > best_sc[eid]) best_sc[eid] = es[k].sel;
            }
        }
        std::sort(uniq_eids, uniq_eids + n_uniq, [&](int32_t a, int32_t b) {
            if (tok_cnt[a] != tok_cnt[b]) return tok_cnt[a] > tok_cnt[b];
            return best_sc[a] > best_sc[b];
        });
        int n_pred = std::min(n_uniq, 24);
        return store.begin_lookahead((uint32_t)nb.meta.moe_idx, uniq_eids, n_pred, max_miss);
    }

    void routed_moe_prepare_latent(
        ThreadPool& pool, const NemoBlockWeights& b,
        const float* shortcut_in, int M, Scratch& sc)
    {
        for (int m = 0; m < M; ++m) {
            quantize_f32_to_q8(shortcut_in + (size_t)m * 3072,
                               sc.qx_3072.data() + (size_t)m * 3072,
                               sc.sx_3072.data() + (size_t)m * 96, 3072);
        }
        matmul_q8_soa(pool, b.ffn_latent_down.qs, b.ffn_latent_down.d,
                      sc.qx_3072.data(), sc.sx_3072.data(), sc.latent_in.data(), 768, 3072, M);
        for (int m = 0; m < M; ++m) {
            quantize_f32_to_q8(sc.latent_in.data() + (size_t)m * 768,
                               sc.qx_768.data() + (size_t)m * 768,
                               sc.sx_768.data() + (size_t)m * 24, 768);
        }
        std::memset(sc.latent_acc.data(), 0, (size_t)M * 768 * sizeof(float));
    }

    // Run ready experts using NCH2 Column-Major Neuron-Sparse w2 (6-8x less w2 traffic!) or NCH1 fallback!
    void run_ready_expert_subset(
        ThreadPool& pool, const RoutePlan& plan, const ExpertStore::PrefetchBatch& batch,
        int u_start, const int* wi_list, int n_idx, int M, Scratch& sc)
    {
        if (n_idx <= 0) return;
        const int n_threads = std::min(pool.num_threads(), Scratch::MAX_TL);
        const bool col_w2 = is_v2_col_w2;
        const bool v3_compact = is_v3_compact;

        // v3.9 Adaptive H-Slice L1D-Hot MoE Scheduler (16/16 Oryon cores saturated even for n_idx = 1, 2, 3!):
        //   n_idx == 1 -> 16 x 256-row slices (all 16 cores on BOTH w1 & sparse w2 in 1 barrier!)
        //   n_idx == 2 ->  8 x 512-row slices (16 jobs -> 2x faster than 4-slice!)
        //   n_idx >= 3 ->  4 x 1024-row slices (12..32+ jobs, 100% L1D-hot!)
        if (col_w2 && n_idx >= 1 && n_threads >= 4 && M <= 8) {
            const int cnt_clamped = std::min(n_idx, ExpertStore::MAX_IO);
            int sorted_wi[ExpertStore::MAX_IO];
            std::memcpy(sorted_wi, wi_list, (size_t)cnt_clamped * sizeof(int));
            if (M > 1 && cnt_clamped > 1) {
                std::sort(sorted_wi, sorted_wi + cnt_clamped, [&](int a, int b) {
                    return plan.exp_tok_count[u_start + a] > plan.exp_tok_count[u_start + b];
                });
            }
            const int sl_shift   = (cnt_clamped == 1) ? 4 : ((cnt_clamped <= 3) ? 3 : 2);
            const int n_slices   = 1 << sl_shift; // 16, 8, or 4
            const int slice_h    = 4096 >> sl_shift; // 256, 512, or 1024
            const int total_jobs = cnt_clamped * n_slices;
            const int active_nt  = std::min(n_threads, total_jobs);
            const size_t acc_floats = (size_t)M * 768;
            uint8_t used_tl[Scratch::MAX_TL]{};
            std::atomic<int> cursor{0};

            struct SliceCtx {
                const NemoModel* self;
                const RoutePlan* plan;
                const ExpertStore::PrefetchBatch* batch;
                const int* wi_list;
                int u_start, total_jobs, M, sl_shift, sl_mask, slice_h;
                bool v3_compact;
                size_t acc_floats;
                Scratch* sc;
                uint8_t* used_tl;
                std::atomic<int>* cursor;
            } sctx{ this, &plan, &batch, sorted_wi, u_start, total_jobs, M, sl_shift, n_slices - 1, slice_h, v3_compact, acc_floats, &sc, used_tl, &cursor };

            pool.run([](void* raw, int tid, int) {
                auto* c = (SliceCtx*)raw;
                if (tid >= Scratch::MAX_TL) return;
                float* my_acc = c->sc->tl_latent_acc.data() + (size_t)tid * c->acc_floats;
                alignas(64) float mh[8 * 1024]; // 1..16 KB -> 100% L1D-hot!
                bool zeroed = false;
                const int sh = c->slice_h;

                while (true) {
                    int job = c->cursor->fetch_add(1, std::memory_order_relaxed);
                    if (job >= c->total_jobs) break;
                    if (!zeroed) {
                        std::memset(my_acc, 0, c->acc_floats * sizeof(float));
                        c->used_tl[tid] = 1;
                        zeroed = true;
                    }
                    const int idx = job >> c->sl_shift;
                    const int sl  = job & c->sl_mask;
                    const int wi  = c->wi_list[idx];
                    const int u   = c->u_start + wi;
                    const uint8_t* blob  = c->batch->ptrs[wi];

                    if (c->v3_compact) {
                        const auto* bh  = (const Nch3BlobHeader*)blob;
                        const int n_pad = (int)bh->n_pad;
                        const int n_sl  = c->sl_mask + 1;
                        const int sh_e  = (((n_pad + n_sl - 1) / n_sl) + 3) & ~3;
                        const int h0    = sl * sh_e;
                        const int h1    = std::min(h0 + sh_e, n_pad);
                        if (h0 >= h1) continue;
                        const int cur_h = h1 - h0;
                        const uint8_t*  w1_qs  = blob + bh->w1_qs_off + (size_t)h0 * 384;
                        const uint32_t* w1_tab = (const uint32_t*)(blob + bh->w1_sc_tab_off) + (h0 >> 2);
                        const uint8_t*  w1_dat = blob + bh->w1_sc_dat_off;
                        const uint8_t*  w2_qs  = blob + bh->w2_qs_off + (size_t)h0 * 384;
                        const uint32_t* w2_tab = (const uint32_t*)(blob + bh->w2_sc_tab_off) + (h0 >> 2);
                        const uint8_t*  w2_dat = blob + bh->w2_sc_dat_off;

                        const int nt = c->plan->exp_tok_count[u];
                        if (nt == 1) {
                            const int m    = c->plan->exp_tok_idx[u][0];
                            const float wt = c->plan->exp_tok_w[u][0];
                            nch3_gemv_w1_range(w1_qs, w1_tab, w1_dat,
                                               c->sc->qx_768.data() + (size_t)m * 768,
                                               c->sc->sx_768.data() + (size_t)m * 24,
                                               mh, 0, cur_h);
                            nch3_gemv_w2_col_sparse(w2_qs, w2_tab, w2_dat, mh, my_acc + (size_t)m * 768, cur_h, wt);
                        } else {
                            for (int off = 0; off < nt; off += 8) {
                                const int cur_nt = std::min(8, nt - off);
                                const int8_t* qx_in[8];  const float* sx_in[8];
                                float* h_ptrs[8];        float* acc_ptrs[8];
                                float wts[8];
                                for (int k = 0; k < cur_nt; ++k) {
                                    int m = c->plan->exp_tok_idx[u][off + k];
                                    qx_in[k]    = c->sc->qx_768.data() + (size_t)m * 768;
                                    sx_in[k]    = c->sc->sx_768.data() + (size_t)m * 24;
                                    h_ptrs[k]   = mh + (size_t)k * cur_h;
                                    acc_ptrs[k] = my_acc + (size_t)m * 768;
                                    wts[k]      = c->plan->exp_tok_w[u][off + k];
                                }
                                nch3_gemm_w1_batched_range(w1_qs, w1_tab, w1_dat, qx_in, sx_in, h_ptrs, cur_nt, 0, cur_h);
                                nch3_gemm_w2_col_sparse_batched(w2_qs, w2_tab, w2_dat, h_ptrs, acc_ptrs, wts, cur_nt, cur_h);
                            }
                        }
                        continue;
                    }

                    const int h0  = sl * sh;
                    const uint8_t* w1_qs = blob + c->self->exp_layout.w1_qs_off + (size_t)h0 * 384;
                    const uint8_t* w1_sc = blob + c->self->exp_layout.w1_sc_off + (size_t)h0 * 24;
                    const uint8_t* w2_qs = blob + c->self->exp_layout.w2_qs_off + (size_t)h0 * 384;
                    const uint8_t* w2_sc = blob + c->self->exp_layout.w2_sc_off + (size_t)h0 * 24;

                    const int nt = c->plan->exp_tok_count[u];
                    if (nt == 1) {
                        const int m    = c->plan->exp_tok_idx[u][0];
                        const float wt = c->plan->exp_tok_w[u][0];
                        gemv_mxfp4_soa_range(w1_qs, w1_sc,
                                             c->sc->qx_768.data() + (size_t)m * 768,
                                             c->sc->sx_768.data() + (size_t)m * 24,
                                             mh, 0, sh, 768, true, 0.0f);
                        gemv_mxfp4_col_sparse(w2_qs, w2_sc, mh, my_acc + (size_t)m * 768, sh, 768, wt);
                    } else {
                        for (int off = 0; off < nt; off += 8) {
                            const int cur_nt = std::min(8, nt - off);
                            const int8_t* qx_in[8];  const float* sx_in[8];
                            float* h_ptrs[8];        float* acc_ptrs[8];
                            float wts[8];
                            for (int k = 0; k < cur_nt; ++k) {
                                int m = c->plan->exp_tok_idx[u][off + k];
                                qx_in[k]    = c->sc->qx_768.data() + (size_t)m * 768;
                                sx_in[k]    = c->sc->sx_768.data() + (size_t)m * 24;
                                h_ptrs[k]   = mh + (size_t)k * sh;
                                acc_ptrs[k] = my_acc + (size_t)m * 768;
                                wts[k]      = c->plan->exp_tok_w[u][off + k];
                            }
                            gemm_mxfp4_soa_batched_range(w1_qs, w1_sc, qx_in, sx_in, h_ptrs, nullptr,
                                                         cur_nt, 0, sh, 768, true);
                            gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, h_ptrs, acc_ptrs, wts, cur_nt, sh, 768);
                        }
                    }
                }
            }, &sctx, active_nt);

            float* dst = sc.latent_acc.data();
            for (int t = 0; t < active_nt; ++t) {
                if (!used_tl[t]) continue;
                const float* src = sc.tl_latent_acc.data() + (size_t)t * acc_floats;
                for (size_t i = 0; i < acc_floats; i += 8) {
                    vst1q_f32(dst + i + 0, vaddq_f32(vld1q_f32(dst + i + 0), vld1q_f32(src + i + 0)));
                    vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
                }
            }
            return;
        }

        if (n_idx >= 6 && n_threads >= 2) {
            // LPT (Longest Processing Time first): schedule multi-token experts first to eliminate barrier stragglers!
            int sorted_wi[ExpertStore::MAX_IO];
            const int cnt_clamped = std::min(n_idx, ExpertStore::MAX_IO);
            std::memcpy(sorted_wi, wi_list, (size_t)cnt_clamped * sizeof(int));
            if (M > 1) {
                std::sort(sorted_wi, sorted_wi + cnt_clamped, [&](int a, int b) {
                    return plan.exp_tok_count[u_start + a] > plan.exp_tok_count[u_start + b];
                });
            }
            const int active_nt = std::min(n_threads, cnt_clamped);
            const size_t acc_floats = (size_t)M * 768;
            uint8_t used_tl[Scratch::MAX_TL]{};
            std::atomic<int> cursor{0};

            struct EpCtx {
                const NemoModel* self;
                const RoutePlan* plan;
                const ExpertStore::PrefetchBatch* batch;
                const int* wi_list;
                int u_start, n_idx, M;
                bool col_w2, v3_compact;
                size_t acc_floats;
                Scratch* sc;
                uint8_t* used_tl;
                std::atomic<int>* cursor;
            } ctx{ this, &plan, &batch, sorted_wi, u_start, cnt_clamped, M, col_w2, v3_compact, acc_floats, &sc, used_tl, &cursor };

            pool.run([](void* raw, int tid, int) {
                auto* c = (EpCtx*)raw;
                if (tid >= Scratch::MAX_TL) return;
                float*  my_acc = c->sc->tl_latent_acc.data() + (size_t)tid * c->acc_floats;
                float*  my_h   = c->sc->tl_exp_h.data()      + (size_t)tid * (8 * 4096);
                int8_t* my_qx  = c->sc->tl_exp_qx.data()     + (size_t)tid * (8 * 4096);
                float*  my_sx  = c->sc->tl_exp_sx.data()     + (size_t)tid * (8 * 128);
                bool zeroed = false;

                while (true) {
                    int idx = c->cursor->fetch_add(1, std::memory_order_relaxed);
                    if (idx >= c->n_idx) break;
                    if (!zeroed) {
                        std::memset(my_acc, 0, c->acc_floats * sizeof(float));
                        c->used_tl[tid] = 1;
                        zeroed = true;
                    }
                    int wi = c->wi_list[idx];
                    int u  = c->u_start + wi;
                    const uint8_t* blob  = c->batch->ptrs[wi];
                    if (c->v3_compact) {
                        const auto* bh = (const Nch3BlobHeader*)blob;
                        const int n_pad = (int)bh->n_pad;
                        if (n_pad <= 0) continue;
                        const uint8_t*  w1_qs  = blob + bh->w1_qs_off;
                        const uint32_t* w1_tab = (const uint32_t*)(blob + bh->w1_sc_tab_off);
                        const uint8_t*  w1_dat = blob + bh->w1_sc_dat_off;
                        const uint8_t*  w2_qs  = blob + bh->w2_qs_off;
                        const uint32_t* w2_tab = (const uint32_t*)(blob + bh->w2_sc_tab_off);
                        const uint8_t*  w2_dat = blob + bh->w2_sc_dat_off;
                        int nt = c->plan->exp_tok_count[u];
                        if (nt == 1) {
                            int m    = c->plan->exp_tok_idx[u][0];
                            float wt = c->plan->exp_tok_w[u][0];
                            nch3_gemv_w1_range(w1_qs, w1_tab, w1_dat,
                                               c->sc->qx_768.data() + (size_t)m * 768,
                                               c->sc->sx_768.data() + (size_t)m * 24,
                                               my_h, 0, n_pad);
                            nch3_gemv_w2_col_sparse(w2_qs, w2_tab, w2_dat, my_h, my_acc + (size_t)m * 768, n_pad, wt);
                        } else {
                            alignas(64) float loc_acc[8 * 768];
                            for (int off = 0; off < nt; off += 8) {
                                int cur_nt = std::min(8, nt - off);
                                const int8_t* qx_in[8];  const float* sx_in[8];  float* h_ptrs[8];
                                float* acc_ptrs[8];      float wts[8];           int tok_m[8];
                                std::memset(loc_acc, 0, (size_t)cur_nt * 768 * sizeof(float));
                                for (int k = 0; k < cur_nt; ++k) {
                                    int m = c->plan->exp_tok_idx[u][off + k];
                                    tok_m[k]    = m;
                                    qx_in[k]    = c->sc->qx_768.data() + (size_t)m * 768;
                                    sx_in[k]    = c->sc->sx_768.data() + (size_t)m * 24;
                                    h_ptrs[k]   = my_h + (size_t)k * n_pad;
                                    acc_ptrs[k] = loc_acc + (size_t)k * 768;
                                    wts[k]      = c->plan->exp_tok_w[u][off + k];
                                }
                                nch3_gemm_w1_batched_range(w1_qs, w1_tab, w1_dat, qx_in, sx_in, h_ptrs, cur_nt, 0, n_pad);
                                nch3_gemm_w2_col_sparse_batched(w2_qs, w2_tab, w2_dat, h_ptrs, acc_ptrs, wts, cur_nt, n_pad);
                                for (int k = 0; k < cur_nt; ++k) {
                                    float* dst = my_acc + (size_t)tok_m[k] * 768;
                                    const float* src = loc_acc + (size_t)k * 768;
                                    for (int j = 0; j < 768; j += 8) {
                                        vst1q_f32(dst + j + 0, vaddq_f32(vld1q_f32(dst + j + 0), vld1q_f32(src + j + 0)));
                                        vst1q_f32(dst + j + 4, vaddq_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4)));
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    const uint8_t* w1_qs = blob + c->self->exp_layout.w1_qs_off;
                    const uint8_t* w1_sc = blob + c->self->exp_layout.w1_sc_off;
                    const uint8_t* w2_qs = blob + c->self->exp_layout.w2_qs_off;
                    const uint8_t* w2_sc = blob + c->self->exp_layout.w2_sc_off;

                    int nt = c->plan->exp_tok_count[u];
                    if (nt == 1) {
                        int m    = c->plan->exp_tok_idx[u][0];
                        float wt = c->plan->exp_tok_w[u][0];
                        gemv_mxfp4_soa_range(w1_qs, w1_sc,
                                             c->sc->qx_768.data() + (size_t)m * 768,
                                             c->sc->sx_768.data() + (size_t)m * 24,
                                             my_h, 0, 4096, 768, true, 0.0f);
                        if (c->col_w2) {
                            gemv_mxfp4_col_sparse(w2_qs, w2_sc, my_h, my_acc + (size_t)m * 768, 4096, 768, wt);
                        } else {
                            quantize_f32_to_q8(my_h, my_qx, my_sx, 4096);
                            gemv_mxfp4_soa_range(w2_qs, w2_sc, my_qx, my_sx,
                                                 my_acc + (size_t)m * 768, 0, 768, 4096, false, wt);
                        }
                    } else {
                        alignas(64) float loc_acc[8 * 768];
                        for (int off = 0; off < nt; off += 8) {
                            int cur_nt = std::min(8, nt - off);
                            const int8_t* qx_in[8];  const float* sx_in[8];  float* h_ptrs[8];
                            const int8_t* qx_h[8];   const float* sx_h[8];   float* acc_ptrs[8];
                            float wts[8];
                            int   tok_m[8];
                            std::memset(loc_acc, 0, (size_t)cur_nt * 768 * sizeof(float));
                            for (int k = 0; k < cur_nt; ++k) {
                                int m = c->plan->exp_tok_idx[u][off + k];
                                tok_m[k]    = m;
                                qx_in[k]    = c->sc->qx_768.data() + (size_t)m * 768;
                                sx_in[k]    = c->sc->sx_768.data() + (size_t)m * 24;
                                h_ptrs[k]   = my_h  + (size_t)k * 4096;
                                qx_h[k]     = my_qx + (size_t)k * 4096;
                                sx_h[k]     = my_sx + (size_t)k * 128;
                                acc_ptrs[k] = loc_acc + (size_t)k * 768;
                                wts[k]      = c->plan->exp_tok_w[u][off + k];
                            }
                            gemm_mxfp4_soa_batched_range(w1_qs, w1_sc, qx_in, sx_in, h_ptrs, nullptr,
                                                         cur_nt, 0, 4096, 768, true);
                            if (c->col_w2) {
                                gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, h_ptrs, acc_ptrs, wts, cur_nt, 4096, 768);
                            } else {
                                for (int k = 0; k < cur_nt; ++k) {
                                    quantize_f32_to_q8(h_ptrs[k], (int8_t*)qx_h[k], (float*)sx_h[k], 4096);
                                }
                                gemm_mxfp4_soa_batched_range(w2_qs, w2_sc, qx_h, sx_h, acc_ptrs, wts,
                                                             cur_nt, 0, 768, 4096, false);
                            }
                            for (int k = 0; k < cur_nt; ++k) {
                                float* dst = my_acc + (size_t)tok_m[k] * 768;
                                const float* src = loc_acc + (size_t)k * 768;
                                for (int j = 0; j < 768; j += 8) {
                                    vst1q_f32(dst + j + 0, vaddq_f32(vld1q_f32(dst + j + 0), vld1q_f32(src + j + 0)));
                                    vst1q_f32(dst + j + 4, vaddq_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4)));
                                }
                            }
                        }
                    }
                }
            }, &ctx, active_nt);

            float* dst = sc.latent_acc.data();
            for (int t = 0; t < active_nt; ++t) {
                if (!used_tl[t]) continue;
                const float* src = sc.tl_latent_acc.data() + (size_t)t * acc_floats;
                for (size_t i = 0; i < acc_floats; i += 8) {
                    vst1q_f32(dst + i + 0, vaddq_f32(vld1q_f32(dst + i + 0), vld1q_f32(src + i + 0)));
                    vst1q_f32(dst + i + 4, vaddq_f32(vld1q_f32(dst + i + 4), vld1q_f32(src + i + 4)));
                }
            }
            return;
        }

        // Small subset (< 6 experts): gang-schedule all cores per expert!
        for (int idx = 0; idx < n_idx; ++idx) {
            int wi = wi_list[idx];
            int u  = u_start + wi;
            const uint8_t* blob  = batch.ptrs[wi];
            if (v3_compact) {
                const auto* bh = (const Nch3BlobHeader*)blob;
                const int n_pad = (int)bh->n_pad;
                if (n_pad <= 0) continue;
                const int n_grp = n_pad >> 2;
                const uint8_t*  w1_qs  = blob + bh->w1_qs_off;
                const uint32_t* w1_tab = (const uint32_t*)(blob + bh->w1_sc_tab_off);
                const uint8_t*  w1_dat = blob + bh->w1_sc_dat_off;
                const uint8_t*  w2_qs  = blob + bh->w2_qs_off;
                const uint32_t* w2_tab = (const uint32_t*)(blob + bh->w2_sc_tab_off);
                const uint8_t*  w2_dat = blob + bh->w2_sc_dat_off;
                int nt = plan.exp_tok_count[u];
                if (nt == 1) {
                    int m = plan.exp_tok_idx[u][0];
                    float wt = plan.exp_tok_w[u][0];
                    const int8_t* qx = sc.qx_768.data() + (size_t)m * 768;
                    const float*  sx = sc.sx_768.data() + (size_t)m * 24;
                    float*        eh = sc.exp_h.data();
                    pool.parallel_for(n_grp, [&](int g0, int g1, int) {
                        nch3_gemv_w1_range(w1_qs, w1_tab, w1_dat, qx, sx, eh, g0 * 4, g1 * 4);
                    }, 8);
                    nch3_gemv_w2_col_sparse(w2_qs, w2_tab, w2_dat, eh, sc.latent_acc.data() + (size_t)m * 768, n_pad, wt);
                } else {
                    for (int off = 0; off < nt; off += 8) {
                        int cur_nt = std::min(8, nt - off);
                        const int8_t* qx_in[8];  const float* sx_in[8];  float* h_ptrs[8];
                        float* acc_ptrs[8];      float wts[8];
                        for (int k = 0; k < cur_nt; ++k) {
                            int m = plan.exp_tok_idx[u][off + k];
                            qx_in[k]    = sc.qx_768.data() + (size_t)m * 768;
                            sx_in[k]    = sc.sx_768.data() + (size_t)m * 24;
                            h_ptrs[k]   = sc.exp_h.data() + (size_t)k * n_pad;
                            acc_ptrs[k] = sc.latent_acc.data() + (size_t)m * 768;
                            wts[k]      = plan.exp_tok_w[u][off + k];
                        }
                        pool.parallel_for(n_grp, [&](int g0, int g1, int) {
                            nch3_gemm_w1_batched_range(w1_qs, w1_tab, w1_dat, qx_in, sx_in, h_ptrs, cur_nt, g0 * 4, g1 * 4);
                        }, 8);
                        nch3_gemm_w2_col_sparse_batched(w2_qs, w2_tab, w2_dat, h_ptrs, acc_ptrs, wts, cur_nt, n_pad);
                    }
                }
                continue;
            }
            const uint8_t* w1_qs = blob + exp_layout.w1_qs_off;
            const uint8_t* w1_sc = blob + exp_layout.w1_sc_off;
            const uint8_t* w2_qs = blob + exp_layout.w2_qs_off;
            const uint8_t* w2_sc = blob + exp_layout.w2_sc_off;

            int nt = plan.exp_tok_count[u];
            if (nt == 1) {
                int m = plan.exp_tok_idx[u][0];
                float wt = plan.exp_tok_w[u][0];
                const int8_t* qx = sc.qx_768.data() + (size_t)m * 768;
                const float*  sx = sc.sx_768.data() + (size_t)m * 24;
                float*        eh = sc.exp_h.data();
                pool.parallel_for(4096, [&](int r0, int r1, int) {
                    gemv_mxfp4_soa_range(w1_qs, w1_sc, qx, sx, eh, r0, r1, 768, true, 0.0f);
                }, 32);
                float* dst = sc.latent_acc.data() + (size_t)m * 768;
                if (col_w2) {
                    gemv_mxfp4_col_sparse(w2_qs, w2_sc, eh, dst, 4096, 768, wt);
                } else {
                    quantize_f32_to_q8(eh, sc.exp_qx.data(), sc.exp_sx.data(), 4096);
                    pool.parallel_for(768, [&](int r0, int r1, int) {
                        gemv_mxfp4_soa_range(w2_qs, w2_sc, sc.exp_qx.data(), sc.exp_sx.data(),
                                             dst, r0, r1, 4096, false, wt);
                    }, 16);
                }
            } else {
                for (int off = 0; off < nt; off += 8) {
                    int cur_nt = std::min(8, nt - off);
                    const int8_t* qx_in[8];  const float* sx_in[8];  float* h_ptrs[8];
                    const int8_t* qx_h[8];   const float* sx_h[8];   float* acc_ptrs[8];
                    float wts[8];
                    for (int k = 0; k < cur_nt; ++k) {
                        int m = plan.exp_tok_idx[u][off + k];
                        qx_in[k]    = sc.qx_768.data() + (size_t)m * 768;
                        sx_in[k]    = sc.sx_768.data() + (size_t)m * 24;
                        h_ptrs[k]   = sc.exp_h.data()  + (size_t)k * 4096;
                        qx_h[k]     = sc.exp_qx.data() + (size_t)k * 4096;
                        sx_h[k]     = sc.exp_sx.data() + (size_t)k * 128;
                        acc_ptrs[k] = sc.latent_acc.data() + (size_t)m * 768;
                        wts[k]      = plan.exp_tok_w[u][off + k];
                    }
                    pool.parallel_for(4096, [&](int r0, int r1, int) {
                        gemm_mxfp4_soa_batched_range(w1_qs, w1_sc, qx_in, sx_in, h_ptrs, nullptr,
                                                     cur_nt, r0, r1, 768, true);
                    }, 32);
                    if (col_w2) {
                        gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, h_ptrs, acc_ptrs, wts, cur_nt, 4096, 768);
                    } else {
                        for (int k = 0; k < cur_nt; ++k) {
                            quantize_f32_to_q8(h_ptrs[k], (int8_t*)qx_h[k], (float*)sx_h[k], 4096);
                        }
                        pool.parallel_for(768, [&](int r0, int r1, int) {
                            gemm_mxfp4_soa_batched_range(w2_qs, w2_sc, qx_h, sx_h, acc_ptrs, wts,
                                                         cur_nt, r0, r1, 4096, false);
                        }, 16);
                    }
                }
            }
        }
    }

    void routed_moe_finalize_up(ThreadPool& pool, const NemoBlockWeights& b, int M, Scratch& sc, float* routed_out) {
        for (int m = 0; m < M; ++m) {
            rms_norm(sc.latent_acc.data() + (size_t)m * 768, b.ffn_routed_norm,
                     sc.latent_norm.data() + (size_t)m * 768, 768, hdr.cfg.rms_eps);
            quantize_f32_to_q8(sc.latent_norm.data() + (size_t)m * 768,
                               sc.qx_768.data() + (size_t)m * 768,
                               sc.sx_768.data() + (size_t)m * 24, 768);
        }
        matmul_q8_soa(pool, b.ffn_latent_up.qs, b.ffn_latent_up.d,
                      sc.qx_768.data(), sc.sx_768.data(), routed_out, 3072, 768, M);
    }

    bool routed_moe_phase_a_hits(
        ThreadPool& pool, const NemoBlockWeights& b,
        const float* shortcut_in, int M,
        Scratch& sc, const RoutePlan& plan, ExpertStore::PrefetchBatch& pf_batch,
        float* routed_out)
    {
        routed_moe_prepare_latent(pool, b, shortcut_in, M, sc);
        int ready_wi[ExpertStore::MAX_IO];
        int n_ready = 0;
        for (int wi = 0; wi < pf_batch.count; ++wi) {
            if (pf_batch.pending_idx[wi] == -1 && pf_batch.ptrs[wi] != nullptr) {
                ready_wi[n_ready++] = wi;
                pf_batch.executed[wi] = 1;
            }
        }
        run_ready_expert_subset(pool, plan, pf_batch, 0, ready_wi, n_ready, M, sc);
        if (pf_batch.n_pending == 0 && !pf_batch.has_lookahead_dep && plan.n_unique <= plan.prefetched_cnt) {
            store.unpin_batch(pf_batch);
            routed_moe_finalize_up(pool, b, M, sc, routed_out);
            return true;
        }
        return false;
    }

    void routed_moe_phase_b_finish(
        ThreadPool& pool, const NemoBlockWeights& b,
        const float* shortcut_in, int M,
        Scratch& sc, const RoutePlan& plan, ExpertStore::PrefetchBatch& pf_batch,
        float* routed_out, bool latent_already_prepared, bool insert_cache = true,
        const std::function<void(int)>& on_early_lookahead = nullptr,
        const std::function<void()>& on_wait_work = nullptr)
    {
        if (!latent_already_prepared) {
            routed_moe_prepare_latent(pool, b, shortcut_in, M, sc);
        }

        ExpertStore::PrefetchBatch waves[2]{};
        bool has_next = (plan.n_unique > plan.prefetched_cnt);
        int next_u = plan.prefetched_cnt;
        int cur_bank = 1;
        if (has_next) {
            int cnt = std::min(ExpertStore::MAX_IO, plan.n_unique - next_u);
            store.begin_prefetch((uint32_t)b.meta.moe_idx, plan.unique_eids + next_u, cnt, waves[cur_bank], insert_cache, cur_bank);
        }

        // v3.9 CQE-Streaming Phase-B + Non-Starving Early Lookahead + Hidden CPU Shared Expert:
        //   1. Poll any already-completed Bank-0 experts immediately (0 syscalls)
        //   2. Fire bid+1 lookahead EARLY once Bank-0 pending <= 4 so NVMe QD never collapses to 0!
        //   3. While waiting for Bank-0's first NVMe CQE, run CPU Shared Expert (~0.22 ms -> 100% hidden!)
        //   4. Stream each arriving NVMe expert onto 16 Oryon cores the microsecond its CQE lands!
        bool fired_drained = false;
        bool did_wait_work = false;
        int rdy_wi[ExpertStore::MAX_IO];

        while (true) {
            int nr = store.poll_ready_subset(pf_batch, rdy_wi);
            if (on_early_lookahead && !fired_drained && !has_next && pf_batch.n_pending <= 4) {
                fired_drained = true;
                on_early_lookahead(std::clamp(9 - pf_batch.n_pending, 5, 8));
            }
            if (nr > 0) {
                run_ready_expert_subset(pool, plan, pf_batch, 0, rdy_wi, nr, M, sc);
                continue;
            }
            if (pf_batch.n_pending <= 0 && !pf_batch.has_lookahead_dep) break;
            if (on_wait_work && !did_wait_work) {
                did_wait_work = true;
                on_wait_work();
                continue;
            }
            nr = store.wait_ready_subset(pf_batch, rdy_wi);
            if (on_early_lookahead && !fired_drained && !has_next && pf_batch.n_pending <= 4) {
                fired_drained = true;
                on_early_lookahead(std::clamp(9 - pf_batch.n_pending, 5, 8));
            }
            if (nr > 0) {
                run_ready_expert_subset(pool, plan, pf_batch, 0, rdy_wi, nr, M, sc);
            }
        }
        int rem_wi[ExpertStore::MAX_IO];
        int n_rem = 0;
        for (int wi = 0; wi < pf_batch.count; ++wi) {
            if (!pf_batch.executed[wi] && pf_batch.ptrs[wi] != nullptr) {
                rem_wi[n_rem++] = wi;
                pf_batch.executed[wi] = 1;
            }
        }
        if (n_rem > 0) run_ready_expert_subset(pool, plan, pf_batch, 0, rem_wi, n_rem, M, sc);
        store.unpin_batch(pf_batch);

        while (has_next) {
            int u = next_u;
            int cnt = std::min(ExpertStore::MAX_IO, plan.n_unique - u);
            int wb = cur_bank;
            next_u = u + cnt;
            has_next = (next_u < plan.n_unique);
            cur_bank ^= 1;
            if (has_next) {
                int ncnt = std::min(ExpertStore::MAX_IO, plan.n_unique - next_u);
                store.begin_prefetch((uint32_t)b.meta.moe_idx, plan.unique_eids + next_u, ncnt, waves[cur_bank], insert_cache, cur_bank);
            }
            while (true) {
                int nr = store.poll_ready_subset(waves[wb], rdy_wi);
                if (on_early_lookahead && !fired_drained && !has_next && waves[wb].n_pending <= 4) {
                    fired_drained = true;
                    on_early_lookahead(std::clamp(10 - waves[wb].n_pending, 4, 10));
                }
                if (nr > 0) {
                    run_ready_expert_subset(pool, plan, waves[wb], u, rdy_wi, nr, M, sc);
                    continue;
                }
                if (waves[wb].n_pending <= 0 && !waves[wb].has_lookahead_dep) break;
                if (on_wait_work && !did_wait_work) {
                    did_wait_work = true;
                    on_wait_work();
                    continue;
                }
                nr = store.wait_ready_subset(waves[wb], rdy_wi);
                if (nr > 0) {
                    run_ready_expert_subset(pool, plan, waves[wb], u, rdy_wi, nr, M, sc);
                }
            }
            int wrem[ExpertStore::MAX_IO];
            int nwrem = 0;
            for (int wi = 0; wi < cnt; ++wi) {
                if (!waves[wb].executed[wi] && waves[wb].ptrs[wi] != nullptr) {
                    wrem[nwrem++] = wi;
                    waves[wb].executed[wi] = 1;
                }
            }
            if (nwrem > 0) run_ready_expert_subset(pool, plan, waves[wb], u, wrem, nwrem, M, sc);
            store.unpin_batch(waves[wb]);
        }

        if (on_early_lookahead && !fired_drained) {
            fired_drained = true;
            on_early_lookahead(8);
        }
        routed_moe_finalize_up(pool, b, M, sc, routed_out);
    }

    void execute_routed_moe(
        ThreadPool& pool, const NemoBlockWeights& b,
        const float* shortcut_in, int M,
        Scratch& sc, const RoutePlan& plan, ExpertStore::PrefetchBatch& pf_batch,
        float* routed_out, bool insert_cache = true)
    {
        routed_moe_phase_b_finish(pool, b, shortcut_in, M, sc, plan, pf_batch, routed_out, false, insert_cache);
    }

    // ========================================================================
    // True Multi-Slot Batched Trunk Forward Pass (`n_reqs` simultaneous slots!)
    //   - Combines all active slots into ONE dense HTP0 + deduplicated MoE batch!
    //   - Strictly isolates per-slot GDP states & Paged FP8 MQA KV caches!
    //   - Supports multimodal negative pseudo-ID vision embeddings seamlessly!
    // ========================================================================
    void forward_batch_multi(
        ThreadPool& pool, Scratch& sc,
        const BatchSlotReq* reqs, int n_reqs,
        bool insert_expert_cache = true)
    {
        if (n_reqs <= 0) return;

        int M = 0;
        int max_seq = 0;
        int tok_off[32]{};
        int pos0_arr[32]{};
        int total_logits_rows = 0;
        for (int r = 0; r < n_reqs; ++r) {
            tok_off[r]  = M;
            pos0_arr[r] = reqs[r].st->cur_pos;
            M += reqs[r].count;
            max_seq = std::max(max_seq, pos0_arr[r] + reqs[r].count);
            if (reqs[r].save_spec_rollback) {
                reqs[r].st->ensure_spec_buffers();
                reqs[r].st->spec_saved_m = reqs[r].count;
            }
            if (reqs[r].out_logits && reqs[r].compute_logits > 0) {
                total_logits_rows += std::min(reqs[r].compute_logits, reqs[r].count);
            }
        }
        if (M <= 0) return;
        sc.ensure(M, max_seq);
        const float eps = hdr.cfg.rms_eps;

        // 1. Token / Vision embeddings -> replicate into 3 Wide Residual streams [M, 3, 3072]
        alignas(64) float emb_f32[3072];
        for (int r = 0; r < n_reqs; ++r) {
            const auto& rq = reqs[r];
            for (int lm = 0; lm < rq.count; ++lm) {
                int m = tok_off[r] + lm;
                int32_t tid = rq.tokens[lm];
                const float* vis_ptr = rq.vis ? rq.vis->find(tid) : nullptr;
                const float* src_emb = emb_f32;
                if (vis_ptr) {
                    src_emb = vis_ptr;
                } else {
                    store.read_embedding_row(tid, sc.emb_row.data());
                    dequant_q8_row(sc.emb_row.data(), 3072, emb_f32);
                }
                float* sbase = sc.streams.data() + (size_t)m * 3 * 3072;
                std::memcpy(sbase + 0 * 3072, src_emb, 3072 * sizeof(float));
                std::memcpy(sbase + 1 * 3072, src_emb, 3072 * sizeof(float));
                std::memcpy(sbase + 2 * 3072, src_emb, 3072 * sizeof(float));
            }
        }

        auto wide_read = [&](const float* rw, const float* norm_w, float* dst) {
            float32x4_t w0 = vdupq_n_f32(rw[0]), w1 = vdupq_n_f32(rw[1]), w2 = vdupq_n_f32(rw[2]);
            for (int m = 0; m < M; ++m) {
                const float* s0 = sc.streams.data() + ((size_t)m * 3 + 0) * 3072;
                const float* s1 = s0 + 3072;
                const float* s2 = s1 + 3072;
                float* d = dst + (size_t)m * 3072;
                for (int c = 0; c < 3072; c += 8) {
                    vst1q_f32(d + c + 0, vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(s0 + c + 0), w0), vld1q_f32(s1 + c + 0), w1), vld1q_f32(s2 + c + 0), w2));
                    vst1q_f32(d + c + 4, vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(s0 + c + 4), w0), vld1q_f32(s1 + c + 4), w1), vld1q_f32(s2 + c + 4), w2));
                }
                rms_norm(d, norm_w, d, 3072, eps);
            }
        };

        auto wide_write = [&](const float* ret_w, const float* wr_w, const float* upd) {
            for (int m = 0; m < M; ++m) {
                const float* u = upd + (size_t)m * 3072;
                for (int s = 0; s < 3; ++s) {
                    float* dst = sc.streams.data() + ((size_t)m * 3 + s) * 3072;
                    float32x4_t vr = vdupq_n_f32(ret_w[s]);
                    float32x4_t vw = vdupq_n_f32(wr_w[s]);
                    for (int c = 0; c < 3072; c += 8) {
                        vst1q_f32(dst + c + 0, vfmaq_f32(vmulq_f32(vld1q_f32(dst + c + 0), vr), vld1q_f32(u + c + 0), vw));
                        vst1q_f32(dst + c + 4, vfmaq_f32(vmulq_f32(vld1q_f32(dst + c + 4), vr), vld1q_f32(u + c + 4), vw));
                    }
                }
            }
        };

        auto t_now = []() { return std::chrono::steady_clock::now(); };
        auto t_ms  = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        // 2. Run all 40 Trunk Blocks
        for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
            const auto& b = blocks[bid];
            const bool has_moe = (b.meta.ffn_type == FFN_MOE);

            wide_read(b.hc_attn_read, b.attn_norm, sc.cur.data());

            ExpertStore::PrefetchBatch pf_batch{};
            bool routed_done_early = false;
            bool routed_latent_ready = false;
            bool npu_inflight = false;
            bool gpu_inflight = false;

            // PHASE 1 ASYNC HTP0 OVERLAP (v4.0 Vertically-Fused Single-Op Q8_0 on Dedicated Core 17!):
            //   Launch HTP0 IMMEDIATELY at t=0.00ms (lock-free Core 17 wakeup <0.5us!), then run
            //   BF16 routing + Core 16 2-Stage Pipelined IORING + Phase-A MoE concurrently behind HTP0!
            if (has_moe && use_npu && M >= npu.npu_min_m && npu.has_weight(b.attn_q.qs)) {
                if (b.meta.is_gdp) {
                    const float* gx = sc.cur.data();
                    if (npu.is_rht128(b.attn_q.qs)) {
                        rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), M, 3072);
                        gx = sc.cur_rht.data();
                    }
                    npu.start_async_gdp_quad(b.attn_q.qs, gx,
                                             sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
                } else {
                    npu.start_async_qkv(b.attn_q.qs, sc.cur.data(),
                                        sc.mqa_q.data(), sc.mqa_k.data(), sc.mqa_v.data(), M);
                }
                npu_inflight = true;
            }

            if (has_moe) {
                auto tr0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                wide_read(b.hc_moe_read, b.ffn_pre_exp_norm, sc.shortcut.data());
                route_and_prefetch_moe(pool, b, sc.shortcut.data(), M, sc, sc.route, pf_batch, insert_expert_cache);
                if (prof.enabled) prof.router_ms += t_ms(tr0, t_now());
            }

            // ---- Mixer: GDP or Sparse MQA + DSA ----
            if (b.meta.is_gdp) {
                const int g_idx = b.meta.gdp_idx;
                bool did_npu_quad = false;
                bool alpha_beta_done = false;
                auto tp0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};

                if (gpu_inflight || npu_inflight) {
                    auto te0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    routed_done_early = routed_moe_phase_a_hits(pool, b, sc.shortcut.data(), M, sc, sc.route, pf_batch, sc.routed_out.data());
                    routed_latent_ready = true;
                    // Overlap ssm_alpha + ssm_beta (only depends on sc.cur!) BEFORE waiting on HTP0 GDP_Quad!
                    for (int m = 0; m < M; ++m) {
                        const float* cx = sc.cur.data() + (size_t)m * 3072;
                        gemv_f32_range(b.ssm_alpha.w, cx, sc.gdp_alpha.data() + (size_t)m * 24, 0, 24, 3072);
                        gemv_f32_range(b.ssm_beta.w,  cx, sc.gdp_beta.data()  + (size_t)m * 72, 0, 72, 3072);
                    }
                    alpha_beta_done = true;
                    auto tw0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    if (prof.enabled) prof.routed_exp_ms += t_ms(te0, tw0);
                    // v4.0: Overlap newly landed Phase-B NVMe experts (+ latent_up) behind BOTH Adreno & HTP0 wait!
                    if ((gpu_inflight || npu_inflight) && !routed_done_early) {
                        int rdy_wi[ExpertStore::MAX_IO];
                        while ((gpu_inflight ? gpu.is_async_busy() : npu.is_async_busy()) &&
                               (pf_batch.n_pending > 0 || pf_batch.has_lookahead_dep)) {
                            int nr = store.poll_ready_subset(pf_batch, rdy_wi);
                            if (nr > 0) {
                                auto tov0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                                run_ready_expert_subset(pool, sc.route, pf_batch, 0, rdy_wi, nr, M, sc);
                                if (pf_batch.n_pending == 0 && !pf_batch.has_lookahead_dep && sc.route.n_unique <= sc.route.prefetched_cnt) {
                                    store.unpin_batch(pf_batch);
                                    routed_moe_finalize_up(pool, b, M, sc, sc.routed_out.data());
                                    routed_done_early = true;
                                }
                                if (prof.enabled) {
                                    double ov_ms = t_ms(tov0, t_now());
                                    prof.routed_exp_ms += ov_ms;
                                    prof.npu_wait_ms   -= ov_ms;
                                }
                                if (routed_done_early) break;
                            } else {
                                YieldProcessor();
                            }
                        }
                    }
                    did_npu_quad = gpu_inflight
                        ? gpu.wait_and_copy_gdp_quad(sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M)
                        : npu.wait_async();
                    if (prof.enabled) prof.npu_wait_ms += t_ms(tw0, t_now());
                } else if (use_npu && (!has_moe ? (M >= npu_sync_min_m || ((M == 1) ? q_star_m1 : q_star_m4) == 100) : true) && npu.has_weight(b.attn_q.qs)) {
                    const float* gx = sc.cur.data();
                    if (npu.is_rht128(b.attn_q.qs)) {
                        rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), M, 3072);
                        gx = sc.cur_rht.data();
                    }
                    did_npu_quad = npu.matmul_gdp_quad_f32(b.attn_q.qs, gx,
                                                           sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
                    if (prof.enabled) prof.gdp_proj_ms += t_ms(tp0, t_now());
                }
                if (!did_npu_quad && gpu_inflight && use_npu && npu.has_weight(b.attn_q.qs)) {
                    const float* gx = sc.cur.data();
                    if (npu.is_rht128(b.attn_q.qs)) {
                        rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), M, 3072);
                        gx = sc.cur_rht.data();
                    }
                    did_npu_quad = npu.matmul_gdp_quad_f32(b.attn_q.qs, gx,
                                                           sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
                }
                if (!did_npu_quad && b.gdp_q4_wqkvg.qs) {
                    auto tc0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    const float* gx = sc.cur.data();
                    if (b.gdp_q4_wqkvg.rht128) {
                        rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), M, 3072);
                        gx = sc.cur_rht.data();
                    }
                    for (int m = 0; m < M; ++m) {
                        quantize_f32_to_q8(gx + (size_t)m * 3072,
                                           sc.qx_3072.data() + (size_t)m * 3072,
                                           sc.sx_3072.data() + (size_t)m * 96, 3072);
                    }
                    matmul_q4_soa_quad(pool, b.gdp_q4_wqkvg.qs, b.gdp_q4_wqkvg.d,
                                       sc.qx_3072.data(), sc.sx_3072.data(),
                                       sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
                    did_npu_quad = true;
                    if (prof.enabled) prof.gdp_proj_ms += t_ms(tc0, t_now());
                }
                if (!did_npu_quad) {
                    ensure_cpu_committed(b.attn_q);
                    ensure_cpu_committed(b.attn_k);
                    ensure_cpu_committed(b.attn_v);
                    ensure_cpu_committed(b.attn_gate);
                    auto tc0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    // Tri-Engine Co-Execution on Non-MoE GDP blocks:
                    //   1) If calibrated Adreno K50% split wins: Adreno runs K[9216] (50%) || CPU runs Q+V+Gate[9216] (50%)!
                    //   2) Else Bandwidth-Adaptive q* CPU+HTP0 split!
                    const bool split_gpu_k = (use_gpu && !has_moe && M >= 1 && M <= 4 &&
                                              ((M == 1) ? use_gpu_nonmoe_m1 : use_gpu_nonmoe_m4) &&
                                              gpu.has_q8(b.attn_k.qs));
                    const int sp = (!split_gpu_k && use_npu && !has_moe && M < npu_sync_min_m && npu.has_weight(b.attn_v.qs))
                        ? ((M == 1) ? q_star_m1 : q_star_m4)
                        : 0;
                    bool split_vg = (sp == 33 && npu.has_weight(b.attn_gate.qs));
                    bool split_v  = (!split_vg && sp == 25);
                    if (split_vg) {
                        npu.start_async_gdp_vg(b.attn_q.qs, sc.cur.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
                    } else if (split_v) {
                        npu.start_async_matmul(b.attn_v.qs, sc.cur.data(), sc.gdp_v.data(), 4608, 3072, M);
                    }

                    for (int m = 0; m < M; ++m) {
                        quantize_f32_to_q8(sc.cur.data() + (size_t)m * 3072,
                                           sc.qx_3072.data() + (size_t)m * 3072,
                                           sc.sx_3072.data() + (size_t)m * 96, 3072);
                    }
                    const int8_t* qx = sc.qx_3072.data();
                    const float*  sx = sc.sx_3072.data();
                    alignas(64) int8x16_t px2[96 * 4];
                    alignas(64) float32x4_t ps2[96];
                    alignas(64) int8x16_t px4[96 * 8];
                    alignas(64) float32x4_t ps01[96], ps23[96];
                    uint8_t nz96[96];
                    if (M == 2) pack_q8_m2_x(qx, sx, qx + 3072, sx + 96, 3072, px2, ps2, nz96);
                    else if (M == 3 || M == 4) pack_q8_m34_x(qx, sx, M, 3072, px4, ps01, ps23, nz96);
                    auto run_mat_slice = [&](const Q8Mat& W, float* out, int r0, int r1) {
                        if (M == 1)      gemv_q8_soa_range(W.qs, W.d, qx, sx, out, r0, r1, 3072);
                        else if (M == 2) gemm_q8_soa_m2_packed_range(W.qs, W.d, px2, ps2, nz96, out, r0, r1, W.rows, 3072);
                        else if (M <= 4) gemm_q8_soa_m34_packed_range(W.qs, W.d, px4, ps01, ps23, nz96, out, r0, r1, W.rows, 3072, M == 4);
                        else             gemm_q8_soa_i8mm_range(W.qs, W.d, qx, sx, out, r0, r1, W.rows, 3072, M);
                    };

                    if (split_gpu_k && gpu.start_async_gdp_k(b.attn_k.qs, qx, sx, M)) {
                        // Adreno X2-90 runs K[9216] (50%) || Oryon CPU runs Q[3072] + V[4608] + Gate[1536] (50%)!
                        pool.parallel_for(9216, [&](int r0, int r1, int) {
                            if (r0 < 3072) run_mat_slice(b.attn_q, sc.gdp_q.data(), r0, std::min(r1, 3072));
                            if (r1 > 3072 && r0 < 7680) run_mat_slice(b.attn_v, sc.gdp_v.data(), std::max(r0, 3072) - 3072, std::min(r1, 7680) - 3072);
                            if (r1 > 7680) run_mat_slice(b.attn_gate, sc.gdp_gate.data(), std::max(r0, 7680) - 7680, r1 - 7680);
                        }, 32);
                        gpu.wait_and_copy_gdp_k(sc.gdp_k.data(), M);
                    } else if (split_vg) {
                        // Oryon CPU computes Q[3072] + K[9216] (66.7%) while HTP0 computes V[4608] + Gate[1536] (33.3%)!
                        pool.parallel_for(12288, [&](int r0, int r1, int) {
                            if (r0 < 3072) run_mat_slice(b.attn_q, sc.gdp_q.data(), r0, std::min(r1, 3072));
                            if (r1 > 3072) run_mat_slice(b.attn_k, sc.gdp_k.data(), std::max(r0, 3072) - 3072, r1 - 3072);
                        }, 32);
                        if (!npu.wait_async()) {
                            pool.parallel_for(6144, [&](int r0, int r1, int) {
                                if (r0 < 4608) run_mat_slice(b.attn_v, sc.gdp_v.data(), r0, std::min(r1, 4608));
                                if (r1 > 4608) run_mat_slice(b.attn_gate, sc.gdp_gate.data(), std::max(r0, 4608) - 4608, r1 - 4608);
                            }, 32);
                        }
                    } else if (split_v) {
                        // Oryon CPU computes Q[3072] + K[9216] + Gate[1536] (75%) while HTP0 computes V[4608] (25%)!
                        pool.parallel_for(13824, [&](int r0, int r1, int) {
                            if (r0 < 3072) run_mat_slice(b.attn_q, sc.gdp_q.data(), r0, std::min(r1, 3072));
                            if (r1 > 3072 && r0 < 12288) run_mat_slice(b.attn_k, sc.gdp_k.data(), std::max(r0, 3072) - 3072, std::min(r1, 12288) - 3072);
                            if (r1 > 12288) run_mat_slice(b.attn_gate, sc.gdp_gate.data(), std::max(r0, 12288) - 12288, r1 - 12288);
                        }, 32);
                        if (!npu.wait_async()) {
                            pool.parallel_for(4608, [&](int r0, int r1, int) {
                                run_mat_slice(b.attn_v, sc.gdp_v.data(), r0, r1);
                            }, 32);
                        }
                    } else {
                        pool.parallel_for(18432, [&](int r0, int r1, int) {
                            if (r0 < 3072) run_mat_slice(b.attn_q, sc.gdp_q.data(), r0, std::min(r1, 3072));
                            if (r1 > 3072 && r0 < 12288) run_mat_slice(b.attn_k, sc.gdp_k.data(), std::max(r0, 3072) - 3072, std::min(r1, 12288) - 3072);
                            if (r1 > 12288 && r0 < 16896) run_mat_slice(b.attn_v, sc.gdp_v.data(), std::max(r0, 12288) - 12288, std::min(r1, 16896) - 12288);
                            if (r1 > 16896) run_mat_slice(b.attn_gate, sc.gdp_gate.data(), std::max(r0, 16896) - 16896, r1 - 16896);
                        }, 32);
                    }
                    if (prof.enabled) prof.gdp_proj_ms += t_ms(tc0, t_now());
                }

                auto trec0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                if (!alpha_beta_done) {
                    for (int m = 0; m < M; ++m) {
                        const float* cx = sc.cur.data() + (size_t)m * 3072;
                        gemv_f32_range(b.ssm_alpha.w, cx, sc.gdp_alpha.data() + (size_t)m * 24, 0, 24, 3072);
                        gemv_f32_range(b.ssm_beta.w,  cx, sc.gdp_beta.data()  + (size_t)m * 72, 0, 72, 3072);
                    }
                }

                // Per-slot isolated 24-Head GDP Recurrence:
                //   - 16-core PARALLEL rollback snapshot (copies per-head 32 KB Sh + 8.4 KB conv inside parallel_for,
                //     eliminating 63 MB/pass single-threaded memcpy & pre-warming Sh into L1D for FREE!)
                //   - Exact Chunkwise WY-Blocked `gdp_head_chunk_p3` for ALL r_cnt >= 2 (both prefill & MTP verify!)
                const float* cw = b.ssm_conv1d;
                for (int r = 0; r < n_reqs; ++r) {
                    NemoState& st = *reqs[r].st;
                    const int r_off = tok_off[r];
                    const int r_cnt = reqs[r].count;
                    const bool save_rb = reqs[r].save_spec_rollback;
                    float* S_layer = st.gdp_s_ptr(g_idx);
                    float* C_layer = st.gdp_c_ptr(g_idx);
                    float* c0_base = C_layer + 0 * 16896;
                    float* c1_base = C_layer + 1 * 16896;
                    float* c2_base = C_layer + 2 * 16896;
                    float* snap_s_layer = save_rb ? (st.snap_gdp_state.data() + (size_t)g_idx * (24 * 64 * 128)) : nullptr;
                    float* snap_c_layer = save_rb ? (st.snap_gdp_conv.data()  + (size_t)g_idx * (3 * 16896))     : nullptr;

                    if (r_cnt >= 2) {
                        pool.parallel_for(24, [&](int h0, int h1, int) {
                            alignas(64) float q_blk[8 * 128];
                            alignas(64) float k_blk[24 * 128];
                            alignas(64) float v_blk[24 * 64];
                            alignas(64) float o_blk[8 * 64];
                            float g_blk[8];
                            float b_blk[24];
                            for (int h = h0; h < h1; ++h) {
                                float* Sh = S_layer + (size_t)h * (64 * 128);
                                const int ch_q  = h * 128;
                                const int ch_k0 = 3072 + (0 * 24 + h) * 128;
                                const int ch_k1 = 3072 + (1 * 24 + h) * 128;
                                const int ch_k2 = 3072 + (2 * 24 + h) * 128;
                                const int ch_v0 = 12288 + (0 * 24 + h) * 64;
                                const int ch_v1 = 12288 + (1 * 24 + h) * 64;
                                const int ch_v2 = 12288 + (2 * 24 + h) * 64;

                                if (save_rb) {
                                    std::memcpy(snap_s_layer + (size_t)h * (64 * 128), Sh, (64 * 128) * sizeof(float));
                                    for (int tap = 0; tap < 3; ++tap) {
                                        const float* sc_src = C_layer + (size_t)tap * 16896;
                                        float*       sc_dst = snap_c_layer + (size_t)tap * 16896;
                                        std::memcpy(sc_dst + ch_q,  sc_src + ch_q,  128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_k0, sc_src + ch_k0, 128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_k1, sc_src + ch_k1, 128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_k2, sc_src + ch_k2, 128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_v0, sc_src + ch_v0,  64 * sizeof(float));
                                        std::memcpy(sc_dst + ch_v1, sc_src + ch_v1,  64 * sizeof(float));
                                        std::memcpy(sc_dst + ch_v2, sc_src + ch_v2,  64 * sizeof(float));
                                    }
                                }

                                for (int lm0 = 0; lm0 < r_cnt; lm0 += 8) {
                                    const int C = std::min(8, r_cnt - lm0);
                                    for (int t = 0; t < C; ++t) {
                                        const int lm = lm0 + t;
                                        const int m  = r_off + lm;
                                        const bool save_tok = save_rb && (lm + 1 < r_cnt); // Last token is never replayed on rollback!
                                        const float* q_in = sc.gdp_q.data() + (size_t)m * 3072;
                                        const float* k_in = sc.gdp_k.data() + (size_t)m * 9216;
                                        const float* v_in = sc.gdp_v.data() + (size_t)m * 4608;
                                        float* qh = q_blk + (size_t)t * 128;
                                        float* k0 = k_blk + (size_t)(3 * t + 0) * 128;
                                        float* k1 = k_blk + (size_t)(3 * t + 1) * 128;
                                        float* k2 = k_blk + (size_t)(3 * t + 2) * 128;
                                        float* v0 = v_blk + (size_t)(3 * t + 0) * 64;
                                        float* v1 = v_blk + (size_t)(3 * t + 1) * 64;
                                        float* v2 = v_blk + (size_t)(3 * t + 2) * 64;
                                        float* spec_cin = save_tok
                                            ? (st.spec_conv_in.data() + ((size_t)g_idx * 8 + lm) * 16896)
                                            : nullptr;

                                        conv1d_silu_slice(c0_base + ch_q,  c1_base + ch_q,  c2_base + ch_q,  cw + (size_t)ch_q  * 4, q_in + ch_q,           spec_cin ? (spec_cin + ch_q)  : nullptr, qh, 128);
                                        conv1d_silu_slice(c0_base + ch_k0, c1_base + ch_k0, c2_base + ch_k0, cw + (size_t)ch_k0 * 4, k_in + (ch_k0 - 3072), spec_cin ? (spec_cin + ch_k0) : nullptr, k0, 128);
                                        conv1d_silu_slice(c0_base + ch_k1, c1_base + ch_k1, c2_base + ch_k1, cw + (size_t)ch_k1 * 4, k_in + (ch_k1 - 3072), spec_cin ? (spec_cin + ch_k1) : nullptr, k1, 128);
                                        conv1d_silu_slice(c0_base + ch_k2, c1_base + ch_k2, c2_base + ch_k2, cw + (size_t)ch_k2 * 4, k_in + (ch_k2 - 3072), spec_cin ? (spec_cin + ch_k2) : nullptr, k2, 128);
                                        conv1d_silu_slice(c0_base + ch_v0, c1_base + ch_v0, c2_base + ch_v0, cw + (size_t)ch_v0 * 4, v_in + (ch_v0 - 12288), spec_cin ? (spec_cin + ch_v0) : nullptr, v0, 64);
                                        conv1d_silu_slice(c0_base + ch_v1, c1_base + ch_v1, c2_base + ch_v1, cw + (size_t)ch_v1 * 4, v_in + (ch_v1 - 12288), spec_cin ? (spec_cin + ch_v1) : nullptr, v1, 64);
                                        conv1d_silu_slice(c0_base + ch_v2, c1_base + ch_v2, c2_base + ch_v2, cw + (size_t)ch_v2 * 4, v_in + (ch_v2 - 12288), spec_cin ? (spec_cin + ch_v2) : nullptr, v2, 64);

                                        l2_norm_inplace(qh, 128, 1.0f, 1e-6f);
                                        l2_norm_inplace(k0, 128, 1.0f, 1e-6f);
                                        l2_norm_inplace(k1, 128, 1.0f, 1e-6f);
                                        l2_norm_inplace(k2, 128, 1.0f, 1e-6f);

                                        const float* a_raw = sc.gdp_alpha.data() + (size_t)m * 24;
                                        const float* b_raw = sc.gdp_beta.data()  + (size_t)m * 72;
                                        float dec_g = b.ssm_a[h] * fast_softplus(a_raw[h] + b.ssm_dt_b[h]);
                                        float bt0 = fast_sigmoid(b_raw[0 * 24 + h]);
                                        float bt1 = fast_sigmoid(b_raw[1 * 24 + h]);
                                        float bt2 = fast_sigmoid(b_raw[2 * 24 + h]);
                                        g_blk[t]         = dec_g;
                                        b_blk[3 * t + 0] = bt0;
                                        b_blk[3 * t + 1] = bt1;
                                        b_blk[3 * t + 2] = bt2;

                                        if (save_tok) {
                                            size_t km_off = ((size_t)g_idx * 8 + lm) * 9216;
                                            size_t vm_off = ((size_t)g_idx * 8 + lm) * 4608;
                                            std::memcpy(st.spec_k.data() + km_off + (0 * 24 + h) * 128, k0, 128 * 4);
                                            std::memcpy(st.spec_k.data() + km_off + (1 * 24 + h) * 128, k1, 128 * 4);
                                            std::memcpy(st.spec_k.data() + km_off + (2 * 24 + h) * 128, k2, 128 * 4);
                                            std::memcpy(st.spec_v.data() + vm_off + (0 * 24 + h) * 64,  v0,  64 * 4);
                                            std::memcpy(st.spec_v.data() + vm_off + (1 * 24 + h) * 64,  v1,  64 * 4);
                                            std::memcpy(st.spec_v.data() + vm_off + (2 * 24 + h) * 64,  v2,  64 * 4);
                                            st.spec_g[((size_t)g_idx * 8 + lm) * 24 + h] = dec_g;
                                            st.spec_beta[((size_t)g_idx * 8 + lm) * 72 + 0 * 24 + h] = bt0;
                                            st.spec_beta[((size_t)g_idx * 8 + lm) * 72 + 1 * 24 + h] = bt1;
                                            st.spec_beta[((size_t)g_idx * 8 + lm) * 72 + 2 * 24 + h] = bt2;
                                        }
                                    }

                                    gdp_head_chunk_p3(Sh, q_blk, k_blk, v_blk, g_blk, b_blk, o_blk, C);

                                    for (int t = 0; t < C; ++t) {
                                        const int m = r_off + lm0 + t;
                                        const float* gh = sc.gdp_gate.data() + (size_t)m * 1536 + h * 64;
                                        float* oh = sc.gdp_out.data() + (size_t)m * 1536 + h * 64;
                                        const float* ob = o_blk + (size_t)t * 64;
                                        for (int i = 0; i < 64; i += 4) {
                                            float32x4_t vg = vsiluq_f32(vld1q_f32(gh + i));
                                            vst1q_f32(oh + i, vmulq_f32(vld1q_f32(ob + i), vg));
                                        }
                                        rms_norm(oh, b.ssm_norm + h * 64, oh, 64, eps);
                                    }
                                }
                            }
                        }, 1);
                    } else {
                        pool.parallel_for(24, [&](int h0, int h1, int) {
                            alignas(64) float qh[128], k0[128], k1[128], k2[128], v0[64], v1[64], v2[64];
                            for (int h = h0; h < h1; ++h) {
                                float* Sh = S_layer + (size_t)h * (64 * 128);
                                const int ch_q  = h * 128;
                                const int ch_k0 = 3072 + (0 * 24 + h) * 128;
                                const int ch_k1 = 3072 + (1 * 24 + h) * 128;
                                const int ch_k2 = 3072 + (2 * 24 + h) * 128;
                                const int ch_v0 = 12288 + (0 * 24 + h) * 64;
                                const int ch_v1 = 12288 + (1 * 24 + h) * 64;
                                const int ch_v2 = 12288 + (2 * 24 + h) * 64;

                                if (save_rb) {
                                    std::memcpy(snap_s_layer + (size_t)h * (64 * 128), Sh, (64 * 128) * sizeof(float));
                                    for (int tap = 0; tap < 3; ++tap) {
                                        const float* sc_src = C_layer + (size_t)tap * 16896;
                                        float*       sc_dst = snap_c_layer + (size_t)tap * 16896;
                                        std::memcpy(sc_dst + ch_q,  sc_src + ch_q,  128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_k0, sc_src + ch_k0, 128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_k1, sc_src + ch_k1, 128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_k2, sc_src + ch_k2, 128 * sizeof(float));
                                        std::memcpy(sc_dst + ch_v0, sc_src + ch_v0,  64 * sizeof(float));
                                        std::memcpy(sc_dst + ch_v1, sc_src + ch_v1,  64 * sizeof(float));
                                        std::memcpy(sc_dst + ch_v2, sc_src + ch_v2,  64 * sizeof(float));
                                    }
                                }

                                const int m = r_off;
                                const float* q_in = sc.gdp_q.data() + (size_t)m * 3072;
                                const float* k_in = sc.gdp_k.data() + (size_t)m * 9216;
                                const float* v_in = sc.gdp_v.data() + (size_t)m * 4608;
                                const float* g_in = sc.gdp_gate.data() + (size_t)m * 1536;
                                float* spec_cin = save_rb
                                    ? (st.spec_conv_in.data() + ((size_t)g_idx * 8) * 16896)
                                    : nullptr;

                                conv1d_silu_slice(c0_base + ch_q,  c1_base + ch_q,  c2_base + ch_q,  cw + (size_t)ch_q  * 4, q_in + ch_q,           spec_cin ? (spec_cin + ch_q)  : nullptr, qh, 128);
                                conv1d_silu_slice(c0_base + ch_k0, c1_base + ch_k0, c2_base + ch_k0, cw + (size_t)ch_k0 * 4, k_in + (ch_k0 - 3072), spec_cin ? (spec_cin + ch_k0) : nullptr, k0, 128);
                                conv1d_silu_slice(c0_base + ch_k1, c1_base + ch_k1, c2_base + ch_k1, cw + (size_t)ch_k1 * 4, k_in + (ch_k1 - 3072), spec_cin ? (spec_cin + ch_k1) : nullptr, k1, 128);
                                conv1d_silu_slice(c0_base + ch_k2, c1_base + ch_k2, c2_base + ch_k2, cw + (size_t)ch_k2 * 4, k_in + (ch_k2 - 3072), spec_cin ? (spec_cin + ch_k2) : nullptr, k2, 128);
                                conv1d_silu_slice(c0_base + ch_v0, c1_base + ch_v0, c2_base + ch_v0, cw + (size_t)ch_v0 * 4, v_in + (ch_v0 - 12288), spec_cin ? (spec_cin + ch_v0) : nullptr, v0, 64);
                                conv1d_silu_slice(c0_base + ch_v1, c1_base + ch_v1, c2_base + ch_v1, cw + (size_t)ch_v1 * 4, v_in + (ch_v1 - 12288), spec_cin ? (spec_cin + ch_v1) : nullptr, v1, 64);
                                conv1d_silu_slice(c0_base + ch_v2, c1_base + ch_v2, c2_base + ch_v2, cw + (size_t)ch_v2 * 4, v_in + (ch_v2 - 12288), spec_cin ? (spec_cin + ch_v2) : nullptr, v2, 64);

                                l2_norm_inplace(qh, 128, 1.0f, 1e-6f);
                                l2_norm_inplace(k0, 128, 1.0f, 1e-6f);
                                l2_norm_inplace(k1, 128, 1.0f, 1e-6f);
                                l2_norm_inplace(k2, 128, 1.0f, 1e-6f);

                                const float* a_raw = sc.gdp_alpha.data() + (size_t)m * 24;
                                const float* b_raw = sc.gdp_beta.data()  + (size_t)m * 72;
                                float dec_g = b.ssm_a[h] * fast_softplus(a_raw[h] + b.ssm_dt_b[h]);
                                float bt0 = fast_sigmoid(b_raw[0 * 24 + h]);
                                float bt1 = fast_sigmoid(b_raw[1 * 24 + h]);
                                float bt2 = fast_sigmoid(b_raw[2 * 24 + h]);

                                if (save_rb) {
                                    size_t km_off = ((size_t)g_idx * 8) * 9216;
                                    size_t vm_off = ((size_t)g_idx * 8) * 4608;
                                    std::memcpy(st.spec_k.data() + km_off + (0 * 24 + h) * 128, k0, 128 * 4);
                                    std::memcpy(st.spec_k.data() + km_off + (1 * 24 + h) * 128, k1, 128 * 4);
                                    std::memcpy(st.spec_k.data() + km_off + (2 * 24 + h) * 128, k2, 128 * 4);
                                    std::memcpy(st.spec_v.data() + vm_off + (0 * 24 + h) * 64,  v0,  64 * 4);
                                    std::memcpy(st.spec_v.data() + vm_off + (1 * 24 + h) * 64,  v1,  64 * 4);
                                    std::memcpy(st.spec_v.data() + vm_off + (2 * 24 + h) * 64,  v2,  64 * 4);
                                    st.spec_g[((size_t)g_idx * 8) * 24 + h] = dec_g;
                                    st.spec_beta[((size_t)g_idx * 8) * 72 + 0 * 24 + h] = bt0;
                                    st.spec_beta[((size_t)g_idx * 8) * 72 + 1 * 24 + h] = bt1;
                                    st.spec_beta[((size_t)g_idx * 8) * 72 + 2 * 24 + h] = bt2;
                                }

                                float* oh = sc.gdp_out.data() + (size_t)m * 1536 + h * 64;
                                gdp_head_step_p3(Sh, qh, k0, k1, k2, v0, v1, v2, dec_g, bt0, bt1, bt2, oh);

                                const float* gh = g_in + h * 64;
                                for (int i = 0; i < 64; i += 4) {
                                    float32x4_t vg = vsiluq_f32(vld1q_f32(gh + i));
                                    vst1q_f32(oh + i, vmulq_f32(vld1q_f32(oh + i), vg));
                                }
                                rms_norm(oh, b.ssm_norm + h * 64, oh, 64, eps);
                            }
                        }, 1);
                    }
                }

                if (prof.enabled) prof.gdp_rec_ms += t_ms(trec0, t_now());
                auto two0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                bool did_wo_npu = (use_npu && M >= npu_sync_min_m && npu.has_weight(b.attn_out.qs)) &&
                                  npu.matmul_f32(b.attn_out.qs, sc.gdp_out.data(), sc.mixer_out.data(), 3072, 1536, M);
                if (!did_wo_npu) {
                    for (int m = 0; m < M; ++m) {
                        quantize_f32_to_q8(sc.gdp_out.data() + (size_t)m * 1536,
                                           sc.qx_1536.data() + (size_t)m * 1536,
                                           sc.sx_1536.data() + (size_t)m * 48, 1536);
                    }
                    matmul_q8_soa(pool, b.attn_out.qs, b.attn_out.d, sc.qx_1536.data(), sc.sx_1536.data(), sc.mixer_out.data(), 3072, 1536, M);
                }
                if (prof.enabled) prof.gdp_wo_ms += t_ms(two0, t_now());
            } else {
                // Sparse MQA + DSA Lightning Indexer
                const int a_idx = b.meta.attn_idx;
                bool did_npu_qkv = false;
                auto tm0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                if (npu_inflight) {
                    auto te0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    routed_done_early = routed_moe_phase_a_hits(pool, b, sc.shortcut.data(), M, sc, sc.route, pf_batch, sc.routed_out.data());
                    routed_latent_ready = true;
                    auto tw0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    if (prof.enabled) prof.routed_exp_ms += t_ms(te0, tw0);
                    if (!routed_done_early) {
                        int rdy_wi[ExpertStore::MAX_IO];
                        while (npu.is_async_busy() && (pf_batch.n_pending > 0 || pf_batch.has_lookahead_dep)) {
                            int nr = store.poll_ready_subset(pf_batch, rdy_wi);
                            if (nr > 0) {
                                auto tov0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                                run_ready_expert_subset(pool, sc.route, pf_batch, 0, rdy_wi, nr, M, sc);
                                if (pf_batch.n_pending == 0 && !pf_batch.has_lookahead_dep && sc.route.n_unique <= sc.route.prefetched_cnt) {
                                    store.unpin_batch(pf_batch);
                                    routed_moe_finalize_up(pool, b, M, sc, sc.routed_out.data());
                                    routed_done_early = true;
                                }
                                if (prof.enabled) {
                                    double ov_ms = t_ms(tov0, t_now());
                                    prof.routed_exp_ms += ov_ms;
                                    prof.npu_wait_ms   -= ov_ms;
                                }
                                if (routed_done_early) break;
                            } else {
                                YieldProcessor();
                            }
                        }
                    }
                    did_npu_qkv = npu.wait_async();
                    if (prof.enabled) prof.npu_wait_ms += t_ms(tw0, t_now());
                } else if (use_npu && (!has_moe ? (M >= npu_sync_min_m) : true) && npu.has_weight(b.attn_q.qs)) {
                    did_npu_qkv = npu.matmul_qkv_f32(b.attn_q.qs, sc.cur.data(),
                                                     sc.mqa_q.data(), sc.mqa_k.data(), sc.mqa_v.data(), M);
                    if (prof.enabled) prof.mqa_proj_ms += t_ms(tm0, t_now());
                }
                if (!did_npu_qkv) {
                    ensure_cpu_committed(b.attn_q);
                    ensure_cpu_committed(b.attn_k);
                    ensure_cpu_committed(b.attn_v);
                    auto tc0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    for (int m = 0; m < M; ++m) {
                        quantize_f32_to_q8(sc.cur.data() + (size_t)m * 3072,
                                           sc.qx_3072.data() + (size_t)m * 3072,
                                           sc.sx_3072.data() + (size_t)m * 96, 3072);
                    }
                    const int8_t* qx = sc.qx_3072.data();
                    const float*  sx = sc.sx_3072.data();
                    alignas(64) int8x16_t px2[96 * 4];
                    alignas(64) float32x4_t ps2[96];
                    alignas(64) int8x16_t px4[96 * 8];
                    alignas(64) float32x4_t ps01[96], ps23[96];
                    uint8_t nz96[96];
                    if (M == 2) pack_q8_m2_x(qx, sx, qx + 3072, sx + 96, 3072, px2, ps2, nz96);
                    else if (M == 3 || M == 4) pack_q8_m34_x(qx, sx, M, 3072, px4, ps01, ps23, nz96);
                    auto run_mat_slice = [&](const Q8Mat& W, float* out, int r0, int r1) {
                        if (M == 1)      gemv_q8_soa_range(W.qs, W.d, qx, sx, out, r0, r1, 3072);
                        else if (M == 2) gemm_q8_soa_m2_packed_range(W.qs, W.d, px2, ps2, nz96, out, r0, r1, W.rows, 3072);
                        else if (M <= 4) gemm_q8_soa_m34_packed_range(W.qs, W.d, px4, ps01, ps23, nz96, out, r0, r1, W.rows, 3072, M == 4);
                        else             gemm_q8_soa_i8mm_range(W.qs, W.d, qx, sx, out, r0, r1, W.rows, 3072, M);
                    };
                    pool.parallel_for(4608, [&](int r0, int r1, int) {
                        if (r0 < 4096) run_mat_slice(b.attn_q, sc.mqa_q.data(), r0, std::min(r1, 4096));
                        if (r1 > 4096 && r0 < 4352) run_mat_slice(b.attn_k, sc.mqa_k.data(), std::max(r0, 4096) - 4096, std::min(r1, 4352) - 4096);
                        if (r1 > 4352) run_mat_slice(b.attn_v, sc.mqa_v.data(), std::max(r0, 4352) - 4352, r1 - 4352);
                    }, 32);
                    if (prof.enabled) prof.mqa_proj_ms += t_ms(tc0, t_now());
                }

                auto ta0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                for (int r = 0; r < n_reqs; ++r) {
                    PagedKvLayer& kv_l = reqs[r].st->kv[a_idx];
                    const int off_r = tok_off[r];
                    run_sparse_mqa_batch(pool, b,
                                         sc.cur.data() + (size_t)off_r * 3072,
                                         sc.mqa_q.data() + (size_t)off_r * 4096,
                                         sc.mqa_k.data() + (size_t)off_r * 256,
                                         sc.mqa_v.data() + (size_t)off_r * 256,
                                         kv_l, pos0_arr[r], reqs[r].count,
                                         sc.mqa_out.data() + (size_t)off_r * 4096,
                                         sc, false);
                }
                if (prof.enabled) prof.mqa_attn_ms += t_ms(ta0, t_now());

                auto two0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                bool did_mqa_wo = (use_npu && M >= npu_sync_min_m && npu.has_weight(b.attn_out.qs)) &&
                                  npu.matmul_f32(b.attn_out.qs, sc.mqa_out.data(), sc.mixer_out.data(), 3072, 4096, M);
                if (!did_mqa_wo) {
                    for (int m = 0; m < M; ++m) {
                        quantize_f32_to_q8(sc.mqa_out.data() + (size_t)m * 4096,
                                           sc.qx_4096.data() + (size_t)m * 4096,
                                           sc.sx_4096.data() + (size_t)m * 128, 4096);
                    }
                    matmul_q8_soa(pool, b.attn_out.qs, b.attn_out.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.mixer_out.data(), 3072, 4096, M);
                }
                if (prof.enabled) prof.mqa_wo_ms += t_ms(two0, t_now());
            }

            // Update 3-stream Wide Residual after mixer
            wide_write(b.hc_attn_retain, b.hc_attn_write, sc.mixer_out.data());

            // ---- FFN (Dense MLP or Shortcut MoE with Dual-Phase Async HTP0!) ----
            if (b.meta.ffn_type != FFN_NONE) {
                wide_read(b.hc_ffn_read, b.ffn_norm, sc.cur.data());
                if (b.meta.ffn_type == FFN_DENSE) {
                    auto td0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                    if (b.ffn_up_q4.qs && b.ffn_down_q4.qs) {
                        for (int m = 0; m < M; ++m) {
                            rht128_quantize_f32_to_q8(sc.cur.data() + (size_t)m * 3072,
                                                      sc.qx_3072.data() + (size_t)m * 3072,
                                                      sc.sx_3072.data() + (size_t)m * 96, 3072);
                        }
                        matmul_q4_soa(pool, b.ffn_up_q4.qs, b.ffn_up_q4.d,
                                      sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 12288, 3072, M);
                        if (M > 1) {
                            pool.parallel_for(M, [&](int m0, int m1, int) {
                                for (int m = m0; m < m1; ++m) {
                                    clamp_relu_sqr_rht128_to_q8(sc.ffn_h.data() + (size_t)m * 12288,
                                                                sc.qx_12288.data() + (size_t)m * 12288,
                                                                sc.sx_12288.data() + (size_t)m * 384, 12288);
                                }
                            }, 1);
                        } else {
                            clamp_relu_sqr_rht128_to_q8(sc.ffn_h.data(), sc.qx_12288.data(), sc.sx_12288.data(), 12288);
                        }
                        matmul_q4_soa(pool, b.ffn_down_q4.qs, b.ffn_down_q4.d,
                                      sc.qx_12288.data(), sc.sx_12288.data(), sc.ffn_out.data(), 3072, 12288, M);
                        if (prof.enabled) prof.dense_ffn_ms += t_ms(td0, t_now());
                    } else {
                    bool npu_up = (use_npu && M >= npu_sync_min_m && npu.has_weight(b.ffn_up.qs));
                    bool did_up = npu_up && npu.matmul_f32(b.ffn_up.qs, sc.cur.data(), sc.ffn_h.data(), 12288, 3072, M);
                    if (!did_up) {
                        for (int m = 0; m < M; ++m) {
                            quantize_f32_to_q8(sc.cur.data() + (size_t)m * 3072,
                                               sc.qx_3072.data() + (size_t)m * 3072,
                                               sc.sx_3072.data() + (size_t)m * 96, 3072);
                        }
                        const int dgp = (M == 1) ? gpu.dense_pct_m1 : gpu.dense_pct_m4;
                        matmul_q8_tri(pool, b.ffn_up, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), M, dgp);
                    }
                    bool npu_dn = (use_npu && M >= npu_sync_min_m && npu.has_weight(b.ffn_down.qs));
                    bool did_dn = false;
                    // Parallel vectorized Clamped ReLU^2 (+ Q8 quant when running CPU/Adreno down-proj!)
                    if (npu_dn || b.ffn_down_col.qs) {
                        pool.parallel_for(M * 12288 / 256, [&](int b0, int b1, int) {
                            float* hp = sc.ffn_h.data();
                            for (int i = b0 * 256; i < b1 * 256; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                        }, 8);
                    }
                    if (npu_dn) {
                        did_dn = npu.matmul_f32(b.ffn_down.qs, sc.ffn_h.data(), sc.ffn_out.data(), 3072, 12288, M);
                    }
                    if (!did_dn) {
                        if (b.ffn_down_col.qs) {
                            matmul_q8_col_sparse(pool, b.ffn_down_col.qs, b.ffn_down_col.d, sc.ffn_h.data(), sc.ffn_out.data(), 3072, 12288, M);
                        } else {
                            if (M > 1) {
                                pool.parallel_for(M, [&](int m0, int m1, int) {
                                    for (int m = m0; m < m1; ++m) {
                                        clamp_relu_sqr_to_q8(sc.ffn_h.data() + (size_t)m * 12288, sc.qx_12288.data() + (size_t)m * 12288, sc.sx_12288.data() + (size_t)m * 384, 12288);
                                    }
                                }, 1);
                            } else {
                                clamp_relu_sqr_to_q8(sc.ffn_h.data(), sc.qx_12288.data(), sc.sx_12288.data(), 12288);
                            }
                            const int dgp = (M == 1) ? gpu.dense_pct_m1 : gpu.dense_pct_m4;
                            matmul_q8_tri(pool, b.ffn_down, sc.qx_12288.data(), sc.sx_12288.data(), sc.ffn_out.data(), M, dgp);
                        }
                    }
                    if (prof.enabled) prof.dense_ffn_ms += t_ms(td0, t_now());
                    }
                } else {
                    // PHASE 2 ASYNC HTP0 OVERLAP:
                    // Offload Shared Expert to HTP0 when Phase B has >= 2 real SSD misses (so HTP0's ~0.75 ms
                    // hides cleanly behind NVMe DMA!) OR when M >= npu_sync_min_m (prefill).
                    const int layer_misses = pf_batch.n_pending + (pf_batch.has_lookahead_dep ? 1 : 0) +
                                             std::max(0, sc.route.n_unique - sc.route.prefetched_cnt);
                    lookahead_miss_ewma = lookahead_miss_ewma * 0.90 + (double)layer_misses * 0.10;
                    const bool heavy_phase_b = !routed_done_early &&
                                               (pf_batch.n_pending >= 1 || pf_batch.has_lookahead_dep || sc.route.n_unique > sc.route.prefetched_cnt);
                    bool can_npu_shexp = use_npu && (b.shexp_npu_only || heavy_phase_b || M >= npu_sync_min_m) &&
                                         npu.has_weight(b.ffn_up_shexp.qs) && npu.has_weight(b.ffn_down_shexp.qs);
                    bool shexp_inflight = false;
                    if (can_npu_shexp) {
                        npu.start_async_shared_expert(b.ffn_up_shexp.qs, b.ffn_down_shexp.qs,
                                                      sc.cur.data(), sc.ffn_h.data(), sc.sh_out.data(), M);
                        shexp_inflight = true;
                    }

                    const bool want_next_la = (bid + 1 < hdr.cfg.n_blocks) &&
                                              blocks[bid + 1].meta.ffn_type == FFN_MOE &&
                                              (shexp_inflight || lookahead_miss_ewma >= 0.25);
                    bool launched_next_la = false;
                    auto fire_next_la = [&](int max_miss_la) {
                        if (want_next_la && !launched_next_la) {
                            if (launch_next_block_lookahead(pool, bid + 1, M, sc, max_miss_la)) {
                                launched_next_la = true;
                            }
                        }
                    };

                    bool shexp_done_cpu = false;
                    auto run_cpu_shexp = [&]() {
                        if (shexp_done_cpu) return;
                        shexp_done_cpu = true;
                        auto ts_in = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                        if (b.ffn_up_shexp_q4.qs && b.ffn_down_shexp_q4.qs) {
                            rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), M, 3072);
                            for (int m = 0; m < M; ++m) {
                                quantize_f32_to_q8(sc.cur_rht.data() + (size_t)m * 3072,
                                                   sc.qx_3072.data() + (size_t)m * 3072,
                                                   sc.sx_3072.data() + (size_t)m * 96, 3072);
                            }
                            matmul_q4_soa(pool, b.ffn_up_shexp_q4.qs, b.ffn_up_shexp_q4.d,
                                          sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 4096, 3072, M);
                            if (M > 1) {
                                pool.parallel_for(M, [&](int m0, int m1, int) {
                                    for (int m = m0; m < m1; ++m) {
                                        float* hp = sc.ffn_h.data() + (size_t)m * 4096;
                                        for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                                        rht128_rows_f32(hp, hp, 1, 4096);
                                        quantize_f32_to_q8(hp, sc.qx_4096.data() + (size_t)m * 4096, sc.sx_4096.data() + (size_t)m * 128, 4096);
                                    }
                                }, 1);
                            } else {
                                float* hp = sc.ffn_h.data();
                                for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                                rht128_rows_f32(hp, hp, 1, 4096);
                                quantize_f32_to_q8(hp, sc.qx_4096.data(), sc.sx_4096.data(), 4096);
                            }
                            matmul_q4_soa(pool, b.ffn_down_shexp_q4.qs, b.ffn_down_shexp_q4.d,
                                          sc.qx_4096.data(), sc.sx_4096.data(), sc.sh_out.data(), 3072, 4096, M);
                            if (prof.enabled) prof.shared_exp_ms += t_ms(ts_in, t_now());
                            return;
                        }
                        ensure_cpu_committed(b.ffn_up_shexp);
                        ensure_cpu_committed(b.ffn_down_shexp);
                        for (int m = 0; m < M; ++m) {
                            quantize_f32_to_q8(sc.cur.data() + (size_t)m * 3072,
                                               sc.qx_3072.data() + (size_t)m * 3072,
                                               sc.sx_3072.data() + (size_t)m * 96, 3072);
                        }
                        matmul_q8_soa(pool, b.ffn_up_shexp.qs, b.ffn_up_shexp.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 4096, 3072, M);
                        if (b.ffn_down_shexp_col.qs) {
                            for (int m = 0; m < M; ++m) {
                                float* hp = sc.ffn_h.data() + (size_t)m * 4096;
                                for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                            }
                            matmul_q8_col_sparse(pool, b.ffn_down_shexp_col.qs, b.ffn_down_shexp_col.d, sc.ffn_h.data(), sc.sh_out.data(), 3072, 4096, M);
                        } else {
                            if (M > 1) {
                                pool.parallel_for(M, [&](int m0, int m1, int) {
                                    for (int m = m0; m < m1; ++m) {
                                        clamp_relu_sqr_to_q8(sc.ffn_h.data() + (size_t)m * 4096,
                                                             sc.qx_4096.data() + (size_t)m * 4096,
                                                             sc.sx_4096.data() + (size_t)m * 128, 4096);
                                    }
                                }, 1);
                            } else {
                                clamp_relu_sqr_to_q8(sc.ffn_h.data(), sc.qx_4096.data(), sc.sx_4096.data(), 4096);
                            }
                            matmul_q8_soa(pool, b.ffn_down_shexp.qs, b.ffn_down_shexp.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.sh_out.data(), 3072, 4096, M);
                        }
                        if (prof.enabled) prof.shared_exp_ms += t_ms(ts_in, t_now());
                    };

                    // v3.9 CQE-Streaming Phase B + Early Non-Starving Lookahead + NVMe-Hidden CPU Shared Expert!
                    if (!routed_done_early) {
                        auto te0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                        routed_moe_phase_b_finish(pool, b, sc.shortcut.data(), M, sc, sc.route, pf_batch,
                                                  sc.routed_out.data(), routed_latent_ready, insert_expert_cache,
                                                  want_next_la ? std::function<void(int)>(fire_next_la) : nullptr,
                                                  (!shexp_inflight) ? std::function<void()>(run_cpu_shexp) : nullptr);
                        if (prof.enabled) prof.routed_exp_ms += t_ms(te0, t_now());
                    } else {
                        fire_next_la(8);
                    }

                    bool did_sh_npu = false;
                    if (shexp_inflight) {
                        auto ts0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
                        did_sh_npu = npu.wait_async();
                        if (prof.enabled) prof.shared_exp_ms += t_ms(ts0, t_now());
                    }
                    if (!did_sh_npu && !shexp_done_cpu) {
                        run_cpu_shexp();
                    }

                    const int total = M * 3072;
                    for (int i = 0; i < total; i += 8) {
                        vst1q_f32(sc.ffn_out.data() + i + 0, vaddq_f32(vld1q_f32(sc.sh_out.data() + i + 0), vld1q_f32(sc.routed_out.data() + i + 0)));
                        vst1q_f32(sc.ffn_out.data() + i + 4, vaddq_f32(vld1q_f32(sc.sh_out.data() + i + 4), vld1q_f32(sc.routed_out.data() + i + 4)));
                    }
                }
                wide_write(b.hc_ffn_retain, b.hc_ffn_write, sc.ffn_out.data());
            }
        }

        // 3. Final Wide Residual Readout + Output RMSNorm -> h_final [M, 3072]
        wide_read(hc_head_read, output_norm, sc.h_final.data());
        for (int r = 0; r < n_reqs; ++r) {
            if (reqs[r].out_h) {
                std::memcpy(reqs[r].out_h, sc.h_final.data() + (size_t)tok_off[r] * 3072, (size_t)reqs[r].count * 3072 * sizeof(float));
            }
            reqs[r].st->cur_pos = pos0_arr[r] + reqs[r].count;
        }

        // 4. Batched LM Head across ALL requesting slots in ONE I8MM pass (reads Plane H ONCE!)
        if (total_logits_rows > 0) {
            auto tl0 = prof.enabled ? t_now() : std::chrono::steady_clock::time_point{};
            const int V = (int)hdr.cfg.vocab_size;
            if (n_reqs == 1) {
                int lc = std::min(reqs[0].compute_logits, reqs[0].count);
                int m0 = reqs[0].count - lc;
                for (int i = 0; i < lc; ++i) {
                    quantize_f32_to_q8(sc.h_final.data() + (size_t)(m0 + i) * 3072,
                                       sc.qx_3072.data() + (size_t)i * 3072,
                                       sc.sx_3072.data() + (size_t)i * 96, 3072);
                }
                if (split_lm.ready) {
                    int tk = (reqs[0].lm_top_k == 0) ? 128 : reqs[0].lm_top_k;
                    split_lm.eval_certified(pool, sc.qx_3072.data(), sc.sx_3072.data(), reqs[0].out_logits,
                                            V, lc, tk, reqs[0].lm_force_ids, reqs[0].lm_force_n,
                                            reqs[0].lm_repeat_penalty, reqs[0].lm_delta_floor);
                } else {
                    const int lmgp = (lc == 1) ? gpu.lm_pct_m1 : gpu.lm_pct_m4;
                    matmul_q8_tri(pool, output, sc.qx_3072.data(), sc.sx_3072.data(), reqs[0].out_logits, lc, lmgp);
                }
            } else {
                // Pack all requesting slots' final hidden vectors contiguously -> ONE LM head GEMM!
                int li = 0;
                int max_tk = 1;
                bool want_full = false;
                float max_rp = 1.0f;
                float min_delta = 0.0f;
                bool has_delta = false;
                std::vector<int32_t> force_union;
                for (int r = 0; r < n_reqs; ++r) {
                    if (!reqs[r].out_logits || reqs[r].compute_logits <= 0) continue;
                    int lc = std::min(reqs[r].compute_logits, reqs[r].count);
                    int m0 = tok_off[r] + (reqs[r].count - lc);
                    for (int i = 0; i < lc; ++i) {
                        quantize_f32_to_q8(sc.h_final.data() + (size_t)(m0 + i) * 3072,
                                           sc.qx_3072.data() + (size_t)li * 3072,
                                           sc.sx_3072.data() + (size_t)li * 96, 3072);
                        ++li;
                    }
                    if (reqs[r].lm_top_k < 0) want_full = true;
                    else max_tk = std::max(max_tk, (reqs[r].lm_top_k == 0) ? 128 : reqs[r].lm_top_k);
                    min_delta = has_delta ? std::min(min_delta, reqs[r].lm_delta_floor) : reqs[r].lm_delta_floor;
                    has_delta = true;
                    if (reqs[r].lm_repeat_penalty != 1.0f && reqs[r].lm_force_ids && reqs[r].lm_force_n > 0) {
                        max_rp = std::max(max_rp, reqs[r].lm_repeat_penalty);
                        force_union.insert(force_union.end(), reqs[r].lm_force_ids, reqs[r].lm_force_ids + reqs[r].lm_force_n);
                    }
                }
                sc.lm_logits_tmp.resize((size_t)total_logits_rows * V);
                if (split_lm.ready) {
                    split_lm.eval_certified(pool, sc.qx_3072.data(), sc.sx_3072.data(), sc.lm_logits_tmp.data(),
                                            V, total_logits_rows, want_full ? -1 : max_tk,
                                            force_union.empty() ? nullptr : force_union.data(),
                                            (int)force_union.size(), max_rp, has_delta ? min_delta : -1e30f);
                } else {
                    const int lmgp = (total_logits_rows == 1) ? gpu.lm_pct_m1 : gpu.lm_pct_m4;
                    matmul_q8_tri(pool, output, sc.qx_3072.data(), sc.sx_3072.data(), sc.lm_logits_tmp.data(), total_logits_rows, lmgp);
                }
                int off_l = 0;
                for (int r = 0; r < n_reqs; ++r) {
                    if (!reqs[r].out_logits || reqs[r].compute_logits <= 0) continue;
                    int lc = std::min(reqs[r].compute_logits, reqs[r].count);
                    std::memcpy(reqs[r].out_logits, sc.lm_logits_tmp.data() + (size_t)off_l * V, (size_t)lc * V * sizeof(float));
                    off_l += lc;
                }
            }
            if (prof.enabled) prof.lm_head_ms += t_ms(tl0, t_now());
        }
    }

    // Tri-Engine Concurrent CPU + Adreno X2-90 Q8_SOA GEMM helper (0 B copy, cos = 1.0000000!)
    // Splits rows [0..cpu_rows) on Oryon CPU || [cpu_rows..W.rows) on Adreno X2-90 simultaneously!
    // v3.8 Self-Healing WDDM Watchdog: if Windows display-sleep / GPU contention stalls Adreno >16-22ms
    // (vs ~5.8ms pure Oryon CPU), automatically falls back to CPU for 64 steps and probes cleanly!
    void matmul_q8_tri(ThreadPool& pool, const Q8Mat& W, const int8_t* qx, const float* sx,
                       float* out, int M, int gpu_pct, int rows_limit = 0)
    {
        const int nrows = (rows_limit > 0 && rows_limit <= W.rows) ? rows_limit : W.rows;
        const bool is_lm = (nrows >= 65536);
        // Gate Adreno q8_v3 strictly to >=65536 rows (full 262K lm_head) so tiny 17K MTP shortlist
        // stays on Oryon CPU (0.35ms) and never pays GPU idle-wakeup latency!
        if (use_gpu && gpu_pct > 0 && M >= 1 && M <= 4 && nrows >= 65536 && gpu.has_q8(W.qs)) {
            if (is_lm && gpu_lm_cooldown_ > 0) {
                --gpu_lm_cooldown_;
            } else {
                int gpu_rows = ((nrows * gpu_pct) / 100) & ~127;
                if (gpu_rows >= 256 && gpu_rows < nrows) {
                    int cpu_rows = nrows - gpu_rows;
                    auto tg0 = is_lm ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    if (gpu.start_async_q8(W.qs, qx, sx, cpu_rows, gpu_rows, W.cols, M, nrows)) {
                        if (M == 1) {
                            pool.parallel_for(cpu_rows, [&](int r0, int r1, int) {
                                gemv_q8_soa_range(W.qs, W.d, qx, sx, out, r0, r1, W.cols);
                            }, is_lm ? 128 : 32);
                        } else if (M == 2 && W.cols <= 12288) {
                            alignas(64) int8x16_t px[384 * 4];
                            alignas(64) float32x4_t ps[384];
                            uint8_t nz[384];
                            pack_q8_m2_x(qx, sx, qx + W.cols, sx + (W.cols >> 5), W.cols, px, ps, nz);
                            pool.parallel_for(cpu_rows, [&](int r0, int r1, int) {
                                gemm_q8_soa_m2_packed_range(W.qs, W.d, px, ps, nz, out, r0, r1, nrows, W.cols);
                            }, is_lm ? 128 : 32);
                        } else if ((M == 3 || M == 4) && W.cols <= 12288) {
                            alignas(64) int8x16_t px[384 * 8];
                            alignas(64) float32x4_t ps01[384], ps23[384];
                            uint8_t nz[384];
                            pack_q8_m34_x(qx, sx, M, W.cols, px, ps01, ps23, nz);
                            const bool wt3 = (M == 4);
                            pool.parallel_for(cpu_rows, [&](int r0, int r1, int) {
                                gemm_q8_soa_m34_packed_range(W.qs, W.d, px, ps01, ps23, nz, out, r0, r1, nrows, W.cols, wt3);
                            }, is_lm ? 128 : 32);
                        } else {
                            pool.parallel_for(cpu_rows, [&](int r0, int r1, int) {
                                gemm_q8_soa_i8mm_range(W.qs, W.d, qx, sx, out, r0, r1, nrows, W.cols, M);
                            }, is_lm ? 128 : 32);
                        }
                        gpu.wait_and_copy_q8(out, cpu_rows, gpu_rows, M, nrows);
                        if (is_lm) {
                            double gms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
                            const double stall_thresh = (M == 1) ? 8.0 : 9.0;
                            if (gms > 18.0 || (gms > stall_thresh && ++gpu_lm_stall_streak_ >= 2)) {
                                gpu_lm_backoff_ = (gpu_lm_backoff_ == 0) ? 256 : std::min(4096, gpu_lm_backoff_ * 4);
                                if (!gpu_lm_stall_logged_) {
                                    fprintf(stderr, "[gpu-adreno] WDDM/contention stall (%.1f ms vs ~6 ms CPU) -> auto CPU lm_head fallback (re-probes in %d steps)\n", gms, gpu_lm_backoff_);
                                    gpu_lm_stall_logged_ = true;
                                }
                                gpu_lm_cooldown_ = gpu_lm_backoff_;
                                gpu_lm_stall_streak_ = 0;
                            } else if (gms <= stall_thresh) {
                                gpu_lm_stall_streak_ = 0;
                                gpu_lm_backoff_ = 0;
                                gpu_lm_stall_logged_ = false;
                            }
                        }
                        return;
                    }
                }
            }
        }
        matmul_q8_soa(pool, W.qs, W.d, qx, sx, out, nrows, W.cols, M);
    }

    // Convenience LM Head helper for flexible / macro-prefill / staged callers
    void compute_lm_head_rows(ThreadPool& pool, Scratch& sc,
                              const float* h_rows, int n_rows, float* out_logits,
                              int top_k_exact = 128,
                              const int32_t* force_ids = nullptr, int force_n = 0,
                              float repeat_penalty = 1.0f, float delta_floor = -1e30f)
    {
        if (n_rows <= 0 || !h_rows || !out_logits) return;
        auto tl0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        sc.ensure(std::max(n_rows, sc.max_m), std::max(1, sc.max_attn_ctx));
        for (int i = 0; i < n_rows; ++i) {
            quantize_f32_to_q8(h_rows + (size_t)i * 3072,
                               sc.qx_3072.data() + (size_t)i * 3072,
                               sc.sx_3072.data() + (size_t)i * 96, 3072);
        }
        if (split_lm.ready) {
            int tk = (top_k_exact == 0) ? 128 : top_k_exact;
            split_lm.eval_certified(pool, sc.qx_3072.data(), sc.sx_3072.data(), out_logits,
                                    (int)hdr.cfg.vocab_size, n_rows, tk, force_ids, force_n, repeat_penalty, delta_floor);
        } else {
            const int lmgp = (n_rows == 1) ? gpu.lm_pct_m1 : gpu.lm_pct_m4;
            matmul_q8_tri(pool, output, sc.qx_3072.data(), sc.sx_3072.data(), out_logits, n_rows, lmgp);
        }
        if (prof.enabled) prof.lm_head_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tl0).count();
    }

    // ========================================================================
    // v3.3 FreeToken Multi-Slot Shared Macro-Prefill (`M = 512..2048`, 1..8 slots!)
    //   - Packs up to 8 concurrent prefilling slots into ONE shared M=1024 wave:
    //     reads every active MoE expert on NVMe/RAM ONCE across all active slots,
    //     shares HTP0 HMX QKV/Quad/Out/SharedExp dispatches, and isolates each
    //     slot's GDP recurrent state & Sparse MQA Paged-KV cache per sub-batch!
    //   - 100% mathematically identical to isolated single-slot forward passes!
    // ========================================================================
    struct MacroSlotSlice {
        int req_idx;
        int lm_start;
        int count;
        int req_pos;
    };

    struct SharedPrefillPlanItem {
        int slot_idx;
        int chunk;
    };

    // v3.3 Shortest-Remaining-First Water-Filling Prefill Packer:
    //   - Sorts active prefill slots by ascending remaining tokens (short prompts finish first!)
    //   - Packs up to `budget` tokens across up to 8 slots, redistributing surplus from short
    //     prompts (or anchor-trimmed slots) evenly across remaining longer prompts!
    template <typename TrimFn>
    static int plan_shared_prefill(
        const int* rem, int n_pf, int budget, SharedPrefillPlanItem* out, TrimFn&& trim_fn)
    {
        if (!rem || n_pf <= 0 || budget <= 0 || !out) return 0;
        const int n = std::min(n_pf, 8);
        int order[8];
        for (int i = 0; i < n; ++i) order[i] = i;
        std::stable_sort(order, order + n, [&](int a, int b) {
            return rem[a] < rem[b];
        });
        int left_budget = budget;
        int left_slots  = n;
        int n_out = 0;
        for (int k = 0; k < n && left_budget > 0; ++k) {
            const int si = order[k];
            if (rem[si] <= 0) { --left_slots; continue; }
            const int fair = std::max(1, left_budget / std::max(1, left_slots));
            int take = std::min(rem[si], std::min(left_budget, fair));
            take = trim_fn(si, take);
            if (take > left_budget) take = left_budget;
            if (take > rem[si]) take = rem[si];
            if (take > 0) {
                out[n_out++] = { si, take };
                left_budget -= take;
            }
            --left_slots;
        }
        return n_out;
    }

    static int compute_sub_batch_slices(
        const int* tok_off, const int* counts, const int* pos0_arr,
        int n_reqs, int m0, int mc, MacroSlotSlice* out)
    {
        int n_sl = 0;
        const int m1 = m0 + mc;
        for (int r = 0; r < n_reqs; ++r) {
            const int r0 = tok_off[r];
            const int r1 = r0 + counts[r];
            const int ov0 = std::max(m0, r0);
            const int ov1 = std::min(m1, r1);
            if (ov0 >= ov1) continue;
            out[n_sl++] = { r, ov0 - m0, ov1 - ov0, pos0_arr[r] + (ov0 - r0) };
        }
        return n_sl;
    }

    void forward_prefill_macro_multi(
        ThreadPool& pool, Scratch& sc,
        const BatchSlotReq* reqs, int n_reqs,
        const std::function<void(int bid, int n_blocks)>& on_block_progress = nullptr)
    {
        if (!reqs || n_reqs <= 0) return;
        if (n_reqs > 8) n_reqs = 8;
        constexpr int SUB_M = 64; // Matches HTP0 BatchCache(64) with zero VMEM bloat/eviction!
        int tok_off[8]{};
        int req_counts[8]{};
        int pos0_arr[8]{};
        int M = 0;
        int max_end_pos = 0;
        int total_logits_rows = 0;
        for (int r = 0; r < n_reqs; ++r) {
            tok_off[r]    = M;
            req_counts[r] = reqs[r].count;
            pos0_arr[r]   = reqs[r].st->cur_pos;
            M += reqs[r].count;
            max_end_pos = std::max(max_end_pos, pos0_arr[r] + reqs[r].count);
            if (reqs[r].out_logits && reqs[r].compute_logits > 0) {
                total_logits_rows += std::min(reqs[r].compute_logits, reqs[r].count);
            }
        }
        if (M <= 0) return;
        const float eps = hdr.cfg.rms_eps;
        sc.ensure(std::max(SUB_M, total_logits_rows), max_end_pos);

        // Temporary macro workspace (~95 MB for M=1024, ~180 MB for M=2048; freed on exit!)
        std::vector<float>  m_streams((size_t)M * 3 * 3072);
        std::vector<float>  m_sh_out((size_t)M * 3072);
        std::vector<int8_t> m_qx768((size_t)M * 768);
        std::vector<float>  m_sx768((size_t)M * 24);
        std::vector<float>  m_lat_acc((size_t)M * 768);

        const int n_threads = std::min(pool.num_threads(), Scratch::MAX_TL);
        std::vector<float>  m_tl_acc((size_t)n_threads * M * 768);
        std::vector<int>    exp_toks[512];
        std::vector<float>  exp_wts[512];

        // 1. Embed all M tokens across all `n_reqs` slots into 3-stream Wide Residual [M, 3, 3072]
        alignas(64) float emb_f32[3072];
        for (int r = 0; r < n_reqs; ++r) {
            const auto& rq = reqs[r];
            for (int lm = 0; lm < rq.count; ++lm) {
                const int m = tok_off[r] + lm;
                int32_t tid = rq.tokens[lm];
                const float* vis_ptr = rq.vis ? rq.vis->find(tid) : nullptr;
                const float* src_emb = emb_f32;
                if (vis_ptr) {
                    src_emb = vis_ptr;
                } else {
                    store.read_embedding_row(tid, sc.emb_row.data());
                    dequant_q8_row(sc.emb_row.data(), 3072, emb_f32);
                }
                float* sbase = m_streams.data() + (size_t)m * 3 * 3072;
                std::memcpy(sbase + 0 * 3072, src_emb, 3072 * sizeof(float));
                std::memcpy(sbase + 1 * 3072, src_emb, 3072 * sizeof(float));
                std::memcpy(sbase + 2 * 3072, src_emb, 3072 * sizeof(float));
            }
        }

        auto wide_read_sub = [&](int m0, int mc, const float* rw, const float* norm_w, float* dst) {
            float32x4_t w0 = vdupq_n_f32(rw[0]), w1 = vdupq_n_f32(rw[1]), w2 = vdupq_n_f32(rw[2]);
            for (int lm = 0; lm < mc; ++lm) {
                const float* s0 = m_streams.data() + ((size_t)(m0 + lm) * 3 + 0) * 3072;
                const float* s1 = s0 + 3072;
                const float* s2 = s1 + 3072;
                float* d = dst + (size_t)lm * 3072;
                for (int c = 0; c < 3072; c += 8) {
                    vst1q_f32(d + c + 0, vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(s0 + c + 0), w0), vld1q_f32(s1 + c + 0), w1), vld1q_f32(s2 + c + 0), w2));
                    vst1q_f32(d + c + 4, vfmaq_f32(vfmaq_f32(vmulq_f32(vld1q_f32(s0 + c + 4), w0), vld1q_f32(s1 + c + 4), w1), vld1q_f32(s2 + c + 4), w2));
                }
                rms_norm(d, norm_w, d, 3072, eps);
            }
        };

        auto wide_write_sub = [&](int m0, int mc, const float* ret_w, const float* wr_w, const float* upd) {
            for (int lm = 0; lm < mc; ++lm) {
                const float* u = upd + (size_t)lm * 3072;
                for (int s = 0; s < 3; ++s) {
                    float* dst = m_streams.data() + ((size_t)(m0 + lm) * 3 + s) * 3072;
                    float32x4_t vr = vdupq_n_f32(ret_w[s]);
                    float32x4_t vw = vdupq_n_f32(wr_w[s]);
                    for (int c = 0; c < 3072; c += 8) {
                        vst1q_f32(dst + c + 0, vfmaq_f32(vmulq_f32(vld1q_f32(dst + c + 0), vr), vld1q_f32(u + c + 0), vw));
                        vst1q_f32(dst + c + 4, vfmaq_f32(vmulq_f32(vld1q_f32(dst + c + 4), vr), vld1q_f32(u + c + 4), vw));
                    }
                }
            }
        };

        // Helper: finish Mixer for sub-batch [m0, m0+mc) after sc.cur is loaded (and optional async HTP0 QKV/Quad launched)
        auto finish_mixer_sub = [&](const NemoBlockWeights& b, int m0, int mc, bool npu_async_launched) {
            if (b.meta.is_gdp) {
                const int g_idx = b.meta.gdp_idx;
                bool did_npu = false;
                if (npu_async_launched) {
                    did_npu = npu.wait_async();
                } else if (use_npu && mc >= npu.npu_min_m && npu.has_weight(b.attn_q.qs)) {
                    const float* gx = sc.cur.data();
                    if (npu.is_rht128(b.attn_q.qs)) {
                        rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), mc, 3072);
                        gx = sc.cur_rht.data();
                    }
                    did_npu = npu.matmul_gdp_quad_f32(b.attn_q.qs, gx,
                                                      sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), mc);
                }
                if (!did_npu && b.gdp_q4_wqkvg.qs) {
                    const float* gx = sc.cur.data();
                    if (b.gdp_q4_wqkvg.rht128) {
                        rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), mc, 3072);
                        gx = sc.cur_rht.data();
                    }
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(gx + (size_t)lm * 3072,
                                           sc.qx_3072.data() + (size_t)lm * 3072,
                                           sc.sx_3072.data() + (size_t)lm * 96, 3072);
                    }
                    matmul_q4_soa_quad(pool, b.gdp_q4_wqkvg.qs, b.gdp_q4_wqkvg.d,
                                       sc.qx_3072.data(), sc.sx_3072.data(),
                                       sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), mc);
                    did_npu = true;
                }
                if (!did_npu) {
                    ensure_cpu_committed(b.attn_q);
                    ensure_cpu_committed(b.attn_k);
                    ensure_cpu_committed(b.attn_v);
                    ensure_cpu_committed(b.attn_gate);
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(sc.cur.data() + (size_t)lm * 3072,
                                           sc.qx_3072.data() + (size_t)lm * 3072,
                                           sc.sx_3072.data() + (size_t)lm * 96, 3072);
                    }
                    const int8_t* qx = sc.qx_3072.data();
                    const float*  sx = sc.sx_3072.data();
                    auto run_ms = [&](const Q8Mat& W, float* out, int r0, int r1) {
                        if (mc == 1) gemv_q8_soa_range(W.qs, W.d, qx, sx, out, r0, r1, 3072);
                        else         gemm_q8_soa_i8mm_range(W.qs, W.d, qx, sx, out, r0, r1, W.rows, 3072, mc);
                    };
                    pool.parallel_for(18432, [&](int r0, int r1, int) {
                        if (r0 < 3072) run_ms(b.attn_q, sc.gdp_q.data(), r0, std::min(r1, 3072));
                        if (r1 > 3072 && r0 < 12288) run_ms(b.attn_k, sc.gdp_k.data(), std::max(r0, 3072) - 3072, std::min(r1, 12288) - 3072);
                        if (r1 > 12288 && r0 < 16896) run_ms(b.attn_v, sc.gdp_v.data(), std::max(r0, 12288) - 12288, std::min(r1, 16896) - 12288);
                        if (r1 > 16896) run_ms(b.attn_gate, sc.gdp_gate.data(), std::max(r0, 16896) - 16896, r1 - 16896);
                    }, 32);
                }
                for (int lm = 0; lm < mc; ++lm) {
                    const float* cx = sc.cur.data() + (size_t)lm * 3072;
                    gemv_f32_range(b.ssm_alpha.w, cx, sc.gdp_alpha.data() + (size_t)lm * 24, 0, 24, 3072);
                    gemv_f32_range(b.ssm_beta.w,  cx, sc.gdp_beta.data()  + (size_t)lm * 72, 0, 72, 3072);
                }
                MacroSlotSlice slices[8];
                const int n_sl = compute_sub_batch_slices(tok_off, req_counts, pos0_arr, n_reqs, m0, mc, slices);
                const float* cw = b.ssm_conv1d;
                for (int si = 0; si < n_sl; ++si) {
                    const auto& sl = slices[si];
                    float* S_layer = reqs[sl.req_idx].st->gdp_s_ptr(g_idx);
                    float* C_layer = reqs[sl.req_idx].st->gdp_c_ptr(g_idx);
                    float* c0_base = C_layer + 0 * 16896;
                    float* c1_base = C_layer + 1 * 16896;
                    float* c2_base = C_layer + 2 * 16896;
                    const int lm_base = sl.lm_start;
                    const int sl_cnt  = sl.count;

                    pool.parallel_for(24, [&](int h0, int h1, int) {
                        alignas(64) float q_blk[16 * 128];
                        alignas(64) float k_blk[48 * 128];
                        alignas(64) float v_blk[48 * 64];
                        alignas(64) float o_blk[16 * 64];
                        float g_blk[16], b_blk[48];
                        for (int h = h0; h < h1; ++h) {
                            float* Sh = S_layer + (size_t)h * (64 * 128);
                            const int ch_q  = h * 128;
                            const int ch_k0 = 3072 + (0 * 24 + h) * 128;
                            const int ch_k1 = 3072 + (1 * 24 + h) * 128;
                            const int ch_k2 = 3072 + (2 * 24 + h) * 128;
                            const int ch_v0 = 12288 + (0 * 24 + h) * 64;
                            const int ch_v1 = 12288 + (1 * 24 + h) * 64;
                            const int ch_v2 = 12288 + (2 * 24 + h) * 64;
                            for (int off_c = 0; off_c < sl_cnt; off_c += 8) {
                                const int C = std::min(8, sl_cnt - off_c);
                                for (int t = 0; t < C; ++t) {
                                    const int lm = lm_base + off_c + t;
                                    const float* q_in = sc.gdp_q.data() + (size_t)lm * 3072;
                                    const float* k_in = sc.gdp_k.data() + (size_t)lm * 9216;
                                    const float* v_in = sc.gdp_v.data() + (size_t)lm * 4608;
                                    float* qh = q_blk + (size_t)t * 128;
                                    float* k0 = k_blk + (size_t)(3 * t + 0) * 128;
                                    float* k1 = k_blk + (size_t)(3 * t + 1) * 128;
                                    float* k2 = k_blk + (size_t)(3 * t + 2) * 128;
                                    float* v0 = v_blk + (size_t)(3 * t + 0) * 64;
                                    float* v1 = v_blk + (size_t)(3 * t + 1) * 64;
                                    float* v2 = v_blk + (size_t)(3 * t + 2) * 64;
                                    conv1d_silu_slice(c0_base + ch_q,  c1_base + ch_q,  c2_base + ch_q,  cw + (size_t)ch_q  * 4, q_in + ch_q,           nullptr, qh, 128);
                                    conv1d_silu_slice(c0_base + ch_k0, c1_base + ch_k0, c2_base + ch_k0, cw + (size_t)ch_k0 * 4, k_in + (ch_k0 - 3072), nullptr, k0, 128);
                                    conv1d_silu_slice(c0_base + ch_k1, c1_base + ch_k1, c2_base + ch_k1, cw + (size_t)ch_k1 * 4, k_in + (ch_k1 - 3072), nullptr, k1, 128);
                                    conv1d_silu_slice(c0_base + ch_k2, c1_base + ch_k2, c2_base + ch_k2, cw + (size_t)ch_k2 * 4, k_in + (ch_k2 - 3072), nullptr, k2, 128);
                                    conv1d_silu_slice(c0_base + ch_v0, c1_base + ch_v0, c2_base + ch_v0, cw + (size_t)ch_v0 * 4, v_in + (ch_v0 - 12288), nullptr, v0, 64);
                                    conv1d_silu_slice(c0_base + ch_v1, c1_base + ch_v1, c2_base + ch_v1, cw + (size_t)ch_v1 * 4, v_in + (ch_v1 - 12288), nullptr, v1, 64);
                                    conv1d_silu_slice(c0_base + ch_v2, c1_base + ch_v2, c2_base + ch_v2, cw + (size_t)ch_v2 * 4, v_in + (ch_v2 - 12288), nullptr, v2, 64);
                                    l2_norm_inplace(qh, 128, 1.0f, 1e-6f);
                                    l2_norm_inplace(k0, 128, 1.0f, 1e-6f);
                                    l2_norm_inplace(k1, 128, 1.0f, 1e-6f);
                                    l2_norm_inplace(k2, 128, 1.0f, 1e-6f);
                                    const float* a_raw = sc.gdp_alpha.data() + (size_t)lm * 24;
                                    const float* b_raw = sc.gdp_beta.data()  + (size_t)lm * 72;
                                    g_blk[t]         = b.ssm_a[h] * fast_softplus(a_raw[h] + b.ssm_dt_b[h]);
                                    b_blk[3 * t + 0] = fast_sigmoid(b_raw[0 * 24 + h]);
                                    b_blk[3 * t + 1] = fast_sigmoid(b_raw[1 * 24 + h]);
                                    b_blk[3 * t + 2] = fast_sigmoid(b_raw[2 * 24 + h]);
                                }
                                gdp_head_chunk_p3(Sh, q_blk, k_blk, v_blk, g_blk, b_blk, o_blk, C);
                                for (int t = 0; t < C; ++t) {
                                    const int lm = lm_base + off_c + t;
                                    const float* gh = sc.gdp_gate.data() + (size_t)lm * 1536 + h * 64;
                                    float* oh = sc.gdp_out.data() + (size_t)lm * 1536 + h * 64;
                                    const float* ob = o_blk + (size_t)t * 64;
                                    for (int i = 0; i < 64; i += 4) {
                                        float32x4_t vg = vsiluq_f32(vld1q_f32(gh + i));
                                        vst1q_f32(oh + i, vmulq_f32(vld1q_f32(ob + i), vg));
                                    }
                                    rms_norm(oh, b.ssm_norm + h * 64, oh, 64, eps);
                                }
                            }
                        }
                    }, 1);
                }

                bool did_wo = (use_npu && mc >= npu_sync_min_m && npu.has_weight(b.attn_out.qs)) &&
                              npu.matmul_f32(b.attn_out.qs, sc.gdp_out.data(), sc.mixer_out.data(), 3072, 1536, mc);
                if (!did_wo) {
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(sc.gdp_out.data() + (size_t)lm * 1536,
                                           sc.qx_1536.data() + (size_t)lm * 1536,
                                           sc.sx_1536.data() + (size_t)lm * 48, 1536);
                    }
                    matmul_q8_soa(pool, b.attn_out.qs, b.attn_out.d, sc.qx_1536.data(), sc.sx_1536.data(), sc.mixer_out.data(), 3072, 1536, mc);
                }
            } else {
                const int a_idx = b.meta.attn_idx;
                bool did_qkv = false;
                if (npu_async_launched) {
                    did_qkv = npu.wait_async();
                } else if (use_npu && mc >= npu.npu_min_m && npu.has_weight(b.attn_q.qs)) {
                    did_qkv = npu.matmul_qkv_f32(b.attn_q.qs, sc.cur.data(),
                                                 sc.mqa_q.data(), sc.mqa_k.data(), sc.mqa_v.data(), mc);
                }
                if (!did_qkv) {
                    ensure_cpu_committed(b.attn_q);
                    ensure_cpu_committed(b.attn_k);
                    ensure_cpu_committed(b.attn_v);
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(sc.cur.data() + (size_t)lm * 3072,
                                           sc.qx_3072.data() + (size_t)lm * 3072,
                                           sc.sx_3072.data() + (size_t)lm * 96, 3072);
                    }
                    const int8_t* qx = sc.qx_3072.data();
                    const float*  sx = sc.sx_3072.data();
                    auto run_ms = [&](const Q8Mat& W, float* out, int r0, int r1) {
                        if (mc == 1) gemv_q8_soa_range(W.qs, W.d, qx, sx, out, r0, r1, 3072);
                        else         gemm_q8_soa_i8mm_range(W.qs, W.d, qx, sx, out, r0, r1, W.rows, 3072, mc);
                    };
                    pool.parallel_for(4608, [&](int r0, int r1, int) {
                        if (r0 < 4096) run_ms(b.attn_q, sc.mqa_q.data(), r0, std::min(r1, 4096));
                        if (r1 > 4096 && r0 < 4352) run_ms(b.attn_k, sc.mqa_k.data(), std::max(r0, 4096) - 4096, std::min(r1, 4352) - 4096);
                        if (r1 > 4352) run_ms(b.attn_v, sc.mqa_v.data(), std::max(r0, 4352) - 4352, r1 - 4352);
                    }, 32);
                }
                MacroSlotSlice slices[8];
                const int n_sl = compute_sub_batch_slices(tok_off, req_counts, pos0_arr, n_reqs, m0, mc, slices);
                for (int si = 0; si < n_sl; ++si) {
                    const auto& sl = slices[si];
                    PagedKvLayer& kv_l = reqs[sl.req_idx].st->kv[a_idx];
                    run_sparse_mqa_batch(pool, b,
                                         sc.cur.data()     + (size_t)sl.lm_start * 3072,
                                         sc.mqa_q.data()   + (size_t)sl.lm_start * 4096,
                                         sc.mqa_k.data()   + (size_t)sl.lm_start * 256,
                                         sc.mqa_v.data()   + (size_t)sl.lm_start * 256,
                                         kv_l, sl.req_pos, sl.count,
                                         sc.mqa_out.data() + (size_t)sl.lm_start * 4096,
                                         sc, false);
                }
                bool did_wo = (use_npu && mc >= npu_sync_min_m && npu.has_weight(b.attn_out.qs)) &&
                              npu.matmul_f32(b.attn_out.qs, sc.mqa_out.data(), sc.mixer_out.data(), 3072, 4096, mc);
                if (!did_wo) {
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(sc.mqa_out.data() + (size_t)lm * 4096,
                                           sc.qx_4096.data() + (size_t)lm * 4096,
                                           sc.sx_4096.data() + (size_t)lm * 128, 4096);
                    }
                    matmul_q8_soa(pool, b.attn_out.qs, b.attn_out.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.mixer_out.data(), 3072, 4096, mc);
                }
            }
            wide_write_sub(m0, mc, b.hc_attn_retain, b.hc_attn_write, sc.mixer_out.data());
        };

        // 2. Run all 40 Trunk Blocks Layer-First with 3-Way NVMe+HTP0+CPU Overlap!
        double pm_non_moe = 0, pm_route = 0, pm_io = 0, pm_moe_cpu = 0, pm_mixer = 0, pm_shexp = 0;
        auto pm_now = []() { return std::chrono::steady_clock::now(); };
        auto pm_ms  = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
            const auto& b = blocks[bid];
            const bool has_moe = (b.meta.ffn_type == FFN_MOE);

            if (!has_moe) {
                auto t0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                // Non-MoE block (Dense MLP or FFN_NONE): run Mixer + optional Dense MLP in SUB_M=64 sub-batches
                for (int m0 = 0; m0 < M; m0 += SUB_M) {
                    const int mc = std::min(SUB_M, M - m0);
                    wide_read_sub(m0, mc, b.hc_attn_read, b.attn_norm, sc.cur.data());
                    finish_mixer_sub(b, m0, mc, false);
                }
                if (b.meta.ffn_type == FFN_DENSE) {
                    for (int m0 = 0; m0 < M; m0 += SUB_M) {
                        const int mc = std::min(SUB_M, M - m0);
                        wide_read_sub(m0, mc, b.hc_ffn_read, b.ffn_norm, sc.cur.data());
                        if (b.ffn_up_q4.qs && b.ffn_down_q4.qs) {
                            pool.parallel_for(mc, [&](int m0i, int m1i, int) {
                                for (int lm = m0i; lm < m1i; ++lm) {
                                    rht128_quantize_f32_to_q8(sc.cur.data() + (size_t)lm * 3072,
                                                              sc.qx_3072.data() + (size_t)lm * 3072,
                                                              sc.sx_3072.data() + (size_t)lm * 96, 3072);
                                }
                            }, 1);
                            matmul_q4_soa(pool, b.ffn_up_q4.qs, b.ffn_up_q4.d,
                                          sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 12288, 3072, mc);
                            pool.parallel_for(mc, [&](int m0i, int m1i, int) {
                                for (int lm = m0i; lm < m1i; ++lm) {
                                    clamp_relu_sqr_rht128_to_q8(sc.ffn_h.data() + (size_t)lm * 12288,
                                                                sc.qx_12288.data() + (size_t)lm * 12288,
                                                                sc.sx_12288.data() + (size_t)lm * 384, 12288);
                                }
                            }, 1);
                            matmul_q4_soa(pool, b.ffn_down_q4.qs, b.ffn_down_q4.d,
                                          sc.qx_12288.data(), sc.sx_12288.data(), sc.ffn_out.data(), 3072, 12288, mc);
                        } else {
                        bool did_up = (use_npu && mc >= npu_sync_min_m && npu.has_weight(b.ffn_up.qs)) &&
                                      npu.matmul_f32(b.ffn_up.qs, sc.cur.data(), sc.ffn_h.data(), 12288, 3072, mc);
                        if (!did_up) {
                            for (int lm = 0; lm < mc; ++lm) {
                                quantize_f32_to_q8(sc.cur.data() + (size_t)lm * 3072,
                                                   sc.qx_3072.data() + (size_t)lm * 3072,
                                                   sc.sx_3072.data() + (size_t)lm * 96, 3072);
                            }
                            matmul_q8_soa(pool, b.ffn_up.qs, b.ffn_up.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 12288, 3072, mc);
                        }
                        for (int lm = 0; lm < mc; ++lm) {
                            float* hp = sc.ffn_h.data() + (size_t)lm * 12288;
                            for (int i = 0; i < 12288; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                        }
                        bool did_dn = (use_npu && mc >= npu_sync_min_m && npu.has_weight(b.ffn_down.qs)) &&
                                      npu.matmul_f32(b.ffn_down.qs, sc.ffn_h.data(), sc.ffn_out.data(), 3072, 12288, mc);
                        if (!did_dn) {
                            if (b.ffn_down_col.qs) {
                                matmul_q8_col_sparse(pool, b.ffn_down_col.qs, b.ffn_down_col.d, sc.ffn_h.data(), sc.ffn_out.data(), 3072, 12288, mc);
                            } else {
                                for (int lm = 0; lm < mc; ++lm) {
                                    quantize_f32_to_q8(sc.ffn_h.data() + (size_t)lm * 12288,
                                                       sc.qx_12288.data() + (size_t)lm * 12288,
                                                       sc.sx_12288.data() + (size_t)lm * 384, 12288);
                                }
                                matmul_q8_soa(pool, b.ffn_down.qs, b.ffn_down.d, sc.qx_12288.data(), sc.sx_12288.data(), sc.ffn_out.data(), 3072, 12288, mc);
                            }
                        }
                        }
                        wide_write_sub(m0, mc, b.hc_ffn_retain, b.hc_ffn_write, sc.ffn_out.data());
                    }
                }
                if (prof.enabled) pm_non_moe += pm_ms(t0, pm_now());
            } else {
                // Shortcut-MoE block:
                // Phase 1: Pre-Mixer Routing + Latent Down for ALL M tokens (reads PRE-MIXER m_streams!)
                auto tr0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                for (int e = 0; e < 512; ++e) { exp_toks[e].clear(); exp_wts[e].clear(); }
                for (int m0 = 0; m0 < M; m0 += SUB_M) {
                    const int mc = std::min(SUB_M, M - m0);
                    wide_read_sub(m0, mc, b.hc_moe_read, b.ffn_pre_exp_norm, sc.shortcut.data());
                    pool.parallel_for(512, [&](int r0, int r1, int) {
                        gemm_bf16_range(b.ffn_gate_inp.w, sc.shortcut.data(), sc.router_logits.data(), r0, r1, 512, 3072, mc);
                    }, 16);
                    for (int lm = 0; lm < mc; ++lm) {
                        const float* rl = sc.router_logits.data() + (size_t)lm * 512;
                        const float* rb = b.ffn_exp_probs_b;
                        float probs[512];
                        struct EScore { float sel; int32_t id; };
                        EScore es[512];
                        for (int e = 0; e < 512; ++e) {
                            float p = fast_sigmoid(rl[e]);
                            probs[e] = p;
                            es[e] = { p + rb[e], e };
                        }
                        std::nth_element(es, es + 10, es + 512,
                                         [](const EScore& x, const EScore& y) { return x.sel > y.sel; });
                        float sum = 0.0f;
                        for (int k = 0; k < 10; ++k) sum += probs[es[k].id];
                        float inv = hdr.cfg.routed_scale / std::max(sum, 6.103515625e-5f);
                        for (int k = 0; k < 10; ++k) {
                            int32_t eid = es[k].id;
                            exp_toks[eid].push_back(m0 + lm);
                            exp_wts[eid].push_back(probs[eid] * inv);
                        }
                    }
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(sc.shortcut.data() + (size_t)lm * 3072,
                                           sc.qx_3072.data() + (size_t)lm * 3072,
                                           sc.sx_3072.data() + (size_t)lm * 96, 3072);
                    }
                    matmul_q8_soa(pool, b.ffn_latent_down.qs, b.ffn_latent_down.d,
                                  sc.qx_3072.data(), sc.sx_3072.data(), sc.latent_in.data(), 768, 3072, mc);
                    for (int lm = 0; lm < mc; ++lm) {
                        quantize_f32_to_q8(sc.latent_in.data() + (size_t)lm * 768,
                                           m_qx768.data() + (size_t)(m0 + lm) * 768,
                                           m_sx768.data() + (size_t)(m0 + lm) * 24, 768);
                    }
                }
                if (prof.enabled) pm_route += pm_ms(tr0, pm_now());

                // Phase 2: 3-Way Heterogeneous Overlap (NVMe IORING Wave w+1 || HTP0 Mixer Sub-batch s || CPU MoE Wave w)!
                int32_t act_eids[512];
                int n_act = 0;
                for (int e = 0; e < 512; ++e) {
                    if (!exp_toks[e].empty()) act_eids[n_act++] = e;
                }

                const size_t acc_floats = (size_t)M * 768;
                uint8_t used_tl[Scratch::MAX_TL]{};
                const int n_sub = (M + SUB_M - 1) / SUB_M;
                std::vector<uint8_t> sh_done_sub((size_t)n_sub, 0);
                int next_sub = 0;

                ExpertStore::MacroWave waves[2]{};
                int cur_pp = 0;
                int n_waves = (n_act + ExpertStore::MACRO_BATCH - 1) / ExpertStore::MACRO_BATCH;
                if (n_waves > 0) {
                    int cnt0 = std::min(ExpertStore::MACRO_BATCH, n_act);
                    store.begin_macro_wave((uint32_t)b.meta.moe_idx, act_eids, cnt0, waves[0], 0, true);
                }

                struct MoeTile { int16_t wi; int16_t off; int16_t cur_nt; };
                std::vector<MoeTile> wave_tiles;
                wave_tiles.reserve(512);

                for (int w = 0; w < n_waves; ++w) {
                    const int e_off = w * ExpertStore::MACRO_BATCH;
                    const int cnt   = std::min(ExpertStore::MACRO_BATCH, n_act - e_off);
                    // Overlap NVMe DMA of Wave w+1 into pingpong ^ 1 while CPU+HTP0 run Wave w!
                    if (w + 1 < n_waves) {
                        int n_off = (w + 1) * ExpertStore::MACRO_BATCH;
                        int n_cnt = std::min(ExpertStore::MACRO_BATCH, n_act - n_off);
                        store.begin_macro_wave((uint32_t)b.meta.moe_idx, act_eids + n_off, n_cnt, waves[cur_pp ^ 1], cur_pp ^ 1, true);
                    }

                    // Overlap HTP0 Mixer QKV/Quad for sub-batch `next_sub` CONCURRENTLY with first half of Wave w!
                    bool launched_mixer_npu = false;
                    int mix_m0 = 0, mix_mc = 0;
                    bool do_mixer_this_wave = (next_sub < n_sub);
                    if (do_mixer_this_wave) {
                        mix_m0 = next_sub * SUB_M;
                        mix_mc = std::min(SUB_M, M - mix_m0);
                        wide_read_sub(mix_m0, mix_mc, b.hc_attn_read, b.attn_norm, sc.cur.data());
                        if (use_npu && mix_mc >= npu.npu_min_m && npu.has_weight(b.attn_q.qs)) {
                            if (b.meta.is_gdp) {
                                const float* gx = sc.cur.data();
                                if (npu.is_rht128(b.attn_q.qs)) {
                                    rht128_rows_f32(sc.cur.data(), sc.cur_rht.data(), mix_mc, 3072);
                                    gx = sc.cur_rht.data();
                                }
                                npu.start_async_gdp_quad(b.attn_q.qs, gx,
                                                         sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), mix_mc);
                            } else {
                                npu.start_async_qkv(b.attn_q.qs, sc.cur.data(),
                                                    sc.mqa_q.data(), sc.mqa_k.data(), sc.mqa_v.data(), mix_mc);
                            }
                            launched_mixer_npu = true;
                        }
                    }

                    auto tio0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                    store.finish_macro_wave(waves[cur_pp]);
                    if (prof.enabled) pm_io += pm_ms(tio0, pm_now());

                    // Build fine-grained <=4-token work-stealing tiles across all <=32 experts in Wave w!
                    // 4-Way Overlap: Partition up to ~40% of cold macro_buf_ tiles to Adreno X2-90 DP4A
                    // (runs w1 + Clamped ReLU^2 concurrently with Oryon CPU + HTP0 + NVMe IORING!),
                    // while Oryon CPU runs the remaining ~60% of tiles and sweeps Adreno's 13% sparse w2!
                    wave_tiles.clear();
                    std::vector<MoeTile> gpu_tiles;
                    std::vector<AdrenoGpu::W1Job> gpu_w1_jobs;
                    std::vector<uint32_t> gpu_tile_hoff;
                    const uint8_t* mb_base = store.macro_buf_ptr(cur_pp);
                    const size_t   mb_sz   = store.macro_buf_bytes();
                    const bool can_gpu_macro = use_gpu && is_v2_col_w2 && !is_v3_compact && gpu.macro_w1_pct > 0 &&
                                               mb_base != nullptr && M <= 1024 &&
                                               gpu.register_macro_buf(cur_pp, (uint8_t*)mb_base, mb_sz);

                    int total_wave_tiles = 0;
                    for (int i = 0; i < cnt; ++i) total_wave_tiles += ((int)exp_toks[act_eids[e_off + i]].size() + 3) / 4;
                    const int max_gpu_tiles = can_gpu_macro ? (total_wave_tiles * gpu.macro_w1_pct) / 100 : 0;
                    const size_t max_h_toks = can_gpu_macro ? gpu.max_macro_h_slots() : 0;
                    size_t cur_h_toks = 0;

                    for (int i = 0; i < cnt; ++i) {
                        const int eid = act_eids[e_off + i];
                        const int nt  = (int)exp_toks[eid].size();
                        const uint8_t* ptr = waves[cur_pp].ptrs[i];
                        const bool in_macro_buf = can_gpu_macro && ptr >= mb_base && (size_t)(ptr - mb_base) + store.blob_bytes() <= mb_sz;
                        const uint32_t blob_uv4 = in_macro_buf ? (uint32_t)(((size_t)(ptr - mb_base)) >> 4) : 0u;
                        for (int off = 0; off < nt; off += 4) {
                            const int cur_nt = std::min(4, nt - off);
                            MoeTile tl{ (int16_t)i, (int16_t)off, (int16_t)cur_nt };
                            if (in_macro_buf && (int)gpu_tiles.size() < max_gpu_tiles &&
                                cur_h_toks + (size_t)cur_nt <= max_h_toks && gpu_w1_jobs.size() + 16 <= 8192) {
                                const uint32_t hoff = (uint32_t)(cur_h_toks * 4096ULL);
                                const auto& tvec = exp_toks[eid];
                                uint32_t t0 = (uint32_t)tvec[off + 0];
                                uint32_t t1 = (cur_nt > 1) ? (uint32_t)tvec[off + 1] : t0;
                                uint32_t t2 = (cur_nt > 2) ? (uint32_t)tvec[off + 2] : t0;
                                uint32_t t3 = (cur_nt > 3) ? (uint32_t)tvec[off + 3] : t0;
                                for (uint32_t hb = 0; hb < 16u; ++hb) {
                                    gpu_w1_jobs.push_back({ blob_uv4, (uint32_t)cur_nt, t0, t1, t2, t3, hoff, hb });
                                }
                                gpu_tiles.push_back(tl);
                                gpu_tile_hoff.push_back(hoff);
                                cur_h_toks += (size_t)cur_nt;
                            } else {
                                wave_tiles.push_back(tl);
                            }
                        }
                    }
                    bool gpu_macro_inflight = false;
                    if (!gpu_w1_jobs.empty()) {
                        gpu_macro_inflight = gpu.start_async_macro_w1(cur_pp, m_qx768.data(), m_sx768.data(), M,
                                                                      gpu_w1_jobs.data(), (uint32_t)gpu_w1_jobs.size());
                        if (!gpu_macro_inflight) {
                            for (const auto& tl : gpu_tiles) wave_tiles.push_back(tl);
                            gpu_tiles.clear();
                        }
                    }
                    const int n_tiles = (int)wave_tiles.size();

                    auto run_tile_slice = [&](int t_begin, int t_end) {
                        if (t_end <= t_begin) return;
                        std::atomic<int> cursor{t_begin};
                        struct MacroTileCtx {
                            const NemoModel* self;
                            const ExpertStore::MacroWave* wave;
                            const int32_t* act_eids;
                            const MoeTile* tiles;
                            const std::vector<int>* exp_toks;
                            const std::vector<float>* exp_wts;
                            const int8_t* m_qx768;
                            const float*  m_sx768;
                            float* m_tl_acc;
                            Scratch* sc;
                            uint8_t* used_tl;
                            std::atomic<int>* cursor;
                            int t_end;
                            size_t acc_floats;
                            bool col_w2;
                            bool v3_compact;
                        } tctx{ this, &waves[cur_pp], act_eids + e_off, wave_tiles.data(), exp_toks, exp_wts,
                                m_qx768.data(), m_sx768.data(), m_tl_acc.data(), &sc, used_tl,
                                &cursor, t_end, acc_floats, is_v2_col_w2, is_v3_compact };

                        int active_nt = std::min(n_threads, t_end - t_begin);
                        pool.run([](void* raw, int tid, int) {
                            auto* c = (MacroTileCtx*)raw;
                            if (tid >= Scratch::MAX_TL) return;
                            float*  my_acc = c->m_tl_acc + (size_t)tid * c->acc_floats;
                            float*  my_h   = c->sc->tl_exp_h.data()  + (size_t)tid * (8 * 4096);
                            int8_t* my_qx  = c->sc->tl_exp_qx.data() + (size_t)tid * (8 * 4096);
                            float*  my_sx  = c->sc->tl_exp_sx.data() + (size_t)tid * (8 * 128);
                            alignas(64) float loc_acc[4 * 768]; // 12 KB -> 100% L1D hot!

                            while (true) {
                                int idx = c->cursor->fetch_add(1, std::memory_order_relaxed);
                                if (idx >= c->t_end) break;
                                if (!c->used_tl[tid]) {
                                    std::memset(my_acc, 0, c->acc_floats * sizeof(float));
                                    c->used_tl[tid] = 1;
                                }
                                const MoeTile tl = c->tiles[idx];
                                const int eid = c->act_eids[tl.wi];
                                const uint8_t* blob  = c->wave->ptrs[tl.wi];
                                const auto& toks  = c->exp_toks[eid];
                                const auto& wts_v = c->exp_wts[eid];
                                const int cur_nt  = tl.cur_nt;
                                if (c->v3_compact) {
                                    const auto* bh = (const Nch3BlobHeader*)blob;
                                    const int n_pad = (int)bh->n_pad;
                                    if (n_pad <= 0) continue;
                                    const uint8_t*  w1_qs  = blob + bh->w1_qs_off;
                                    const uint32_t* w1_tab = (const uint32_t*)(blob + bh->w1_sc_tab_off);
                                    const uint8_t*  w1_dat = blob + bh->w1_sc_dat_off;
                                    const uint8_t*  w2_qs  = blob + bh->w2_qs_off;
                                    const uint32_t* w2_tab = (const uint32_t*)(blob + bh->w2_sc_tab_off);
                                    const uint8_t*  w2_dat = blob + bh->w2_sc_dat_off;
                                    const int8_t* qx_in[4];  const float* sx_in[4];  float* h_ptrs[4];
                                    float* acc_ptrs[4];      float wts[4];           int tok_m[4];
                                    std::memset(loc_acc, 0, (size_t)cur_nt * 768 * sizeof(float));
                                    for (int k = 0; k < cur_nt; ++k) {
                                        int m = toks[tl.off + k];
                                        tok_m[k]    = m;
                                        qx_in[k]    = c->m_qx768 + (size_t)m * 768;
                                        sx_in[k]    = c->m_sx768 + (size_t)m * 24;
                                        h_ptrs[k]   = my_h + (size_t)k * n_pad;
                                        acc_ptrs[k] = loc_acc + (size_t)k * 768;
                                        wts[k]      = wts_v[tl.off + k];
                                    }
                                    nch3_gemm_w1_batched_range(w1_qs, w1_tab, w1_dat, qx_in, sx_in, h_ptrs, cur_nt, 0, n_pad);
                                    nch3_gemm_w2_col_sparse_batched(w2_qs, w2_tab, w2_dat, h_ptrs, acc_ptrs, wts, cur_nt, n_pad);
                                    for (int k = 0; k < cur_nt; ++k) {
                                        float* dst = my_acc + (size_t)tok_m[k] * 768;
                                        const float* src = loc_acc + (size_t)k * 768;
                                        for (int j = 0; j < 768; j += 8) {
                                            vst1q_f32(dst + j + 0, vaddq_f32(vld1q_f32(dst + j + 0), vld1q_f32(src + j + 0)));
                                            vst1q_f32(dst + j + 4, vaddq_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4)));
                                        }
                                    }
                                    continue;
                                }
                                const uint8_t* w1_qs = blob + c->self->exp_layout.w1_qs_off;
                                const uint8_t* w1_sc = blob + c->self->exp_layout.w1_sc_off;
                                const uint8_t* w2_qs = blob + c->self->exp_layout.w2_qs_off;
                                const uint8_t* w2_sc = blob + c->self->exp_layout.w2_sc_off;

                                const int8_t* qx_in[4];  const float* sx_in[4];  float* h_ptrs[4];
                                const int8_t* qx_h[4];   const float* sx_h[4];   float* acc_ptrs[4];
                                float wts[4];
                                int   tok_m[4];
                                std::memset(loc_acc, 0, (size_t)cur_nt * 768 * sizeof(float));
                                for (int k = 0; k < cur_nt; ++k) {
                                    int m = toks[tl.off + k];
                                    tok_m[k]    = m;
                                    qx_in[k]    = c->m_qx768 + (size_t)m * 768;
                                    sx_in[k]    = c->m_sx768 + (size_t)m * 24;
                                    h_ptrs[k]   = my_h  + (size_t)k * 4096;
                                    qx_h[k]     = my_qx + (size_t)k * 4096;
                                    sx_h[k]     = my_sx + (size_t)k * 128;
                                    acc_ptrs[k] = loc_acc + (size_t)k * 768;
                                    wts[k]      = wts_v[tl.off + k];
                                }
                                gemm_mxfp4_soa_batched_range(w1_qs, w1_sc, qx_in, sx_in, h_ptrs, nullptr,
                                                             cur_nt, 0, 4096, 768, true);
                                if (c->col_w2) {
                                    gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, h_ptrs, acc_ptrs, wts, cur_nt, 4096, 768);
                                } else {
                                    for (int k = 0; k < cur_nt; ++k) quantize_f32_to_q8(h_ptrs[k], (int8_t*)qx_h[k], (float*)sx_h[k], 4096);
                                    gemm_mxfp4_soa_batched_range(w2_qs, w2_sc, qx_h, sx_h, acc_ptrs, wts,
                                                                 cur_nt, 0, 768, 4096, false);
                                }
                                for (int k = 0; k < cur_nt; ++k) {
                                    float* dst = my_acc + (size_t)tok_m[k] * 768;
                                    const float* src = loc_acc + (size_t)k * 768;
                                    for (int j = 0; j < 768; j += 8) {
                                        vst1q_f32(dst + j + 0, vaddq_f32(vld1q_f32(dst + j + 0), vld1q_f32(src + j + 0)));
                                        vst1q_f32(dst + j + 4, vaddq_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4)));
                                    }
                                }
                            }
                        }, &tctx, active_nt);
                    };

                    // Split Wave w tiles in two halves so HTP0 runs BOTH Mixer s (half 1) AND SharedExp s (half 2)
                    // 100% OVERLAPPED with 14-core CPU Routed MoE!
                    const bool can_overlap_sh = do_mixer_this_wave && use_npu && mix_mc >= npu_sync_min_m &&
                                                npu.has_weight(b.ffn_up_shexp.qs) && npu.has_weight(b.ffn_down_shexp.qs) &&
                                                n_tiles >= 4;
                    const int split_t = can_overlap_sh ? (n_tiles / 2) : n_tiles;

                    auto tmc0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                    run_tile_slice(0, split_t);
                    if (prof.enabled) pm_moe_cpu += pm_ms(tmc0, pm_now());

                    // Finish Mixer sub-batch (HTP0 QKV/Quad already completed during first half of MoE wave!)
                    bool launched_sh_npu = false;
                    int  sh_sub_idx = -1;
                    if (do_mixer_this_wave) {
                        auto tmx0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                        finish_mixer_sub(b, mix_m0, mix_mc, launched_mixer_npu);
                        if (prof.enabled) pm_mixer += pm_ms(tmx0, pm_now());
                        if (can_overlap_sh) {
                            wide_read_sub(mix_m0, mix_mc, b.hc_ffn_read, b.ffn_norm, sc.cur.data());
                            npu.start_async_shared_expert(b.ffn_up_shexp.qs, b.ffn_down_shexp.qs,
                                                          sc.cur.data(), sc.ffn_h.data(),
                                                          m_sh_out.data() + (size_t)mix_m0 * 3072, mix_mc);
                            launched_sh_npu = true;
                            sh_sub_idx = next_sub;
                        }
                        ++next_sub;
                    }

                    if (split_t < n_tiles) {
                        auto tmc1 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                        run_tile_slice(split_t, n_tiles);
                        if (prof.enabled) pm_moe_cpu += pm_ms(tmc1, pm_now());
                    }

                    if (launched_sh_npu) {
                        auto tshw0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                        if (npu.wait_async()) sh_done_sub[(size_t)sh_sub_idx] = 1;
                        if (prof.enabled) pm_shexp += pm_ms(tshw0, pm_now());
                    }

                    // Collect Adreno DP4A w1 results and sweep ONLY the ~13% sparse w2 columns on CPU!
                    if (gpu_macro_inflight) {
                        auto tmc2 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                        const float* h_gpu_base = gpu.wait_macro_w1();
                        if (h_gpu_base && !gpu_tiles.empty()) {
                            std::atomic<int> gcur{0};
                            struct GpuW2Ctx {
                                const NemoModel* self;
                                const ExpertStore::MacroWave* wave;
                                const int32_t* act_eids;
                                const MoeTile* gtiles;
                                const uint32_t* hoffs;
                                const float* h_base;
                                const std::vector<int>* exp_toks;
                                const std::vector<float>* exp_wts;
                                float* m_tl_acc;
                                uint8_t* used_tl;
                                std::atomic<int>* cursor;
                                int n_gtiles;
                                size_t acc_floats;
                            } gctx{ this, &waves[cur_pp], act_eids + e_off, gpu_tiles.data(), gpu_tile_hoff.data(),
                                    h_gpu_base, exp_toks, exp_wts, m_tl_acc.data(), used_tl,
                                    &gcur, (int)gpu_tiles.size(), acc_floats };
                            int gnt = std::min(n_threads, (int)gpu_tiles.size());
                            pool.run([](void* raw, int tid, int) {
                                auto* c = (GpuW2Ctx*)raw;
                                if (tid >= Scratch::MAX_TL) return;
                                float* my_acc = c->m_tl_acc + (size_t)tid * c->acc_floats;
                                alignas(64) float loc_acc[4 * 768];
                                while (true) {
                                    int idx = c->cursor->fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= c->n_gtiles) break;
                                    if (!c->used_tl[tid]) {
                                        std::memset(my_acc, 0, c->acc_floats * sizeof(float));
                                        c->used_tl[tid] = 1;
                                    }
                                    const MoeTile tl = c->gtiles[idx];
                                    const int eid = c->act_eids[tl.wi];
                                    const uint8_t* blob  = c->wave->ptrs[tl.wi];
                                    const uint8_t* w2_qs = blob + c->self->exp_layout.w2_qs_off;
                                    const uint8_t* w2_sc = blob + c->self->exp_layout.w2_sc_off;
                                    const auto& toks  = c->exp_toks[eid];
                                    const auto& wts_v = c->exp_wts[eid];
                                    const int cur_nt  = tl.cur_nt;
                                    float* h_ptrs[4]; float* acc_ptrs[4]; float wts[4]; int tok_m[4];
                                    std::memset(loc_acc, 0, (size_t)cur_nt * 768 * sizeof(float));
                                    for (int k = 0; k < cur_nt; ++k) {
                                        tok_m[k]    = toks[tl.off + k];
                                        h_ptrs[k]   = (float*)(c->h_base + c->hoffs[idx] + (size_t)k * 4096);
                                        acc_ptrs[k] = loc_acc + (size_t)k * 768;
                                        wts[k]      = wts_v[tl.off + k];
                                    }
                                    gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, h_ptrs, acc_ptrs, wts, cur_nt, 4096, 768);
                                    for (int k = 0; k < cur_nt; ++k) {
                                        float* dst = my_acc + (size_t)tok_m[k] * 768;
                                        const float* src = loc_acc + (size_t)k * 768;
                                        for (int j = 0; j < 768; j += 8) {
                                            vst1q_f32(dst + j + 0, vaddq_f32(vld1q_f32(dst + j + 0), vld1q_f32(src + j + 0)));
                                            vst1q_f32(dst + j + 4, vaddq_f32(vld1q_f32(dst + j + 4), vld1q_f32(src + j + 4)));
                                        }
                                    }
                                }
                            }, &gctx, gnt);
                        }
                        if (prof.enabled) pm_moe_cpu += pm_ms(tmc2, pm_now());
                    }

                    store.release_macro_wave(waves[cur_pp]);
                    cur_pp ^= 1;
                }

                // Finish any remaining Mixer sub-batches if n_sub > n_waves
                while (next_sub < n_sub) {
                    auto tmx0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                    const int m0 = next_sub * SUB_M;
                    const int mc = std::min(SUB_M, M - m0);
                    wide_read_sub(m0, mc, b.hc_attn_read, b.attn_norm, sc.cur.data());
                    finish_mixer_sub(b, m0, mc, false);
                    if (prof.enabled) pm_mixer += pm_ms(tmx0, pm_now());
                    ++next_sub;
                }

                auto tsh0 = prof.enabled ? pm_now() : std::chrono::steady_clock::time_point{};
                // Parallel 14-core reduction of thread-local routed accumulators -> m_lat_acc!
                int active_tids[Scratch::MAX_TL];
                int n_used_t = 0;
                for (int t = 0; t < n_threads; ++t) {
                    if (used_tl[t]) active_tids[n_used_t++] = t;
                }
                if (n_used_t == 0) {
                    std::memset(m_lat_acc.data(), 0, acc_floats * sizeof(float));
                } else {
                    pool.parallel_for(M, [&](int m0, int m1, int) {
                        const size_t off = (size_t)m0 * 768;
                        const size_t len = (size_t)(m1 - m0) * 768;
                        float* dst_p = m_lat_acc.data() + off;
                        const float* s0 = m_tl_acc.data() + (size_t)active_tids[0] * acc_floats + off;
                        std::memcpy(dst_p, s0, len * sizeof(float));
                        for (int k = 1; k < n_used_t; ++k) {
                            const float* sk = m_tl_acc.data() + (size_t)active_tids[k] * acc_floats + off;
                            for (size_t i = 0; i < len; i += 8) {
                                vst1q_f32(dst_p + i + 0, vaddq_f32(vld1q_f32(dst_p + i + 0), vld1q_f32(sk + i + 0)));
                                vst1q_f32(dst_p + i + 4, vaddq_f32(vld1q_f32(dst_p + i + 4), vld1q_f32(sk + i + 4)));
                            }
                        }
                    }, 8);
                }

                // Phase 3: rms_norm + latent_up + (any un-overlapped Shared Expert) + Wide-Residual Writeback
                for (int s = 0; s < n_sub; ++s) {
                    const int m0 = s * SUB_M;
                    const int mc = std::min(SUB_M, M - m0);
                    const float* sh_ptr = sh_done_sub[(size_t)s] ? (m_sh_out.data() + (size_t)m0 * 3072) : sc.sh_out.data();

                    if (sh_done_sub[(size_t)s]) {
                        // Shared Expert ALREADY computed on HTP0 behind MoE Wave w! Just run rms_norm + latent_up!
                        for (int lm = 0; lm < mc; ++lm) {
                            rms_norm(m_lat_acc.data() + (size_t)(m0 + lm) * 768, b.ffn_routed_norm,
                                     sc.latent_norm.data() + (size_t)lm * 768, 768, eps);
                            quantize_f32_to_q8(sc.latent_norm.data() + (size_t)lm * 768,
                                               sc.qx_768.data() + (size_t)lm * 768,
                                               sc.sx_768.data() + (size_t)lm * 24, 768);
                        }
                        matmul_q8_soa(pool, b.ffn_latent_up.qs, b.ffn_latent_up.d,
                                      sc.qx_768.data(), sc.sx_768.data(), sc.routed_out.data(), 3072, 768, mc);
                    } else {
                        wide_read_sub(m0, mc, b.hc_ffn_read, b.ffn_norm, sc.cur.data());
                        bool did_sh_npu = false;
                        if (use_npu && (b.shexp_npu_only || mc >= npu_sync_min_m) && npu.has_weight(b.ffn_up_shexp.qs) && npu.has_weight(b.ffn_down_shexp.qs)) {
                            npu.start_async_shared_expert(b.ffn_up_shexp.qs, b.ffn_down_shexp.qs,
                                                          sc.cur.data(), sc.ffn_h.data(), sc.sh_out.data(), mc);
                            for (int lm = 0; lm < mc; ++lm) {
                                rms_norm(m_lat_acc.data() + (size_t)(m0 + lm) * 768, b.ffn_routed_norm,
                                         sc.latent_norm.data() + (size_t)lm * 768, 768, eps);
                                quantize_f32_to_q8(sc.latent_norm.data() + (size_t)lm * 768,
                                                   sc.qx_768.data() + (size_t)lm * 768,
                                                   sc.sx_768.data() + (size_t)lm * 24, 768);
                            }
                            matmul_q8_soa(pool, b.ffn_latent_up.qs, b.ffn_latent_up.d,
                                          sc.qx_768.data(), sc.sx_768.data(), sc.routed_out.data(), 3072, 768, mc);
                            did_sh_npu = npu.wait_async();
                        } else {
                            for (int lm = 0; lm < mc; ++lm) {
                                rms_norm(m_lat_acc.data() + (size_t)(m0 + lm) * 768, b.ffn_routed_norm,
                                         sc.latent_norm.data() + (size_t)lm * 768, 768, eps);
                                quantize_f32_to_q8(sc.latent_norm.data() + (size_t)lm * 768,
                                                   sc.qx_768.data() + (size_t)lm * 768,
                                                   sc.sx_768.data() + (size_t)lm * 24, 768);
                            }
                            matmul_q8_soa(pool, b.ffn_latent_up.qs, b.ffn_latent_up.d,
                                          sc.qx_768.data(), sc.sx_768.data(), sc.routed_out.data(), 3072, 768, mc);
                        }
                        if (!did_sh_npu) {
                            if (b.ffn_up_shexp_q4.qs && b.ffn_down_shexp_q4.qs) {
                                pool.parallel_for(mc, [&](int m0i, int m1i, int) {
                                    for (int lm = m0i; lm < m1i; ++lm) {
                                        rht128_rows_f32(sc.cur.data() + (size_t)lm * 3072, sc.cur_rht.data() + (size_t)lm * 3072, 1, 3072);
                                        quantize_f32_to_q8(sc.cur_rht.data() + (size_t)lm * 3072,
                                                           sc.qx_3072.data() + (size_t)lm * 3072,
                                                           sc.sx_3072.data() + (size_t)lm * 96, 3072);
                                    }
                                }, 1);
                                matmul_q4_soa(pool, b.ffn_up_shexp_q4.qs, b.ffn_up_shexp_q4.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 4096, 3072, mc);
                                pool.parallel_for(mc, [&](int m0i, int m1i, int) {
                                    for (int lm = m0i; lm < m1i; ++lm) {
                                        float* hp = sc.ffn_h.data() + (size_t)lm * 4096;
                                        for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                                        rht128_rows_f32(hp, hp, 1, 4096);
                                        quantize_f32_to_q8(hp, sc.qx_4096.data() + (size_t)lm * 4096, sc.sx_4096.data() + (size_t)lm * 128, 4096);
                                    }
                                }, 1);
                                matmul_q4_soa(pool, b.ffn_down_shexp_q4.qs, b.ffn_down_shexp_q4.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.sh_out.data(), 3072, 4096, mc);
                            } else {
                            ensure_cpu_committed(b.ffn_up_shexp);
                            ensure_cpu_committed(b.ffn_down_shexp);
                            for (int lm = 0; lm < mc; ++lm) {
                                quantize_f32_to_q8(sc.cur.data() + (size_t)lm * 3072,
                                                   sc.qx_3072.data() + (size_t)lm * 3072,
                                                   sc.sx_3072.data() + (size_t)lm * 96, 3072);
                            }
                            matmul_q8_soa(pool, b.ffn_up_shexp.qs, b.ffn_up_shexp.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 4096, 3072, mc);
                            if (b.ffn_down_shexp_col.qs) {
                                for (int lm = 0; lm < mc; ++lm) {
                                    float* hp = sc.ffn_h.data() + (size_t)lm * 4096;
                                    for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                                }
                                matmul_q8_col_sparse(pool, b.ffn_down_shexp_col.qs, b.ffn_down_shexp_col.d, sc.ffn_h.data(), sc.sh_out.data(), 3072, 4096, mc);
                            } else {
                                for (int lm = 0; lm < mc; ++lm) {
                                    clamp_relu_sqr_to_q8(sc.ffn_h.data() + (size_t)lm * 4096,
                                                         sc.qx_4096.data() + (size_t)lm * 4096,
                                                         sc.sx_4096.data() + (size_t)lm * 128, 4096);
                                }
                                matmul_q8_soa(pool, b.ffn_down_shexp.qs, b.ffn_down_shexp.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.sh_out.data(), 3072, 4096, mc);
                            }
                            }
                        }
                    }

                    const int total = mc * 3072;
                    for (int i = 0; i < total; i += 8) {
                        vst1q_f32(sc.ffn_out.data() + i + 0, vaddq_f32(vld1q_f32(sh_ptr + i + 0), vld1q_f32(sc.routed_out.data() + i + 0)));
                        vst1q_f32(sc.ffn_out.data() + i + 4, vaddq_f32(vld1q_f32(sh_ptr + i + 4), vld1q_f32(sc.routed_out.data() + i + 4)));
                    }
                    wide_write_sub(m0, mc, b.hc_ffn_retain, b.hc_ffn_write, sc.ffn_out.data());
                }
                if (prof.enabled) pm_shexp += pm_ms(tsh0, pm_now());
            }

            if (on_block_progress) on_block_progress((int)bid + 1, (int)hdr.cfg.n_blocks);
        }
        if (prof.enabled) {
            printf("[macro-prof] M=%d | non_moe=%.1f route=%.1f io_wait=%.1f moe_cpu=%.1f mixer=%.1f reduce+shexp=%.1f ms\n",
                   M, pm_non_moe, pm_route, pm_io, pm_moe_cpu, pm_mixer, pm_shexp);
        }

        // 3. Final Wide Residual Readout + Output RMSNorm + Batched LM Head across requesting slots
        for (int r = 0; r < n_reqs; ++r) {
            reqs[r].st->cur_pos = pos0_arr[r] + reqs[r].count;
            if (reqs[r].out_h) {
                const int r_off = tok_off[r];
                const int r_cnt = reqs[r].count;
                for (int lm0 = 0; lm0 < r_cnt; lm0 += SUB_M) {
                    int mc = std::min(SUB_M, r_cnt - lm0);
                    wide_read_sub(r_off + lm0, mc, hc_head_read, output_norm,
                                  reqs[r].out_h + (size_t)lm0 * 3072);
                }
            }
        }
        if (total_logits_rows > 0) {
            const int V = (int)hdr.cfg.vocab_size;
            std::vector<float> lm_h((size_t)total_logits_rows * 3072);
            int li = 0;
            for (int r = 0; r < n_reqs; ++r) {
                if (!reqs[r].out_logits || reqs[r].compute_logits <= 0) continue;
                const int lc = std::min(reqs[r].compute_logits, reqs[r].count);
                const int lm0 = reqs[r].count - lc;
                if (reqs[r].out_h) {
                    std::memcpy(lm_h.data() + (size_t)li * 3072,
                                reqs[r].out_h + (size_t)lm0 * 3072,
                                (size_t)lc * 3072 * sizeof(float));
                } else {
                    for (int i = 0; i < lc; i += SUB_M) {
                        int mc = std::min(SUB_M, lc - i);
                        wide_read_sub(tok_off[r] + lm0 + i, mc, hc_head_read, output_norm,
                                      lm_h.data() + (size_t)(li + i) * 3072);
                    }
                }
                li += lc;
            }
            if (n_reqs == 1 && reqs[0].out_logits && reqs[0].compute_logits > 0) {
                int tk = (reqs[0].lm_top_k == 0) ? 128 : reqs[0].lm_top_k;
                compute_lm_head_rows(pool, sc, lm_h.data(), total_logits_rows, reqs[0].out_logits,
                                     tk, reqs[0].lm_force_ids, reqs[0].lm_force_n,
                                     reqs[0].lm_repeat_penalty, reqs[0].lm_delta_floor);
            } else {
                sc.lm_logits_tmp.resize((size_t)total_logits_rows * V);
                int max_tk = 1; bool want_full = false; float max_rp = 1.0f;
                float min_delta = 0.0f; bool has_delta = false;
                std::vector<int32_t> force_union;
                for (int r = 0; r < n_reqs; ++r) {
                    if (!reqs[r].out_logits || reqs[r].compute_logits <= 0) continue;
                    if (reqs[r].lm_top_k < 0) want_full = true;
                    else max_tk = std::max(max_tk, (reqs[r].lm_top_k == 0) ? 128 : reqs[r].lm_top_k);
                    min_delta = has_delta ? std::min(min_delta, reqs[r].lm_delta_floor) : reqs[r].lm_delta_floor;
                    has_delta = true;
                    if (reqs[r].lm_repeat_penalty != 1.0f && reqs[r].lm_force_ids && reqs[r].lm_force_n > 0) {
                        max_rp = std::max(max_rp, reqs[r].lm_repeat_penalty);
                        force_union.insert(force_union.end(), reqs[r].lm_force_ids, reqs[r].lm_force_ids + reqs[r].lm_force_n);
                    }
                }
                compute_lm_head_rows(pool, sc, lm_h.data(), total_logits_rows, sc.lm_logits_tmp.data(),
                                     want_full ? -1 : max_tk,
                                     force_union.empty() ? nullptr : force_union.data(),
                                     (int)force_union.size(), max_rp, has_delta ? min_delta : -1e30f);
                int off_l = 0;
                for (int r = 0; r < n_reqs; ++r) {
                    if (!reqs[r].out_logits || reqs[r].compute_logits <= 0) continue;
                    const int lc = std::min(reqs[r].compute_logits, reqs[r].count);
                    std::memcpy(reqs[r].out_logits, sc.lm_logits_tmp.data() + (size_t)off_l * V,
                                (size_t)lc * V * sizeof(float));
                    off_l += lc;
                }
            }
        }

        // 4. Elastic RAM Balance: keep Windows at 0% swap during massive 256K-1M context growth!
        if (max_end_pos >= 16384) {
            store.trim_for_memory_pressure(2.0);
        }
    }

    // Convenience Single-Slot Macro-Prefill Wrapper (backward-compatible with CLI/tests!)
    void forward_prefill_macro(
        ThreadPool& pool, NemoState& st, Scratch& sc,
        const int32_t* tokens, int M,
        float* out_logits_last = nullptr,
        float* out_h_all = nullptr,
        const VisEmbLookup* vis = nullptr,
        const std::function<void(int bid, int n_blocks)>& on_block_progress = nullptr,
        int lm_top_k = 0,
        const int32_t* lm_force_ids = nullptr, int lm_force_n = 0,
        float lm_repeat_penalty = 1.0f, float lm_delta_floor = -1e30f)
    {
        if (M <= 0) return;
        BatchSlotReq rq{};
        rq.st                 = &st;
        rq.tokens             = tokens;
        rq.count              = M;
        rq.compute_logits     = out_logits_last ? 1 : 0;
        rq.out_logits         = out_logits_last;
        rq.out_h              = out_h_all;
        rq.save_spec_rollback = false;
        rq.vis                = vis;
        rq.lm_top_k           = lm_top_k;
        rq.lm_force_ids       = lm_force_ids;
        rq.lm_force_n         = lm_force_n;
        rq.lm_repeat_penalty  = lm_repeat_penalty;
        rq.lm_delta_floor     = lm_delta_floor;
        forward_prefill_macro_multi(pool, sc, &rq, 1, on_block_progress);
    }

    // Convenience Single-Slot Wrapper (backward-compatible with CLI/tests!)
    void forward_batch(
        ThreadPool& pool, NemoState& st, Scratch& sc,
        const int32_t* tokens, int M,
        float* out_logits, int compute_logits_count,
        float* out_h_all = nullptr,
        bool save_spec_rollback = false,
        bool insert_expert_cache = true,
        const VisEmbLookup* vis = nullptr,
        int lm_top_k = 0,
        const int32_t* lm_force_ids = nullptr, int lm_force_n = 0,
        float lm_repeat_penalty = 1.0f, float lm_delta_floor = -1e30f)
    {
        BatchSlotReq rq{};
        rq.st                 = &st;
        rq.tokens             = tokens;
        rq.count              = M;
        rq.compute_logits     = compute_logits_count;
        rq.out_logits         = out_logits;
        rq.out_h              = out_h_all;
        rq.save_spec_rollback = save_spec_rollback;
        rq.vis                = vis;
        rq.lm_top_k           = lm_top_k;
        rq.lm_force_ids       = lm_force_ids;
        rq.lm_force_n         = lm_force_n;
        rq.lm_repeat_penalty  = lm_repeat_penalty;
        rq.lm_delta_floor     = lm_delta_floor;
        forward_batch_multi(pool, sc, &rq, 1, insert_expert_cache);
    }

    // Exact Speculative GDP Rollback (using 2-pass skip-readout GDP!)
    void rollback_spec(ThreadPool& pool, NemoState& st, int start_pos, int n_kept) {
        if (n_kept == st.spec_saved_m) return;
        auto trb0 = prof.enabled ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        st.cur_pos = start_pos + n_kept;

        pool.parallel_for(32, [&](int g0, int g1, int) {
            for (int g = g0; g < g1; ++g) {
                float* S_layer = st.gdp_s_ptr(g);
                float* C_layer = st.gdp_c_ptr(g);
                std::memcpy(S_layer, st.snap_gdp_state.data() + (size_t)g * (24 * 64 * 128), (size_t)(24 * 64 * 128) * sizeof(float));
                std::memcpy(C_layer, st.snap_gdp_conv.data()  + (size_t)g * (3 * 16896),     (size_t)(3 * 16896) * sizeof(float));

                float* c0 = C_layer + 0 * 16896;
                float* c1 = C_layer + 1 * 16896;
                float* c2 = C_layer + 2 * 16896;
                for (int m = 0; m < n_kept; ++m) {
                    const float* cin = st.spec_conv_in.data() + ((size_t)g * 8 + m) * 16896;
                    std::memcpy(c0, c1, 16896 * sizeof(float));
                    std::memcpy(c1, c2, 16896 * sizeof(float));
                    std::memcpy(c2, cin, 16896 * sizeof(float));

                    const float* km = st.spec_k.data() + ((size_t)g * 8 + m) * 9216;
                    const float* vm = st.spec_v.data() + ((size_t)g * 8 + m) * 4608;
                    const float* gm = st.spec_g.data() + ((size_t)g * 8 + m) * 24;
                    const float* bm = st.spec_beta.data() + ((size_t)g * 8 + m) * 72;
                    for (int h = 0; h < 24; ++h) {
                        gdp_head_step_p3(S_layer + (size_t)h * (64 * 128), nullptr,
                                         km + (0 * 24 + h) * 128, km + (1 * 24 + h) * 128, km + (2 * 24 + h) * 128,
                                         vm + (0 * 24 + h) * 64,  vm + (1 * 24 + h) * 64,  vm + (2 * 24 + h) * 64,
                                         gm[h], bm[0 * 24 + h], bm[1 * 24 + h], bm[2 * 24 + h], nullptr);
                    }
                }
            }
        }, 1);
        if (prof.enabled) prof.rollback_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trb0).count();
    }

private:
    // Live ~25 ms Bandwidth-Adaptive q* CPU+HTP0 Co-Execution calibration on first non-MoE GDP block!
    void calibrate_q_star(ThreadPool& pool) {
        const NemoBlockWeights* probe = nullptr;
        for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
            const auto& b = blocks[bid];
            if (b.meta.is_gdp && b.meta.ffn_type != FFN_MOE &&
                b.attn_q.qs && b.attn_k.qs && b.attn_v.qs && b.attn_gate.qs &&
                npu.has_weight(b.attn_v.qs) && npu.has_weight(b.attn_gate.qs)) {
                probe = &b;
                break;
            }
        }
        if (!probe) return;
        const auto& b = *probe;

        std::vector<float> x(4 * 3072, 0.1f);
        std::vector<int8_t> qx(4 * 3072);
        std::vector<float>  sx(4 * 96);
        std::vector<float> oq(4 * 3072), ok(4 * 9216), ov(4 * 4608), og(4 * 1536);

        auto bench_mode = [&](int M, int mode) -> double {
            auto run_once = [&]() {
                if (mode == 100) {
                    npu.matmul_gdp_quad_f32(b.attn_q.qs, x.data(), oq.data(), ok.data(), ov.data(), og.data(), M);
                    return;
                }
                if (mode == 33) npu.start_async_gdp_vg(b.attn_q.qs, x.data(), ov.data(), og.data(), M);
                else if (mode == 25) npu.start_async_matmul(b.attn_v.qs, x.data(), ov.data(), 4608, 3072, M);
                for (int m = 0; m < M; ++m) quantize_f32_to_q8(x.data() + (size_t)m * 3072, qx.data() + (size_t)m * 3072, sx.data() + (size_t)m * 96, 3072);
                auto run_ms = [&](const Q8Mat& W, float* out, int r0, int r1) {
                    if (M == 1) gemv_q8_soa_range(W.qs, W.d, qx.data(), sx.data(), out, r0, r1, 3072);
                    else        gemm_q8_soa_i8mm_range(W.qs, W.d, qx.data(), sx.data(), out, r0, r1, W.rows, 3072, M);
                };
                if (mode == 33) {
                    pool.parallel_for(12288, [&](int r0, int r1, int) {
                        if (r0 < 3072) run_ms(b.attn_q, oq.data(), r0, std::min(r1, 3072));
                        if (r1 > 3072) run_ms(b.attn_k, ok.data(), std::max(r0, 3072) - 3072, r1 - 3072);
                    }, 32);
                    npu.wait_async();
                } else if (mode == 25) {
                    pool.parallel_for(13824, [&](int r0, int r1, int) {
                        if (r0 < 3072) run_ms(b.attn_q, oq.data(), r0, std::min(r1, 3072));
                        if (r1 > 3072 && r0 < 12288) run_ms(b.attn_k, ok.data(), std::max(r0, 3072) - 3072, std::min(r1, 12288) - 3072);
                        if (r1 > 12288) run_ms(b.attn_gate, og.data(), std::max(r0, 12288) - 12288, r1 - 12288);
                    }, 32);
                    npu.wait_async();
                } else {
                    pool.parallel_for(18432, [&](int r0, int r1, int) {
                        if (r0 < 3072) run_ms(b.attn_q, oq.data(), r0, std::min(r1, 3072));
                        if (r1 > 3072 && r0 < 12288) run_ms(b.attn_k, ok.data(), std::max(r0, 3072) - 3072, std::min(r1, 12288) - 3072);
                        if (r1 > 12288 && r0 < 16896) run_ms(b.attn_v, ov.data(), std::max(r0, 12288) - 12288, std::min(r1, 16896) - 12288);
                        if (r1 > 16896) run_ms(b.attn_gate, og.data(), std::max(r0, 16896) - 16896, r1 - 16896);
                    }, 32);
                }
            };
            run_once(); // warm up BatchCache, FastRPC HTP0 session & L2!
            run_once();
            run_once();
            double samples[5]{};
            for (int it = 0; it < 5; ++it) {
                auto t0 = std::chrono::steady_clock::now();
                run_once();
                samples[it] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
            std::sort(samples, samples + 5);
            return samples[2]; // median of 5 eliminates startup/OS jitter spikes
        };

        auto pick_best = [&](int M) -> int {
            double t0   = bench_mode(M, 0);
            double t25  = bench_mode(M, 25);
            double t33  = bench_mode(M, 33);
            double t100 = (npu.has_weight(b.attn_q.qs) && npu.has_weight(b.attn_k.qs)) ? bench_mode(M, 100) : 1e9;
            // Engage HTP0 25% co-execution whenever competitive (<= 1.01x CPU median) because
            // offloading dense mixers frees Oryon L2/DRAM bandwidth for concurrent MoE experts;
            // promote to 33%/100% whenever strictly faster.
            int best = 0;
            double best_t = t0;
            if (t25  <= t0 * 1.01) { best = 25; best_t = t25; }
            if (t33  <  best_t * 0.99) { best = 33; best_t = t33; }
            if (t100 <  best_t * 0.98) { best = 100; best_t = t100; }
            printf("[npu-htp] q* calib (M=%d): cpu100=%.3fms, split25=%.3fms, split33=%.3fms, npu100=%.3fms -> picked q*=%d%%\n",
                   M, t0, t25, t33, t100, best);
            return best;
        };
        q_star_m1 = pick_best(1);
        q_star_m4 = pick_best(4);
    }

    // Live ~45 ms Tri-Engine Calibration: benchmarks Oryon CPU vs Adreno X2-90 vs Hexagon HTP0
    // on real model weights so EVERY op runs on the physically fastest silicon on AC or battery!
    void calibrate_tri_engine(ThreadPool& pool) {
        if (!use_gpu || !gpu.ready) return;

        std::vector<float> x(4 * 3072, 0.1f);
        std::vector<int8_t> qx(4 * 3072);
        std::vector<float>  sx(4 * 96);
        for (int m = 0; m < 4; ++m) {
            quantize_f32_to_q8(x.data() + (size_t)m * 3072, qx.data() + (size_t)m * 3072, sx.data() + (size_t)m * 96, 3072);
        }

        // 1. Calibrate lm_head [262144 x 3072] CPU + Adreno q8_v3 concurrent split (M=1 & M=4)
        if (!split_lm.ready && gpu.has_q8(output.qs)) {
            std::vector<float> y((size_t)4 * output.rows);
            auto bench_lm = [&](int M, int gp, double& worst_out) -> double {
                matmul_q8_tri(pool, output, qx.data(), sx.data(), y.data(), M, gp); // warmup
                double best = 1e9, worst = 0.0;
                for (int it = 0; it < 3; ++it) {
                    auto t0 = std::chrono::steady_clock::now();
                    matmul_q8_tri(pool, output, qx.data(), sx.data(), y.data(), M, gp);
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    best = std::min(best, ms);
                    worst = std::max(worst, ms);
                }
                worst_out = worst;
                return best;
            };
            auto pick_lm = [&](int M) -> int {
                const int pcts[5] = { 45, 50, 55, 60, 65 };
                double w0 = 0;
                double t0 = bench_lm(M, 0, w0);
                double ts[5]{}, ws[5]{};
                int best_p = 0; double best_t = t0 * 0.94; double win_t = t0;
                const double jitter_cap = std::max(9.0, t0 * 1.35);
                for (int i = 0; i < 5; ++i) {
                    ts[i] = bench_lm(M, pcts[i], ws[i]);
                    if (ts[i] < best_t && ws[i] <= jitter_cap) {
                        best_p = pcts[i]; best_t = ts[i]; win_t = ts[i];
                    }
                }
                printf("[gpu-adreno] lm_head calib (M=%d): cpu=%.2fms (%.0f GB/s) | s45=%.2f s50=%.2f s55=%.2f s60=%.2f s65=%.2f -> picked %d%% (%.0f GB/s!)\n",
                       M, t0, 855.6 / t0, ts[0], ts[1], ts[2], ts[3], ts[4], best_p, 855.6 / win_t);
                return best_p;
            };
            gpu.lm_pct_m1 = pick_lm(1);
            gpu.lm_pct_m4 = pick_lm(4);
            if (gpu.lm_pct_m4 == 0) gpu.lm_pct_m1 = 0;
        }

        // Keep Non-MoE GDP K50% conservative (only enable if decisively >6% faster on M=1/M=4)
        use_gpu_nonmoe_m1 = false;
        use_gpu_nonmoe_m4 = false;
        gpu.use_for_moe_gdp_m1 = false;
        gpu.use_for_moe_gdp_m4 = false;
        for (uint32_t bid = 0; bid < hdr.cfg.n_blocks; ++bid) {
            const auto& b = blocks[bid];
            if (b.meta.is_gdp && b.meta.ffn_type != FFN_MOE && gpu.has_q8(b.attn_k.qs)) {
                std::vector<float> oq(4 * 3072), ok(4 * 9216), ov(4 * 4608), og(4 * 1536);
                auto bench_nonmoe = [&](int M, bool split_k) -> double {
                    auto run_once = [&]() {
                        alignas(64) int8x16_t px4[96 * 8]; alignas(64) float32x4_t ps01[96], ps23[96]; uint8_t nz96[96];
                        if (M > 1) pack_q8_m34_x(qx.data(), sx.data(), M, 3072, px4, ps01, ps23, nz96);
                        auto run_sl = [&](const Q8Mat& W, float* out, int r0, int r1) {
                            if (M == 1) gemv_q8_soa_range(W.qs, W.d, qx.data(), sx.data(), out, r0, r1, 3072);
                            else        gemm_q8_soa_m34_packed_range(W.qs, W.d, px4, ps01, ps23, nz96, out, r0, r1, W.rows, 3072, M == 4);
                        };
                        if (split_k && gpu.start_async_gdp_k(b.attn_k.qs, qx.data(), sx.data(), M)) {
                            pool.parallel_for(9216, [&](int r0, int r1, int) {
                                if (r0 < 3072) run_sl(b.attn_q, oq.data(), r0, std::min(r1, 3072));
                                if (r1 > 3072 && r0 < 7680) run_sl(b.attn_v, ov.data(), std::max(r0, 3072) - 3072, std::min(r1, 7680) - 3072);
                                if (r1 > 7680) run_sl(b.attn_gate, og.data(), std::max(r0, 7680) - 7680, r1 - 7680);
                            }, 32);
                            gpu.wait_and_copy_gdp_k(ok.data(), M);
                        } else {
                            pool.parallel_for(18432, [&](int r0, int r1, int) {
                                if (r0 < 3072) run_sl(b.attn_q, oq.data(), r0, std::min(r1, 3072));
                                if (r1 > 3072 && r0 < 12288) run_sl(b.attn_k, ok.data(), std::max(r0, 3072) - 3072, std::min(r1, 12288) - 3072);
                                if (r1 > 12288 && r0 < 16896) run_sl(b.attn_v, ov.data(), std::max(r0, 12288) - 12288, std::min(r1, 16896) - 12288);
                                if (r1 > 16896) run_sl(b.attn_gate, og.data(), std::max(r0, 16896) - 16896, r1 - 16896);
                            }, 32);
                        }
                    };
                    run_once(); run_once();
                    double samples[5]{};
                    for (int it = 0; it < 5; ++it) {
                        auto t0 = std::chrono::steady_clock::now();
                        run_once();
                        samples[it] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    }
                    std::sort(samples, samples + 5);
                    return samples[2];
                };
                double c1 = bench_nonmoe(1, false), g1 = bench_nonmoe(1, true);
                double c4 = bench_nonmoe(4, false), g4 = bench_nonmoe(4, true);
                use_gpu_nonmoe_m1 = (g1 < c1 * 0.94);
                use_gpu_nonmoe_m4 = (g4 < c4 * 0.94);
                printf("[gpu-adreno] non-MoE GDP K50%% calib: M=1 cpu=%.2fms gpu50=%.2fms (%s) | M=4 cpu=%.2fms gpu50=%.2fms (%s)\n",
                       c1, g1, use_gpu_nonmoe_m1 ? "GPU-K50" : "CPU", c4, g4, use_gpu_nonmoe_m4 ? "GPU-K50" : "CPU");
                break;
            }
        }
    }

    uint8_t* tier0_mem_    = nullptr;
    uint8_t* col_w2_mem_   = nullptr;
    uint8_t* gdp_q4_mem_   = nullptr;
    uint8_t* shexp_q4_mem_ = nullptr;
    uint8_t* dense_q4_mem_ = nullptr;
    std::string nch_path_;
    std::unordered_map<const int8_t*, std::pair<uint64_t, uint64_t>> tier0_q8_ranges_;
    mutable std::mutex recommit_mu_;
    int  gpu_lm_stall_streak_ = 0;
    int  gpu_lm_cooldown_     = 0;
    int  gpu_lm_backoff_      = 0;
    bool gpu_lm_stall_logged_ = false;
};

} // namespace nch
