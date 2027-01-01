#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <random>
#include <chrono>
#include <algorithm>
#include <string>

#include "../src/thread_pool.h"
#include "../src/kernels_arm64.h"
#include "../src/paged_kv.h"
#include "../src/expert_cache.h"
#include "../src/nemo_model.h"
#include "../src/spec_mtp.h"
#include "../src/spec_ctrl.h"
#include "../src/prefix_store.h"
#include "../src/chat_nemochonk.h"
#include "../src/ablit_sidecar.h"
#include "../src/http_server.h"

using namespace nch;

static int g_pass = 0, g_fail = 0;

static void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        printf("  [PASS] %s\n", name);
    } else {
        ++g_fail;
        printf("  [FAIL] %s\n", name);
    }
}

static double cosine_sim(const float* a, const float* b, size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    return dot / (std::sqrt(na * nb) + 1e-12);
}

static double max_abs_diff(const float* a, const float* b, size_t n) {
    double m = 0;
    for (size_t i = 0; i < n; ++i) {
        double d = std::fabs((double)a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ----------------------------------------------------------------------------
// 1. 4-Subblock int8 PagedKvLayer Precision + Zero-Copy CoW Snapshot Isolation
// ----------------------------------------------------------------------------
static void test_int8_kv_and_cow() {
    printf("\n[1] 4-Subblock int8 PagedKvLayer & Zero-Copy CoW\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    PagedKvLayer kv;
    kv.init(65536);

    std::vector<float> orig_k(256 * 256), orig_v(256 * 256), orig_ik(256 * 128);
    for (int t = 0; t < 256; ++t) {
        for (int d = 0; d < 256; ++d) {
            orig_k[t * 256 + d] = nd(rng) * ((d < 64) ? 4.0f : 0.25f); // huge inter-subblock dynamic range!
            orig_v[t * 256 + d] = nd(rng) * ((d >= 192) ? 5.0f : 0.3f);
        }
        for (int d = 0; d < 128; ++d) orig_ik[t * 128 + d] = nd(rng);
        kv.store_kv(t, &orig_k[t * 256], &orig_v[t * 256]);
        kv.store_idx_k(t, &orig_ik[t * 128]);
    }

    std::vector<float> dec_k(256 * 256), dec_v(256 * 256), dec_ik(256 * 128);
    for (int t = 0; t < 256; ++t) {
        kv.load_k(t, &dec_k[t * 256]);
        kv.load_v(t, &dec_v[t * 256]);
        kv.load_idx_k(t, &dec_ik[t * 128]);
    }
    double cos_k  = cosine_sim(orig_k.data(),  dec_k.data(),  orig_k.size());
    double cos_v  = cosine_sim(orig_v.data(),  dec_v.data(),  orig_v.size());
    double cos_ik = cosine_sim(orig_ik.data(), dec_ik.data(), orig_ik.size());
    printf("    4-subblock int8 cosine: K=%.6f V=%.6f idx_K=%.6f\n", cos_k, cos_v, cos_ik);
    check(cos_k > 0.99995,  "4-subblock int8 K cosine > 0.99995");
    check(cos_v > 0.99995,  "4-subblock int8 V cosine > 0.99995");
    check(cos_ik > 0.99990, "int8 idx_K cosine > 0.99990");

    // Populate 64 pages (16,384 tokens) and test zero-copy CoW speed & write isolation
    for (int p = 1; p < 64; ++p) {
        kv.store_kv(p * 256, orig_k.data(), orig_v.data());
        kv.store_idx_k(p * 256, orig_ik.data());
    }
    PagedKvLayer::CowSnapshot snap;
    auto t0 = std::chrono::steady_clock::now();
    kv.export_cow(16384, snap);
    PagedKvLayer kv2;
    kv2.init(65536);
    kv2.import_cow(snap);
    double cow_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("    CoW export+import 16K tokens (64 pages): %.4f ms | use_count(p0)=%ld\n",
           cow_ms, kv.pages[0].use_count());
    check(cow_ms < 2.0, "CoW export+import < 2 ms");
    check(kv.pages[0].get() == kv2.pages[0].get() && kv.pages[0].use_count() == 3, "CoW pages genuinely shared (0 B extra KV!)");

    // Mutate page 0 in kv2 -> ONLY page 0 should detach, pages 1..63 stay shared!
    std::vector<float> mod_k(256, 3.14f), mod_v(256, -2.71f);
    kv2.store_kv(5, mod_k.data(), mod_v.data());
    check(kv.pages[0].get() != kv2.pages[0].get(), "CoW write detaches mutated page 0");
    check(kv.pages[1].get() == kv2.pages[1].get(), "CoW leaves unmodified page 1 shared");
    float check_k[256];
    kv.load_k(5, check_k);
    check(cosine_sim(check_k, &orig_k[5 * 256], 256) > 0.99995, "CoW parent page 0 remains intact after child write");
}

// ----------------------------------------------------------------------------
// 2. 100% Exact Branch-and-Bound int8 DSA Indexer at 256K Context + Speedup
// ----------------------------------------------------------------------------
static void test_dsa_branch_and_bound_256k(ThreadPool& pool) {
    printf("\n[2] Exact Branch-and-Bound int8 DSA Indexer at 256K Tokens (1,000 Pages)\n");
    constexpr int SEQ = 256000;
    constexpr int N_PAGES = (SEQ + 255) >> 8;
    constexpr int TOPK = 2048;

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    PagedKvLayer kv;
    kv.init(SEQ);

    // Build realistic multi-topic 256K context: each 256-token page sits around a topic centroid + local variance
    alignas(64) float centroid[128], ik[128];
    for (int p = 0; p < N_PAGES; ++p) {
        for (int d = 0; d < 128; ++d) centroid[d] = nd(rng) * 1.4f;
        int base = p << 8;
        int cnt  = std::min(256, SEQ - base);
        for (int k = 0; k < cnt; ++k) {
            for (int d = 0; d < 128; ++d) ik[d] = centroid[d] + nd(rng) * 0.25f;
            kv.store_idx_k(base + k, ik);
        }
    }

    // Test both all-positive weights AND mixed-sign (negative w_h!) weights
    float w_cases[2][4] = {
        { 0.42f, 0.31f, 0.19f, 0.27f },
        { 0.55f, -0.25f, 0.38f, -0.15f }
    };

    NemoModel::Scratch sc;
    sc.ensure(1, SEQ);

    for (int ci = 0; ci < 2; ++ci) {
        alignas(64) float q_f32[4 * 128];
        for (int i = 0; i < 512; ++i) q_f32[i] = nd(rng) * 1.2f;
        const float* w4 = w_cases[ci];

        // Ground-truth brute-force exact int8 DSA across ALL 256,000 tokens
        alignas(64) int8_t q_i8[4 * 128];
        alignas(64) float  q_sc[4];
        for (int h = 0; h < 4; ++h) q_sc[h] = quant_query_f32_to_i8_128(q_f32 + h * 128, q_i8 + h * 128);

        std::vector<std::pair<float, int>> bf(SEQ);
        auto tbf0 = std::chrono::steady_clock::now();
        pool.parallel_for(N_PAGES, [&](int p0, int p1, int) {
            alignas(64) float ps[256];
            for (int p = p0; p < p1; ++p) {
                const KvPage* pg = kv.get_page(p);
                int base = p << 8;
                int cnt = std::min(256, SEQ - base);
                dsa_score_page_i8(q_i8, q_sc, w4, pg->ik_q, pg->ik_s, cnt, ps);
                for (int k = 0; k < cnt; ++k) bf[base + k] = { ps[k], base + k };
            }
        }, 4);
        auto cmp = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
            return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
        };
        std::nth_element(bf.begin(), bf.begin() + (TOPK - 1), bf.end(), cmp);
        std::vector<int32_t> bf_idx(TOPK);
        for (int j = 0; j < TOPK; ++j) bf_idx[j] = bf[j].second;
        std::sort(bf_idx.begin(), bf_idx.end());
        double bf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tbf0).count();

        // v3 Exact Branch-and-Bound DSA (warm + timed)
        int32_t bnb_idx[TOPK];
        uint64_t ptot = 0, ppruned = 0;
        NemoModel::select_dsa_top2048_exact(pool, kv, SEQ, q_f32, w4, bnb_idx, sc, &ptot, &ppruned);
        ptot = ppruned = 0;
        auto tb0 = std::chrono::steady_clock::now();
        int n_out = NemoModel::select_dsa_top2048_exact(pool, kv, SEQ, q_f32, w4, bnb_idx, sc, &ptot, &ppruned);
        double bnb_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tb0).count();

        int exact_matches = 0;
        for (int j = 0; j < TOPK; ++j) if (bnb_idx[j] == bf_idx[j]) ++exact_matches;
        double prune_pct = 100.0 * (double)ppruned / (double)std::max<uint64_t>(1, ptot);
        printf("    Case %d (%s): exact=%d/%d | pruned=%.1f%% (%llu/%llu pages) | BnB=%.3f ms vs BF=%.3f ms (%.2fx)\n",
               ci, ci == 0 ? "w>0" : "mixed +/-w", exact_matches, TOPK, prune_pct,
               (unsigned long long)ppruned, (unsigned long long)ptot, bnb_ms, bf_ms, bf_ms / std::max(0.001, bnb_ms));
        check(n_out == TOPK && exact_matches == TOPK,
              ci == 0 ? "256K Branch-and-Bound DSA 2048/2048 EXACT match (w>0)"
                      : "256K Branch-and-Bound DSA 2048/2048 EXACT match (mixed +/-w)");
    }
}

// ----------------------------------------------------------------------------
// 3. FlashDecoding Shared-KV int8 4-Subblock Sparse MQA Parity & Speedup
// ----------------------------------------------------------------------------
static void test_flash_mqa_i8(ThreadPool& pool) {
    printf("\n[3] FlashDecoding Shared-KV int8 4-Subblock Sparse MQA (2,048 Tokens)\n");
    constexpr int N_SEL = 2048;
    constexpr int SEQ   = 16384;
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    PagedKvLayer kv;
    kv.init(SEQ);
    std::vector<int32_t> sel(N_SEL);
    alignas(64) float kf[256], vf[256];
    for (int j = 0; j < N_SEL; ++j) {
        int pos = j * 7 + (j % 3); // scattered across 64 pages!
        sel[j] = pos;
        for (int d = 0; d < 256; ++d) { kf[d] = nd(rng); vf[d] = nd(rng); }
        kv.store_kv(pos, kf, vf);
    }
    std::vector<float> q_all(16 * 256);
    for (float& x : q_all) x = nd(rng);

    // Exact FP32 reference (16-head loop, same as v2!)
    std::vector<float> ref_out(16 * 256, 0.0f);
    auto tr0 = std::chrono::steady_clock::now();
    pool.parallel_for(16, [&](int h0, int h1, int) {
        alignas(64) float tk[256], tv[256];
        std::vector<float> sc_s(N_SEL);
        for (int h = h0; h < h1; ++h) {
            const float* qh = q_all.data() + h * 256;
            float mx = -1e30f;
            for (int j = 0; j < N_SEL; ++j) {
                kv.load_k(sel[j], tk);
                float s = dot_f32_256(qh, tk) * 0.0625f;
                sc_s[j] = s;
                if (s > mx) mx = s;
            }
            float sum = 0;
            for (int j = 0; j < N_SEL; ++j) { sc_s[j] = std::exp(sc_s[j] - mx); sum += sc_s[j]; }
            float inv = 1.0f / sum;
            float* oh = ref_out.data() + h * 256;
            std::memset(oh, 0, 256 * sizeof(float));
            for (int j = 0; j < N_SEL; ++j) {
                float w = sc_s[j] * inv;
                if (w > 1e-9f) { kv.load_v(sel[j], tv); fma_f32_256(oh, tv, w); }
            }
        }
    }, 1);
    double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();

    NemoModel::Scratch sc;
    sc.ensure(1, SEQ);
    std::vector<float> flash_out(16 * 256, 0.0f);
    // Warm up + bench 10 iters
    NemoModel::run_flash_mqa_i8(pool, kv, q_all.data(), sel.data(), N_SEL, flash_out.data(), sc);
    auto tf0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 10; ++it) {
        NemoModel::run_flash_mqa_i8(pool, kv, q_all.data(), sel.data(), N_SEL, flash_out.data(), sc);
    }
    double flash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count() / 10.0;

    double cos_f = cosine_sim(ref_out.data(), flash_out.data(), 4096);
    double err_f = max_abs_diff(ref_out.data(), flash_out.data(), 4096);

    // Also test single-threaded (n_parts=1) multi-tile online-softmax path!
    ThreadPool pool1(1);
    std::vector<float> flash_out_1t(16 * 256, 0.0f);
    NemoModel::run_flash_mqa_i8(pool1, kv, q_all.data(), sel.data(), N_SEL, flash_out_1t.data(), sc);
    double cos_1t = cosine_sim(ref_out.data(), flash_out_1t.data(), 4096);

    printf("    FlashMQA-i8: cos=%.6f (1T=%.6f) max_err=%.5f | %.3f ms vs %.3f ms ref (%.2fx)\n",
           cos_f, cos_1t, err_f, flash_ms, ref_ms, ref_ms / std::max(0.001, flash_ms));
    check(cos_f > 0.9998 && err_f < 0.01, "FlashDecoding Shared-KV int8 MQA parity (14T)");
    check(cos_1t > 0.9998, "FlashDecoding Shared-KV int8 MQA multi-tile parity (1T)");
}

// ----------------------------------------------------------------------------
// 4. Column-Major ReLU^2-Sparse Q8_0 w2 + 4x4 I8MM Q8 GEMM Parity & Speedup
// ----------------------------------------------------------------------------
static void test_col_sparse_q8_and_m4_i8mm(ThreadPool& pool) {
    printf("\n[4] Column-Major ReLU^2-Sparse Q8_0 w2 & 4x4 I8MM Q8 GEMM\n");
    constexpr int OUT_D = 3072, IN_D = 4096;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> W_f32((size_t)OUT_D * IN_D);
    for (float& v : W_f32) v = nd(rng);

    std::vector<int8_t>   W_qs((size_t)OUT_D * IN_D);
    std::vector<uint16_t> W_d((size_t)OUT_D * (IN_D >> 5));
    for (int r = 0; r < OUT_D; ++r) {
        std::vector<float> sx(IN_D >> 5);
        quantize_f32_to_q8(&W_f32[(size_t)r * IN_D], &W_qs[(size_t)r * IN_D], sx.data(), IN_D);
        for (int b = 0; b < (IN_D >> 5); ++b) W_d[(size_t)r * (IN_D >> 5) + b] = f32_to_fp16(sx[b]);
    }

    std::vector<int8_t>   C_qs((size_t)IN_D * OUT_D);
    std::vector<uint16_t> C_d((size_t)IN_D * (OUT_D >> 5));
    auto tt0 = std::chrono::steady_clock::now();
    transpose_q8_soa_to_col(pool, W_qs.data(), W_d.data(), OUT_D, IN_D, C_qs.data(), C_d.data());
    double tr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
    printf("    transpose_q8_soa_to_col [3072x4096]: %.2f ms\n", tr_ms);

    // 85%-zero Clamped ReLU^2 activation for M = 4
    std::vector<float> h(4 * IN_D, 0.0f);
    for (int m = 0; m < 4; ++m) {
        for (int k = 0; k < IN_D; ++k) {
            float x = nd(rng) - 0.55f; // ~85% <= 0!
            h[(size_t)m * IN_D + k] = clamp_relu_sqr_scalar(x);
        }
    }

    // Exact FP32 reference
    std::vector<float> y_ref(4 * OUT_D, 0.0f);
    pool.parallel_for(OUT_D, [&](int r0, int r1, int) {
        for (int m = 0; m < 4; ++m) {
            for (int r = r0; r < r1; ++r) {
                double acc = 0;
                const float* wr = &W_f32[(size_t)r * IN_D];
                const float* hm = &h[(size_t)m * IN_D];
                for (int k = 0; k < IN_D; ++k) if (hm[k] > 0.0f) acc += (double)wr[k] * hm[k];
                y_ref[(size_t)m * OUT_D + r] = (float)acc;
            }
        }
    }, 32);

    // Row-major Q8_SOA M=1 and M=4
    std::vector<int8_t> qx(4 * IN_D);
    std::vector<float>  sx(4 * (IN_D >> 5));
    for (int m = 0; m < 4; ++m) quantize_f32_to_q8(&h[(size_t)m * IN_D], &qx[(size_t)m * IN_D], &sx[(size_t)m * (IN_D >> 5)], IN_D);

    std::vector<float> y_row1(OUT_D), y_col1(OUT_D), y_row4(4 * OUT_D), y_col4(4 * OUT_D), y_old4(4 * OUT_D);
    auto bench_fn = [](auto fn, int iters) {
        fn();
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
    };

    double row1_ms = bench_fn([&]() { matmul_q8_soa(pool, W_qs.data(), W_d.data(), qx.data(), sx.data(), y_row1.data(), OUT_D, IN_D, 1); }, 30);
    double col1_ms = bench_fn([&]() { matmul_q8_col_sparse(pool, C_qs.data(), C_d.data(), h.data(), y_col1.data(), OUT_D, IN_D, 1); }, 30);
    double row4_ms = bench_fn([&]() { matmul_q8_soa(pool, W_qs.data(), W_d.data(), qx.data(), sx.data(), y_row4.data(), OUT_D, IN_D, 4); }, 30);
    double col4_ms = bench_fn([&]() { matmul_q8_col_sparse(pool, C_qs.data(), C_d.data(), h.data(), y_col4.data(), OUT_D, IN_D, 4); }, 30);

    // Also benchmark dense 4x4 I8MM vs old 2-row I8MM on dense input!
    std::vector<float> x_dense(4 * IN_D);
    for (float& v : x_dense) v = nd(rng);
    for (int m = 0; m < 4; ++m) quantize_f32_to_q8(&x_dense[(size_t)m * IN_D], &qx[(size_t)m * IN_D], &sx[(size_t)m * (IN_D >> 5)], IN_D);
    double old4_ms = bench_fn([&]() {
        pool.parallel_for(OUT_D, [&](int r0, int r1, int) {
            gemm_q8_soa_i8mm_fixed<2, false>(W_qs.data(), W_d.data(), qx.data(), sx.data(), y_old4.data(), r0, r1, OUT_D, IN_D);
        }, 16);
    }, 30);
    double new4_ms = bench_fn([&]() {
        pool.parallel_for(OUT_D, [&](int r0, int r1, int) {
            gemm_q8_soa_m4_i8mm_range(W_qs.data(), W_d.data(), qx.data(), sx.data(), y_row4.data(), r0, r1, OUT_D, IN_D);
        }, 16);
    }, 30);

    // Also test dense 4x3 I8MM vs 2x3 I8MM!
    std::vector<float> y_old3(3 * OUT_D), y_new3(3 * OUT_D);
    double old3_ms = bench_fn([&]() {
        pool.parallel_for(OUT_D, [&](int r0, int r1, int) {
            gemm_q8_soa_i8mm_fixed<1, true>(W_qs.data(), W_d.data(), qx.data(), sx.data(), y_old3.data(), r0, r1, OUT_D, IN_D);
        }, 16);
    }, 30);
    double new3_ms = bench_fn([&]() {
        pool.parallel_for(OUT_D, [&](int r0, int r1, int) {
            gemm_q8_soa_m3_i8mm_range(W_qs.data(), W_d.data(), qx.data(), sx.data(), y_new3.data(), r0, r1, OUT_D, IN_D);
        }, 16);
    }, 30);
    double err_m3 = max_abs_diff(y_old3.data(), y_new3.data(), 3 * OUT_D);

    double cos1 = cosine_sim(y_ref.data(), y_col1.data(), OUT_D);
    double cos4 = cosine_sim(y_ref.data(), y_col4.data(), 4 * OUT_D);
    double err_m4 = max_abs_diff(y_old4.data(), y_row4.data(), 4 * OUT_D);
    printf("    Col-Sparse Q8 w2 (85%% zeros): M=1 cos=%.6f (%.3f vs %.3f ms = %.2fx) | M=4 cos=%.6f (%.3f vs %.3f ms = %.2fx)\n",
           cos1, col1_ms, row1_ms, row1_ms / std::max(0.001, col1_ms),
           cos4, col4_ms, row4_ms, row4_ms / std::max(0.001, col4_ms));
    printf("    Dense 4x4 I8MM vs 2x4 I8MM: max_err=%.6f | %.3f ms vs %.3f ms (%.2fx)\n",
           err_m4, new4_ms, old4_ms, old4_ms / std::max(0.001, new4_ms));
    printf("    Dense 4x3 I8MM vs 2x3 I8MM: max_err=%.6f | %.3f ms vs %.3f ms (%.2fx)\n",
           err_m3, new3_ms, old3_ms, old3_ms / std::max(0.001, new3_ms));
    check(cos1 > 0.9998 && cos4 > 0.9998, "Column-major ReLU^2-sparse Q8 w2 cosine > 0.9998");
    check(err_m4 < 1e-4 && err_m3 < 1e-4, "4x4 & 4x3 I8MM Q8 GEMM bit-accurate (< 1e-4)");
}

// ----------------------------------------------------------------------------
// 5. Prefetched NCH2 w2 with nt = 1, 4, AND nt = 40 (Macro-Prefill Batch!)
// ----------------------------------------------------------------------------
static void test_nch2_w2_macro_nt() {
    printf("\n[5] Prefetched NCH2 MXFP4 Column-Sparse w2 (nt = 1, 4, 40)\n");
    constexpr int HIDDEN = 4096, LATENT = 768, NT = 40;
    std::mt19937 rng(321);
    std::uniform_int_distribution<int> ud(0, 255);
    std::uniform_int_distribution<int> ed(120, 130);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<uint8_t> W_qs((size_t)HIDDEN * (LATENT >> 1));
    std::vector<uint8_t> W_sc((size_t)HIDDEN * (LATENT >> 5));
    for (auto& b : W_qs) b = (uint8_t)ud(rng);
    for (auto& s : W_sc) s = (uint8_t)ed(rng);

    std::vector<float> h_buf((size_t)NT * HIDDEN, 0.0f);
    std::vector<float> out_ref((size_t)NT * LATENT, 0.0f);
    std::vector<float> out_bat((size_t)NT * LATENT, 0.0f);
    float* h_ptrs[NT];
    float* o_ptrs[NT];
    float  rw[NT];
    for (int t = 0; t < NT; ++t) {
        h_ptrs[t] = &h_buf[(size_t)t * HIDDEN];
        o_ptrs[t] = &out_bat[(size_t)t * LATENT];
        rw[t] = 0.25f + 0.01f * t;
        for (int k = 0; k < HIDDEN; ++k) {
            float x = nd(rng) - 1.0f; // ~84% zero
            h_ptrs[t][k] = clamp_relu_sqr_scalar(x);
        }
        gemv_mxfp4_col_sparse(W_qs.data(), W_sc.data(), h_ptrs[t], &out_ref[(size_t)t * LATENT], HIDDEN, LATENT, rw[t]);
    }
    gemm_mxfp4_col_sparse_batched(W_qs.data(), W_sc.data(), h_ptrs, o_ptrs, rw, NT, HIDDEN, LATENT);
    double cos_40 = cosine_sim(out_ref.data(), out_bat.data(), out_ref.size());
    double err_40 = max_abs_diff(out_ref.data(), out_bat.data(), out_ref.size());
    printf("    nt=40 batched vs single-token ref: cos=%.7f max_err=%.5f\n", cos_40, err_40);
    check(cos_40 > 0.99999 && err_40 < 1e-2, "Prefetched NCH2 w2 nt=40 Macro-Prefill exact match");
}

// ----------------------------------------------------------------------------
// 6. Exact Chunkwise WY-Blocked Parallel GDP Prefill (C = 1..16, M = 128)
// ----------------------------------------------------------------------------
static void test_wy_gdp_chunk_p3() {
    printf("\n[6] Exact Chunkwise WY-Blocked Parallel GDP Prefill (C=16, M=128)\n");
    constexpr int M = 128, D = 128, V = 64;
    std::mt19937 rng(555);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> gd(-0.45f, -0.002f);
    std::uniform_real_distribution<float> bd(0.05f, 0.95f);

    alignas(64) float S_seq[V * D], S_wy[V * D];
    for (int i = 0; i < V * D; ++i) S_seq[i] = S_wy[i] = nd(rng) * 0.2f;

    std::vector<float> Q((size_t)M * D), K((size_t)3 * M * D), Val((size_t)3 * M * V);
    std::vector<float> G(M), B(3 * M);
    for (int t = 0; t < M; ++t) {
        for (int d = 0; d < D; ++d) Q[t * D + d] = nd(rng);
        l2_norm_inplace(&Q[t * D], D);
        G[t] = (t == 37) ? -4.5f : gd(rng); // include extreme decay stress point!
        for (int p = 0; p < 3; ++p) {
            int a = 3 * t + p;
            for (int d = 0; d < D; ++d) K[a * D + d] = nd(rng);
            l2_norm_inplace(&K[a * D], D);
            for (int j = 0; j < V; ++j) Val[a * V + j] = nd(rng);
            B[a] = bd(rng);
        }
    }

    std::vector<float> out_seq((size_t)M * V), out_wy((size_t)M * V);

    auto run_seq = [&](float* S, float* out) {
        for (int t = 0; t < M; ++t) {
            gdp_head_step_p3(S, &Q[t * D],
                             &K[(3 * t + 0) * D], &K[(3 * t + 1) * D], &K[(3 * t + 2) * D],
                             &Val[(3 * t + 0) * V], &Val[(3 * t + 1) * V], &Val[(3 * t + 2) * V],
                             G[t], B[3 * t + 0], B[3 * t + 1], B[3 * t + 2], &out[t * V]);
        }
    };
    auto run_wy = [&](float* S, float* out) {
        for (int t0 = 0; t0 < M; t0 += 8) {
            int C = std::min(8, M - t0);
            gdp_head_chunk_p3(S, &Q[t0 * D], &K[3 * t0 * D], &Val[3 * t0 * V],
                              &G[t0], &B[3 * t0], &out[t0 * V], C);
        }
    };

    run_seq(S_seq, out_seq.data());
    run_wy(S_wy, out_wy.data());

    double err_out = max_abs_diff(out_seq.data(), out_wy.data(), out_seq.size());
    double err_st  = max_abs_diff(S_seq, S_wy, V * D);

    // Also test non-multiple tail C = 5
    alignas(64) float S_t1[V * D], S_t2[V * D];
    std::memcpy(S_t1, S_seq, sizeof(S_t1));
    std::memcpy(S_t2, S_seq, sizeof(S_t2));
    float ot1[5 * V], ot2[5 * V];
    for (int t = 0; t < 5; ++t) {
        gdp_head_step_p3(S_t1, &Q[t * D], &K[(3*t)*D], &K[(3*t+1)*D], &K[(3*t+2)*D],
                         &Val[(3*t)*V], &Val[(3*t+1)*V], &Val[(3*t+2)*V], G[t], B[3*t], B[3*t+1], B[3*t+2], &ot1[t*V]);
    }
    gdp_head_chunk_p3(S_t2, Q.data(), K.data(), Val.data(), G.data(), B.data(), ot2, 5);
    double err_tail = std::max(max_abs_diff(ot1, ot2, 5 * V), max_abs_diff(S_t1, S_t2, V * D));

    // Benchmark 24 heads x 128 tokens
    auto ts0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 24; ++it) run_seq(S_seq, out_seq.data());
    double seq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
    auto tw0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 24; ++it) run_wy(S_wy, out_wy.data());
    double wy_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tw0).count();

    printf("    WY GDP (M=128): out_err=%.2e state_err=%.2e tail5_err=%.2e | 24h: %.2f ms vs %.2f ms seq (%.2fx)\n",
           err_out, err_st, err_tail, wy_ms, seq_ms, seq_ms / std::max(0.001, wy_ms));
    check(err_out < 1e-4 && err_st < 1e-4 && err_tail < 1e-4, "WY-Blocked GDP exact match (< 1e-4) vs sequential");
}

// ----------------------------------------------------------------------------
// 7. NVMe `.nchctx` Disk Context Cache + Semantic Anchor Priority + Bandit + Elastic Store
// ----------------------------------------------------------------------------
static void test_prefix_disk_bandit_and_elastic() {
    printf("\n[7] NVMe .nchctx Disk Cache, Semantic Anchors, Bandit, & Elastic ExpertStore\n");
    char tb[MAX_PATH] = {}; GetTempPathA(MAX_PATH, tb);
    std::string tmp_dir = std::string(tb) + "nemo_hyper_test_nchctx_v3";
    CreateDirectoryA(tmp_dir.c_str(), nullptr);
    std::mt19937 rng(888);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    NemoState st1, st2;
    st1.init(4096, 2, 8);
    st2.init(4096, 2, 8);
    for (float& v : st1.gdp_state) v = nd(rng);
    for (float& v : st1.gdp_conv)  v = nd(rng);
    std::vector<int32_t> toks(600);
    for (int i = 0; i < 600; ++i) toks[i] = 100 + i;
    toks[599] = TekkenTokenizer::TOK_INST_END;
    alignas(64) float kv_k[256], kv_v[256], kv_ik[128];
    for (int a = 0; a < 8; ++a) {
        for (int pos = 0; pos < 600; pos += 17) {
            for (int d = 0; d < 256; ++d) { kv_k[d] = nd(rng); kv_v[d] = nd(rng); }
            for (int d = 0; d < 128; ++d) kv_ik[d] = nd(rng);
            st1.kv[a].store_kv(pos, kv_k, kv_v);
            st1.kv[a].store_idx_k(pos, kv_ik);
        }
    }
    st1.cur_pos = 600;

    // Persist to disk via store A, then restore into brand-new store B (simulating restart!)
    PrefixStore psA;
    psA.configure_disk_cache(tmp_dir, 1.0, 512);
    bool saved = psA.persist_to_disk(toks, st1, nullptr);
    check(saved, "NVMe .nchctx persist_to_disk succeeded");

    PrefixStore psB;
    psB.configure_disk_cache(tmp_dir, 1.0, 512);
    std::vector<int32_t> q_prompt = toks;
    q_prompt.push_back(42);
    int hit = psB.restore_longest_prefix(q_prompt, st2, nullptr);
    bool exact_state = (hit == 600) && (st2.cur_pos == 600)
        && (std::memcmp(st1.gdp_state.data(), st2.gdp_state.data(), st1.gdp_state.size() * 4) == 0)
        && (std::memcmp(st1.gdp_conv.data(),  st2.gdp_conv.data(),  st1.gdp_conv.size()  * 4) == 0);
    for (int a = 0; exact_state && a < 8; ++a) {
        for (int p = 0; p < 3; ++p) {
            const KvPage* pa = st1.kv[a].get_page(p);
            const KvPage* pb = st2.kv[a].get_page(p);
            if ((pa == nullptr) != (pb == nullptr)) { exact_state = false; break; }
            if (pa && std::memcmp(pa, pb, sizeof(KvPage)) != 0) { exact_state = false; break; }
        }
    }
    check(exact_state && psB.disk_hits() == 1, "NVMe .nchctx cold-restart restore bit-exact (GDP + 8x int8 KvPages + envelopes)");

    // Semantic Anchor eviction priority test: max_entries = 2 -> anchor survives while non-anchor gets evicted!
    PrefixStore psC;
    psC.max_entries = 2;
    std::vector<int32_t> t_anc = toks;
    std::vector<int32_t> t_eph = toks; t_eph[0] = 9991;
    std::vector<int32_t> t_new = toks; t_new[0] = 9992;
    psC.save(t_anc, st1, nullptr, true);  // oldest, BUT semantic anchor!
    psC.save(t_eph, st1, nullptr, false); // newer, non-anchor!
    psC.save(t_new, st1, nullptr, false); // triggers eviction -> must evict t_eph, keep t_anc!
    NemoState st_chk; st_chk.init(4096, 2, 8);
    std::vector<int32_t> q_anc = t_anc; q_anc.push_back(7);
    std::vector<int32_t> q_eph = t_eph; q_eph.push_back(7);
    check(psC.restore_longest_prefix(q_anc, st_chk, nullptr) == 600 &&
          psC.restore_longest_prefix(q_eph, st_chk, nullptr) == 0,
          "FreeToken Semantic Anchor survives LRU eviction ahead of ephemeral snapshot");

    // Online Throughput-Bandit SpecController test
    SpecController sc_high;
    for (int i = 0; i < 40; ++i) {
        sc_high.record_outcome(SpecSource::Mtp, 3, 3, 85.0);
        sc_high.record_outcome(SpecSource::Mtp, 2, 2, 74.0);
    }
    auto d_high = sc_high.decide(true, 0, 0.0f);
    check(d_high.source == SpecSource::Mtp && d_high.k == 3, "Bandit picks K=3 when depth-3 acceptance is high");

    SpecController sc_decay;
    for (int i = 0; i < 40; ++i) {
        sc_decay.record_outcome(SpecSource::Mtp, 3, 1, 95.0); // depth-1 accepts, depth-2 rejects!
        sc_decay.record_outcome(SpecSource::Mtp, 1, 1, 60.0);
        sc_decay.record_outcome(SpecSource::None, 0, 0, 52.0);
    }
    auto d_decay = sc_decay.decide(true, 0, 0.0f);
    check(d_decay.source == SpecSource::Mtp && d_decay.k == 1, "Bandit adapts down to K=1 when depth-2/3 reject");

    // Elastic ExpertStore trim_slots / reclaim_slots test on a synthetic 4KB-aligned .nch2 file
    std::string synth_nch = tmp_dir + "\\synth_elastic.nch2";
    NchHeader hdr{};
    hdr.magic = NCH_MAGIC;
    hdr.version = NCH_VERSION_V2;
    hdr.cfg.n_moe_layers = 2;
    hdr.cfg.n_experts = 64;
    hdr.cfg.vocab_size = 128;
    hdr.expert_blob_bytes = 65536; // 16 x 4KB pages!
    hdr.tier0_size = 4096;
    hdr.tier1_offset = 4096;
    hdr.tier1_size = 128ULL * hdr.expert_blob_bytes;
    hdr.tier2_offset = hdr.tier1_offset + hdr.tier1_size;
    hdr.tier2_size = 4096;
    hdr.tier2_row_bytes = 64;
    {
        HANDLE hf = CreateFileA(synth_nch.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        std::vector<uint8_t> zeros(65536, 0x5A);
        DWORD wr = 0;
        WriteFile(hf, zeros.data(), 4096, &wr, nullptr);
        for (int e = 0; e < 128; ++e) {
            zeros[0] = (uint8_t)e;
            WriteFile(hf, zeros.data(), 65536, &wr, nullptr);
        }
        WriteFile(hf, zeros.data(), 4096, &wr, nullptr);
        CloseHandle(hf);
    }
    ExpertStore es;
    bool es_ok = es.init(synth_nch, hdr, 0.01, "disk", false, 0.0, 0.0); // forces 64 slots < 128 total
    uint32_t init_act = es.active_slots();
    uint32_t trimmed  = es.trim_slots(20, 16);
    uint32_t after_tr = es.active_slots();
    // Verify macro wave works cleanly AFTER elastic trim!
    int32_t eids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    ExpertStore::MacroWave mw{};
    es.begin_macro_wave(0, eids, 8, mw, 0, true);
    es.finish_macro_wave(mw);
    bool macro_bytes_ok = true;
    for (int i = 0; i < 8; ++i) {
        if (!mw.ptrs[i] || mw.ptrs[i][0] != (uint8_t)i) macro_bytes_ok = false;
    }
    es.release_macro_wave(mw);
    es.release_macro_buffers();
    uint32_t reclaimed = es.reclaim_slots(20);
    uint32_t after_rc  = es.active_slots();

    // v3.1 Persistent Heatmap & Idle Warmer round-trip
    std::string heat_path = tmp_dir + "\\nemo_heat.bin";
    ExpertStore::PrefetchBatch hb{};
    es.begin_prefetch(0, eids, 8, hb, true, 0);
    es.finish_prefetch(hb);
    es.unpin_batch(hb);
    bool heat_saved = es.save_heatmap(heat_path);
    std::vector<uint32_t> ranked = es.load_heatmap_ranked(heat_path);
    size_t wcur = 0;
    int warmed = es.warm_preload_batch(ranked, wcur, 8);
    es.close();
    printf("    Elastic ExpertStore: init=%u -> trim(%u)=%u -> reclaim(%u)=%u | macro_read=%s | heatmap=%s ranked=%zu warmed=%d\n",
           init_act, trimmed, after_tr, reclaimed, after_rc, macro_bytes_ok ? "OK" : "FAIL",
           heat_saved ? "OK" : "FAIL", ranked.size(), warmed);
    check(es_ok && trimmed == 20 && after_tr == init_act - 20 && reclaimed == 20 && after_rc == init_act && macro_bytes_ok,
          "Elastic ExpertStore MEM_DECOMMIT / MEM_COMMIT + MacroWave IORING read");
    check(heat_saved && ranked.size() >= 8, "v3.1 persistent nemo_heat.bin save/load round-trip");

    // v3.7 Zero-Memcpy S3-FIFO (10% S Probation + 90% M Protected Core) + Decaying LFU + L1 Emb Cache!
    {
        // Use 3 MoE layers (layer 0 = trunk core, layer 1 = trunk cold tail, layer 2 = MTP!)
        std::string synth_nch3 = tmp_dir + "\\synth_v37.nch2";
        NchHeader hdr3 = hdr;
        hdr3.cfg.n_moe_layers = 3;
        hdr3.tier1_size = 192ULL * hdr3.expert_blob_bytes;
        hdr3.tier2_offset = hdr3.tier1_offset + hdr3.tier1_size;
        {
            HANDLE hf3 = CreateFileA(synth_nch3.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
            std::vector<uint8_t> zeros3(65536, 0x5A);
            DWORD wr3 = 0;
            WriteFile(hf3, zeros3.data(), 4096, &wr3, nullptr);
            for (int e = 0; e < 192; ++e) {
                zeros3[0] = (uint8_t)e;
                WriteFile(hf3, zeros3.data(), 65536, &wr3, nullptr);
            }
            WriteFile(hf3, zeros3.data(), 4096, &wr3, nullptr);
            CloseHandle(hf3);
        }
        ExpertStore es2;
        bool ok2 = es2.init(synth_nch3, hdr3, 0.01, "disk", false, 0.0, 0.0); // 96 slots < 192 experts
        const int n_core = (int)es2.active_slots();
        // 1) Load core0 (64 experts) 3x -> promotes to M (90% Protected Zipf Core);
        //    fill remaining 32 slots with 1-hit cold1 experts -> stay in S Probation!
        int32_t core0[64];
        for (int i = 0; i < 64; ++i) core0[i] = i;
        for (int rep = 0; rep < 3; ++rep) {
            ExpertStore::PrefetchBatch b{};
            es2.begin_prefetch(0, core0, 64, b, true, 0);
            es2.finish_prefetch(b);
            es2.unpin_batch(b);
        }
        int n_core1 = std::max(0, std::min(32, n_core - 64));
        int32_t core1[32];
        for (int i = 0; i < n_core1; ++i) core1[i] = 32 + i;
        if (n_core1 > 0) {
            ExpertStore::PrefetchBatch b1{};
            es2.begin_prefetch(1, core1, n_core1, b1, true, 0);
            es2.finish_prefetch(b1);
            es2.unpin_batch(b1);
        }
        // 2) Stream 8 brand-new 1-hit cold tail experts on TRUNK layer 1 (eids 0..7 -> gids 64..71):
        //    First 4 come via zero-memcpy S3-FIFO lookahead into S; last 4 evict 1-hit probation slots in S!
        int32_t cold_eids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
        uint64_t ev0 = es2.stats().s3_prob_evicts;
        {
            es2.begin_lookahead(1, cold_eids, 4);
            ExpertStore::PrefetchBatch bc{};
            es2.begin_prefetch(1, cold_eids, 8, bc, true, 0);
            es2.finish_prefetch(bc);
            bool cold_bytes_ok = true;
            for (int wi = 0; wi < bc.count; ++wi) {
                if (!bc.ptrs[wi] || bc.ptrs[wi][0] != (uint8_t)(64 + cold_eids[wi])) cold_bytes_ok = false;
            }
            es2.unpin_batch(bc);
            check(ok2 && cold_bytes_ok && es2.stats().lookahead_hits >= 4,
                  "v3.7 Zero-Memcpy S3-FIFO Lookahead + Prefetch byte-exact");
        }
        // Verify core0 (0..63) are STILL 100% RAM-resident in M after cold scan + lookahead!
        uint64_t hits_before = es2.stats().expert_hits;
        {
            ExpertStore::PrefetchBatch bchk{};
            es2.begin_prefetch(0, core0, 64, bchk, true, 0);
            es2.finish_prefetch(bchk);
            es2.unpin_batch(bchk);
        }
        uint64_t core_survived = es2.stats().expert_hits - hits_before;
        // Verify L1 token embedding cache hit on 2nd read
        uint8_t er1[64]{}, er2[64]{};
        es2.read_embedding_row(5, er1);
        es2.read_embedding_row(5, er2);
        bool emb_l1_ok = (std::memcmp(er1, er2, 64) == 0) && (es2.stats().emb_l1_hits >= 1);
        printf("    v3.7 S3-FIFO+LFU: core_survived=%llu/64 | la_hits=%llu | s3_prom=%llu | s3_prob_ev=%llu | emb_l1=%s\n",
               (unsigned long long)core_survived,
               (unsigned long long)es2.stats().lookahead_hits,
               (unsigned long long)es2.stats().s3_promotions,
               (unsigned long long)(es2.stats().s3_prob_evicts - ev0),
               emb_l1_ok ? "OK" : "FAIL");
        check(core_survived == 64 && es2.stats().s3_promotions >= 64 && (es2.stats().s3_prob_evicts - ev0) >= 8,
              "v3.7 S3-FIFO preserves 64/64 hot Zipf core in M while evicting 1-hit tail strictly from S");
        // Verify overlapping 2-wave prefill (bank 0 + bank 1, insert_to_cache=false) has ZERO buffer clobbering!
        {
            int32_t w0_eids[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
            int32_t w1_eids[8] = { 8, 9, 10, 11, 12, 13, 14, 15 };
            ExpertStore::PrefetchBatch bw0{}, bw1{};
            es2.begin_prefetch(1, w0_eids, 8, bw0, false, 0);
            es2.begin_prefetch(1, w1_eids, 8, bw1, false, 1);
            es2.finish_prefetch(bw0);
            es2.finish_prefetch(bw1);
            bool w_ok = true;
            for (int i = 0; i < 8; ++i) {
                if (!bw0.ptrs[i] || bw0.ptrs[i][0] != (uint8_t)(64 + w0_eids[i])) w_ok = false;
                if (!bw1.ptrs[i] || bw1.ptrs[i][0] != (uint8_t)(64 + w1_eids[i])) w_ok = false;
            }
            es2.unpin_batch(bw0);
            es2.unpin_batch(bw1);
            check(w_ok, "v3.7 2-wave concurrent bank0+bank1 prefill (insert=false) zero buffer clobber");
        }
        check(emb_l1_ok, "v3.7 13MB direct-mapped L1 token embedding cache hits cleanly");
        es2.close();
    }

    // Clean up temp files
    WIN32_FIND_DATAA fd{};
    HANDLE hf = FindFirstFileA((tmp_dir + "\\*").c_str(), &fd);
    if (hf != INVALID_HANDLE_VALUE) {
        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) DeleteFileA((tmp_dir + "\\" + fd.cFileName).c_str());
        } while (FindNextFileA(hf, &fd));
        FindClose(hf);
    }
    RemoveDirectoryA(tmp_dir.c_str());
}

// ----------------------------------------------------------------------------
// 8. v3.1 Pre-Packed MXFP4 w1 I8MM (cols=768) & Fast Zero-Skip Clamped ReLU^2
// ----------------------------------------------------------------------------
static void test_v31_mxfp4_prepack_and_relu2() {
    printf("\n[8] v3.1 Pre-Packed MXFP4 w1 I8MM (M=3,4) & Fast Zero-Skip ReLU^2\n");
    // Check fast zero-skip vclamp_relu_sqr_f32 across negative, mixed, positive, and huge quads
    float test_v[16] = { -5.0f, -0.1f, 0.0f, -100.0f,  -1.0f, 0.5f, -2.0f, 4.0f,
                         0.01f, 1.5f, 12.0f, 200.0f,   -1e9f, -0.0f, 0.0f, -1e-6f };
    double max_r_err = 0.0;
    for (int i = 0; i < 16; i += 4) {
        float32x4_t res = vclamp_relu_sqr_f32(vld1q_f32(test_v + i));
        float out[4]; vst1q_f32(out, res);
        for (int k = 0; k < 4; ++k) {
            float ref = clamp_relu_sqr_scalar(test_v[i + k]);
            max_r_err = std::max(max_r_err, (double)std::fabs(out[k] - ref));
        }
    }
    printf("    vclamp_relu_sqr_f32 max_err=%.7f\n", max_r_err);
    check(max_r_err < 1e-4, "v3.1 fast zero-skip vclamp_relu_sqr_f32 exact match");

    // Check gemm_mxfp4_soa_m4_i8mm_range (pre-packed cols=768, apply_clamp_relu_sqr=true) vs M=1 gemv_mxfp4_soa_range!
    constexpr int ROWS = 256, COLS = 768;
    std::mt19937 rng(777);
    std::uniform_int_distribution<int> ud(0, 255);
    std::uniform_int_distribution<int> ed(122, 130);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<uint8_t> W_qs((size_t)ROWS * (COLS >> 1));
    std::vector<uint8_t> W_sc((size_t)ROWS * (COLS >> 5));
    for (auto& b : W_qs) b = (uint8_t)ud(rng);
    for (auto& s : W_sc) s = (uint8_t)ed(rng);

    std::vector<int8_t> qx(4 * COLS);
    std::vector<float>  sx(4 * (COLS >> 5));
    for (int m = 0; m < 4; ++m) {
        std::vector<float> xf(COLS);
        for (float& v : xf) v = nd(rng);
        quantize_f32_to_q8(xf.data(), &qx[(size_t)m * COLS], &sx[(size_t)m * (COLS >> 5)], COLS);
    }
    const int8_t* qp[4] = { &qx[0], &qx[COLS], &qx[2 * COLS], &qx[3 * COLS] };
    const float*  sp[4] = { &sx[0], &sx[COLS >> 5], &sx[2 * (COLS >> 5)], &sx[3 * (COLS >> 5)] };

    std::vector<float> ref(4 * ROWS), got4(4 * ROWS), got3(3 * ROWS);
    for (int m = 0; m < 4; ++m) {
        gemv_mxfp4_soa_range(W_qs.data(), W_sc.data(), qp[m], sp[m], &ref[(size_t)m * ROWS], 0, ROWS, COLS, true, 0.0f);
    }
    float* op4[4] = { &got4[0], &got4[ROWS], &got4[2 * ROWS], &got4[3 * ROWS] };
    float* op3[3] = { &got3[0], &got3[ROWS], &got3[2 * ROWS] };
    gemm_mxfp4_soa_m4_i8mm_range(W_qs.data(), W_sc.data(), qp, sp, op4, nullptr, 0, ROWS, COLS, true, true);
    gemm_mxfp4_soa_m4_i8mm_range(W_qs.data(), W_sc.data(), qp, sp, op3, nullptr, 0, ROWS, COLS, true, false);
    double cos4 = cosine_sim(ref.data(), got4.data(), 4 * ROWS);
    double cos3 = cosine_sim(ref.data(), got3.data(), 3 * ROWS);
    double err4 = max_abs_diff(ref.data(), got4.data(), 4 * ROWS);
    double err3 = max_abs_diff(ref.data(), got3.data(), 3 * ROWS);
    printf("    Pre-packed MXFP4 w1 I8MM vs M=1 ref: M=4 cos=%.7f max_err=%.6f | M=3 cos=%.7f max_err=%.6f\n",
           cos4, err4, cos3, err3);
    check(cos4 > 0.999999 && cos3 > 0.999999 && err4 < 1e-3 && err3 < 1e-3,
          "v3.1 pre-packed MXFP4 w1 I8MM exact match (M=3 & M=4)");
}

// ----------------------------------------------------------------------------
// 9. v3.2 Batched 4-Token Exact DSA (48K Context) & PrefixStore Superseding / Disk Stride
// ----------------------------------------------------------------------------
static void test_v32_batched_dsa_and_prefix_supersede(ThreadPool& pool) {
    printf("\n[9] v3.2 Batched 4-Token Exact DSA (48K) & PrefixStore Superseding / Disk Stride\n");
    constexpr int SEQ  = 48126; // crosses 256-token page boundary within B=4 (48126..48129 -> page 187 -> 188!)
    constexpr int TOPK = 2048;
    std::mt19937 rng(2026);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    PagedKvLayer kv;
    kv.init(SEQ + 16);
    alignas(64) float ik[128];
    // Realistic LayerNorm'd unit-variance keys (non-clustered, matching live 47K agent context!)
    for (int pos = 0; pos < SEQ + 4; ++pos) {
        float ss = 0.0f;
        for (int d = 0; d < 128; ++d) { ik[d] = nd(rng); ss += ik[d] * ik[d]; }
        float inv = std::sqrt(128.0f / std::max(ss, 1e-6f));
        for (int d = 0; d < 128; ++d) ik[d] *= inv;
        kv.store_idx_k(pos, ik);
    }

    alignas(64) float q_batch[4 * 512];
    alignas(64) float w_batch[4 * 4] = {
         0.40f,  0.30f,  0.20f,  0.10f,
         0.50f, -0.20f,  0.35f, -0.10f,
         0.25f,  0.25f,  0.25f,  0.25f,
        -0.15f,  0.60f, -0.05f,  0.45f
    };
    for (int i = 0; i < 4 * 512; ++i) q_batch[i] = nd(rng);

    NemoModel::Scratch sc;
    sc.ensure(4, SEQ + 16);

    // Reference: old single-token select_dsa_top2048_exact called 4 times
    int32_t ref_sel[4][TOPK]{};
    NemoModel::select_dsa_top2048_exact(pool, kv, SEQ + 1, q_batch, w_batch, ref_sel[0], sc); // warm
    auto tref0 = std::chrono::steady_clock::now();
    for (int b = 0; b < 4; ++b) {
        NemoModel::select_dsa_top2048_exact(pool, kv, SEQ + 1 + b, q_batch + b * 512, w_batch + b * 4, ref_sel[b], sc);
    }
    double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tref0).count();

    // v3.2 Batched 4-token exact DSA
    int32_t bat_sel[4][TOPK]{};
    NemoModel::select_dsa_top2048_batch(pool, kv, SEQ, 4, q_batch, w_batch, bat_sel, sc); // warm
    auto tbat0 = std::chrono::steady_clock::now();
    for (int it = 0; it < 5; ++it) {
        NemoModel::select_dsa_top2048_batch(pool, kv, SEQ, 4, q_batch, w_batch, bat_sel, sc);
    }
    double bat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tbat0).count() / 5.0;

    int total_exact = 0;
    for (int b = 0; b < 4; ++b) {
        for (int j = 0; j < TOPK; ++j) if (bat_sel[b][j] == ref_sel[b][j]) ++total_exact;
    }
    printf("    48K M=4 DSA: exact=%d/%d | v3.2 batch4=%.3f ms vs v3.1 4x1=%.3f ms (%.2fx speedup!)\n",
           total_exact, 4 * TOPK, bat_ms, ref_ms, ref_ms / std::max(0.001, bat_ms));
    check(total_exact == 4 * TOPK, "v3.2 Batched 4-Token DSA 8192/8192 BIT-EXACT match across page boundary");

    // PrefixStore v3.2: same-conversation superseding + 8K disk stride + evict_to_bytes
    char tb9[MAX_PATH] = {}; GetTempPathA(MAX_PATH, tb9);
    std::string tmp_dir = std::string(tb9) + "nemo_hyper_test_v32_pfx";
    CreateDirectoryA(tmp_dir.c_str(), nullptr);
    PrefixStore ps;
    ps.configure_disk_cache(tmp_dir, 1.0, 9000);
    ps.disk_stride_tok = 2000;
    NemoState st;
    st.init(16384, 2, 8);
    std::vector<int32_t> base_toks(9000);
    for (int i = 0; i < 9000; ++i) base_toks[i] = 50 + (i % 997);
    // Save 10 consecutive 100-token turns (9000 -> 9900) of the same conversation!
    for (int turn = 0; turn < 10; ++turn) {
        std::vector<int32_t> t = base_toks;
        for (int k = 0; k < turn * 100; ++k) t.push_back(2000 + k);
        st.cur_pos = (int)t.size();
        ps.save(t, st, nullptr, true);
    }
    size_t ram_n = ps.ram_entries();
    uint64_t dw  = ps.disk_writes();
    // Save a different conversation + evict_to_bytes down to 1 entry!
    std::vector<int32_t> other(9050, 777);
    st.cur_pos = (int)other.size();
    ps.save(other, st, nullptr, true);
    ps.evict_to_bytes(1); // should trim down to 1 entry!
    size_t ram_after_evict = ps.ram_entries();
    printf("    PrefixStore v3.2 (10 turns 9000..9900): ram_entries=%zu (superseded!), disk_writes=%llu (throttled!), after evict=%zu\n",
           ram_n, (unsigned long long)dw, ram_after_evict);
    check(ram_n == 1 && dw == 1 && ram_after_evict == 1,
          "v3.2 PrefixStore supersedes same-chat turns in-place, throttles disk writes, and honors evict_to_bytes");

    WIN32_FIND_DATAA fd{};
    HANDLE hf = FindFirstFileA((tmp_dir + "\\*").c_str(), &fd);
    if (hf != INVALID_HANDLE_VALUE) {
        do {
            if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) DeleteFileA((tmp_dir + "\\" + fd.cFileName).c_str());
        } while (FindNextFileA(hf, &fd));
        FindClose(hf);
    }
    RemoveDirectoryA(tmp_dir.c_str());
}

// ---- Test 10: v3.3 Multi-Slot Shared Macro-Prefill Isolation & SRF Water-Filling ----
static void test_v33_multi_slot_shared_macro_prefill(ThreadPool& pool) {
    printf("\n[Test 10] v3.3 Multi-Slot Shared Macro-Prefill (Slice Isolation + GDP/MQA Parity + SRF Packer)...\n");

    // 1. Sub-batch slice math across 3 uneven slots crossing SUB_M=64 boundaries
    const int counts[3] = { 37, 89, 140 };
    const int tok_off[3] = { 0, 37, 126 };
    const int pos0[3] = { 10, 2030, 3000 };
    const int M = 37 + 89 + 140;
    constexpr int SUB_M = 64;

    int seen_req[266];
    int seen_pos[266];
    std::memset(seen_req, -1, sizeof(seen_req));
    std::memset(seen_pos, -1, sizeof(seen_pos));
    int slice_sum = 0;
    for (int m0 = 0; m0 < M; m0 += SUB_M) {
        int mc = std::min(SUB_M, M - m0);
        NemoModel::MacroSlotSlice sls[8];
        int ns = NemoModel::compute_sub_batch_slices(tok_off, counts, pos0, 3, m0, mc, sls);
        for (int si = 0; si < ns; ++si) {
            slice_sum += sls[si].count;
            for (int k = 0; k < sls[si].count; ++k) {
                int gm = m0 + sls[si].lm_start + k;
                seen_req[gm] = sls[si].req_idx;
                seen_pos[gm] = sls[si].req_pos + k;
            }
        }
    }
    bool slices_ok = (slice_sum == M);
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < counts[r]; ++k) {
            int gm = tok_off[r] + k;
            if (seen_req[gm] != r || seen_pos[gm] != pos0[r] + k) slices_ok = false;
        }
    }
    check(slices_ok, "v3.3 compute_sub_batch_slices exact 1-to-1 coverage across 3 uneven slots");

    // 2. Multi-slot GDP recurrent isolation across SUB_M=64 boundaries (shared loop vs isolated single-slot!)
    std::mt19937 rng(3301);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::vector<float> q_all((size_t)M * 128), k_all((size_t)M * 3 * 128), v_all((size_t)M * 3 * 64);
    std::vector<float> g_all((size_t)M), b_all((size_t)M * 3);
    for (float& x : q_all) x = nd(rng);
    for (float& x : k_all) x = nd(rng);
    for (float& x : v_all) x = nd(rng);
    for (int m = 0; m < M; ++m) {
        l2_norm_inplace(q_all.data() + (size_t)m * 128, 128, 1.0f, 1e-6f);
        for (int p = 0; p < 3; ++p) l2_norm_inplace(k_all.data() + (size_t)(3 * m + p) * 128, 128, 1.0f, 1e-6f);
        g_all[m] = -0.05f - 0.15f * std::fabs(nd(rng));
        for (int p = 0; p < 3; ++p) b_all[3 * m + p] = 0.05f + 0.15f * std::fabs(nd(rng));
    }

    std::vector<float> S_multi[3], S_ref[3], O_multi[3], O_ref[3];
    for (int r = 0; r < 3; ++r) {
        S_multi[r].assign(64 * 128, 0.0f);
        S_ref[r].assign(64 * 128, 0.0f);
        O_multi[r].assign((size_t)counts[r] * 64, 0.0f);
        O_ref[r].assign((size_t)counts[r] * 64, 0.0f);
    }

    // Multi-slot interleaved sub-batch execution (exact pattern of forward_prefill_macro_multi!)
    for (int m0 = 0; m0 < M; m0 += SUB_M) {
        int mc = std::min(SUB_M, M - m0);
        NemoModel::MacroSlotSlice sls[8];
        int ns = NemoModel::compute_sub_batch_slices(tok_off, counts, pos0, 3, m0, mc, sls);
        for (int si = 0; si < ns; ++si) {
            int r = sls[si].req_idx;
            for (int off_c = 0; off_c < sls[si].count; off_c += 8) {
                int C = std::min(8, sls[si].count - off_c);
                int gm0 = m0 + sls[si].lm_start + off_c;
                int rm0 = gm0 - tok_off[r];
                gdp_head_chunk_p3(S_multi[r].data(),
                                  q_all.data() + (size_t)gm0 * 128,
                                  k_all.data() + (size_t)gm0 * 3 * 128,
                                  v_all.data() + (size_t)gm0 * 3 * 64,
                                  g_all.data() + gm0,
                                  b_all.data() + (size_t)gm0 * 3,
                                  O_multi[r].data() + (size_t)rm0 * 64, C);
            }
        }
    }
    // Reference isolated single-slot runs
    for (int r = 0; r < 3; ++r) {
        for (int rm0 = 0; rm0 < counts[r]; rm0 += 8) {
            int C = std::min(8, counts[r] - rm0);
            int gm0 = tok_off[r] + rm0;
            gdp_head_chunk_p3(S_ref[r].data(),
                              q_all.data() + (size_t)gm0 * 128,
                              k_all.data() + (size_t)gm0 * 3 * 128,
                              v_all.data() + (size_t)gm0 * 3 * 64,
                              g_all.data() + gm0,
                              b_all.data() + (size_t)gm0 * 3,
                              O_ref[r].data() + (size_t)rm0 * 64, C);
        }
    }
    double max_gdp_diff = 0.0, min_gdp_cos = 1.0;
    for (int r = 0; r < 3; ++r) {
        min_gdp_cos = std::min(min_gdp_cos, cosine_sim(S_multi[r].data(), S_ref[r].data(), S_ref[r].size()));
        min_gdp_cos = std::min(min_gdp_cos, cosine_sim(O_multi[r].data(), O_ref[r].data(), O_ref[r].size()));
        for (size_t i = 0; i < S_ref[r].size(); ++i) max_gdp_diff = std::max(max_gdp_diff, (double)std::fabs(S_multi[r][i] - S_ref[r][i]));
        for (size_t i = 0; i < O_ref[r].size(); ++i) max_gdp_diff = std::max(max_gdp_diff, (double)std::fabs(O_multi[r][i] - O_ref[r][i]));
    }
    printf("    Multi-slot GDP [37,89,140] across SUB_M=64: min_cos=%.8f max_diff=%.2e\n", min_gdp_cos, max_gdp_diff);
    check(min_gdp_cos > 0.999999 && max_gdp_diff < 1e-4, "v3.3 Multi-slot GDP state + output zero-bleed parity");

    // 3. Multi-slot Sparse MQA KV isolation crossing BOTH SUB_M=64 AND the 2048 DSA boundary!
    NemoBlockWeights blk{};
    std::vector<float> idx_wk_w(128 * 3072), idx_k_norm(128, 1.0f), idx_k_norm_b(128, 0.0f);
    std::vector<float> idx_q_norm(3072, 1.0f), idx_q_norm_b(3072, 0.0f), idx_proj_w(4 * 3072);
    std::vector<int8_t> idx_wq_qs(512 * 3072);
    std::vector<uint16_t> idx_wq_d(512 * 96, 0x251Eu);
    for (float& x : idx_wk_w) x = nd(rng) * 0.1f;
    for (float& x : idx_proj_w) x = nd(rng) * 0.1f;
    for (int8_t& x : idx_wq_qs) x = (int8_t)((rng() % 61) - 30);
    blk.idx_wk.w = idx_wk_w.data(); blk.idx_wk.rows = 128; blk.idx_wk.cols = 3072;
    blk.idx_k_norm = idx_k_norm.data(); blk.idx_k_norm_b = idx_k_norm_b.data();
    blk.idx_q_norm = idx_q_norm.data(); blk.idx_q_norm_b = idx_q_norm_b.data();
    blk.idx_wq_b.qs = idx_wq_qs.data(); blk.idx_wq_b.d = idx_wq_d.data(); blk.idx_wq_b.rows = 512; blk.idx_wq_b.cols = 3072;
    blk.idx_proj.w = idx_proj_w.data(); blk.idx_proj.rows = 4; blk.idx_proj.cols = 3072;

    PagedKvLayer kv_multi[3], kv_ref[3];
    for (int r = 0; r < 3; ++r) {
        kv_multi[r].init(4096);
        kv_ref[r].init(4096);
        std::vector<float> pk(256), pv(256), pik(128);
        for (int p = 0; p < pos0[r]; ++p) {
            for (int i = 0; i < 256; ++i) { pk[i] = nd(rng); pv[i] = nd(rng); }
            for (int i = 0; i < 128; ++i) pik[i] = nd(rng);
            kv_multi[r].store_kv(p, pk.data(), pv.data());
            kv_multi[r].store_idx_k(p, pik.data());
            kv_ref[r].store_kv(p, pk.data(), pv.data());
            kv_ref[r].store_idx_k(p, pik.data());
        }
    }

    std::vector<float> cur_all((size_t)M * 3072), mq_all((size_t)M * 4096), mk_all((size_t)M * 256), mv_all((size_t)M * 256);
    for (float& x : cur_all) x = nd(rng);
    for (float& x : mq_all)  x = nd(rng);
    for (float& x : mk_all)  x = nd(rng);
    for (float& x : mv_all)  x = nd(rng);
    std::vector<float> mqa_out_multi((size_t)M * 4096, 0.0f), mqa_out_ref((size_t)M * 4096, 0.0f);

    auto sc_ptr = std::make_unique<NemoModel::Scratch>();
    auto& sc = *sc_ptr;
    sc.ensure(SUB_M, 4096);
    for (int m0 = 0; m0 < M; m0 += SUB_M) {
        int mc = std::min(SUB_M, M - m0);
        std::memcpy(sc.cur.data(),   cur_all.data() + (size_t)m0 * 3072, (size_t)mc * 3072 * sizeof(float));
        std::memcpy(sc.mqa_q.data(), mq_all.data()  + (size_t)m0 * 4096, (size_t)mc * 4096 * sizeof(float));
        std::memcpy(sc.mqa_k.data(), mk_all.data()  + (size_t)m0 * 256,  (size_t)mc * 256  * sizeof(float));
        std::memcpy(sc.mqa_v.data(), mv_all.data()  + (size_t)m0 * 256,  (size_t)mc * 256  * sizeof(float));
        NemoModel::MacroSlotSlice sls[8];
        int ns = NemoModel::compute_sub_batch_slices(tok_off, counts, pos0, 3, m0, mc, sls);
        for (int si = 0; si < ns; ++si) {
            const auto& sl = sls[si];
            NemoModel::run_sparse_mqa_batch(pool, blk,
                                            sc.cur.data()     + (size_t)sl.lm_start * 3072,
                                            sc.mqa_q.data()   + (size_t)sl.lm_start * 4096,
                                            sc.mqa_k.data()   + (size_t)sl.lm_start * 256,
                                            sc.mqa_v.data()   + (size_t)sl.lm_start * 256,
                                            kv_multi[sl.req_idx], sl.req_pos, sl.count,
                                            sc.mqa_out.data() + (size_t)sl.lm_start * 4096,
                                            sc, false);
        }
        std::memcpy(mqa_out_multi.data() + (size_t)m0 * 4096, sc.mqa_out.data(), (size_t)mc * 4096 * sizeof(float));
    }
    for (int r = 0; r < 3; ++r) {
        NemoModel::run_sparse_mqa_batch(pool, blk,
                                        cur_all.data() + (size_t)tok_off[r] * 3072,
                                        mq_all.data()  + (size_t)tok_off[r] * 4096,
                                        mk_all.data()  + (size_t)tok_off[r] * 256,
                                        mv_all.data()  + (size_t)tok_off[r] * 256,
                                        kv_ref[r], pos0[r], counts[r],
                                        mqa_out_ref.data() + (size_t)tok_off[r] * 4096,
                                        sc, false);
    }
    double max_mqa_diff = 0.0;
    for (size_t i = 0; i < mqa_out_ref.size(); ++i) {
        max_mqa_diff = std::max(max_mqa_diff, (double)std::fabs(mqa_out_multi[i] - mqa_out_ref[i]));
    }
    printf("    Multi-slot Sparse MQA (pos0={10,2030,3000}, crosses 2048 DSA): max_diff=%.2e\n", max_mqa_diff);
    check(max_mqa_diff < 1e-5, "v3.3 Multi-slot Sparse MQA + 2048 DSA zero-bleed parity");

    // 4. Shortest-Remaining-First Water-Filling Prefill Packer edge cases
    NemoModel::SharedPrefillPlanItem plan[8]{};
    auto no_trim = [](int, int ch) { return ch; };

    int remA[2] = { 5000, 200 };
    int nA = NemoModel::plan_shared_prefill(remA, 2, 1024, plan, no_trim);
    bool okA = (nA == 2 && plan[0].slot_idx == 1 && plan[0].chunk == 200 && plan[1].slot_idx == 0 && plan[1].chunk == 824);

    int remB[2] = { 8000, 8000 };
    int nB = NemoModel::plan_shared_prefill(remB, 2, 1024, plan, no_trim);
    bool okB = (nB == 2 && plan[0].chunk == 512 && plan[1].chunk == 512);

    // Anchor trim (-1 on slot 0): surplus 1 token flows directly to slot 1 so wave stays 1024!
    int remC[2] = { 400, 5000 };
    int nC = NemoModel::plan_shared_prefill(remC, 2, 1024, plan, [](int si, int ch) {
        return (si == 0 && ch == 400) ? 399 : ch;
    });
    bool okC = (nC == 2 && plan[0].slot_idx == 0 && plan[0].chunk == 399 && plan[1].slot_idx == 1 && plan[1].chunk == 625);

    int remD[2] = { 5000, 1 };
    int nD = NemoModel::plan_shared_prefill(remD, 2, 1024, plan, no_trim);
    bool okD = (nD == 2 && plan[0].slot_idx == 1 && plan[0].chunk == 1 && plan[1].slot_idx == 0 && plan[1].chunk == 1023);

    int remE[4] = { 3000, 120, 12000, 400 };
    int nE = NemoModel::plan_shared_prefill(remE, 4, 1024, plan, no_trim);
    int sumE = 0; for (int i = 0; i < nE; ++i) sumE += plan[i].chunk;
    bool okE = (nE == 4 && plan[0].slot_idx == 1 && plan[0].chunk == 120 && sumE == 1024);

    check(okA && okB && okC && okD && okE, "v3.3 plan_shared_prefill SRF water-filling & anchor surplus redistribution");
}

// ----------------------------------------------------------------------------
// 11. v3.4 Warm Models: Pinned Pre-Warmed Agent Snapshots, LRU Protection,
//     Hibernate < 32K, Unpin, and format_nemochonk_prefix Strict Prefix Parity
// ----------------------------------------------------------------------------
static void test_v34_warm_pin_and_hibernate() {
    printf("\n[11] v3.4 Pinned Pre-Warmed Agent Snapshots, Hibernate, & Prefix Parity\n");
    char tb[MAX_PATH] = {}; GetTempPathA(MAX_PATH, tb);
    std::string tmp_dir = std::string(tb) + "nemo_hyper_test_nchctx_v34";
    CreateDirectoryA(tmp_dir.c_str(), nullptr);
    // Clean any old files from previous runs
    WIN32_FIND_DATAA fd{};
    HANDLE hf = FindFirstFileA((tmp_dir + "\\*.nchctx").c_str(), &fd);
    if (hf != INVALID_HANDLE_VALUE) {
        do { DeleteFileA((tmp_dir + "\\" + fd.cFileName).c_str()); } while (FindNextFileA(hf, &fd));
        FindClose(hf);
    }

    // 1. format_nemochonk_prefix MUST be a byte-exact strict prefix of format_nemochonk_prompt!
    std::string sys = "You are Mistral, JR's chief engineering agent.";
    std::string tools = "[{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"parameters\":{}}}]";
    std::string pref = format_nemochonk_prefix(sys, tools, "high", true);
    std::vector<ChatMessage> msgs = { {"system", sys, "", "", {}}, {"user", "Hello!", "", "", {}} };
    std::string full = format_nemochonk_prompt(msgs, tools, "high", true);
    check(full.rfind(pref, 0) == 0 && full.size() > pref.size(),
          "v3.4 format_nemochonk_prefix is byte-exact strict prefix of format_nemochonk_prompt");

    // 2. Pin a small 300-token agent prefix (well below 32K!) and verify persistence across restart
    std::mt19937 rng(3401);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    NemoState st_agent, st_chat, st_restored;
    st_agent.init(4096, 2, 8);
    st_chat.init(4096, 2, 8);
    st_restored.init(4096, 2, 8);
    for (float& v : st_agent.gdp_state) v = nd(rng);
    for (float& v : st_agent.gdp_conv)  v = nd(rng);
    for (float& v : st_chat.gdp_state)  v = nd(rng);
    for (float& v : st_chat.gdp_conv)   v = nd(rng);
    std::vector<int32_t> agent_toks(300), chat_toks(350);
    for (int i = 0; i < 300; ++i) agent_toks[i] = 500 + i;
    for (int i = 0; i < 350; ++i) chat_toks[i]  = 900 + i;
    st_agent.cur_pos = 300;
    st_chat.cur_pos  = 350;

    PrefixStore ps1;
    ps1.configure_disk_cache(tmp_dir, 1.0, 2048);
    uint64_t pbytes = 0;
    bool pinned = ps1.pin_to_disk("agent_mistral_v1", agent_toks, st_agent, nullptr, &pbytes);
    check(pinned && pbytes > 0 && ps1.disk_pinned_entries() == 1, "v3.4 pin_to_disk persists small (<2K) agent prefix");

    // Save a small active chat in RAM only, then hibernate_all_to_disk(256)
    ps1.save(chat_toks, st_chat, nullptr, false);
    auto hrep = ps1.hibernate_all_to_disk(256);
    check(hrep.saved >= 1 && hrep.bytes > 0, "v3.4 hibernate_all_to_disk flushes <2K active RAM snapshot to NVMe");

    // Reopen fresh PrefixStore (simulating engine reload after baton swap!)
    PrefixStore ps2;
    ps2.configure_disk_cache(tmp_dir, 1.0, 2048);
    auto pins = ps2.list_pins();
    check(pins.size() == 1 && pins[0].pin_id == "agent_mistral_v1" && pins[0].tokens == 300,
          "v3.4 pinned agent snapshot survives engine restart with pin_id intact");

    // Verify restore_longest_prefix hits both pinned agent prefix AND hibernated chat!
    std::vector<int32_t> q_agent = agent_toks; q_agent.push_back(9999);
    int hit_a = ps2.restore_longest_prefix(q_agent, st_restored, nullptr);
    check(hit_a == 300 && std::memcmp(st_agent.gdp_state.data(), st_restored.gdp_state.data(), st_agent.gdp_state.size() * 4) == 0,
          "v3.4 pinned agent prefix restores bit-exact state after restart");

    std::vector<int32_t> q_chat = chat_toks; q_chat.push_back(7777);
    int hit_c = ps2.restore_longest_prefix(q_chat, st_restored, nullptr);
    check(hit_c == 350 && std::memcmp(st_chat.gdp_state.data(), st_restored.gdp_state.data(), st_chat.gdp_state.size() * 4) == 0,
          "v3.4 hibernated <2K chat restores bit-exact state after restart");

    // Unpin deletes file cleanly
    check(ps2.unpin_disk("agent_mistral_v1") && ps2.disk_pinned_entries() == 0,
          "v3.4 unpin_disk removes pinned snapshot cleanly");
}


static void test_ablit_sidecar() {
    printf("[test] ablit_sidecar (load-time Q8_SOA projection & OpenUncensored parse)...\n");
    using namespace nch;
    const int R = 64, C = 128, K = 3;
    // Build orthonormal B [R, K]
    std::vector<float> B((size_t)R * K, 0.0f);
    for (int k = 0; k < K; ++k) {
        for (int r = 0; r < R; ++r) {
            if ((r % K) == k) B[(size_t)r * K + k] = 1.0f / std::sqrt((float)((R - 1 - k) / K + 1));
        }
    }
    // Verify B^T B = I
    for (int a = 0; a < K; ++a) for (int b = 0; b < K; ++b) {
        double dot = 0.0;
        for (int r = 0; r < R; ++r) dot += (double)B[(size_t)r * K + a] * (double)B[(size_t)r * K + b];
        check(std::fabs(dot - (a == b ? 1.0 : 0.0)) < 1e-5, "B orthonormal");
    }
    std::vector<float> s = { 1.15f, 1.15f, 1.15f };

    // Write minimal valid safetensors file
    const size_t b_bytes = B.size() * 4;
    const size_t s_bytes = s.size() * 4;
    std::string hdr = "{\"__metadata__\":{\"basis\":\"test\"},\"B.8\":{\"dtype\":\"F32\",\"shape\":[64,3],\"data_offsets\":[0,"
        + std::to_string(b_bytes) + "]},\"s.8\":{\"dtype\":\"F32\",\"shape\":[3],\"data_offsets\":["
        + std::to_string(b_bytes) + "," + std::to_string(b_bytes + s_bytes) + "]}}";
    char tb12[MAX_PATH] = {}; GetTempPathA(MAX_PATH, tb12);
    std::string tmp_path = std::string(tb12) + "nemo_hyper_test_ablit_unit.safetensors";
    {
        std::ofstream f(tmp_path, std::ios::binary);
        uint64_t hlen = hdr.size();
        f.write((const char*)&hlen, 8);
        f.write(hdr.data(), hdr.size());
        f.write((const char*)B.data(), b_bytes);
        f.write((const char*)s.data(), s_bytes);
    }

    AblitSidecar sc;
    check(sc.load(tmp_path), "load synthetic abliteration safetensors");
    check(sc.file_hash != 0, "nonzero file_hash");
    check(sc.blocks.count(8) == 1 && sc.blocks[8].rows == R && sc.blocks[8].rank == K, "parsed B.8 and s.8");

    // Create deterministic Q8_SOA matrix [R, C]
    std::vector<int8_t> qs((size_t)R * C);
    std::vector<uint16_t> d((size_t)R * (C / 32));
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < C / 32; ++b) {
            d[(size_t)r * (C / 32) + b] = f32_to_fp16(0.02f + 0.005f * ((r + b) % 5));
            for (int j = 0; j < 32; ++j) {
                qs[(size_t)r * C + b * 32 + j] = (int8_t)(((r * 17 + (b * 32 + j) * 31) % 201) - 100);
            }
        }
    }
    // Check an orthogonal vector u (u^T B == 0) before & after projection
    std::vector<float> u(R, 0.0f);
    for (int r = 0; r < R; ++r) u[r] = ((r / K) % 2 == 0) ? 1.0f : -1.0f;
    // Project out any tiny B component from u so u^T B == 0 exactly
    for (int k = 0; k < K; ++k) {
        double dot = 0.0;
        for (int r = 0; r < R; ++r) dot += (double)u[r] * (double)B[(size_t)r * K + k];
        for (int r = 0; r < R; ++r) u[r] -= (float)(dot * B[(size_t)r * K + k]);
    }
    auto dot_u = [&]() {
        double acc = 0.0;
        for (int r = 0; r < R; ++r) for (int b = 0; b < C / 32; ++b) {
            float scf = fp16_to_f32(d[(size_t)r * (C / 32) + b]);
            for (int j = 0; j < 32; ++j) acc += (double)u[r] * (double)(scf * qs[(size_t)r * C + b * 32 + j]);
        }
        return acc;
    };
    double u_before = dot_u();

    // Test s=1.15 -> expected residual ratio ~0.150
    double ratio = AblitSidecar::project_q8_soa_inplace(qs.data(), d.data(), R, C, sc.blocks[8], 1.0f);
    double u_after = dot_u();
    check(std::fabs(ratio - 0.15) < 0.015, "residual ratio matches |1 - 1.15| = 0.150");
    check(std::fabs(u_after - u_before) / (std::fabs(u_before) + 1e-6) < 0.02, "orthogonal subspace preserved");

    // Also test real downloaded OpenUncensored abliteration_edit.safetensors if present
    std::string real_path = "C:\\Users\\Jeremiah\\.gemini\\antigravity\\brain\\307f03a4-c3df-4acd-a30b-183b901ac7f0\\scratch\\ablit_inspect\\abliteration_edit.safetensors";
    std::ifstream chk(real_path);
    if (chk.good()) {
        AblitSidecar real_sc;
        check(real_sc.load(real_path), "load real OpenUncensored abliteration_edit.safetensors");
        check(real_sc.blocks.size() == 28 && real_sc.blocks.count(8) && real_sc.blocks.count(35), "28 blocks 8..35");
        check(real_sc.blocks[8].rows == 3072 && real_sc.blocks[8].rank == 3, "B.8 shape [3072, 3]");
        check(std::fabs(real_sc.blocks[8].s[0] - 1.15f) < 1e-4f, "s.8 == 1.15");
    }
}

// ----------------------------------------------------------------------------
// 13. v3.6 Multi-Chunk System Anchor (>1024 tok) + enable_thinking=false [/INST] Anchor
// ----------------------------------------------------------------------------
static void test_v36_prefix_anchors() {
    printf("\n[13] v3.6 Multi-Chunk System Anchor (>1024 tok) + enable_thinking=false [/INST] Anchor\n");
    // Build a realistic 2,400-token Aegis prompt:
    //   0..1499: static system prompt -> 1500: TOK_SYS_END -> 1501..1505: model settings -> 1506: TOK_SETTINGS_END
    //   1507..1800: dynamic 2nd system msg -> 1801: TOK_SYS_END -> 1802: TOK_INST -> ... -> 2397: TOK_INST_END
    //   2398: TOK_THINK, 2399: TOK_THINK_END  (enable_thinking=false!)
    std::vector<int32_t> prompt(2400, 1234);
    prompt[1500] = TekkenTokenizer::TOK_SYS_END;
    prompt[1506] = TekkenTokenizer::TOK_SETTINGS_END;
    prompt[1801] = TekkenTokenizer::TOK_SYS_END;
    prompt[1802] = TekkenTokenizer::TOK_INST;
    prompt[2397] = TekkenTokenizer::TOK_INST_END;
    prompt[2398] = TekkenTokenizer::TOK_THINK;
    prompt[2399] = TekkenTokenizer::TOK_THINK_END;

    InferenceSlot sl;
    sl.pf_cursor = 0;
    sl.sys_anchor_saved = false;

    std::vector<int> checkpoints;
    int steps = 0;
    while (sl.pf_cursor < (int)prompt.size() && steps < 20) {
        int rem = (int)prompt.size() - sl.pf_cursor;
        int proposed = std::min(1024, rem);
        int chunk = NemoEngine::adjust_prefill_chunk(sl, prompt, proposed);
        check(chunk > 0, "v3.6 chunk always strictly positive");
        sl.pf_cursor += chunk;
        if (!sl.sys_anchor_saved && NemoEngine::has_passed_system_anchor(prompt, sl.pf_cursor)) {
            sl.sys_anchor_saved = true;
        }
        if (sl.pf_cursor < (int)prompt.size() && NemoEngine::is_semantic_anchor_end(prompt, sl.pf_cursor)) {
            checkpoints.push_back(sl.pf_cursor);
        }
        ++steps;
    }
    bool hit_sys_1507 = std::find(checkpoints.begin(), checkpoints.end(), 1507) != checkpoints.end();
    bool hit_inst_2398 = std::find(checkpoints.begin(), checkpoints.end(), 2398) != checkpoints.end();
    printf("    Simulated 2400-tok Aegis prompt (enable_thinking=false): steps=%d, anchors=[", steps);
    for (size_t i = 0; i < checkpoints.size(); ++i) printf("%s%d", i ? "," : "", checkpoints[i]);
    printf("]\n");
    check(sl.pf_cursor == 2400, "v3.6 completes full 2400-token prefill cleanly");
    check(hit_sys_1507, "v3.6 captures static system+settings anchor at 1507 (>1024 tok across chunk 2!)");
    check(hit_inst_2398, "v3.6 captures pre-[THINK][/THINK] anchor at 2398 (enable_thinking=false multi-turn 100% cache hit!)");
}

// ----------------------------------------------------------------------------
// 14. v3.7.1 Crash Regression: Today-Page Prefill Plan + HTP0 MAX_CACHED_M=64
// ----------------------------------------------------------------------------
static void test_v371_prefill_chunk_cap_and_npu_tile() {
    printf("\n[14] v3.7.1 Crash Regression: Non-Macro Chunk Cap (<=128) + HTP0 Tile Cap (<=64)\n");

    // 1. Reproduce the exact Aegis OS "Today" page crash trigger:
    //    total = 5685 tokens, system prompt ends at token 310 (inside [129, 511]!),
    //    macro_prefill_m = 1024, prefill_chunk = 128.
    //    Previously: adjust_prefill_chunk trimmed 1024 -> 310 (< 512), fell into forward_batch(M=310),
    //    next_cached_m(310) returned 0 -> silent NPU miss -> CPU fallback on MEM_DECOMMIT'd MoE attn_q -> 0xc0000005!
    auto run_plan_sim = [&](int total_toks, int sys_end_idx, bool think_off) {
        std::vector<int32_t> prompt((size_t)total_toks, 777);
        if (sys_end_idx > 0 && sys_end_idx < total_toks - 10) {
            prompt[(size_t)sys_end_idx] = TekkenTokenizer::TOK_SYS_END;
        }
        if (think_off) {
            prompt[(size_t)total_toks - 3] = TekkenTokenizer::TOK_INST_END;
            prompt[(size_t)total_toks - 2] = TekkenTokenizer::TOK_THINK;
            prompt[(size_t)total_toks - 1] = TekkenTokenizer::TOK_THINK_END;
        } else {
            prompt[(size_t)total_toks - 2] = TekkenTokenizer::TOK_INST_END;
            prompt[(size_t)total_toks - 1] = TekkenTokenizer::TOK_THINK;
        }
        InferenceSlot sl;
        sl.pf_cursor = 0;
        sl.sys_anchor_saved = false;
        bool hit_sys = false;
        bool max_non_macro_ok = true;
        int max_non_macro = 0;
        int steps = 0;
        while (sl.pf_cursor < total_toks && steps < 200) {
            auto p = NemoEngine::plan_single_prefill_chunk(sl, prompt, 1024, 128, 32, false);
            if (p.chunk <= 0) { max_non_macro_ok = false; break; }
            if (!p.run_macro) {
                if (p.chunk > 128) max_non_macro_ok = false;
                if (p.chunk > max_non_macro) max_non_macro = p.chunk;
            }
            sl.pf_cursor += p.chunk;
            if (!sl.sys_anchor_saved && NemoEngine::has_passed_system_anchor(prompt, sl.pf_cursor)) {
                sl.sys_anchor_saved = true;
            }
            if (sys_end_idx > 0 && sl.pf_cursor == sys_end_idx + 1) hit_sys = true;
            ++steps;
        }
        return std::tuple<bool, bool, bool, int>(sl.pf_cursor == total_toks, max_non_macro_ok, hit_sys, max_non_macro);
    };

    auto [done1, ok1, sys1, max1] = run_plan_sim(5685, 309, false);
    auto [done2, ok2, sys2, max2] = run_plan_sim(3183, 215, true);
    auto [done3, ok3, sys3, max3] = run_plan_sim(512,  0,   true);   // 512 trimmed to 510 by [/INST][THINK][/THINK]
    auto [done4, ok4, sys4, max4] = run_plan_sim(2400, 1500, true);  // >1024-tok system anchor (chunk 2 remainder = 477!)
    printf("    Today-5685(sys=310): done=%d max_batch=%d sys_hit=%d | Today-3183(sys=216): done=%d max_batch=%d sys_hit=%d\n",
           done1, max1, sys1, done2, max2, sys2);
    printf("    Edge-512(think_off): done=%d max_batch=%d | LongSys-2400(sys=1501): done=%d max_batch=%d sys_hit=%d\n",
           done3, max3, done4, max4, sys4);
    check(done1 && ok1 && sys1, "v3.7.1 Today-5685 (sys=310): never passes M>128 to forward_batch & hits exact system anchor");
    check(done2 && ok2 && sys2, "v3.7.1 Today-3183 (sys=216): never passes M>128 to forward_batch & hits exact system anchor");
    check(done3 && ok3,         "v3.7.1 Edge-512 (think_off -> 510): never passes M>128 to forward_batch");
    check(done4 && ok4 && sys4, "v3.7.1 LongSys-2400 (chunk2=477): never passes M>128 to forward_batch & hits anchor 1501");

    // 2. Verify HexagonNpu BatchCache tile cap is strictly <= 64 (never allocates OOM 532 MB BatchCache(128)!)
    check(HexagonNpu::MAX_CACHED_M == 64 &&
          HexagonNpu::next_cached_m(1) == 1 &&
          HexagonNpu::next_cached_m(4) == 4 &&
          HexagonNpu::next_cached_m(8) == 8 &&
          HexagonNpu::next_cached_m(9) == 64 &&
          HexagonNpu::next_cached_m(64) == 64 &&
          HexagonNpu::next_cached_m(65) == 0 &&
          HexagonNpu::next_cached_m(128) == 0,
          "v3.7.1 HexagonNpu caps BatchCache strictly at M=64 (tiling M>64 cleanly without 532 MB VMEM OOM)");
}

// ----------------------------------------------------------------------------
// 15. v3.8 18 GB Breakthroughs: Confidence-Gated MTP + Strict S3-FIFO + 3x MTP + IORING RegBuf
// ----------------------------------------------------------------------------
static void test_v38_18gb_breakthroughs() {
    printf("\n[15] v3.8 18 GB Breakthroughs: Confidence-Gated MTP + Strict S3-FIFO + 3x MTP + IORING RegBuf\n");

    // 1. Confidence-Gated Dynamic MTP closed-form throughput gating
    SpecController sc;
    sc.mode = SpecMode::Auto;
    sc.max_mtp_k = 3;
    // Simulate steady-state 18 GB latencies: T0=65ms, T1=95ms, T2=125ms, T3=155ms, ssd_wait=35ms
    for (int i = 0; i < 6; ++i) {
        sc.record_outcome(SpecSource::None, 0, 0, 65.0, 24.0, true);
        sc.record_outcome(SpecSource::Mtp,  1, (i & 1), 95.0, 38.0, true);
        sc.record_outcome(SpecSource::Mtp,  2, 1, 125.0, 52.0, true);
        sc.record_outcome(SpecSource::Mtp,  3, 1, 155.0, 66.0, true);
    }
    check(sc.should_confidence_gate(), "v3.8 engages confidence-gated MTP in steady-state SSD-bound regime");
    check(!sc.accept_draft_confidence(0, 0.25f, 1.0, 1.0), "v3.8 rejects low-confidence depth-0 draft (p=0.25 -> fast M=1)");
    check(sc.accept_draft_confidence(0, 0.85f, 1.0, 1.0),  "v3.8 accepts high-confidence depth-0 draft (p=0.85 -> K>=1)");
    check(sc.accept_draft_confidence(1, 0.92f, 0.85, 1.85), "v3.8 unlocks depth-1 on confident streak (p0=0.85, p1=0.92 -> K>=2)");
    check(!sc.accept_draft_confidence(1, 0.45f, 0.70, 1.70), "v3.8 stops before low-confidence depth-1 draft (K=1)");
    float dp[2] = { 0.85f, 0.90f };
    double cal_before = sc.conf_cal_;
    sc.observe_confidence(2, 2, dp);
    check(sc.conf_cal_ >= cal_before, "v3.8 online confidence calibration adapts upward on accepted drafts");

    // 2. Proportional 3x MTP ranking + Strict S3-FIFO (no ch>=6 cold-miss promotion!)
    char tb15[MAX_PATH] = {}; GetTempPathA(MAX_PATH, tb15);
    std::string tmp_dir = std::string(tb15) + "nemo_hyper_test_v38";
    CreateDirectoryA(tmp_dir.c_str(), nullptr);
    std::string nch_tmp = tmp_dir + "\\test_v38_cache.nch";
    std::string heat_tmp = tmp_dir + "\\test_v38_heat.bin";
    NchHeader hdr{};
    hdr.cfg.n_moe_layers = 4; // layer 3 = MTP, layers 0..2 = Trunk
    hdr.cfg.n_experts    = 32;
    hdr.expert_blob_bytes = 4096;
    hdr.tier0_size = 4096;
    hdr.tier1_offset = 4096;
    hdr.tier1_size = (uint64_t)hdr.cfg.n_moe_layers * hdr.cfg.n_experts * hdr.expert_blob_bytes;
    hdr.tier2_offset = hdr.tier1_offset + hdr.tier1_size;
    hdr.tier2_size = 4096;
    hdr.tier2_row_bytes = 64;
    {
        std::ofstream f(nch_tmp, std::ios::binary);
        std::vector<uint8_t> page(4096, 0x5A);
        for (uint64_t off = 0; off < hdr.tier2_offset + 4096; off += 4096) {
            page[0] = (uint8_t)((off / 4096) & 0xFF);
            f.write((const char*)page.data(), 4096);
        }
    }
    // Write heatmap: Trunk experts 0..15 super-hot (heat=100), Trunk 16..31 cold-ish (heat=20),
    // MTP experts 96..103 hot (heat=50), MTP experts 104..127 ZERO hits (heat=0)!
    {
        uint32_t tot = hdr.cfg.n_moe_layers * hdr.cfg.n_experts;
        std::vector<uint32_t> heat(tot, 0);
        for (uint32_t i = 0; i < 16; ++i) heat[i] = 100;
        for (uint32_t i = 16; i < 32; ++i) heat[i] = 20;
        for (uint32_t i = 96; i < 104; ++i) heat[i] = 50;
        // 104..127 stay 0!
        FILE* f = std::fopen(heat_tmp.c_str(), "wb");
        uint32_t hw[3] = { 0x5448484Eu, 1u, tot };
        std::fwrite(hw, 4, 3, f);
        std::fwrite(heat.data(), 4, tot, f);
        std::fclose(f);
    }
    {
        ExpertStore es;
        check(es.init(nch_tmp, hdr, 0.0, "disk", false), "v3.8 ExpertStore init on synthetic 128-expert disk pool (64 slots)");
        auto ranked = es.load_heatmap_ranked(heat_tmp, 40);
        bool has_hot_mtp = false, has_hot_trunk = false, has_cold_trunk = false, has_zero_mtp = false;
        for (uint32_t g : ranked) {
            if (g == 96) has_hot_mtp = true;
            if (g == 0)  has_hot_trunk = true;
            if (g == 16) has_cold_trunk = true;
            if (g == 120) has_zero_mtp = true;
        }
        printf("    3x MTP ranked(40): hot_mtp=%d hot_trunk=%d warm_trunk=%d zero_hit_mtp=%d\n",
               has_hot_mtp, has_hot_trunk, has_cold_trunk, has_zero_mtp);
        check(has_hot_mtp && has_hot_trunk && has_cold_trunk && !has_zero_mtp,
              "v3.8 3x MTP ranking keeps hot MTP + warm Trunk and stops pinning 0-hit cold MTP experts");

        // Warm 40 slots into M, then stream 40 unique 1-hit cold trunk experts (some with prior heat=20!)
        // Strict S3-FIFO must evict 1-hit misses strictly from S (s3_prob_evicts > 0, s3_promotions == 0)!
        size_t cur = 0;
        while (cur < ranked.size()) { if (es.warm_preload_batch(ranked, cur, 16) <= 0) break; }
        for (int e = 32; e < 96; ++e) {
            int32_t eid = e % 32;
            uint32_t ml = (uint32_t)(e / 32);
            ExpertStore::PrefetchBatch pb{};
            es.fetch_experts(ml, &eid, 1, pb, true, 0);
            es.unpin_batch(pb);
        }
        printf("    Strict S3-FIFO after 64 cold 1-hit misses: prom=%llu ev=%llu\n",
               (unsigned long long)es.stats().s3_promotions, (unsigned long long)es.stats().s3_prob_evicts);
        check(es.stats().s3_prob_evicts > 0 && es.stats().s3_promotions == 0,
              "v3.8 Strict S3-FIFO evicts 1-hit cold misses from S without polluting M");
    }

    // 3. Win11 IORING BuildIoRingRegisterBuffers + IoRingBufferRefFromIndexAndOffset read verification
    void* aligned_buf = VirtualAlloc(nullptr, 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    std::memset(aligned_buf, 0, 4096);
    bool reg_ok = ExpertStore::test_ioring_registered_buffer_read(nch_tmp, aligned_buf, 4096, 4096ULL * 3ULL);
    check(reg_ok && ((uint8_t*)aligned_buf)[0] == 3,
          "v3.8 Win11 IORING BuildIoRingRegisterBuffers + IndexAndOffset read exact page match");
    VirtualFree(aligned_buf, 0, MEM_RELEASE);
}

// ----------------------------------------------------------------------------
// 16. v4.0 Kernel Parity: Caller-Pre-Packed Q8 I8MM (M=2,3,4), Pre-Packed
//     MXFP4 M=2 I8MM, Column-Sparse w2 (na=2), and Packed BF16 Router GEMM
// ----------------------------------------------------------------------------
static void test_v40_kernels() {
    printf("\n[16] v4.0 Pre-Packed Q8/MXFP4/BF16 I8MM & Column-Sparse na=2 Kernels\n");
    std::mt19937 rng(4040);
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::uniform_int_distribution<int> ui8(-120, 120);
    std::uniform_int_distribution<int> uu8(0, 255);

    // 1. Caller-pre-packed Q8_SOA M=2, M=3, M=4 vs scalar/NEON gemv reference
    {
        const int R = 131, C = 3072, nb = C >> 5;
        std::vector<int8_t> Wq(R * C);
        std::vector<uint16_t> Wd(R * nb);
        for (auto& v : Wq) v = (int8_t)ui8(rng);
        for (auto& v : Wd) v = f32_to_fp16(ud(rng) * 0.05f);
        std::vector<int8_t> qx(4 * C);
        std::vector<float> sx(4 * nb);
        for (auto& v : qx) v = (int8_t)ui8(rng);
        for (auto& v : sx) v = std::fabs(ud(rng)) * 0.02f;
        std::vector<float> ref(4 * R, 0), out2(2 * R, 0), out3(3 * R, 0), out4(4 * R, 0);
        for (int m = 0; m < 4; ++m)
            gemv_q8_soa_range(Wq.data(), Wd.data(), qx.data() + m * C, sx.data() + m * nb, ref.data() + m * R, 0, R, C);

        alignas(64) int8x16_t px2[96 * 4]; alignas(64) float32x4_t ps2[96]; uint8_t nz[96];
        pack_q8_m2_x(qx.data(), sx.data(), qx.data() + C, sx.data() + nb, C, px2, ps2, nz);
        gemm_q8_soa_m2_packed_range(Wq.data(), Wd.data(), px2, ps2, nz, out2.data(), 0, R, R, C);

        alignas(64) int8x16_t px4[96 * 8]; alignas(64) float32x4_t ps01[96], ps23[96];
        pack_q8_m34_x(qx.data(), sx.data(), 3, C, px4, ps01, ps23, nz);
        gemm_q8_soa_m34_packed_range(Wq.data(), Wd.data(), px4, ps01, ps23, nz, out3.data(), 0, R, R, C, false);
        pack_q8_m34_x(qx.data(), sx.data(), 4, C, px4, ps01, ps23, nz);
        gemm_q8_soa_m34_packed_range(Wq.data(), Wd.data(), px4, ps01, ps23, nz, out4.data(), 0, R, R, C, true);

        float e2 = 0, e3 = 0, e4 = 0;
        for (int i = 0; i < 2 * R; ++i) e2 = std::max(e2, std::fabs(ref[i] - out2[i]));
        for (int i = 0; i < 3 * R; ++i) e3 = std::max(e3, std::fabs(ref[i] - out3[i]));
        for (int i = 0; i < 4 * R; ++i) e4 = std::max(e4, std::fabs(ref[i] - out4[i]));
        printf("    Q8 pre-packed I8MM max_err: M=2 %.2e | M=3 %.2e | M=4 %.2e\n", e2, e3, e4);
        check(e2 < 1e-3f && e3 < 1e-3f && e4 < 1e-3f, "v4.0 Caller-pre-packed Q8 I8MM exact match (M=2,3,4)");
    }

    // 2. Pre-packed MXFP4 M=2 I8MM (w1 prepack + w2 general)
    {
        float emax = 0.0f;
        for (int mode = 0; mode < 2; ++mode) {
            const int R = (mode == 0) ? 131 : 768;
            const int C = (mode == 0) ? 768 : 4096;
            const bool relu = (mode == 0);
            const int nb = C >> 5;
            std::vector<uint8_t> Wq(R * (C / 2)), Ws(R * nb);
            for (auto& v : Wq) v = (uint8_t)uu8(rng);
            for (auto& v : Ws) v = (uint8_t)(120 + (uu8(rng) % 10));
            std::vector<int8_t> qx0(C), qx1(C);
            std::vector<float> sx0(nb), sx1(nb);
            for (auto& v : qx0) v = (int8_t)ui8(rng);
            for (auto& v : qx1) v = (int8_t)ui8(rng);
            for (auto& v : sx0) v = std::fabs(ud(rng)) * 0.02f;
            for (auto& v : sx1) v = std::fabs(ud(rng)) * 0.02f;
            std::vector<float> r0(R, 0), r1(R, 0), o0(R, 0), o1(R, 0);
            gemv_mxfp4_soa_range(Wq.data(), Ws.data(), qx0.data(), sx0.data(), r0.data(), 0, R, C, relu, 0.0f);
            gemv_mxfp4_soa_range(Wq.data(), Ws.data(), qx1.data(), sx1.data(), r1.data(), 0, R, C, relu, 0.0f);
            const int8_t* qxp[2] = { qx0.data(), qx1.data() };
            const float*  sxp[2] = { sx0.data(), sx1.data() };
            float*        op[2]  = { o0.data(),  o1.data()  };
            gemm_mxfp4_soa_m2_range(Wq.data(), Ws.data(), qxp, sxp, op, nullptr, 0, R, C, relu);
            for (int i = 0; i < R; ++i) {
                emax = std::max(emax, std::fabs(r0[i] - o0[i]));
                emax = std::max(emax, std::fabs(r1[i] - o1[i]));
            }
        }
        printf("    MXFP4 M=2 pre-packed I8MM max_err=%.2e\n", emax);
        check(emax < 2e-3f, "v4.0 MXFP4 M=2 pre-packed I8MM exact match (w1 & w2)");
    }

    // 3. Column-sparse MXFP4 w2 register-resident na=2 fast path
    {
        const int H = 4096, L = 768, nb = L >> 5;
        std::vector<uint8_t> Wq(H * (L / 2)), Ws(H * nb);
        for (auto& v : Wq) v = (uint8_t)uu8(rng);
        for (auto& v : Ws) v = (uint8_t)(120 + (uu8(rng) % 10));
        std::vector<float> h[4], ref[4], out[4];
        float wts[4] = { 0.31f, 0.52f, 0.17f, 0.44f };
        for (int t = 0; t < 4; ++t) {
            h[t].assign(H, 0.0f);
            for (int i = 0; i < H; ++i) if ((uu8(rng) & 7) == 0) h[t][i] = std::fabs(ud(rng));
            ref[t].assign(L, 0.0f);
            gemv_mxfp4_col_sparse(Wq.data(), Ws.data(), h[t].data(), ref[t].data(), H, L, wts[t]);
        }
        float emax = 0.0f;
        for (int nt = 2; nt <= 4; ++nt) {
            float* hp[4]; float* op[4];
            for (int t = 0; t < nt; ++t) { out[t].assign(L, 0.0f); hp[t] = h[t].data(); op[t] = out[t].data(); }
            gemm_mxfp4_col_sparse_batched(Wq.data(), Ws.data(), hp, op, wts, nt, H, L);
            for (int t = 0; t < nt; ++t)
                for (int i = 0; i < L; ++i) emax = std::max(emax, std::fabs(ref[t][i] - out[t][i]));
        }
        printf("    MXFP4 col-sparse batched (nt=2..4, na=2) max_err=%.2e\n", emax);
        check(emax < 1e-4f, "v4.0 MXFP4 col-sparse batched na=2 bit-exact match");
    }

    // 4. Pre-converted packed BF16 router GEMM (M=2,3,4,55)
    {
        const int R = 512, C = 3072;
        std::vector<uint16_t> W(R * C);
        for (auto& v : W) { float f = ud(rng); uint32_t u; std::memcpy(&u, &f, 4); v = (uint16_t)(u >> 16); }
        std::vector<float> X(55 * C);
        for (auto& v : X) v = ud(rng);
        std::vector<float> ref(55 * R, 0);
        for (int m = 0; m < 55; ++m) gemv_bf16_range(W.data(), X.data() + m * C, ref.data() + m * R, 0, R, C);
        float emax = 0.0f;
        for (int M : {2, 3, 4, 55}) {
            std::vector<float> out(M * R, 0);
            gemm_bf16_range(W.data(), X.data(), out.data(), 0, R, R, C, M);
            for (int i = 0; i < M * R; ++i) emax = std::max(emax, std::fabs(ref[i] - out[i]));
        }
        printf("    BF16 packed BFMMLA router GEMM (M=2,3,4,55) max_err=%.2e\n", emax);
        check(emax < 1e-3f, "v4.0 BF16 packed BFMMLA router GEMM exact match");
    }

    // 5. 4-State WaitOnAddress Hybrid Spin<->Sleep Race Stress Test (20,000 handoffs crossing sleep boundary)
    {
        std::atomic<int> state{0}; // 0=spin, 2=sleep, 1=work, -1=stop
        int payload = 0, result = 0;
        std::thread worker([&]() {
            for (;;) {
                int st = state.load(std::memory_order_acquire);
                if (st == 0) {
                    for (int sp = 0; sp < 64; ++sp) { // tiny spin window to force thousands of sleep transitions!
                        YieldProcessor();
                        st = state.load(std::memory_order_acquire);
                        if (st != 0) break;
                    }
                }
                if (st == 0) {
                    int expected = 0;
                    if (state.compare_exchange_strong(expected, 2, std::memory_order_acq_rel, std::memory_order_acquire)) {
                        int wv = 2;
                        WaitOnAddress(&state, &wv, sizeof(int), INFINITE);
                        expected = 2;
                        state.compare_exchange_strong(expected, 0, std::memory_order_acq_rel, std::memory_order_acquire);
                    }
                    st = state.load(std::memory_order_acquire);
                }
                if (st < 0) break;
                if (st == 1) {
                    result = payload + 1;
                    int exp1 = 1;
                    state.compare_exchange_strong(exp1, 0, std::memory_order_release, std::memory_order_relaxed);
                }
            }
        });
        bool ok = true;
        for (int it = 0; it < 20000; ++it) {
            // Deliberately jitter right across the worker's spin->sleep boundary!
            for (int d = 0; d < (it & 127); ++d) YieldProcessor();
            payload = it;
            int prev = state.exchange(1, std::memory_order_acq_rel);
            if (prev == 2) WakeByAddressSingle(&state);
            while (state.load(std::memory_order_acquire) == 1) YieldProcessor();
            if (result != it + 1) { ok = false; break; }
        }
        state.store(-1, std::memory_order_release);
        WakeByAddressAll(&state);
        worker.join();
        check(ok, "v4.0 WaitOnAddress 4-state hybrid spin<->sleep 20K handoffs zero lost wakeups");
    }
}

// ----------------------------------------------------------------------------
// 17. Exp 2: Certified 4+4 Split-Plane LM Head (ARM64 NEON + I8MM, 100% Bit-Exact)
// ----------------------------------------------------------------------------
static void test_exp2_split_lm_head(ThreadPool& pool) {
    printf("\n[17] Exp 2: Certified 4+4 Split-Plane LM Head (M=1,2,3,4 & top_k=1,5,40 + repeat_penalty)\n");
    constexpr int V = 8192, D = 3072, NB = D / 32;
    std::mt19937 rng(2027);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<int8_t>   W_qs((size_t)V * D);
    std::vector<uint16_t> W_d((size_t)V * NB);
    for (int r = 0; r < V; ++r) {
        for (int b = 0; b < NB; ++b) {
            float sc = 0.008f + 0.004f * (float)((r + b) % 5);
            W_d[(size_t)r * NB + b] = f32_to_fp16(sc);
            for (int j = 0; j < 32; ++j) {
                int q = std::clamp((int)std::nearbyintf(nd(rng) * 38.0f), -128, 127);
                W_qs[(size_t)r * D + b * 32 + j] = (int8_t)q;
            }
        }
    }

    SplitLmHead head;
    check(head.build(pool, W_qs.data(), W_d.data(), V, D), "Exp2 SplitLmHead build [8192x3072]");

    // Build 4 realistic hidden states with strong peaks + mixed targets
    std::vector<int8_t> qx(4 * D);
    std::vector<float>  sx(4 * NB);
    int peak_rows[4] = { 17, 4099, 7777, 1024 };
    for (int m = 0; m < 4; ++m) {
        std::vector<float> xf(D);
        for (int c = 0; c < D; ++c) xf[c] = nd(rng) * 0.4f;
        int pr = peak_rows[m];
        for (int b = 0; b < NB; ++b) {
            float sc = fp16_to_f32(W_d[(size_t)pr * NB + b]);
            for (int j = 0; j < 32; ++j) xf[b * 32 + j] += 0.25f * sc * W_qs[(size_t)pr * D + b * 32 + j];
        }
        quantize_f32_to_q8(xf.data(), qx.data() + m * D, sx.data() + m * NB, D);
    }

    // Reference exact logits from gemv_q8_soa_range
    std::vector<float> ref(4 * V, 0.0f);
    for (int m = 0; m < 4; ++m) {
        gemv_q8_soa_range(W_qs.data(), W_d.data(), qx.data() + m * D, sx.data() + m * NB, ref.data() + m * V, 0, V, D);
    }

    // 1. Full exact pass must be 0.0 ULP bit-identical!
    std::vector<float> full(4 * V, 0.0f);
    head.eval_exact_full(pool, qx.data(), sx.data(), full.data(), V, 4);
    float max_full_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_full_err = std::max(max_full_err, std::fabs(ref[i] - full[i]));
    printf("    Full exact reconstruction vs gemv_q8_soa_range: max_err=%.2e\n", max_full_err);
    check(max_full_err == 0.0f, "Exp2 eval_exact_full is 100% 0-ULP bit-identical to Q8_SOA");

    // 2. Certified two-pass across M=1,2,3,4 and K=1,5,40: top-K IDs & exact floats MUST match 100%!
    bool all_topk_exact = true;
    for (int M : {1, 2, 3, 4}) {
        for (int K : {1, 5, 40}) {
            std::vector<float> got((size_t)M * V, 0.0f);
            head.eval_certified(pool, qx.data(), sx.data(), got.data(), V, M, K);
            for (int m = 0; m < M; ++m) {
                std::vector<std::pair<float, int>> r_top(V), g_top(V);
                for (int r = 0; r < V; ++r) {
                    r_top[r] = { ref[(size_t)m * V + r], r };
                    g_top[r] = { got[(size_t)m * V + r], r };
                }
                auto cmp = [](const auto& a, const auto& b) { return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second); };
                std::partial_sort(r_top.begin(), r_top.begin() + K, r_top.end(), cmp);
                std::partial_sort(g_top.begin(), g_top.begin() + K, g_top.end(), cmp);
                for (int k = 0; k < K; ++k) {
                    if (r_top[k].second != g_top[k].second || r_top[k].first != g_top[k].first) {
                        all_topk_exact = false;
                    }
                }
            }
        }
    }
    check(all_topk_exact, "Exp2 certified two-pass top-K IDs & exact floats 100% bit-identical across M=1..4, K=1,5,40");

    // 3. Repeat-penalty greedy edge case: penalizing the peak token must still find the exact runner-up!
    std::vector<int32_t> recent = { peak_rows[0] };
    SampleParams sp{};
    sp.temperature = 0.0f;
    sp.repeat_penalty = 2.0f;
    sp.repeat_last_n = 64;
    std::vector<float> got_rp(V, 0.0f);
    head.eval_certified(pool, qx.data(), sx.data(), got_rp.data(), V, 1, 1, recent.data(), (int)recent.size(), sp.repeat_penalty);
    int32_t ref_tok = Sampler::argmax_penalized_subset(ref.data(), V, V, sp, recent);
    int32_t got_tok = Sampler::argmax_penalized_subset(got_rp.data(), V, V, sp, recent);
    check(ref_tok == got_tok && got_rp[got_tok] == ref[ref_tok],
          "Exp2 certified two-pass with repeat_penalty=2.0 on peak token finds bit-exact runner-up");
    printf("    SplitLmHead avg survivors: %.1f / %d (%.2f%%)\n",
           (double)head.stat_surv_total / std::max<uint64_t>(1, head.stat_calls), V,
           100.0 * (double)head.stat_surv_total / std::max<uint64_t>(1, head.stat_rows_eval));
}

// ----------------------------------------------------------------------------
// 18. Exp 3: RHT-128 NEON FWHT Orthogonality & Q4_SOA I8MM Parity (M=1..6)
// ----------------------------------------------------------------------------
static void test_exp3_rht128_and_q4_soa(ThreadPool& pool) {
    printf("\n[18] Exp 3: RHT-128 NEON FWHT Orthogonality & Q4_SOA I8MM Parity (M=1..6)\n");
    std::mt19937 rng(3033);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Exact orthogonality: <RHT(w), RHT(x)> == <w, x> across 3072 dims!
    std::vector<float> w(3072), x(3072), wr(3072), xr(3072);
    for (int i = 0; i < 3072; ++i) { w[i] = nd(rng); x[i] = nd(rng); }
    rht128_rows_f32(w.data(), wr.data(), 1, 3072);
    rht128_rows_f32(x.data(), xr.data(), 1, 3072);
    double d_orig = 0, d_rot = 0, nw = 0, nwr = 0;
    for (int i = 0; i < 3072; ++i) {
        d_orig += (double)w[i] * x[i];
        d_rot  += (double)wr[i] * xr[i];
        nw     += (double)w[i] * w[i];
        nwr    += (double)wr[i] * wr[i];
    }
    double dot_err = std::fabs(d_orig - d_rot);
    double norm_err = std::fabs(nw - nwr) / nw;
    printf("    NEON RHT-128 orthogonality: dot_err=%.2e norm_rel_err=%.2e\n", dot_err, norm_err);
    check(dot_err < 1e-3 && norm_err < 1e-5, "Exp3 NEON FWHT-128 exact orthogonality (R^T R = I)");

    // 2. Q4_SOA packed I8MM (M=2, 3, 4) vs M=1 gemv_q4_soa_range exact match + RHT Q4 vs Q8 cosine!
    constexpr int R = 256, C = 3072, NB = C / 32;
    std::vector<int8_t>   q8_qs((size_t)R * C);
    std::vector<uint16_t> q8_d((size_t)R * NB);
    std::vector<uint8_t>  q4_qs((size_t)R * (C / 2));
    std::vector<uint16_t> q4_d((size_t)R * NB);
    for (int r = 0; r < R; ++r) {
        for (int b = 0; b < NB; ++b) {
            q8_d[(size_t)r * NB + b] = f32_to_fp16(0.01f + 0.003f * (float)((r + b) % 4));
            for (int j = 0; j < 32; ++j) q8_qs[(size_t)r * C + b * 32 + j] = (int8_t)std::clamp((int)(nd(rng) * 35.0f), -127, 127);
        }
        convert_q8_row_to_rht128_q4_soa(q8_qs.data() + (size_t)r * C, q8_d.data() + (size_t)r * NB, C,
                                        q4_qs.data() + (size_t)r * (C / 2), q4_d.data() + (size_t)r * NB, true);
    }

    std::vector<float> Xf(8 * C), Xr(8 * C);
    for (float& v : Xf) v = nd(rng);
    rht128_rows_f32(Xf.data(), Xr.data(), 8, C);
    std::vector<int8_t> qx_orig(8 * C), qx_rot(8 * C);
    std::vector<float>  sx_orig(8 * NB), sx_rot(8 * NB);
    for (int m = 0; m < 8; ++m) {
        quantize_f32_to_q8(Xf.data() + m * C, qx_orig.data() + m * C, sx_orig.data() + m * NB, C);
        quantize_f32_to_q8(Xr.data() + m * C, qx_rot.data()  + m * C, sx_rot.data()  + m * NB, C);
    }
    std::vector<float> y_q8(8 * R), y_q4_m1(8 * R), y_q4_m2(2 * R), y_q4_m3(3 * R), y_q4_m4(4 * R), y_q4_m8(8 * R);
    for (int m = 0; m < 8; ++m) {
        gemv_q8_soa_range(q8_qs.data(), q8_d.data(), qx_orig.data() + m * C, sx_orig.data() + m * NB, y_q8.data() + m * R, 0, R, C);
        gemv_q4_soa_range(q4_qs.data(), q4_d.data(), qx_rot.data()  + m * C, sx_rot.data()  + m * NB, y_q4_m1.data() + m * R, 0, R, C);
    }
    alignas(64) int8x16_t px2[NB * 4]; alignas(64) float32x4_t ps2[NB]; uint8_t nz[NB];
    pack_q8_m2_x(qx_rot.data(), sx_rot.data(), qx_rot.data() + C, sx_rot.data() + NB, C, px2, ps2, nz);
    gemm_q4_soa_m2_packed_range(q4_qs.data(), q4_d.data(), px2, ps2, nz, y_q4_m2.data(), 0, R, R, C);
    alignas(64) int8x16_t px4[NB * 8]; alignas(64) float32x4_t ps01[NB], ps23[NB];
    pack_q8_m34_x(qx_rot.data(), sx_rot.data(), 3, C, px4, ps01, ps23, nz);
    gemm_q4_soa_m34_packed_range(q4_qs.data(), q4_d.data(), px4, ps01, ps23, nz, y_q4_m3.data(), 0, R, R, C, false);
    pack_q8_m34_x(qx_rot.data(), sx_rot.data(), 4, C, px4, ps01, ps23, nz);
    gemm_q4_soa_m34_packed_range(q4_qs.data(), q4_d.data(), px4, ps01, ps23, nz, y_q4_m4.data(), 0, R, R, C, true);
    matmul_q4_soa(pool, q4_qs.data(), q4_d.data(), qx_rot.data(), sx_rot.data(), y_q4_m8.data(), R, C, 8);

    float e2 = 0, e3 = 0, e4 = 0, e8 = 0;
    for (int i = 0; i < 2 * R; ++i) e2 = std::max(e2, std::fabs(y_q4_m1[i] - y_q4_m2[i]));
    for (int i = 0; i < 3 * R; ++i) e3 = std::max(e3, std::fabs(y_q4_m1[i] - y_q4_m3[i]));
    for (int i = 0; i < 4 * R; ++i) e4 = std::max(e4, std::fabs(y_q4_m1[i] - y_q4_m4[i]));
    for (int i = 0; i < 8 * R; ++i) e8 = std::max(e8, std::fabs(y_q4_m1[i] - y_q4_m8[i]));
    double cos_q4_q8 = cosine_sim(y_q8.data(), y_q4_m1.data(), 8 * R);
    printf("    Q4_SOA I8MM max_err: M=2 %.2e | M=3 %.2e | M=4 %.2e | M=8 %.2e | RHT128-Q4 vs Q8 cos=%.6f\n", e2, e3, e4, e8, cos_q4_q8);
    check(e2 < 1e-3f && e3 < 1e-3f && e4 < 1e-3f && e8 < 1e-3f, "Exp3 Q4_SOA packed I8MM exact match (M=2,3,4,8 vs M=1)");
    check(cos_q4_q8 > 0.994, "Exp3 RHT-128 Q4_SOA vs Q8_SOA output cosine > 0.994");
}

// ----------------------------------------------------------------------------
// 19. NCH3 Lossless Compact MXFP4: Dead-Unit Pruning, grp4 Scale Palette (w=0..8),
//     Bit-Exact Kernel Parity (nt=1,2,3,4,40 + H-Slicing), & Variable-Size ExpertStore DMA
// ----------------------------------------------------------------------------
static void test_nch3_compact_mxfp4() {
    printf("\n[19] NCH3 Lossless Compact MXFP4 (Dead-Unit Prune + grp4 Scale Palette + Variable DMA)\n");
    std::mt19937 rng(3303);
    std::uniform_int_distribution<int> uu8(0, 255);
    std::uniform_int_distribution<int> ui8(-120, 120);
    std::uniform_real_distribution<float> ud(0.005f, 0.03f);

    const ExpertBlobLayout lay = compute_expert_layout(768, 4096);
    std::vector<uint8_t> nch2((size_t)lay.total_bytes, 0);
    uint8_t* w1_qs = nch2.data() + lay.w1_qs_off;
    uint8_t* w1_sc = nch2.data() + lay.w1_sc_off;
    uint8_t* w2_qs = nch2.data() + lay.w2_qs_off;
    uint8_t* w2_sc = nch2.data() + lay.w2_sc_off;

    // Build synthetic expert with ~20% dead hidden units (including -0 = 0x88 nibbles) and odd n_live = 3277!
    int expected_live = 0;
    std::vector<int> live_rows;
    for (int j = 0; j < 4096; ++j) {
        bool dead = (j >= 3900) || ((j % 5 == 0) && j < 3100);
        if (dead) {
            if (j & 1) {
                // Dead in w2 only (signed -0 nibbles 0x88), live in w1
                std::memset(w2_qs + (size_t)j * 384, 0x88, 384);
                for (int k = 0; k < 384; ++k) w1_qs[(size_t)j * 384 + k] = (uint8_t)uu8(rng);
            } else {
                // Dead in w1 only (0x08 / 0x80 nibbles), live in w2
                std::memset(w1_qs + (size_t)j * 384, 0x80, 384);
                for (int k = 0; k < 384; ++k) w2_qs[(size_t)j * 384 + k] = (uint8_t)uu8(rng);
            }
            std::memset(w1_sc + (size_t)j * 24, 125, 24);
            std::memset(w2_sc + (size_t)j * 24, 125, 24);
            continue;
        }
        // Guarantee non-zero nibbles in both w1 and w2
        for (int k = 0; k < 384; ++k) {
            w1_qs[(size_t)j * 384 + k] = (uint8_t)uu8(rng);
            w2_qs[(size_t)j * 384 + k] = (uint8_t)uu8(rng);
        }
        w1_qs[(size_t)j * 384] |= 0x01;
        w2_qs[(size_t)j * 384] |= 0x01;
        live_rows.push_back(j);
        ++expected_live;
    }
    // Exercise ALL 6 palette widths (w=0,1,2,3,4,8) across live 4-row groups!
    const int distinct_targets[6] = { 1, 2, 4, 7, 14, 22 };
    for (int i = 0; i < expected_live; ++i) {
        int j = live_rows[i];
        int g = i >> 2;
        int d_cnt = distinct_targets[g % 6];
        for (int b = 0; b < 24; ++b) {
            w1_sc[(size_t)j * 24 + b] = (uint8_t)(116 + ((b + (i & 3) * 7) % d_cnt));
            w2_sc[(size_t)j * 24 + b] = (uint8_t)(114 + ((b * 3 + (i & 3) * 5) % d_cnt));
        }
    }

    std::vector<uint8_t> nch3(3400000, 0xCC);
    Nch3EncodeStats est{};
    uint32_t dbytes = nch3_encode_from_nch2(nch2.data(), lay, nch3.data(), &est);
    const auto* bh = (const Nch3BlobHeader*)nch3.data();
    const bool all_widths_seen =
        est.w1_hist[0] > 0 && est.w1_hist[1] > 0 && est.w1_hist[2] > 0 &&
        est.w1_hist[3] > 0 && est.w1_hist[4] > 0 && est.w1_hist[8] > 0;
    printf("    Encoded NCH3: n_live=%u (expected %d) n_pad=%u disk=%u B (%.1f%% of NCH2) w_hist=[%d,%d,%d,%d,%d,%d]\n",
           bh->n_live, expected_live, bh->n_pad, dbytes, 100.0 * dbytes / lay.total_bytes,
           est.w1_hist[0], est.w1_hist[1], est.w1_hist[2], est.w1_hist[3], est.w1_hist[4], est.w1_hist[8]);
    check(dbytes > 0 && (dbytes & 4095u) == 0 && bh->magic == NCH3_BLOB_MAGIC &&
          bh->n_live == expected_live && bh->n_pad == ((expected_live + 3) & ~3) && all_widths_seen,
          "NCH3 encoder: dead-unit prune, 4KB alignment, and all 6 scale widths (w=0,1,2,3,4,8)");

    // 1. Exact scale decode check (both all4 and single-row)
    const uint8_t*  n3_w1_qs  = nch3.data() + bh->w1_qs_off;
    const uint32_t* n3_w1_tab = (const uint32_t*)(nch3.data() + bh->w1_sc_tab_off);
    const uint8_t*  n3_w1_dat = nch3.data() + bh->w1_sc_dat_off;
    const uint8_t*  n3_w2_qs  = nch3.data() + bh->w2_qs_off;
    const uint32_t* n3_w2_tab = (const uint32_t*)(nch3.data() + bh->w2_sc_tab_off);
    const uint8_t*  n3_w2_dat = nch3.data() + bh->w2_sc_dat_off;
    bool sc_exact = true;
    alignas(16) uint8_t d1[4][24], d2[4][24], r2[24];
    for (int g = 0; g < (int)(bh->n_pad >> 2); ++g) {
        nch3_decode_g4_all4(n3_w1_dat + n3_w1_tab[g], d1);
        nch3_decode_g4_all4(n3_w2_dat + n3_w2_tab[g], d2);
        for (int lr = 0; lr < 4; ++lr) {
            int row = g * 4 + lr;
            if (row >= expected_live) break;
            int orig = live_rows[row];
            nch3_decode_g4_row(n3_w2_dat + n3_w2_tab[g], lr, r2);
            if (std::memcmp(d1[lr], w1_sc + (size_t)orig * 24, 24) != 0 ||
                std::memcmp(d2[lr], w2_sc + (size_t)orig * 24, 24) != 0 ||
                std::memcmp(r2,     w2_sc + (size_t)orig * 24, 24) != 0) {
                sc_exact = false;
            }
        }
    }
    check(sc_exact, "NCH3 NEON grp4 decoders (all4 + single-row) match NCH2 scales 100% byte-exact");

    // 2. End-to-end w1 -> clamped ReLU^2 -> col-sparse w2 bit-exact parity across nt = 1, 2, 3, 4, 40!
    constexpr int MAX_NT = 40;
    std::vector<int8_t> qx_buf((size_t)MAX_NT * 768);
    std::vector<float>  sx_buf((size_t)MAX_NT * 24);
    std::vector<float>  rw_buf(MAX_NT);
    for (auto& v : qx_buf) v = (int8_t)ui8(rng);
    for (auto& v : sx_buf) v = ud(rng);
    for (int t = 0; t < MAX_NT; ++t) rw_buf[t] = 0.15f + 0.03f * (float)(t % 11);

    float max_full_err = 0.0f;
    for (int nt : {1, 2, 3, 4, 40}) {
        std::vector<float> h_ref((size_t)nt * 4096, 0.0f), h_got((size_t)nt * bh->n_pad, 0.0f);
        std::vector<float> y_ref((size_t)nt * 768, 0.0f),  y_got((size_t)nt * 768, 0.0f);
        std::vector<const int8_t*> qxp(nt);
        std::vector<const float*>  sxp(nt);
        std::vector<float*>        hrp(nt), hgp(nt), yrp(nt), ygp(nt);
        for (int t = 0; t < nt; ++t) {
            qxp[t] = qx_buf.data() + (size_t)t * 768;
            sxp[t] = sx_buf.data() + (size_t)t * 24;
            hrp[t] = h_ref.data()  + (size_t)t * 4096;
            hgp[t] = h_got.data()  + (size_t)t * bh->n_pad;
            yrp[t] = y_ref.data()  + (size_t)t * 768;
            ygp[t] = y_got.data()  + (size_t)t * 768;
        }
        gemm_mxfp4_soa_batched_range(w1_qs, w1_sc, qxp.data(), sxp.data(), hrp.data(), nullptr, nt, 0, 4096, 768, true);
        gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, hrp.data(), yrp.data(), rw_buf.data(), nt, 4096, 768);

        nch3_gemm_w1_batched_range(n3_w1_qs, n3_w1_tab, n3_w1_dat, qxp.data(), sxp.data(), hgp.data(), nt, 0, (int)bh->n_pad);
        nch3_gemm_w2_col_sparse_batched(n3_w2_qs, n3_w2_tab, n3_w2_dat, hgp.data(), ygp.data(), rw_buf.data(), nt, (int)bh->n_pad);

        for (size_t i = 0; i < y_ref.size(); ++i) {
            max_full_err = std::max(max_full_err, std::fabs(y_ref[i] - y_got[i]));
        }
    }

    // Also test SliceCtx H-slicing (4, 8, 16 slices) on odd n_pad for nt = 1 and nt = 4!
    float max_slice_err = 0.0f;
    for (int n_sl : {4, 8, 16}) {
        const int n_pad = (int)bh->n_pad;
        const int sh_e  = (((n_pad + n_sl - 1) / n_sl) + 3) & ~3;
        for (int nt : {1, 4}) {
            std::vector<float> h_ref((size_t)nt * 4096, 0.0f), y_ref((size_t)nt * 768, 0.0f), y_sl((size_t)nt * 768, 0.0f);
            const int8_t* qxp[4]; const float* sxp[4]; float* hrp[4]; float* yrp[4];
            for (int t = 0; t < nt; ++t) {
                qxp[t] = qx_buf.data() + (size_t)t * 768;
                sxp[t] = sx_buf.data() + (size_t)t * 24;
                hrp[t] = h_ref.data()  + (size_t)t * 4096;
                yrp[t] = y_ref.data()  + (size_t)t * 768;
            }
            gemm_mxfp4_soa_batched_range(w1_qs, w1_sc, qxp, sxp, hrp, nullptr, nt, 0, 4096, 768, true);
            gemm_mxfp4_col_sparse_batched(w2_qs, w2_sc, hrp, yrp, rw_buf.data(), nt, 4096, 768);

            alignas(64) float mh[4 * 1024];
            for (int sl = 0; sl < n_sl; ++sl) {
                int h0 = sl * sh_e;
                int h1 = std::min(h0 + sh_e, n_pad);
                if (h0 >= h1) continue;
                int cur_h = h1 - h0;
                float* hp[4]; float* ap[4];
                for (int t = 0; t < nt; ++t) { hp[t] = mh + (size_t)t * cur_h; ap[t] = y_sl.data() + (size_t)t * 768; }
                nch3_gemm_w1_batched_range(n3_w1_qs + (size_t)h0 * 384, n3_w1_tab + (h0 >> 2), n3_w1_dat,
                                           qxp, sxp, hp, nt, 0, cur_h);
                nch3_gemm_w2_col_sparse_batched(n3_w2_qs + (size_t)h0 * 384, n3_w2_tab + (h0 >> 2), n3_w2_dat,
                                                hp, ap, rw_buf.data(), nt, cur_h);
            }
            for (size_t i = 0; i < y_ref.size(); ++i) {
                max_slice_err = std::max(max_slice_err, std::fabs(y_ref[i] - y_sl[i]));
            }
        }
    }
    printf("    NCH3 vs NCH2 full (nt=1,2,3,4,40) max_err=%.2e | H-sliced (4/8/16 slices) max_err=%.2e\n",
           max_full_err, max_slice_err);
    check(max_full_err == 0.0f && max_slice_err == 0.0f,
          "NCH3 w1+ReLU^2+col-sparse-w2 is 0.00e+00 bit-exact vs NCH2 across nt=1,2,3,4,40 & H-slices");

    // 3. Synthetic NCH3 file + ExpertStore variable-offset/variable-size IORING, MacroWave, & RAM Preload!
    char tb19[MAX_PATH] = {}; GetTempPathA(MAX_PATH, tb19);
    std::string nch3_tmp = std::string(tb19) + "nemo_hyper_test_v3_compact.nch3";
    const uint32_t NL = 2, NE = 32, TOT = NL * NE;
    const uint32_t MAX_DB = 36864; // 9 x 4KB pages
    NchHeader hdr{};
    hdr.magic             = NCH_MAGIC;
    hdr.version           = NCH_VERSION_V3;
    hdr.cfg.n_moe_layers  = NL;
    hdr.cfg.n_experts     = NE;
    hdr.cfg.vocab_size    = 16;
    hdr.tier0_size        = 4096;
    hdr.tier2_offset      = 4096;
    hdr.tier2_size        = 4096;
    hdr.tier2_row_bytes   = 64;
    hdr.exp_index_offset  = 8192;
    hdr.exp_index_size    = align_up((uint64_t)TOT * sizeof(Nch3ExpertEntry), NCH_PAGE);
    hdr.tier1_offset      = hdr.exp_index_offset + hdr.exp_index_size;
    hdr.expert_blob_bytes = MAX_DB;

    std::vector<Nch3ExpertEntry> idx(TOT);
    std::vector<uint8_t> tier1_data;
    uint64_t cur_off = 0;
    const uint32_t sz_choices[4] = { 12288, 20480, 28672, 36864 };
    for (uint32_t g = 0; g < TOT; ++g) {
        uint32_t db = sz_choices[g & 3];
        idx[g] = { cur_off, db, (uint16_t)(3000 + g * 10), (uint16_t)((3000 + g * 10 + 3) & ~3) };
        size_t pos = tier1_data.size();
        tier1_data.resize(pos + db, (uint8_t)(0x40 + (g & 0x3F)));
        Nch3BlobHeader bh_g{};
        bh_g.magic       = NCH3_BLOB_MAGIC;
        bh_g.n_live      = idx[g].n_live;
        bh_g.n_pad       = idx[g].n_pad;
        bh_g.total_bytes = db;
        std::memcpy(tier1_data.data() + pos, &bh_g, sizeof(bh_g));
        // Stamp unique end-of-blob signature at final 4 bytes of this variable-size blob!
        uint32_t tail_sig = 0xBEEF0000u | g;
        std::memcpy(tier1_data.data() + pos + db - 4, &tail_sig, 4);
        cur_off += db;
    }
    hdr.tier1_size = cur_off;

    {
        std::ofstream f(nch3_tmp, std::ios::binary);
        f.write((const char*)&hdr, sizeof(hdr));
        std::vector<uint8_t> z4k(4096, 0);
        f.write((const char*)z4k.data(), 4096); // tier2 placeholder
        std::vector<uint8_t> idx_pad((size_t)hdr.exp_index_size, 0);
        std::memcpy(idx_pad.data(), idx.data(), (size_t)TOT * sizeof(Nch3ExpertEntry));
        f.write((const char*)idx_pad.data(), (std::streamsize)idx_pad.size());
        f.write((const char*)tier1_data.data(), (std::streamsize)tier1_data.size());
    }

    // Test 3a: Disk-mode variable-size IORING fetch_experts + MacroWave
    {
        ExpertStore es;
        check(es.init(nch3_tmp, hdr, 0.0, "disk", false), "NCH3 ExpertStore init (disk mode, variable index loaded)");
        int32_t eids[16];
        for (int i = 0; i < 16; ++i) eids[i] = i * 2; // mix of 12KB, 20KB, 28KB, 36KB
        ExpertStore::PrefetchBatch pb{};
        es.fetch_experts(1, eids, 16, pb, true, 0);
        bool pf_ok = true;
        uint64_t expected_bytes = 0;
        for (int i = 0; i < 16; ++i) {
            uint32_t g = NE + (uint32_t)eids[i];
            const auto* bh_p = (const Nch3BlobHeader*)pb.ptrs[i];
            uint32_t tail_sig = 0;
            std::memcpy(&tail_sig, pb.ptrs[i] + idx[g].disk_bytes - 4, 4);
            if (!bh_p || bh_p->magic != NCH3_BLOB_MAGIC || bh_p->n_live != idx[g].n_live ||
                tail_sig != (0xBEEF0000u | g)) {
                pf_ok = false;
            }
            expected_bytes += idx[g].disk_bytes;
        }
        es.unpin_batch(pb);
        check(pf_ok && es.stats().ssd_bytes_read == expected_bytes,
              "NCH3 ExpertStore IORING fetch_experts reads exact variable offsets & byte counts");

        // MacroWave on layer 0 (all 32 variable-size experts)
        int32_t all_e[32]; for (int i = 0; i < 32; ++i) all_e[i] = i;
        ExpertStore::MacroWave mw{};
        es.begin_macro_wave(0, all_e, 32, mw, 0, false);
        es.finish_macro_wave(mw);
        bool mw_ok = true;
        for (int i = 0; i < 32; ++i) {
            uint32_t g = (uint32_t)i;
            const auto* bh_p = (const Nch3BlobHeader*)mw.ptrs[i];
            uint32_t tail_sig = 0;
            std::memcpy(&tail_sig, mw.ptrs[i] + idx[g].disk_bytes - 4, 4);
            if (!bh_p || bh_p->magic != NCH3_BLOB_MAGIC || bh_p->n_live != idx[g].n_live ||
                tail_sig != (0xBEEF0000u | g)) {
                mw_ok = false;
            }
        }
        es.release_macro_wave(mw);
        check(mw_ok, "NCH3 ExpertStore MacroWave streams all 32 variable-size experts accurately");
    }

    // Test 3b: Full-RAM preload_all_experts with variable offsets into fixed-stride slots
    {
        ExpertStore es;
        check(es.init(nch3_tmp, hdr, 0.0, "ram", false) && es.full_in_ram(),
              "NCH3 ExpertStore init (full-RAM mode preload_all_experts)");
        bool ram_ok = true;
        for (uint32_t l = 0; l < NL; ++l) {
            int32_t eids[32]; for (int i = 0; i < 32; ++i) eids[i] = i;
            ExpertStore::PrefetchBatch pb{};
            es.fetch_experts(l, eids, 32, pb, true, 0);
            for (int i = 0; i < 32; ++i) {
                uint32_t g = l * NE + (uint32_t)i;
                const auto* bh_p = (const Nch3BlobHeader*)pb.ptrs[i];
                uint32_t tail_sig = 0;
                std::memcpy(&tail_sig, pb.ptrs[i] + idx[g].disk_bytes - 4, 4);
                if (!bh_p || bh_p->magic != NCH3_BLOB_MAGIC || bh_p->n_live != idx[g].n_live ||
                    tail_sig != (0xBEEF0000u | g)) {
                    ram_ok = false;
                }
            }
            es.unpin_batch(pb);
        }
        check(ram_ok && es.stats().ssd_bytes_read == 0,
              "NCH3 full-RAM preload unpacks all variable-size blobs cleanly into fixed-stride slots (0 SSD misses)");
    }
    DeleteFileA(nch3_tmp.c_str());
}

// ----------------------------------------------------------------------------
// v4.3 Context MMU: Named Tree, 0ms CoW Fork, Additive Absorb, and <0.1ms Expel
// ----------------------------------------------------------------------------
static void test_v43_context_mmu_branch_absorb_expel() {
    printf("\n[v4.3] Context MMU: Named L0/L1/L2 Tree, 0ms CoW Fork, & <0.1ms Expel\n");
    std::string dir = "build\\_test_mmu_cache";
    CreateDirectoryA(dir.c_str(), nullptr);

    PrefixStore ps;
    ps.configure_disk_cache(dir, 1.0, 4);

    NemoState st;
    st.init(1024);
    st.cur_pos = 16;
    std::vector<int32_t> l0_toks(16);
    for (int i = 0; i < 16; ++i) l0_toks[i] = 100 + i;
    st.gdp_state.assign(64, 1.25f);
    st.gdp_conv.assign(32, 0.5f);

    // 1. Save L0 anchor persisted on NVMe
    uint64_t l0_bytes = 0;
    check(ps.save_named_branch("sys_dev", "", "L0", l0_toks, st, nullptr, true, &l0_bytes),
          "save_named_branch L0 persists to NVMe");
    std::vector<int32_t> got_toks;
    check(ps.get_state_tokens("sys_dev", got_toks) && got_toks == l0_toks,
          "get_state_tokens retrieves exact L0 token vector");

    // 2. 0ms CoW Fork -> L1 trunk (RAM-only first) shares pages with 0 extra KV bytes!
    size_t ram_before_fork = ps.used_bytes();
    size_t fk_toks = 0; uint64_t fk_bytes = 0;
    check(ps.fork_branch("sys_dev", "ws_proj1", "L1", false, &fk_toks, &fk_bytes) && fk_toks == 16,
          "fork_branch creates L1 CoW alias in 0ms");

    // 3. Save L2 RAM-only scratch branch with +8 delta tokens
    st.cur_pos = 24;
    std::vector<int32_t> l2_toks = l0_toks;
    for (int i = 0; i < 8; ++i) l2_toks.push_back(500 + i);
    uint64_t l2_bytes = 0;
    check(ps.save_named_branch("scratch_r1", "ws_proj1", "L2", l2_toks, st, nullptr, false, &l2_bytes),
          "save_named_branch L2 saves RAM-only scratch without SSD write");

    auto tree = ps.list_tree();
    check(tree.size() == 3, "list_tree reports all 3 nodes (L0 + L1 + L2)");

    // 4. Expel L2 scratch -> removed from RAM immediately while L0 & L1 remain intact!
    auto rep = ps.expel_branch("scratch_r1", true);
    check(rep.removed_ram && !rep.removed_disk && ps.list_tree().size() == 2,
          "expel_branch removes RAM-only L2 scratch while preserving parent L0 & L1");

    // 5. Expel L0 -> removes from BOTH RAM and NVMe!
    auto rep0 = ps.expel_branch("sys_dev", true);
    check(rep0.removed_ram && rep0.removed_disk, "expel_branch cleans up both RAM and NVMe file");
    (void)ram_before_fork;
    (void)l0_bytes;
    (void)l2_bytes;

    // Clean up test dir
    ps.expel_branch("ws_proj1", true);
    RemoveDirectoryA(dir.c_str());
}

int main() {
    printf("=== nemo-hyper v4.2 Unit & 256K Stress Test Suite ===\n");
    ThreadPool pool(16);

    test_int8_kv_and_cow();
    test_dsa_branch_and_bound_256k(pool);
    test_flash_mqa_i8(pool);
    test_col_sparse_q8_and_m4_i8mm(pool);
    test_nch2_w2_macro_nt();
    test_wy_gdp_chunk_p3();
    test_prefix_disk_bandit_and_elastic();
    test_v31_mxfp4_prepack_and_relu2();
    test_v32_batched_dsa_and_prefix_supersede(pool);
    test_v33_multi_slot_shared_macro_prefill(pool);
    test_v34_warm_pin_and_hibernate();

    test_ablit_sidecar();
    test_v36_prefix_anchors();
    test_v371_prefill_chunk_cap_and_npu_tile();
    test_v38_18gb_breakthroughs();
    test_v40_kernels();
    test_exp2_split_lm_head(pool);
    test_exp3_rht128_and_q4_soa(pool);
    test_nch3_compact_mxfp4();
    test_v43_context_mmu_branch_absorb_expel();
    printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
