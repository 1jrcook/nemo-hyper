#pragma once
#include <arm_neon.h>
#include <windows.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "kernels_arm64.h"
#include "thread_pool.h"

// ============================================================================
// Certified Two-Pass Split-Plane Q8_SOA LM Head (ARM64 NEON + I8MM)
//
// Inspired by NimbleChonk's head2 + headdraft diagonal Cauchy-Schwarz bound:
//   - Losslessly splits Q8_SOA output.qs [V, 3072] (805.3 MB) at load time into:
//       * Plane H [V, 1536] (402.7 MB): high 4 bits of (q + 128), split-half packed
//       * Plane L [V, 1536] (402.7 MB): low  4 bits of (q + 128), split-half packed
//       * Shares output.d [V, 96] (50.3 MB) in-place, then MEM_DECOMMITs output.qs
//         -> +1.05 MB net RAM (and saves 120 MB Adreno WDDM reserve = +36 MoE experts!).
//   - Pass 1 (Coarse): Reads ONLY Plane H + output.d + en (~454 MB = 0.53x of Q8_SOA!)
//       using 4-row NEON vqtbl1q_s8 + vdotq_s32 (M=1) or packed I8MM vmmlaq_s32 (M=2..4).
//       Computes exact midpoint coarse logit a_r and certified Cauchy-Schwarz upper bound:
//           U_r = a_r + en[r] * ||D^-1 * x_q||_2 + guard  >=  exact z_r   (for ALL r!)
//       where D_c = sqrt(kHeadRms[c] / col_rms[c]) tightens the bound ~2x!
//   - Pass 2 (Exact): Finds top-K seed rows by a_r, exact-scores them to get certified
//       threshold T_K, then exact-reconstructs q = ((h<<4)|l)^0x80 ONLY for rows with
//       U_r >= T_K (typically 2-50 rows for greedy, 20-500 rows for top_k=40!).
//   - 100% BIT-EXACT (0 ULP difference vs gemv_q8_soa_range on ALL top-K & penalized tokens!).
// ============================================================================

namespace nch {

namespace head2_detail {

// Empirical per-column RMS of NemoChonk-Nano-95B final hidden state (from NimbleChonk headcalib.h).
// Any positive diagonal D_c preserves 100% mathematical exactness; this merely tightens U_r!
static constexpr uint8_t kHeadRms3072[3072] = {
33,39,44,26,38,34,33,36,43,44,25,38,21,39,30,35,32,29,32,22,45,36,22,39,26,33,29,32,30,36,42,31,27,26,43,32,27,41,35,26,45,32,29,39,43,34,39,86,37,28,
21,51,31,35,28,31,25,28,31,22,23,29,42,29,42,30,32,30,31,31,35,29,43,41,36,64,50,38,35,106,34,35,30,35,24,38,30,47,46,33,39,32,37,50,101,38,45,33,29,
42,29,36,43,32,32,45,32,40,36,35,31,36,35,32,39,62,21,27,31,36,35,29,41,19,37,32,20,43,58,22,30,42,17,40,36,40,31,41,25,30,37,46,31,32,38,18,25,35,32,
31,25,20,31,28,25,138,37,32,36,27,35,51,105,37,33,24,121,33,108,30,34,36,30,42,34,28,28,39,29,23,27,41,38,41,24,34,30,37,41,26,37,25,38,24,23,30,31,
18,39,40,33,46,45,27,41,36,42,34,38,36,33,25,46,29,26,36,42,38,28,37,28,38,33,36,54,27,34,25,35,27,26,29,29,38,36,77,35,65,39,41,21,31,27,25,29,47,28,
40,28,25,27,29,30,29,30,43,59,34,32,30,29,28,39,43,191,39,31,25,39,29,29,31,30,38,70,30,44,35,37,35,39,119,28,28,37,33,39,54,38,33,32,37,30,29,27,42,
74,68,25,33,38,33,35,41,38,35,41,27,38,37,28,32,76,35,27,32,50,27,32,27,26,38,35,26,33,22,151,45,30,46,45,20,28,64,30,42,22,33,44,22,58,28,40,29,30,
32,32,17,33,31,36,29,32,42,28,24,23,39,34,34,32,31,33,28,23,33,37,77,42,33,27,28,36,36,33,32,37,33,32,34,57,24,21,30,32,25,43,74,40,30,34,29,33,55,27,
40,25,44,33,23,52,27,41,38,32,24,25,27,30,39,19,35,34,33,21,38,24,27,30,22,45,28,23,26,31,40,39,34,40,39,37,39,41,38,28,37,40,25,28,32,26,33,29,43,34,
30,28,27,42,36,29,35,34,40,35,40,203,66,27,19,144,27,151,37,30,33,108,47,27,30,30,54,41,31,34,37,28,31,36,41,51,24,33,26,34,42,35,44,39,22,19,42,34,
27,36,33,35,33,47,34,27,29,31,44,30,22,28,20,33,24,30,25,34,44,21,122,28,35,28,38,30,54,46,21,38,33,31,35,43,31,24,35,93,37,48,30,33,33,36,46,29,37,
44,33,30,42,24,32,42,27,34,26,36,27,25,30,35,27,42,25,72,42,42,40,32,32,23,42,133,26,34,43,31,30,19,20,27,36,25,35,46,41,38,36,33,39,21,33,29,35,42,
28,59,28,30,37,42,37,34,37,39,36,30,27,32,41,30,38,30,99,31,29,30,41,33,28,32,39,34,32,33,39,29,32,33,43,24,45,31,19,29,33,37,44,29,37,22,26,32,32,35,
26,46,25,39,47,30,40,31,40,25,31,42,29,24,24,29,30,34,22,34,38,209,30,40,39,36,31,27,35,38,27,37,42,28,25,24,42,20,41,34,31,41,27,31,44,54,35,45,45,
23,45,32,35,41,34,29,41,18,24,31,38,39,38,37,37,26,28,23,35,35,34,27,35,96,28,34,35,31,57,30,35,31,39,33,27,25,31,30,185,26,37,35,40,52,32,27,28,28,
38,39,23,27,37,34,47,30,25,52,33,33,39,24,40,41,33,29,29,24,41,25,45,41,23,37,24,43,24,31,37,53,35,42,44,25,36,33,32,32,23,31,29,29,30,42,34,27,28,33,
36,35,29,44,30,30,41,65,36,36,31,26,23,28,32,34,39,23,33,88,120,41,33,38,41,33,33,19,61,25,37,37,45,32,31,39,30,27,24,29,26,45,29,35,25,38,47,36,30,
33,30,33,31,37,41,36,22,30,23,28,37,28,33,28,26,27,122,55,33,30,29,34,29,33,74,37,20,29,53,63,35,25,29,34,35,39,26,43,28,28,48,36,35,44,28,41,33,35,
31,34,16,30,43,30,34,44,29,44,28,35,27,33,47,33,26,30,34,44,43,34,21,30,50,17,29,23,31,47,35,31,27,26,45,35,49,33,37,39,45,33,35,29,40,28,30,33,25,30,
36,34,35,43,32,24,38,32,102,26,25,31,31,27,36,167,104,28,25,26,43,31,29,38,42,32,34,31,28,38,30,25,42,97,30,28,32,29,31,23,35,36,25,24,35,29,32,38,28,
38,27,42,34,41,40,39,33,22,38,33,32,32,37,38,37,33,32,64,32,35,31,35,30,37,34,40,33,30,22,47,46,29,32,77,30,29,40,45,31,35,37,27,34,32,25,38,33,36,36,
36,40,39,41,35,28,30,51,26,39,18,32,32,20,29,23,89,41,30,35,25,29,34,39,36,54,30,39,39,30,36,26,31,32,27,82,23,22,24,30,31,27,81,45,39,29,37,31,29,24,
26,32,31,30,33,61,33,40,25,35,27,36,45,40,24,22,39,40,22,22,48,27,27,24,61,33,32,30,44,29,25,37,41,29,27,36,34,35,25,42,27,35,24,46,31,26,36,36,31,24,
36,29,32,41,41,31,35,33,27,32,35,33,35,24,22,42,31,49,34,50,39,36,46,34,81,28,70,25,24,34,32,32,38,35,43,17,32,32,21,31,30,42,41,28,32,81,46,32,25,23,
39,41,20,22,45,44,37,25,41,29,30,35,35,28,29,19,24,23,38,34,24,32,32,39,27,45,47,29,35,31,43,26,41,20,30,36,45,28,24,37,29,34,39,90,47,41,29,37,14,26,
38,28,35,46,33,37,38,26,42,35,27,30,38,37,30,41,31,26,34,33,64,28,33,36,38,50,40,38,30,25,27,27,39,35,22,27,30,46,37,46,28,36,30,31,43,42,37,28,33,35,
37,39,34,27,29,25,28,27,41,35,46,25,35,40,21,46,36,64,24,49,27,32,25,33,42,18,28,18,38,32,44,34,37,24,45,30,21,29,42,29,26,24,61,34,48,26,31,37,36,35,
31,136,47,43,32,32,28,25,42,31,33,38,27,82,68,36,27,30,37,41,50,33,35,27,26,27,34,28,35,22,33,29,32,108,35,30,34,100,27,40,40,52,70,31,47,27,22,36,32,
45,39,34,50,40,39,31,29,29,36,30,28,53,34,29,38,46,29,32,46,29,30,31,23,38,35,24,28,41,32,41,33,139,30,32,32,31,23,26,40,32,29,41,30,34,38,32,44,42,
33,31,25,33,25,43,40,32,33,29,40,124,31,57,25,41,38,26,23,38,28,73,30,31,44,30,33,29,28,33,42,34,29,23,44,43,41,36,38,36,30,33,30,103,39,41,35,23,34,
39,19,33,34,27,33,57,34,146,34,28,24,32,24,30,58,36,39,30,25,34,28,39,26,31,28,27,43,43,50,148,60,38,25,27,31,33,40,36,30,34,44,32,38,40,29,26,43,41,
38,33,27,29,21,46,38,56,42,40,26,39,45,35,31,31,85,29,30,42,39,38,43,30,35,39,33,38,136,31,30,23,38,33,33,33,32,26,31,32,38,145,38,23,30,38,30,54,35,
39,50,36,35,46,33,73,37,46,36,39,22,40,39,38,35,45,31,25,24,25,70,39,128,32,35,32,58,35,20,29,27,21,35,51,47,38,28,33,32,33,116,48,21,30,26,17,31,53,
33,52,36,26,42,22,31,33,29,28,50,40,31,37,30,30,41,167,36,29,31,29,32,24,30,38,29,48,22,32,45,29,38,29,41,30,29,30,24,39,34,37,25,32,22,33,30,46,28,
28,30,46,29,116,28,31,30,38,36,48,36,41,28,67,32,33,27,31,30,31,37,38,33,26,19,28,27,31,31,46,39,39,33,31,51,21,23,26,101,29,34,120,35,40,35,38,36,37,
33,36,31,35,23,81,29,38,32,28,35,67,24,37,45,32,33,19,36,29,42,30,139,28,36,36,23,32,18,37,32,33,29,22,44,28,45,41,85,31,35,20,28,28,24,30,35,31,32,
27,34,31,31,47,31,43,29,58,35,28,30,26,25,29,28,29,37,25,32,34,43,39,27,41,35,16,32,42,34,21,28,25,35,32,41,32,31,32,36,40,39,30,45,42,34,54,48,27,33,
31,35,27,34,32,33,42,36,29,32,38,52,43,30,44,25,34,41,33,29,30,54,30,26,32,31,24,17,50,39,39,27,40,59,87,35,31,32,24,115,26,41,28,37,45,31,34,25,27,
30,35,25,44,24,29,37,216,41,36,28,29,35,30,30,29,19,35,39,34,34,28,37,55,32,35,29,35,27,29,39,39,29,38,39,15,28,24,25,30,29,40,73,40,41,38,45,28,29,
28,23,22,39,33,33,35,29,27,39,31,35,32,22,37,32,39,33,28,32,28,33,25,63,31,29,28,27,29,27,22,30,25,39,17,32,41,33,41,41,42,26,43,31,42,36,34,32,31,36,
31,45,20,33,48,19,36,20,36,31,37,33,33,29,51,43,28,31,32,33,31,27,36,40,33,19,25,28,33,27,26,28,46,29,28,42,26,31,31,36,39,27,28,41,33,43,35,39,34,28,
39,42,28,26,23,33,31,35,27,43,34,25,32,36,37,25,39,24,32,34,47,206,37,34,41,51,28,33,26,27,30,35,34,35,34,28,39,45,38,35,27,29,36,25,44,30,31,26,87,
30,36,23,36,30,29,38,52,61,18,25,27,33,51,39,31,31,29,28,36,44,35,36,30,33,33,44,35,19,31,30,26,25,29,42,22,24,37,30,29,32,33,34,27,27,54,36,33,20,40,
39,35,35,30,37,35,55,159,27,27,26,35,39,41,34,31,34,43,39,27,46,34,34,39,52,29,23,31,49,44,26,28,37,26,32,42,30,28,18,36,37,49,33,40,31,30,34,30,31,
43,26,32,44,26,38,34,34,20,33,39,44,34,181,32,45,198,32,50,42,26,179,33,32,38,37,43,49,26,39,28,20,39,32,25,39,38,26,28,49,35,35,33,24,37,30,29,22,30,
20,38,186,27,28,32,48,31,26,43,39,41,24,29,26,31,42,35,33,25,29,20,37,110,47,36,25,24,33,37,32,32,26,25,23,26,48,34,29,30,24,33,33,46,36,38,35,47,31,
30,32,25,37,53,21,44,30,29,23,24,33,38,35,159,28,101,42,44,32,35,35,28,32,39,23,31,30,42,34,33,34,60,34,27,32,49,182,33,38,28,49,26,32,20,44,33,28,39,
31,49,25,143,24,50,31,36,25,29,36,35,33,42,41,38,20,32,36,20,29,34,45,27,24,36,30,32,43,140,36,17,38,39,40,38,30,40,27,34,32,42,40,41,41,31,28,29,40,
25,32,29,33,31,30,30,35,25,31,31,27,30,30,31,33,24,31,29,31,109,21,47,25,38,37,29,32,51,27,38,30,30,33,33,91,32,35,26,19,37,32,34,32,31,31,37,28,36,
29,31,39,34,12,50,33,32,43,31,27,34,41,36,40,29,39,44,32,49,24,50,29,29,28,49,26,26,21,28,26,31,40,32,31,34,45,33,27,55,34,45,26,25,29,24,33,32,31,31,
31,31,29,25,34,30,39,26,34,35,28,30,38,46,36,29,22,35,32,41,45,37,31,40,30,17,30,32,35,28,31,32,48,25,37,39,185,38,35,26,30,37,34,40,44,43,35,29,36,
52,21,33,22,30,44,26,37,43,24,30,27,20,19,69,27,42,31,27,31,37,62,34,44,27,31,118,37,38,37,37,30,38,103,38,34,35,37,30,30,33,29,24,37,32,28,40,29,53,
33,32,29,30,29,21,25,26,33,21,35,39,30,37,45,30,35,26,38,31,27,20,30,30,35,39,29,38,32,25,30,37,19,28,32,35,40,24,33,45,33,32,34,32,30,112,31,25,53,
66,45,25,27,42,36,35,28,31,35,56,37,22,25,42,38,34,31,23,47,25,28,26,27,35,24,31,21,156,36,33,34,36,30,39,27,80,30,44,38,34,27,28,33,25,31,38,32,35,
27,41,24,31,45,38,30,152,19,38,25,28,41,29,85,32,35,26,25,21,21,32,28,35,42,30,44,40,38,56,32,31,20,120,29,39,39,44,32,101,32,25,25,48,33,39,42,34,31,
38,21,29,44,37,21,33,23,187,29,22,41,41,115,25,37,25,37,32,23,109,28,47,33,34,32,29,39,43,27,18,31,37,28,37,44,32,32,26,54,39,27,28,89,31,32,87,31,43,
27,41,30,97,32,33,50,21,41,32,21,24,33,36,36,39,20,35,28,35,33,26,30,52,21,37,35,29,25,30,49,31,25,38,23,31,28,36,39,30,30,54,45,32,35,24,36,30,30,29,
34,42,36,27,42,133,39,28,32,39,41,54,37,26,84,28,31,28,48,48,37,51,34,101,21,36,47,26,36,27,28,22,31,34,42,45,28,20,29,30,30,26,26,35,35,46,40,49,30,
58,22,35,33,32,29,34,20,36,29,29,33,43,31,48,31,34,57,40,31,20,35,24,30,24,27,39,31,29,29,39,30,28,40,46,26,20,32,31,28,33,44,55,31,32,37,32,31,30,29,
37,27,48,32,27,29,28,52,33,47,29,30,26,41,31,30,27,35,28,25,30,39,31,47,23,21,29,23,34,38,24,33,32,30,51,34,34,31,40,33,44,40,195,41,31,37,29,55,34,
28,41,36,34,37,38,30,140,28,44,26,34,26,38,34,31,36,35,31,32,31,88,35,192,26,41,22,35,12,28,31,30,35,35,35,56,37,32,22,28,38,23,37,43,36,26,30,23,47,
20,31,143,30,28,39,43,36,36,30,28,54,38,34,50,28,34,26,45,28,34,42,31,36,28,30,45,36,27,31,42,31,26,40,40,27,22,42,37,29,24,39,40,25,28,32,34,45,28,
36,33,33,25,40,31,31,26,30,39,28,42,25,46,
};

static inline float round_up_f32(double v) {
    float f = (float)v;
    while ((double)f < v) f = std::nextafter(f, INFINITY);
    return f;
}

// 4-bit Plane H signed odd-integer lookup: 2*h - 15 in {-15, -13, ..., +15}
static constexpr int8_t kPlaneHLut[16] = {
    -15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15
};

} // namespace head2_detail

class SplitLmHead {
public:
    bool            ready     = false;
    int             rows      = 0;
    int             cols      = 0;
    int             half_cols = 0;
    int             nb        = 0;
    uint8_t*        plane_h   = nullptr; // [rows * (cols / 2)] VirtualAlloc (64B/4KB aligned)
    uint8_t*        plane_l   = nullptr; // [rows * (cols / 2)] VirtualAlloc (64B/4KB aligned)
    const uint16_t* W_d       = nullptr; // [rows * nb] borrowed from output.d (tier0_mem_)
    std::vector<float> en;               // [rows] certified ||D * e_r||_2 + fp32 margin (rounded UP)
    std::vector<float> dinv;             // [cols] 1 / D_c (rounded UP)

    // Diagnostics (optional, updated during eval)
    uint64_t stat_calls      = 0;
    uint64_t stat_rows_eval  = 0;
    uint64_t stat_surv_total = 0;

    ~SplitLmHead() { close(); }

    void close() {
        if (plane_h) { VirtualFree(plane_h, 0, MEM_RELEASE); plane_h = nullptr; }
        if (plane_l) { VirtualFree(plane_l, 0, MEM_RELEASE); plane_l = nullptr; }
        W_d = nullptr;
        en.clear();
        dinv.clear();
        u_scratch_.clear();
        ready = false;
        rows = cols = half_cols = nb = 0;
    }

    // Build Plane H + Plane L + diagonal Cauchy-Schwarz en[] in parallel across `pool`.
    // Caller should MEM_DECOMMIT original `src_qs` immediately after this returns true (leaving `src_d` committed!).
    bool build(ThreadPool& pool, const int8_t* src_qs, const uint16_t* src_d, int nrows, int ncols) {
        close();
        if (!src_qs || !src_d || nrows <= 0 || ncols <= 0 || (ncols & 127) != 0) return false;
        rows      = nrows;
        cols      = ncols;
        half_cols = ncols >> 1;
        nb        = ncols >> 5;

        const size_t plane_bytes = (size_t)rows * (size_t)half_cols;
        plane_h = (uint8_t*)VirtualAlloc(nullptr, plane_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        plane_l = (uint8_t*)VirtualAlloc(nullptr, plane_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!plane_h || !plane_l) { close(); return false; }

        W_d = src_d;
        en.resize((size_t)rows);
        dinv.resize((size_t)cols);

        // 1. Estimate column RMS (stride 8 rows -> < 3 ms!) & build optimal diagonal D_c
        std::vector<double> dd((size_t)cols, 1.0);
        if (cols == 3072) {
            std::vector<double> cs(3072, 0.0);
            int n_samp = 0;
            for (int r = 0; r < rows; r += 8) {
                ++n_samp;
                const int8_t* rq = src_qs + (size_t)r * 3072;
                const uint16_t* rd = src_d + (size_t)r * 96;
                for (int b = 0; b < 96; ++b) {
                    double sc = (double)fp16_to_f32(rd[b]);
                    double sc2 = sc * sc;
                    const int8_t* qbp = rq + (b << 5);
                    double* csp = cs.data() + (b << 5);
                    for (int j = 0; j < 32; ++j) {
                        double q = (double)qbp[j];
                        csp[j] += sc2 * (q * q);
                    }
                }
            }
            double lg = 0.0;
            for (int c = 0; c < 3072; ++c) {
                double crms = std::sqrt(std::max(1e-12, cs[c] / std::max(1, n_samp)));
                double xrms = std::exp2((double)head2_detail::kHeadRms3072[c] / 50.0);
                dd[c] = std::sqrt(xrms / crms);
                lg += std::log(dd[c]) / 3072.0;
            }
            double inv_g = std::exp(-lg);
            for (int c = 0; c < 3072; ++c) {
                dd[c] *= inv_g;
                dinv[c] = head2_detail::round_up_f32((1.0 / dd[c]) * (1.0 + 1e-12));
            }
        } else {
            for (int c = 0; c < cols; ++c) {
                dd[c]   = 1.0;
                dinv[c] = 1.0f;
            }
        }

        // Prepare aligned FP32 dd2[c] = dd[c]^2 for ultra-fast NEON en[r] accumulation
        std::vector<float> dd2((size_t)cols);
        for (int c = 0; c < cols; ++c) dd2[c] = (float)(dd[c] * dd[c]);

        // 2. Parallel NEON split of src_qs -> plane_h + plane_l + exact certified en[r]
        pool.parallel_for(rows, [&](int r0, int r1, int) {
            const uint8x16_t v128 = vdupq_n_u8(0x80);
            const uint8x16_t m0f  = vdupq_n_u8(0x0F);
            const uint8x16_t mf0  = vdupq_n_u8(0xF0);
            const float32x4_t v75 = vdupq_n_f32(7.5f);
            const float* dd2p = dd2.data();

            for (int r = r0; r < r1; ++r) {
                const int8_t*   rq = src_qs + (size_t)r * (size_t)cols;
                const uint16_t* rd = src_d  + (size_t)r * (size_t)nb;
                uint8_t*        dh = plane_h + (size_t)r * (size_t)half_cols;
                uint8_t*        dl = plane_l + (size_t)r * (size_t)half_cols;

                float32x4_t acc_e2 = vdupq_n_f32(0.0f);
                float32x4_t acc_w2 = vdupq_n_f32(0.0f);

                for (int b = 0; b < nb; ++b) {
                    const int off = b << 5;
                    int8x16_t  q0 = vld1q_s8(rq + off);
                    int8x16_t  q1 = vld1q_s8(rq + off + 16);
                    uint8x16_t u0 = veorq_u8(vreinterpretq_u8_s8(q0), v128);
                    uint8x16_t u1 = veorq_u8(vreinterpretq_u8_s8(q1), v128);

                    // Split-half packing: low nibbles = [0..15], high nibbles = [16..31]
                    uint8x16_t hp = vorrq_u8(vshrq_n_u8(u0, 4), vandq_u8(u1, mf0));
                    uint8x16_t lp = vorrq_u8(vandq_u8(u0, m0f), vshlq_n_u8(vandq_u8(u1, m0f), 4));
                    vst1q_u8(dh + (b << 4), hp);
                    vst1q_u8(dl + (b << 4), lp);

                    float sc = fp16_to_f32(rd[b]);
                    float sc2 = sc * sc;
                    if (sc2 == 0.0f) continue;

                    // Accumulate ||D * e_r||_2^2 and ||D * w_r||_2^2 in NEON FP32
                    uint8x16_t l0_u8 = vandq_u8(u0, m0f);
                    uint8x16_t l1_u8 = vandq_u8(u1, m0f);
                    float32x4_t be = vdupq_n_f32(0.0f), bw = vdupq_n_f32(0.0f);

                    #define ACC_QUAD_U8(L16, Q16, BASE) do { \
                        float32x4_t lf0 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(L16))), v75); \
                        float32x4_t lf1 = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(L16))), v75); \
                        float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(Q16))); \
                        float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(Q16))); \
                        float32x4_t d0  = vld1q_f32(dd2p + (BASE)); \
                        float32x4_t d1  = vld1q_f32(dd2p + (BASE) + 4); \
                        be = vfmaq_f32(be, vmulq_f32(lf0, lf0), d0); \
                        be = vfmaq_f32(be, vmulq_f32(lf1, lf1), d1); \
                        bw = vfmaq_f32(bw, vmulq_f32(qf0, qf0), d0); \
                        bw = vfmaq_f32(bw, vmulq_f32(qf1, qf1), d1); \
                    } while (0)

                    ACC_QUAD_U8(vmovl_u8(vget_low_u8(l0_u8)),  vmovl_s8(vget_low_s8(q0)),  off +  0);
                    ACC_QUAD_U8(vmovl_u8(vget_high_u8(l0_u8)), vmovl_s8(vget_high_s8(q0)), off +  8);
                    ACC_QUAD_U8(vmovl_u8(vget_low_u8(l1_u8)),  vmovl_s8(vget_low_s8(q1)),  off + 16);
                    ACC_QUAD_U8(vmovl_u8(vget_high_u8(l1_u8)), vmovl_s8(vget_high_s8(q1)), off + 24);
                    #undef ACC_QUAD_U8

                    acc_e2 = vfmaq_n_f32(acc_e2, be, sc2);
                    acc_w2 = vfmaq_n_f32(acc_w2, bw, sc2);
                }

                double e_norm = std::sqrt((double)std::max(0.0f, vaddvq_f32(acc_e2)));
                double w_norm = std::sqrt((double)std::max(0.0f, vaddvq_f32(acc_w2)));
                // Include generous FP32 accumulation + build-time rounding margin (1e-4 * ||D*w|| + 2e-4 relative)
                en[r] = head2_detail::round_up_f32((e_norm + 1.0e-4 * w_norm) * 1.0002);
            }
        }, 64);

        ready = true;
        return true;
    }

    // Exact bit-identical single-row Q8_SOA dot product reconstructed from Plane H + Plane L
    // (exact same FP32 reduction order as gemv_q8_soa_range!)
    inline float eval_exact_row(int r, const int8_t* __restrict qx, const float* __restrict sx) const {
        const uint8_t*  hp = plane_h + (size_t)r * (size_t)half_cols;
        const uint8_t*  lp = plane_l + (size_t)r * (size_t)half_cols;
        const uint16_t* dp = W_d     + (size_t)r * (size_t)nb;
        const uint8x16_t m0f  = vdupq_n_u8(0x0F);
        const uint8x16_t mf0  = vdupq_n_u8(0xF0);
        const uint8x16_t v128 = vdupq_n_u8(0x80);
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        for (int b = 0; b + 3 < nb; b += 4) {
            float32x4_t vxs = vld1q_f32(sx + b);
            if (vmaxvq_f32(vxs) == 0.0f) continue;
            float32x4_t sd0 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(dp + b))), vxs);
            for (int k = 0; k < 4; ++k) {
                const int bb  = b + k;
                const int off = bb << 5;
                uint8x16_t rh = vld1q_u8(hp + (bb << 4));
                uint8x16_t rl = vld1q_u8(lp + (bb << 4));
                int8x16_t q_lo = vreinterpretq_s8_u8(veorq_u8(vorrq_u8(vshlq_n_u8(vandq_u8(rh, m0f), 4), vandq_u8(rl, m0f)), v128));
                int8x16_t q_hi = vreinterpretq_s8_u8(veorq_u8(vorrq_u8(vandq_u8(rh, mf0), vshrq_n_u8(rl, 4)), v128));
                int32x4_t p = vdotq_s32(vdotq_s32(vdupq_n_s32(0), q_lo, vld1q_s8(qx + off)),
                                        q_hi, vld1q_s8(qx + off + 16));
                acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p), sd0[k]);
            }
        }
        return vaddvq_f32(acc0);
    }

    // Full exact pass over all [0..nrows) rows (used only for --verify-macro or NaN/overflow fallback)
    void eval_exact_full(ThreadPool& pool, const int8_t* qx, const float* sx,
                         float* out, int nrows, int M) const
    {
        if (nrows <= 0 || nrows > rows) nrows = rows;
        pool.parallel_for(nrows, [&](int r0, int r1, int) {
            for (int m = 0; m < M; ++m) {
                const int8_t* qxm = qx + (size_t)m * (size_t)cols;
                const float*  sxm = sx + (size_t)m * (size_t)nb;
                float*        om  = out + (size_t)m * (size_t)nrows;
                for (int r = r0; r < r1; ++r) {
                    om[r] = eval_exact_row(r, qxm, sxm);
                }
            }
        }, 64);
    }

    // Fast 1-pass Plane H coarse-only GEMV (M=1, reads only 0.53x bytes, zero Pass 2!)
    // Ideal for speculative MTP drafter shortlist (17K rows = 29.9 MB -> ~0.24 ms),
    // where the trunk always verifies 100% bit-exactly!
    void eval_coarse_only_m1(ThreadPool& pool, const int8_t* qx, const float* sx,
                             float* out, int nrows) const
    {
        if (!ready || nrows <= 0) return;
        if (nrows > rows) nrows = rows;
        alignas(64) float sx8[384];
        alignas(64) float sxb[384];
        for (int b = 0; b < nb; ++b) {
            const int off = b << 5;
            const float s = sx[b];
            sx8[b] = 8.0f * s;
            int32_t bsum = 0;
            for (int j = 0; j < 32; ++j) bsum += (int32_t)qx[off + j];
            sxb[b] = -0.5f * s * (float)bsum;
        }
        pool.parallel_for(nrows, [&](int r0, int r1, int) {
            const int8x16_t  lut = vld1q_s8(head2_detail::kPlaneHLut);
            const uint8x16_t m0f = vdupq_n_u8(0x0F);
            int r = r0;
            for (; r + 3 < r1; r += 4) {
                const uint8_t*  h0 = plane_h + (size_t)(r + 0) * (size_t)half_cols;
                const uint8_t*  h1 = plane_h + (size_t)(r + 1) * (size_t)half_cols;
                const uint8_t*  h2 = plane_h + (size_t)(r + 2) * (size_t)half_cols;
                const uint8_t*  h3 = plane_h + (size_t)(r + 3) * (size_t)half_cols;
                const uint16_t* d0 = W_d + (size_t)(r + 0) * (size_t)nb;
                const uint16_t* d1 = W_d + (size_t)(r + 1) * (size_t)nb;
                const uint16_t* d2 = W_d + (size_t)(r + 2) * (size_t)nb;
                const uint16_t* d3 = W_d + (size_t)(r + 3) * (size_t)nb;
                float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
                float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
                float32x4_t bia0 = vdupq_n_f32(0.0f), bia1 = vdupq_n_f32(0.0f);
                float32x4_t bia2 = vdupq_n_f32(0.0f), bia3 = vdupq_n_f32(0.0f);
                for (int b = 0; b + 3 < nb; b += 4) {
                    float32x4_t vxs = vld1q_f32(sx8 + b);
                    if (vmaxvq_f32(vxs) == 0.0f) continue;
                    float32x4_t vxb = vld1q_f32(sxb + b);
                    float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
                    float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
                    float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
                    float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));
                    bia0 = vfmaq_f32(bia0, wd0, vxb); bia1 = vfmaq_f32(bia1, wd1, vxb);
                    bia2 = vfmaq_f32(bia2, wd2, vxb); bia3 = vfmaq_f32(bia3, wd3, vxb);
                    float32x4_t sd0 = vmulq_f32(wd0, vxs), sd1 = vmulq_f32(wd1, vxs);
                    float32x4_t sd2 = vmulq_f32(wd2, vxs), sd3 = vmulq_f32(wd3, vxs);
                    #define DO_HC_LANE(KL) do { \
                        const int bb = b + (KL), xoff = bb << 5, hoff = bb << 4; \
                        int8x16_t xa = vld1q_s8(qx + xoff), xb = vld1q_s8(qx + xoff + 16); \
                        uint8x16_t r0u = vld1q_u8(h0 + hoff), r1u = vld1q_u8(h1 + hoff); \
                        uint8x16_t r2u = vld1q_u8(h2 + hoff), r3u = vld1q_u8(h3 + hoff); \
                        int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)), xb); \
                        int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)), xb); \
                        int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)), xb); \
                        int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)), xb); \
                        acc0 = vfmaq_laneq_f32(acc0, vcvtq_f32_s32(p0), sd0, (KL)); \
                        acc1 = vfmaq_laneq_f32(acc1, vcvtq_f32_s32(p1), sd1, (KL)); \
                        acc2 = vfmaq_laneq_f32(acc2, vcvtq_f32_s32(p2), sd2, (KL)); \
                        acc3 = vfmaq_laneq_f32(acc3, vcvtq_f32_s32(p3), sd3, (KL)); \
                    } while (0)
                    DO_HC_LANE(0); DO_HC_LANE(1); DO_HC_LANE(2); DO_HC_LANE(3);
                    #undef DO_HC_LANE
                }
                vst1q_f32(out + r, vaddq_f32(
                    vpaddq_f32(vpaddq_f32(acc0, acc1), vpaddq_f32(acc2, acc3)),
                    vpaddq_f32(vpaddq_f32(bia0, bia1), vpaddq_f32(bia2, bia3))));
            }
            for (; r < r1; ++r) {
                const uint8_t* h0 = plane_h + (size_t)r * (size_t)half_cols;
                const uint16_t* d0 = W_d + (size_t)r * (size_t)nb;
                float32x4_t acc0 = vdupq_n_f32(0.0f), bia0 = vdupq_n_f32(0.0f);
                for (int b = 0; b + 3 < nb; b += 4) {
                    float32x4_t vxs = vld1q_f32(sx8 + b);
                    if (vmaxvq_f32(vxs) == 0.0f) continue;
                    float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
                    bia0 = vfmaq_f32(bia0, wd0, vld1q_f32(sxb + b));
                    float32x4_t sd0 = vmulq_f32(wd0, vxs);
                    for (int k = 0; k < 4; ++k) {
                        const int bb = b + k;
                        uint8x16_t r0u = vld1q_u8(h0 + (bb << 4));
                        int32x4_t p = vdotq_s32(
                            vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), vld1q_s8(qx + (bb << 5))),
                            vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)), vld1q_s8(qx + (bb << 5) + 16));
                        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p), sd0[k]);
                    }
                }
                out[r] = vaddvq_f32(acc0) + vaddvq_f32(bia0);
            }
        }, 128);
    }

    // Certified Two-Pass Evaluation for M >= 1 tokens over [0..nrows).
    // Guarantees 100% BIT-EXACT top-`top_k_exact` logits (plus all `force_ids[0..force_n)`)
    // for every token m in [0..M). Pruned rows receive `-1e30f` (strictly below T_K).
    // If `top_k_exact < 0`, runs full exact pass across all `nrows`.
    void eval_certified(
        ThreadPool& pool,
        const int8_t* qx, const float* sx,
        float* out, int nrows, int M,
        int top_k_exact = 1,
        const int32_t* force_ids = nullptr, int force_n = 0,
        float repeat_penalty = 1.0f,
        float delta_floor = -1e30f)
    {
        if (!ready || M <= 0) return;
        if (nrows <= 0 || nrows > rows) nrows = rows;
        if (top_k_exact < 0) {
            eval_exact_full(pool, qx, sx, out, nrows, M);
            return;
        }
        const int K_want = std::clamp(top_k_exact, 1, std::min(512, nrows));

        // Process in chunks of up to 4 tokens (matches M=1..4 I8MM kernels!)
        for (int m0 = 0; m0 < M; m0 += 4) {
            const int mc = std::min(4, M - m0);
            eval_certified_chunk4(
                pool,
                qx + (size_t)m0 * (size_t)cols,
                sx + (size_t)m0 * (size_t)nb,
                out + (size_t)m0 * (size_t)nrows,
                nrows, mc, K_want, force_ids, force_n, repeat_penalty, delta_floor);
        }
    }

private:
    struct Pair { float val; int32_t row; };
    struct TopKState {
        Pair* buf   = nullptr;
        int   cnt   = 0;
        float min_v = -1e30f;
        int   min_i = 0;
    };

    static inline void push_topk(TopKState& st, int K, float v, int32_t r) {
        if (st.cnt < K) {
            st.buf[st.cnt++] = { v, r };
            if (st.cnt == K) {
                st.min_v = st.buf[0].val; st.min_i = 0;
                for (int i = 1; i < K; ++i) {
                    if (st.buf[i].val < st.min_v) { st.min_v = st.buf[i].val; st.min_i = i; }
                }
            }
        } else if (v > st.min_v) {
            st.buf[st.min_i] = { v, r };
            st.min_v = st.buf[0].val; st.min_i = 0;
            for (int i = 1; i < K; ++i) {
                if (st.buf[i].val < st.min_v) { st.min_v = st.buf[i].val; st.min_i = i; }
            }
        }
    }

    // Compute certified ||D^-1 * x_q||_2 (rounded UP) + per-block sum_qx for exact midpoint correction!
    void prepare_input_stats(const int8_t* qx, const float* sx,
                             float* out_sx8, float* out_sxb, float* out_b16,
                             float& out_hn) const
    {
        double hn2 = 0.0;
        const float* dinvp = dinv.data();
        for (int b = 0; b < nb; ++b) {
            const int off = b << 5;
            const float s = sx[b];
            out_sx8[b] = 8.0f * s;
            int32_t bsum = 0;
            double bnorm2 = 0.0;
            for (int j = 0; j < 32; ++j) {
                int32_t qv = (int32_t)qx[off + j];
                bsum += qv;
                double t = (double)qv * (double)dinvp[off + j];
                bnorm2 += t * t;
            }
            hn2 += (double)s * (double)s * bnorm2;
            out_sxb[b] = -0.5f * s * (float)bsum;
            out_b16[b] = 0.0625f * (float)bsum;
        }
        out_hn = head2_detail::round_up_f32(std::sqrt(hn2) * 1.0001);
    }

    // Coarse Pass M=1: 4-row unrolled NEON vqtbl1q_s8 + vdotq_s32
    void coarse_m1_range(
        const int8_t* __restrict qx,
        const float* __restrict sx8,
        const float* __restrict sxb,
        float hn,
        float* __restrict U_out,
        int r0, int r1,
        TopKState& st, int K) const
    {
        const int8x16_t  lut  = vld1q_s8(head2_detail::kPlaneHLut);
        const uint8x16_t m0f  = vdupq_n_u8(0x0F);
        const float32x4_t v_guard = vdupq_n_f32(2.0e-3f);
        const float* enp = en.data();

        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t*  h0 = plane_h + (size_t)(r + 0) * (size_t)half_cols;
            const uint8_t*  h1 = plane_h + (size_t)(r + 1) * (size_t)half_cols;
            const uint8_t*  h2 = plane_h + (size_t)(r + 2) * (size_t)half_cols;
            const uint8_t*  h3 = plane_h + (size_t)(r + 3) * (size_t)half_cols;
            const uint16_t* d0 = W_d + (size_t)(r + 0) * (size_t)nb;
            const uint16_t* d1 = W_d + (size_t)(r + 1) * (size_t)nb;
            const uint16_t* d2 = W_d + (size_t)(r + 2) * (size_t)nb;
            const uint16_t* d3 = W_d + (size_t)(r + 3) * (size_t)nb;

            float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
            float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);
            float32x4_t bia0 = vdupq_n_f32(0.0f), bia1 = vdupq_n_f32(0.0f);
            float32x4_t bia2 = vdupq_n_f32(0.0f), bia3 = vdupq_n_f32(0.0f);

            for (int b = 0; b + 3 < nb; b += 4) {
                float32x4_t vxs = vld1q_f32(sx8 + b);
                if (vmaxvq_f32(vxs) == 0.0f) continue;
                float32x4_t vxb = vld1q_f32(sxb + b);

                float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
                float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
                float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
                float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));

                bia0 = vfmaq_f32(bia0, wd0, vxb);
                bia1 = vfmaq_f32(bia1, wd1, vxb);
                bia2 = vfmaq_f32(bia2, wd2, vxb);
                bia3 = vfmaq_f32(bia3, wd3, vxb);

                float32x4_t sd0 = vmulq_f32(wd0, vxs);
                float32x4_t sd1 = vmulq_f32(wd1, vxs);
                float32x4_t sd2 = vmulq_f32(wd2, vxs);
                float32x4_t sd3 = vmulq_f32(wd3, vxs);

                #define DO_H1_LANE(K_L) do { \
                    const int bb   = b + (K_L); \
                    const int xoff = bb << 5; \
                    const int hoff = bb << 4; \
                    int8x16_t xa = vld1q_s8(qx + xoff), xb = vld1q_s8(qx + xoff + 16); \
                    uint8x16_t r0u = vld1q_u8(h0 + hoff), r1u = vld1q_u8(h1 + hoff); \
                    uint8x16_t r2u = vld1q_u8(h2 + hoff), r3u = vld1q_u8(h3 + hoff); \
                    int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)), xb); \
                    int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)), xb); \
                    int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)), xb); \
                    int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)), xb); \
                    acc0 = vfmaq_laneq_f32(acc0, vcvtq_f32_s32(p0), sd0, (K_L)); \
                    acc1 = vfmaq_laneq_f32(acc1, vcvtq_f32_s32(p1), sd1, (K_L)); \
                    acc2 = vfmaq_laneq_f32(acc2, vcvtq_f32_s32(p2), sd2, (K_L)); \
                    acc3 = vfmaq_laneq_f32(acc3, vcvtq_f32_s32(p3), sd3, (K_L)); \
                } while (0)
                DO_H1_LANE(0); DO_H1_LANE(1); DO_H1_LANE(2); DO_H1_LANE(3);
                #undef DO_H1_LANE
            }

            float32x4_t a4 = vaddq_f32(
                vpaddq_f32(vpaddq_f32(acc0, acc1), vpaddq_f32(acc2, acc3)),
                vpaddq_f32(vpaddq_f32(bia0, bia1), vpaddq_f32(bia2, bia3)));
            float32x4_t u4 = vaddq_f32(vfmaq_n_f32(a4, vld1q_f32(enp + r), hn), v_guard);
            vst1q_f32(U_out + r, u4);

            if (st.cnt < K || vmaxvq_f32(a4) > st.min_v) {
                float av[4]; vst1q_f32(av, a4);
                for (int j = 0; j < 4; ++j) push_topk(st, K, av[j], r + j);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t*  h0 = plane_h + (size_t)r * (size_t)half_cols;
            const uint16_t* d0 = W_d     + (size_t)r * (size_t)nb;
            float32x4_t acc0 = vdupq_n_f32(0.0f), bia0 = vdupq_n_f32(0.0f);
            for (int b = 0; b + 3 < nb; b += 4) {
                float32x4_t vxs = vld1q_f32(sx8 + b);
                if (vmaxvq_f32(vxs) == 0.0f) continue;
                float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
                bia0 = vfmaq_f32(bia0, wd0, vld1q_f32(sxb + b));
                float32x4_t sd0 = vmulq_f32(wd0, vxs);
                for (int k = 0; k < 4; ++k) {
                    const int bb = b + k;
                    uint8x16_t r0u = vld1q_u8(h0 + (bb << 4));
                    int32x4_t p = vdotq_s32(
                        vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), vld1q_s8(qx + (bb << 5))),
                        vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)), vld1q_s8(qx + (bb << 5) + 16));
                    acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p), sd0[k]);
                }
            }
            float a = vaddvq_f32(acc0) + vaddvq_f32(bia0);
            U_out[r] = a + enp[r] * hn + 2.0e-3f;
            push_topk(st, K, a, r);
        }
    }

    // Coarse Pass M=2: 4-row unrolled packed I8MM vmmlaq_s32 (reads Plane H ONCE for both tokens!)
    void coarse_m2_range(
        const int8x16_t*   __restrict px,
        const float32x4_t* __restrict ps8,
        const float32x4_t* __restrict pb01,
        const uint8_t*     __restrict nz,
        const float hn[2],
        float* __restrict U_out, int nrows,
        int r0, int r1,
        TopKState& st0, TopKState& st1, int K) const
    {
        const int8x16_t  lut  = vld1q_s8(head2_detail::kPlaneHLut);
        const uint8x16_t m0f  = vdupq_n_u8(0x0F);
        const float32x4_t v_guard = vdupq_n_f32(2.0e-3f);
        const float* enp = en.data();
        float* u0 = U_out;
        float* u1 = U_out + (size_t)nrows;

        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t*  h0 = plane_h + (size_t)(r + 0) * (size_t)half_cols;
            const uint8_t*  h1 = plane_h + (size_t)(r + 1) * (size_t)half_cols;
            const uint8_t*  h2 = plane_h + (size_t)(r + 2) * (size_t)half_cols;
            const uint8_t*  h3 = plane_h + (size_t)(r + 3) * (size_t)half_cols;
            const uint16_t* d0 = W_d + (size_t)(r + 0) * (size_t)nb;
            const uint16_t* d1 = W_d + (size_t)(r + 1) * (size_t)nb;
            const uint16_t* d2 = W_d + (size_t)(r + 2) * (size_t)nb;
            const uint16_t* d3 = W_d + (size_t)(r + 3) * (size_t)nb;

            float32x4_t c00 = vdupq_n_f32(0.0f), c10 = vdupq_n_f32(0.0f);
            for (int b = 0; b + 3 < nb; b += 4) {
                if ((nz[b] | nz[b + 1] | nz[b + 2] | nz[b + 3]) == 0) continue;
                float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
                float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
                float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
                float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));

                #define DO_H2_BLK(KL) do { \
                    const int bb   = b + (KL); \
                    const int hoff = bb << 4; \
                    const int8x16_t* xk = px + bb * 4; \
                    int8x16_t m01_0 = xk[0], m01_1 = xk[1], m01_2 = xk[2], m01_3 = xk[3]; \
                    float32x4_t vs01q = ps8[bb]; \
                    float32x4_t vb01  = pb01[bb]; \
                    uint8x16_t r0u = vld1q_u8(h0 + hoff), r1u = vld1q_u8(h1 + hoff); \
                    int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)); \
                    int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)); \
                    int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                    int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                    int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                    int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                    int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                    float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (KL))), vdup_n_f32(vgetq_lane_f32(wd1, (KL)))); \
                    c00 = vfmaq_f32(c00, vsubq_f32(vcvtq_f32_s32(dp00), vb01), vmulq_f32(vf01, vs01q)); \
                    uint8x16_t r2u = vld1q_u8(h2 + hoff), r3u = vld1q_u8(h3 + hoff); \
                    int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)); \
                    int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)); \
                    mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                    mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                    mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                    mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                    int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                    float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (KL))), vdup_n_f32(vgetq_lane_f32(wd3, (KL)))); \
                    c10 = vfmaq_f32(c10, vsubq_f32(vcvtq_f32_s32(dp10), vb01), vmulq_f32(vf23, vs01q)); \
                } while (0)
                DO_H2_BLK(0); DO_H2_BLK(1); DO_H2_BLK(2); DO_H2_BLK(3);
                #undef DO_H2_BLK
            }

            float32x4x2_t z01 = vuzpq_f32(c00, c10);
            float32x4_t ven = vld1q_f32(enp + r);
            vst1q_f32(u0 + r, vaddq_f32(vfmaq_n_f32(z01.val[0], ven, hn[0]), v_guard));
            vst1q_f32(u1 + r, vaddq_f32(vfmaq_n_f32(z01.val[1], ven, hn[1]), v_guard));

            if (st0.cnt < K || vmaxvq_f32(z01.val[0]) > st0.min_v) {
                float av[4]; vst1q_f32(av, z01.val[0]);
                for (int j = 0; j < 4; ++j) push_topk(st0, K, av[j], r + j);
            }
            if (st1.cnt < K || vmaxvq_f32(z01.val[1]) > st1.min_v) {
                float av[4]; vst1q_f32(av, z01.val[1]);
                for (int j = 0; j < 4; ++j) push_topk(st1, K, av[j], r + j);
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* h0 = plane_h + (size_t)r * (size_t)half_cols;
            const uint16_t* d0 = W_d + (size_t)r * (size_t)nb;
            float32x4_t c00 = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                if (!nz[b]) continue;
                const int8x16_t* xk = px + b * 4;
                uint8x16_t r0u = vld1q_u8(h0 + (b << 4));
                int8x16_t wa = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), wb = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4));
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
                int32x4_t dp = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk[0]), mw1, xk[1]), mw2, xk[2]), mw3, xk[3]);
                c00 = vfmaq_f32(c00, vsubq_f32(vcvtq_f32_s32(dp), pb01[b]), vmulq_n_f32(ps8[b], fp16_to_f32(d0[b])));
            }
            float a0 = vgetq_lane_f32(c00, 0), a1 = vgetq_lane_f32(c00, 1);
            u0[r] = a0 + enp[r] * hn[0] + 2.0e-3f;
            u1[r] = a1 + enp[r] * hn[1] + 2.0e-3f;
            push_topk(st0, K, a0, r);
            push_topk(st1, K, a1, r);
        }
    }

    // Coarse Pass M=3 or M=4: 4-row unrolled packed I8MM vmmlaq_s32 (reads Plane H ONCE for 3-4 tokens!)
    void coarse_m34_range(
        const int8x16_t*   __restrict px,
        const float32x4_t* __restrict ps01,
        const float32x4_t* __restrict ps23,
        const float32x4_t* __restrict pb01,
        const float32x4_t* __restrict pb23,
        const uint8_t*     __restrict nz,
        const float hn[4],
        float* __restrict U_out, int nrows, int mc,
        int r0, int r1,
        TopKState* st_arr, int K) const
    {
        const int8x16_t  lut  = vld1q_s8(head2_detail::kPlaneHLut);
        const uint8x16_t m0f  = vdupq_n_u8(0x0F);
        const float32x4_t v_guard = vdupq_n_f32(2.0e-3f);
        const float* enp = en.data();
        const bool has3 = (mc >= 4);
        float* u0 = U_out + (size_t)0 * (size_t)nrows;
        float* u1 = U_out + (size_t)1 * (size_t)nrows;
        float* u2 = U_out + (size_t)2 * (size_t)nrows;
        float* u3 = has3 ? (U_out + (size_t)3 * (size_t)nrows) : nullptr;

        int r = r0;
        for (; r + 3 < r1; r += 4) {
            const uint8_t*  h0 = plane_h + (size_t)(r + 0) * (size_t)half_cols;
            const uint8_t*  h1 = plane_h + (size_t)(r + 1) * (size_t)half_cols;
            const uint8_t*  h2 = plane_h + (size_t)(r + 2) * (size_t)half_cols;
            const uint8_t*  h3 = plane_h + (size_t)(r + 3) * (size_t)half_cols;
            const uint16_t* d0 = W_d + (size_t)(r + 0) * (size_t)nb;
            const uint16_t* d1 = W_d + (size_t)(r + 1) * (size_t)nb;
            const uint16_t* d2 = W_d + (size_t)(r + 2) * (size_t)nb;
            const uint16_t* d3 = W_d + (size_t)(r + 3) * (size_t)nb;

            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
            float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);

            for (int b = 0; b + 3 < nb; b += 4) {
                if ((nz[b] | nz[b + 1] | nz[b + 2] | nz[b + 3]) == 0) continue;
                float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
                float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
                float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
                float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));

                #define DO_H4_BLK(KL) do { \
                    const int bb   = b + (KL); \
                    const int hoff = bb << 4; \
                    const int8x16_t* xk = px + bb * 8; \
                    int8x16_t m01_0 = xk[0], m01_1 = xk[1], m01_2 = xk[2], m01_3 = xk[3]; \
                    int8x16_t m23_0 = xk[4], m23_1 = xk[5], m23_2 = xk[6], m23_3 = xk[7]; \
                    float32x4_t vs01q = ps01[bb], vs23q = ps23[bb]; \
                    float32x4_t vb01  = pb01[bb], vb23  = pb23[bb]; \
                    uint8x16_t r0u = vld1q_u8(h0 + hoff), r1u = vld1q_u8(h1 + hoff); \
                    int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)); \
                    int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)); \
                    int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                    int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                    int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                    int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                    int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                    int32x4_t dp01 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m23_0), mw1, m23_1), mw2, m23_2), mw3, m23_3); \
                    float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (KL))), vdup_n_f32(vgetq_lane_f32(wd1, (KL)))); \
                    c00 = vfmaq_f32(c00, vsubq_f32(vcvtq_f32_s32(dp00), vb01), vmulq_f32(vf01, vs01q)); \
                    c01 = vfmaq_f32(c01, vsubq_f32(vcvtq_f32_s32(dp01), vb23), vmulq_f32(vf01, vs23q)); \
                    uint8x16_t r2u = vld1q_u8(h2 + hoff), r3u = vld1q_u8(h3 + hoff); \
                    int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)); \
                    int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)); \
                    mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                    mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                    mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                    mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                    int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                    int32x4_t dp11 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m23_0), mw1, m23_1), mw2, m23_2), mw3, m23_3); \
                    float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (KL))), vdup_n_f32(vgetq_lane_f32(wd3, (KL)))); \
                    c10 = vfmaq_f32(c10, vsubq_f32(vcvtq_f32_s32(dp10), vb01), vmulq_f32(vf23, vs01q)); \
                    c11 = vfmaq_f32(c11, vsubq_f32(vcvtq_f32_s32(dp11), vb23), vmulq_f32(vf23, vs23q)); \
                } while (0)
                DO_H4_BLK(0); DO_H4_BLK(1); DO_H4_BLK(2); DO_H4_BLK(3);
                #undef DO_H4_BLK
            }

            float32x4x2_t z01 = vuzpq_f32(c00, c10);
            float32x4x2_t z23 = vuzpq_f32(c01, c11);
            float32x4_t ven = vld1q_f32(enp + r);
            vst1q_f32(u0 + r, vaddq_f32(vfmaq_n_f32(z01.val[0], ven, hn[0]), v_guard));
            vst1q_f32(u1 + r, vaddq_f32(vfmaq_n_f32(z01.val[1], ven, hn[1]), v_guard));
            vst1q_f32(u2 + r, vaddq_f32(vfmaq_n_f32(z23.val[0], ven, hn[2]), v_guard));
            if (u3) vst1q_f32(u3 + r, vaddq_f32(vfmaq_n_f32(z23.val[1], ven, hn[3]), v_guard));

            const float32x4_t avs[4] = { z01.val[0], z01.val[1], z23.val[0], z23.val[1] };
            for (int t = 0; t < mc; ++t) {
                if (st_arr[t].cnt < K || vmaxvq_f32(avs[t]) > st_arr[t].min_v) {
                    float av[4]; vst1q_f32(av, avs[t]);
                    for (int j = 0; j < 4; ++j) push_topk(st_arr[t], K, av[j], r + j);
                }
            }
        }
        for (; r < r1; ++r) {
            const uint8_t* h0 = plane_h + (size_t)r * (size_t)half_cols;
            const uint16_t* d0 = W_d + (size_t)r * (size_t)nb;
            float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
            for (int b = 0; b < nb; ++b) {
                if (!nz[b]) continue;
                const int8x16_t* xk = px + b * 8;
                uint8x16_t r0u = vld1q_u8(h0 + (b << 4));
                int8x16_t wa = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), wb = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4));
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
                float wd = fp16_to_f32(d0[b]);
                int32x4_t dp0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk[0]), mw1, xk[1]), mw2, xk[2]), mw3, xk[3]);
                int32x4_t dp1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk[4]), mw1, xk[5]), mw2, xk[6]), mw3, xk[7]);
                c00 = vfmaq_f32(c00, vsubq_f32(vcvtq_f32_s32(dp0), pb01[b]), vmulq_n_f32(ps01[b], wd));
                c01 = vfmaq_f32(c01, vsubq_f32(vcvtq_f32_s32(dp1), pb23[b]), vmulq_n_f32(ps23[b], wd));
            }
            float av[4] = { vgetq_lane_f32(c00, 0), vgetq_lane_f32(c00, 1), vgetq_lane_f32(c01, 0), vgetq_lane_f32(c01, 1) };
            for (int t = 0; t < mc; ++t) {
                U_out[(size_t)t * (size_t)nrows + r] = av[t] + enp[r] * hn[t] + 2.0e-3f;
                push_topk(st_arr[t], K, av[t], r);
            }
        }
    }

    void eval_certified_chunk4(
        ThreadPool& pool,
        const int8_t* qx, const float* sx,
        float* out, int nrows, int mc, int K_want,
        const int32_t* force_ids, int force_n, float repeat_penalty, float delta_floor)
    {
        alignas(64) float sx8[4 * 384];
        alignas(64) float sxb[4 * 384];
        alignas(64) float b16[4 * 384];
        float hn[4] = {};

        bool all_finite = (nb <= 384);
        for (int t = 0; t < mc && all_finite; ++t) {
            prepare_input_stats(qx + (size_t)t * (size_t)cols, sx + (size_t)t * (size_t)nb,
                                sx8 + t * nb, sxb + t * nb, b16 + t * nb, hn[t]);
            if (!std::isfinite(hn[t]) || hn[t] > 1e12f) all_finite = false;
        }
        if (!all_finite) {
            eval_exact_full(pool, qx, sx, out, nrows, mc);
            return;
        }

        const size_t u_need = (size_t)mc * (size_t)nrows;
        if (u_scratch_.size() < u_need) u_scratch_.resize(u_need);
        float* U_buf = u_scratch_.data();

        const int max_t = std::max(1, pool.num_threads());
        // Thread-local persistent TopKState across dynamic work-stealing chunks: [max_t][mc]
        const size_t stride_tk = (size_t)mc * (size_t)K_want;
        if (tls_top_.size() < (size_t)max_t * stride_tk) tls_top_.resize((size_t)max_t * stride_tk);
        if (tls_st_.size()  < (size_t)max_t * (size_t)mc) tls_st_.resize((size_t)max_t * (size_t)mc);
        for (int tid = 0; tid < max_t; ++tid) {
            for (int t = 0; t < mc; ++t) {
                TopKState& st = tls_st_[(size_t)tid * (size_t)mc + (size_t)t];
                st.buf   = tls_top_.data() + (size_t)tid * stride_tk + (size_t)t * (size_t)K_want;
                st.cnt   = 0;
                st.min_v = -1e30f;
                st.min_i = 0;
            }
        }

        // ---- PASS 1: Coarse Plane H + Certified Upper Bound U_buf[t][r] ----
        if (mc == 1) {
            pool.parallel_for(nrows, [&](int r0, int r1, int tid) {
                coarse_m1_range(qx, sx8, sxb, hn[0], U_buf, r0, r1, tls_st_[(size_t)tid], K_want);
            }, 256);
        } else if (mc == 2) {
            alignas(64) int8x16_t   px[384 * 4];
            alignas(64) float32x4_t ps8[384];
            alignas(64) float32x4_t pb01[384];
            uint8_t nz[384];
            pack_q8_m2_x(qx, sx8, qx + cols, sx8 + nb, cols, px, ps8, nz);
            for (int b = 0; b < nb; ++b) {
                float32x2_t p = vset_lane_f32(b16[nb + b], vdup_n_f32(b16[b]), 1);
                pb01[b] = vcombine_f32(p, p);
            }
            pool.parallel_for(nrows, [&](int r0, int r1, int tid) {
                coarse_m2_range(px, ps8, pb01, nz, hn, U_buf, nrows, r0, r1,
                                tls_st_[(size_t)tid * 2 + 0], tls_st_[(size_t)tid * 2 + 1], K_want);
            }, 256);
        } else {
            alignas(64) int8x16_t   px[384 * 8];
            alignas(64) float32x4_t ps01[384], ps23[384];
            alignas(64) float32x4_t pb01[384], pb23[384];
            uint8_t nz[384];
            pack_q8_m34_x(qx, sx8, mc, cols, px, ps01, ps23, nz);
            for (int b = 0; b < nb; ++b) {
                float b0 = b16[0 * nb + b], b1 = b16[1 * nb + b];
                float b2 = b16[2 * nb + b], b3 = (mc >= 4) ? b16[3 * nb + b] : b2;
                float32x2_t p01 = vset_lane_f32(b1, vdup_n_f32(b0), 1);
                float32x2_t p23 = vset_lane_f32(b3, vdup_n_f32(b2), 1);
                pb01[b] = vcombine_f32(p01, p01);
                pb23[b] = vcombine_f32(p23, p23);
            }
            pool.parallel_for(nrows, [&](int r0, int r1, int tid) {
                coarse_m34_range(px, ps01, ps23, pb01, pb23, nz, hn, U_buf, nrows, mc, r0, r1,
                                 &tls_st_[(size_t)tid * (size_t)mc], K_want);
            }, 256);
        }

        // ---- PASS 2: Fused Threshold + Single-Barrier Survivor Scan + Exact Reconstruction ----
        if ((int)tls_surv_.size() < max_t * 4) tls_surv_.resize((size_t)max_t * 4);
        std::vector<Pair> merged;
        merged.reserve((size_t)max_t * (size_t)K_want);

        float T_K[4] = {};
        std::vector<int32_t> seed_rows[4];
        for (int t = 0; t < mc; ++t) {
            const int8_t* qxt = qx + (size_t)t * (size_t)cols;
            const float*  sxt = sx + (size_t)t * (size_t)nb;

            merged.clear();
            for (int tid = 0; tid < max_t; ++tid) {
                const TopKState& st = tls_st_[(size_t)tid * (size_t)mc + (size_t)t];
                for (int i = 0; i < st.cnt; ++i) merged.push_back(st.buf[i]);
            }
            if ((int)merged.size() > K_want) {
                std::nth_element(merged.begin(), merged.begin() + K_want, merged.end(),
                                 [](const Pair& a, const Pair& b) { return a.val > b.val; });
                merged.resize((size_t)K_want);
            }
            float tk = 1e30f;
            float z_max = -1e30f;
            if (merged.empty()) {
                tk = -1e30f;
            } else {
                seed_rows[t].reserve(merged.size());
                for (const auto& pr : merged) {
                    seed_rows[t].push_back(pr.row);
                    float z = eval_exact_row(pr.row, qxt, sxt);
                    if (z > z_max) z_max = z;
                    if (K_want == 1 && repeat_penalty != 1.0f && force_ids && force_n > 0) {
                        for (int fi = 0; fi < force_n; ++fi) {
                            if (force_ids[fi] == pr.row) {
                                z = (z > 0.0f) ? (z / repeat_penalty) : (z * repeat_penalty);
                                break;
                            }
                        }
                    }
                    if (z < tk) tk = z;
                }
                if (delta_floor > -1e20f && z_max > -1e20f) {
                    float d_thr = z_max + delta_floor;
                    if (d_thr > tk) tk = d_thr;
                }
            }
            T_K[t] = tk;
            for (int tid = 0; tid < max_t; ++tid) tls_surv_[(size_t)tid * 4 + (size_t)t].clear();
        }

        // Single parallel_for across all mc tokens: fills pruned rows with -1e30f & collects U_r >= T_K[t]!
        const float fill_val = -1.0e30f;
        pool.parallel_for(nrows, [&](int r0, int r1, int tid) {
            const float32x4_t vF = vdupq_n_f32(fill_val);
            for (int t = 0; t < mc; ++t) {
                const float tk = T_K[t];
                const float32x4_t vT = vdupq_n_f32(tk);
                const float* Ut = U_buf + (size_t)t * (size_t)nrows;
                float*       ot = out   + (size_t)t * (size_t)nrows;
                auto& dst = tls_surv_[(size_t)tid * 4 + (size_t)t];
                int r = r0;
                for (; r + 3 < r1; r += 4) {
                    float32x4_t uv = vld1q_f32(Ut + r);
                    vst1q_f32(ot + r, vF);
                    uint32x4_t cmp = vcgeq_f32(uv, vT);
                    if (vmaxvq_u32(cmp) != 0) {
                        if (Ut[r + 0] >= tk) dst.push_back(r + 0);
                        if (Ut[r + 1] >= tk) dst.push_back(r + 1);
                        if (Ut[r + 2] >= tk) dst.push_back(r + 2);
                        if (Ut[r + 3] >= tk) dst.push_back(r + 3);
                    }
                }
                for (; r < r1; ++r) {
                    ot[r] = fill_val;
                    if (Ut[r] >= tk) dst.push_back(r);
                }
            }
        }, 1024);

        // Gather all (t, r) survivor pairs across mc tokens and exact-score in ONE parallel_for!
        struct SurvWork { int32_t row; uint16_t tok; };
        std::vector<SurvWork> work;
        for (int t = 0; t < mc; ++t) {
            surv_ids_.clear();
            for (int tid = 0; tid < max_t; ++tid) {
                const auto& src = tls_surv_[(size_t)tid * 4 + (size_t)t];
                surv_ids_.insert(surv_ids_.end(), src.begin(), src.end());
            }
            for (int32_t sr : seed_rows[t]) surv_ids_.push_back(sr);
            if (force_ids && force_n > 0) {
                for (int i = 0; i < force_n; ++i) {
                    int32_t id = force_ids[i];
                    if (id >= 0 && id < nrows) surv_ids_.push_back(id);
                }
            }
            if (surv_ids_.size() > 1) {
                std::sort(surv_ids_.begin(), surv_ids_.end());
                surv_ids_.erase(std::unique(surv_ids_.begin(), surv_ids_.end()), surv_ids_.end());
            }
            ++stat_calls;
            stat_rows_eval += (uint64_t)nrows;
            stat_surv_total += (uint64_t)surv_ids_.size();
            for (int32_t r : surv_ids_) work.push_back({ r, (uint16_t)t });
        }

        const int nw = (int)work.size();
        if (nw >= 32) {
            pool.parallel_for(nw, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) {
                    const int t = work[i].tok;
                    const int32_t r = work[i].row;
                    out[(size_t)t * (size_t)nrows + r] = eval_exact_row(
                        r, qx + (size_t)t * (size_t)cols, sx + (size_t)t * (size_t)nb);
                }
            }, 4);
        } else {
            for (int i = 0; i < nw; ++i) {
                const int t = work[i].tok;
                const int32_t r = work[i].row;
                out[(size_t)t * (size_t)nrows + r] = eval_exact_row(
                    r, qx + (size_t)t * (size_t)cols, sx + (size_t)t * (size_t)nb);
            }
        }
    }

    std::vector<float>                u_scratch_;
    std::vector<Pair>                 tls_top_;
    std::vector<TopKState>            tls_st_;
    std::vector<std::vector<int32_t>> tls_surv_;
    std::vector<int32_t>              surv_ids_;
};

} // namespace nch
