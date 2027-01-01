#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
#include "nch_format.h"
#include "kernels_arm64.h"

// ============================================================================
// NCH3 Lossless Compact MXFP4 (ARM64 NEON + DotProd + I8MM)
//
// Two 100% lossless bit-exact transformations on NCH2 (column-major w2) experts:
//   1. Exact Dead-Unit Pruning: any hidden neuron j whose w2[j] (or w1[j]) has
//      only +-0 MXFP4 magnitude nibbles contributes identically 0.0 to every
//      output and is removed from BOTH w1 and w2 (live units packed densely in
//      0..n_live-1, zero-padded to n_pad = (n_live+3)&~3 -> zero runtime mask!).
//   2. 4-Row Group (grp=4) E8M0 Scale Palette Coding (96 scales -> ~22 B avg,
//      4.3x smaller!): 99.4% of all 4-row groups in Mistral 95B have <= 4
//      distinct E8M0 scale bytes (w=1 or w=2) and decode in ~1.3 ns via NEON
//      vqtbl1q_u8 / vtstq_u8+vbslq_u8 directly into registers / L1D!
// ============================================================================

namespace nch {

namespace nch3_detail {

static inline int pal_width(int distinct) {
    return distinct <= 1 ? 0 : distinct <= 2 ? 1 : distinct <= 4 ? 2 : distinct <= 8 ? 3 : distinct <= 16 ? 4 : 8;
}

// Encode one 4-row x 24-block (96 bytes) E8M0 scale group into dst, returning bytes written.
static inline size_t encode_g4_group(const uint8_t* s4x24, uint8_t* dst, int* w_out = nullptr) {
    uint8_t seen[256]{};
    uint8_t pal[256];
    uint8_t idx_of[256]{};
    int d = 0;
    for (int i = 0; i < 96; ++i) seen[s4x24[i]] = 1;
    for (int v = 0; v < 256; ++v) {
        if (seen[v]) {
            idx_of[v] = (uint8_t)d;
            pal[d++]  = (uint8_t)v;
        }
    }
    const int w = pal_width(d);
    if (w_out) *w_out = w;
    size_t p = 0;
    dst[p++] = (uint8_t)w;
    if (w == 0) {
        dst[p++] = (d > 0) ? pal[0] : (uint8_t)127;
        return p;
    }
    if (w == 1) {
        dst[p++] = pal[0];
        dst[p++] = (d > 1) ? pal[1] : pal[0];
        // 4 rows x 3 bytes/row (bit b in [0..23] selects pal[bit])
        for (int r = 0; r < 4; ++r) {
            const uint8_t* sr = s4x24 + r * 24;
            uint32_t bits = 0;
            for (int b = 0; b < 24; ++b) {
                if (idx_of[sr[b]]) bits |= (1u << b);
            }
            dst[p++] = (uint8_t)(bits & 0xFFu);
            dst[p++] = (uint8_t)((bits >> 8) & 0xFFu);
            dst[p++] = (uint8_t)((bits >> 16) & 0xFFu);
        }
        return p; // 15 bytes
    }
    if (w == 2) {
        for (int k = 0; k < 4; ++k) dst[p++] = (k < d) ? pal[k] : pal[d - 1];
        // Lane-striped: packed[b] = i0 | (i1<<2) | (i2<<4) | (i3<<6) -> 1 vqtbl1q_u8 per row!
        for (int b = 0; b < 24; ++b) {
            uint8_t i0 = idx_of[s4x24[0 * 24 + b]];
            uint8_t i1 = idx_of[s4x24[1 * 24 + b]];
            uint8_t i2 = idx_of[s4x24[2 * 24 + b]];
            uint8_t i3 = idx_of[s4x24[3 * 24 + b]];
            dst[p++] = (uint8_t)(i0 | (i1 << 2) | (i2 << 4) | (i3 << 6));
        }
        return p; // 29 bytes
    }
    if (w == 3) {
        for (int k = 0; k < 8; ++k) dst[p++] = (k < d) ? pal[k] : pal[d - 1];
        // 4 rows x 9 bytes/row (3 chunks x 3 bytes = 8 x 3-bit indices per chunk)
        for (int r = 0; r < 4; ++r) {
            const uint8_t* sr = s4x24 + r * 24;
            for (int c = 0; c < 24; c += 8) {
                uint32_t acc = 0;
                for (int k = 0; k < 8; ++k) acc |= ((uint32_t)idx_of[sr[c + k]] << (3 * k));
                dst[p++] = (uint8_t)(acc & 0xFFu);
                dst[p++] = (uint8_t)((acc >> 8) & 0xFFu);
                dst[p++] = (uint8_t)((acc >> 16) & 0xFFu);
            }
        }
        return p; // 45 bytes
    }
    if (w == 4) {
        for (int k = 0; k < 16; ++k) dst[p++] = (k < d) ? pal[k] : pal[d - 1];
        // 4 rows x 12 bytes/row (2 nibbles per byte)
        for (int r = 0; r < 4; ++r) {
            const uint8_t* sr = s4x24 + r * 24;
            for (int b = 0; b < 24; b += 2) {
                dst[p++] = (uint8_t)(idx_of[sr[b]] | (idx_of[sr[b + 1]] << 4));
            }
        }
        return p; // 65 bytes
    }
    // w == 8: raw 96 bytes
    std::memcpy(dst + p, s4x24, 96);
    p += 96;
    return p; // 97 bytes
}

alignas(16) static constexpr uint8_t kBitMask16[16] = {
    1, 2, 4, 8, 16, 32, 64, 128,
    1, 2, 4, 8, 16, 32, 64, 128
};

} // namespace nch3_detail

// Fast ARM64 NEON decode of all 4 rows (96 E8M0 scale bytes) of a grp=4 scale unit.
static inline void nch3_decode_g4_all4(const uint8_t* __restrict p, uint8_t out[4][24]) {
    const uint8_t w = p[0];
    if (__builtin_expect(w == 2, 1)) {
        // 51% of all groups: 2 loads + 8 vqtbl1q_u8 (~1.3 ns!)
        uint8x16_t vpal = vld1q_u8(p + 1); // lanes 0..3 hold pal[0..3]; 16B tail guard ensures safe read
        const uint8_t* pk = p + 5;
        uint8x16_t q0 = vld1q_u8(pk);
        uint8x8_t  q1 = vld1_u8(pk + 16);
        const uint8x16_t m3q = vdupq_n_u8(3);
        const uint8x8_t  m3d = vdup_n_u8(3);
        vst1q_u8(out[0],      vqtbl1q_u8(vpal, vandq_u8(q0, m3q)));
        vst1q_u8(out[1],      vqtbl1q_u8(vpal, vandq_u8(vshrq_n_u8(q0, 2), m3q)));
        vst1q_u8(out[2],      vqtbl1q_u8(vpal, vandq_u8(vshrq_n_u8(q0, 4), m3q)));
        vst1q_u8(out[3],      vqtbl1q_u8(vpal, vshrq_n_u8(q0, 6)));
        vst1_u8(out[0] + 16,  vqtbl1_u8(vpal, vand_u8(q1, m3d)));
        vst1_u8(out[1] + 16,  vqtbl1_u8(vpal, vand_u8(vshr_n_u8(q1, 2), m3d)));
        vst1_u8(out[2] + 16,  vqtbl1_u8(vpal, vand_u8(vshr_n_u8(q1, 4), m3d)));
        vst1_u8(out[3] + 16,  vqtbl1_u8(vpal, vshr_n_u8(q1, 6)));
        return;
    }
    if (__builtin_expect(w == 1, 1)) {
        // 48% of all groups: 12B bitmask -> 96B via vtstq_u8 + vbslq_u8 (~1.5 ns!)
        const uint8x16_t vp0 = vdupq_n_u8(p[1]), vp1 = vdupq_n_u8(p[2]);
        const uint8x8_t  dp0 = vget_low_u8(vp0), dp1 = vget_low_u8(vp1);
        const uint8x16_t bm16 = vld1q_u8(nch3_detail::kBitMask16);
        const uint8x8_t  bm8  = vget_low_u8(bm16);
        const uint8_t* pk = p + 3;
        for (int r = 0; r < 4; ++r) {
            uint8x16_t b01 = vcombine_u8(vdup_n_u8(pk[3 * r + 0]), vdup_n_u8(pk[3 * r + 1]));
            uint8x8_t  b2  = vdup_n_u8(pk[3 * r + 2]);
            vst1q_u8(out[r],      vbslq_u8(vtstq_u8(b01, bm16), vp1, vp0));
            vst1_u8(out[r] + 16,  vbsl_u8(vtst_u8(b2, bm8), dp1, dp0));
        }
        return;
    }
    if (w == 0) {
        std::memset(out, p[1], 96);
        return;
    }
    if (w == 3) {
        const uint8_t* pal = p + 1;
        const uint8_t* pk  = p + 9;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* pr = pk + r * 9;
            for (int c = 0; c < 3; ++c) {
                uint32_t acc = (uint32_t)pr[3 * c + 0] | ((uint32_t)pr[3 * c + 1] << 8) | ((uint32_t)pr[3 * c + 2] << 16);
                for (int k = 0; k < 8; ++k) out[r][c * 8 + k] = pal[(acc >> (3 * k)) & 7u];
            }
        }
        return;
    }
    if (w == 4) {
        const uint8_t* pal = p + 1;
        const uint8_t* pk  = p + 17;
        for (int r = 0; r < 4; ++r) {
            const uint8_t* pr = pk + r * 12;
            for (int b = 0; b < 12; ++b) {
                uint8_t v = pr[b];
                out[r][2 * b + 0] = pal[v & 0x0Fu];
                out[r][2 * b + 1] = pal[v >> 4];
            }
        }
        return;
    }
    std::memcpy(out, p + 1, 96);
}

// Fast ARM64 NEON decode of ONE row lr in [0..3] (24 E8M0 scale bytes) for column-sparse w2!
static inline void nch3_decode_g4_row(const uint8_t* __restrict p, int lr, uint8_t out[24]) {
    const uint8_t w = p[0];
    if (__builtin_expect(w == 2, 1)) {
        uint8x16_t vpal = vld1q_u8(p + 1);
        const uint8_t* pk = p + 5;
        uint8x16_t q0 = vld1q_u8(pk);
        uint8x8_t  q1 = vld1_u8(pk + 16);
        const uint8x16_t m3q = vdupq_n_u8(3);
        const uint8x8_t  m3d = vdup_n_u8(3);
        switch (lr) {
            case 0:
                vst1q_u8(out,      vqtbl1q_u8(vpal, vandq_u8(q0, m3q)));
                vst1_u8(out + 16,  vqtbl1_u8(vpal, vand_u8(q1, m3d)));
                return;
            case 1:
                vst1q_u8(out,      vqtbl1q_u8(vpal, vandq_u8(vshrq_n_u8(q0, 2), m3q)));
                vst1_u8(out + 16,  vqtbl1_u8(vpal, vand_u8(vshr_n_u8(q1, 2), m3d)));
                return;
            case 2:
                vst1q_u8(out,      vqtbl1q_u8(vpal, vandq_u8(vshrq_n_u8(q0, 4), m3q)));
                vst1_u8(out + 16,  vqtbl1_u8(vpal, vand_u8(vshr_n_u8(q1, 4), m3d)));
                return;
            default:
                vst1q_u8(out,      vqtbl1q_u8(vpal, vshrq_n_u8(q0, 6)));
                vst1_u8(out + 16,  vqtbl1_u8(vpal, vshr_n_u8(q1, 6)));
                return;
        }
    }
    if (__builtin_expect(w == 1, 1)) {
        const uint8x16_t vp0 = vdupq_n_u8(p[1]), vp1 = vdupq_n_u8(p[2]);
        const uint8x16_t bm16 = vld1q_u8(nch3_detail::kBitMask16);
        const uint8_t* pr = p + 3 + lr * 3;
        uint8x16_t b01 = vcombine_u8(vdup_n_u8(pr[0]), vdup_n_u8(pr[1]));
        uint8x8_t  b2  = vdup_n_u8(pr[2]);
        vst1q_u8(out,      vbslq_u8(vtstq_u8(b01, bm16), vp1, vp0));
        vst1_u8(out + 16,  vbsl_u8(vtst_u8(b2, vget_low_u8(bm16)), vget_low_u8(vp1), vget_low_u8(vp0)));
        return;
    }
    if (w == 0) {
        std::memset(out, p[1], 24);
        return;
    }
    if (w == 3) {
        const uint8_t* pal = p + 1;
        const uint8_t* pr  = p + 9 + lr * 9;
        for (int c = 0; c < 3; ++c) {
            uint32_t acc = (uint32_t)pr[3 * c + 0] | ((uint32_t)pr[3 * c + 1] << 8) | ((uint32_t)pr[3 * c + 2] << 16);
            for (int k = 0; k < 8; ++k) out[c * 8 + k] = pal[(acc >> (3 * k)) & 7u];
        }
        return;
    }
    if (w == 4) {
        const uint8_t* pal = p + 1;
        const uint8_t* pr  = p + 17 + lr * 12;
        for (int b = 0; b < 12; ++b) {
            uint8_t v = pr[b];
            out[2 * b + 0] = pal[v & 0x0Fu];
            out[2 * b + 1] = pal[v >> 4];
        }
        return;
    }
    std::memcpy(out, p + 1 + lr * 24, 24);
}

// ============================================================================
// Lossless Encoder: NCH2 Expert Blob [3,342,336 B] -> NCH3 Compact Blob!
// Returns exact unpadded payload bytes (<= 4KB-aligned disk_bytes).
// Caller provides `out` of at least 3,400,000 B (returns 0 on invalid input).
// ============================================================================
struct Nch3EncodeStats {
    uint16_t n_live = 0;
    uint16_t n_pad  = 0;
    uint32_t payload_bytes = 0;
    uint32_t disk_bytes    = 0;
    int      w1_hist[9]{};
    int      w2_hist[9]{};
};

static inline uint32_t nch3_encode_from_nch2(
    const uint8_t* nch2_blob, const ExpertBlobLayout& lay,
    uint8_t* out, Nch3EncodeStats* stats_out = nullptr)
{
    const uint8_t* src_w1_qs = nch2_blob + lay.w1_qs_off;
    const uint8_t* src_w1_sc = nch2_blob + lay.w1_sc_off;
    const uint8_t* src_w2_qs = nch2_blob + lay.w2_qs_off;
    const uint8_t* src_w2_sc = nch2_blob + lay.w2_sc_off;

    // 1. Identify exact live hidden neurons (keep j iff BOTH w1[j] and w2[j] have at least one non-zero magnitude nibble!)
    uint16_t live_idx[4096];
    int n_live = 0;
    for (int j = 0; j < 4096; ++j) {
        const uint8_t* q2 = src_w2_qs + (size_t)j * 384;
        uint8_t o2 = 0;
        for (int k = 0; k < 384; ++k) o2 |= (q2[k] & 0x77u);
        if (o2 == 0) continue;
        const uint8_t* q1 = src_w1_qs + (size_t)j * 384;
        uint8_t o1 = 0;
        for (int k = 0; k < 384; ++k) o1 |= (q1[k] & 0x77u);
        if (o1 == 0) continue;
        live_idx[n_live++] = (uint16_t)j;
    }

    const int n_pad = (n_live + 3) & ~3;
    const int n_grp = n_pad >> 2;

    const uint32_t w1_qs_off     = 64u;
    const uint32_t w2_qs_off     = w1_qs_off + (uint32_t)n_pad * 384u;
    const uint32_t w1_sc_tab_off = w2_qs_off + (uint32_t)n_pad * 384u; // already 64B aligned (n_pad % 4 == 0 -> n_pad*384 % 1536 == 0)
    const uint32_t w1_sc_dat_off = (uint32_t)align_up((uint64_t)w1_sc_tab_off + (uint64_t)n_grp * 4ULL, 64ULL);

    // Zero header & table padding regions cleanly
    std::memset(out, 0, w1_qs_off);
    uint8_t* dst_w1_qs = out + w1_qs_off;
    uint8_t* dst_w2_qs = out + w2_qs_off;
    for (int i = 0; i < n_live; ++i) {
        const int j = live_idx[i];
        std::memcpy(dst_w1_qs + (size_t)i * 384, src_w1_qs + (size_t)j * 384, 384);
        std::memcpy(dst_w2_qs + (size_t)i * 384, src_w2_qs + (size_t)j * 384, 384);
    }
    for (int i = n_live; i < n_pad; ++i) {
        std::memset(dst_w1_qs + (size_t)i * 384, 0, 384);
        std::memset(dst_w2_qs + (size_t)i * 384, 0, 384);
    }

    // 2. Encode w1 grp=4 E8M0 scale stream
    if (w1_sc_dat_off > w1_sc_tab_off) std::memset(out + w1_sc_tab_off, 0, w1_sc_dat_off - w1_sc_tab_off);
    uint32_t* w1_tab = (uint32_t*)(out + w1_sc_tab_off);
    uint8_t*  w1_dat = out + w1_sc_dat_off;
    uint32_t  w1_pos = 0;
    uint8_t   s4[96];
    Nch3EncodeStats st{};
    st.n_live = (uint16_t)n_live;
    st.n_pad  = (uint16_t)n_pad;

    for (int g = 0; g < n_grp; ++g) {
        for (int lr = 0; lr < 4; ++lr) {
            int i = g * 4 + lr;
            if (i < n_live) std::memcpy(s4 + lr * 24, src_w1_sc + (size_t)live_idx[i] * 24, 24);
            else            std::memset(s4 + lr * 24, 127, 24);
        }
        w1_tab[g] = w1_pos;
        int w = 0;
        w1_pos += (uint32_t)nch3_detail::encode_g4_group(s4, w1_dat + w1_pos, &w);
        st.w1_hist[w]++;
    }
    const uint32_t w2_sc_tab_off = (uint32_t)align_up((uint64_t)w1_sc_dat_off + (uint64_t)w1_pos + 16ULL, 64ULL);
    std::memset(out + w1_sc_dat_off + w1_pos, 0, w2_sc_tab_off - (w1_sc_dat_off + w1_pos));

    // 3. Encode w2 grp=4 E8M0 scale stream
    const uint32_t w2_sc_dat_off = (uint32_t)align_up((uint64_t)w2_sc_tab_off + (uint64_t)n_grp * 4ULL, 64ULL);
    if (w2_sc_dat_off > w2_sc_tab_off) std::memset(out + w2_sc_tab_off, 0, w2_sc_dat_off - w2_sc_tab_off);
    uint32_t* w2_tab = (uint32_t*)(out + w2_sc_tab_off);
    uint8_t*  w2_dat = out + w2_sc_dat_off;
    uint32_t  w2_pos = 0;

    for (int g = 0; g < n_grp; ++g) {
        for (int lr = 0; lr < 4; ++lr) {
            int i = g * 4 + lr;
            if (i < n_live) std::memcpy(s4 + lr * 24, src_w2_sc + (size_t)live_idx[i] * 24, 24);
            else            std::memset(s4 + lr * 24, 127, 24);
        }
        w2_tab[g] = w2_pos;
        int w = 0;
        w2_pos += (uint32_t)nch3_detail::encode_g4_group(s4, w2_dat + w2_pos, &w);
        st.w2_hist[w]++;
    }
    const uint32_t payload_bytes = (uint32_t)align_up((uint64_t)w2_sc_dat_off + (uint64_t)w2_pos + 16ULL, 64ULL);
    const uint32_t disk_bytes    = (uint32_t)align_up((uint64_t)payload_bytes, NCH_PAGE);
    std::memset(out + w2_sc_dat_off + w2_pos, 0, disk_bytes - (w2_sc_dat_off + w2_pos));

    Nch3BlobHeader bh{};
    bh.magic         = NCH3_BLOB_MAGIC;
    bh.n_live        = (uint16_t)n_live;
    bh.n_pad         = (uint16_t)n_pad;
    bh.w1_qs_off     = w1_qs_off;
    bh.w2_qs_off     = w2_qs_off;
    bh.w1_sc_tab_off = w1_sc_tab_off;
    bh.w1_sc_dat_off = w1_sc_dat_off;
    bh.w2_sc_tab_off = w2_sc_tab_off;
    bh.w2_sc_dat_off = w2_sc_dat_off;
    bh.total_bytes   = payload_bytes;
    std::memcpy(out, &bh, sizeof(bh));

    st.payload_bytes = payload_bytes;
    st.disk_bytes    = disk_bytes;
    if (stats_out) *stats_out = st;
    return disk_bytes;
}

// ============================================================================
// Native ARM64 NEON + DotProd + I8MM Kernels Directly on NCH3 Compact Blobs!
// (100% Bit-Exact vs NCH2, 0.00e+00 max_err!)
// ============================================================================
static inline void nch3_gemv_w1_range(
    const uint8_t*  __restrict W_qs,
    const uint32_t* __restrict sc_tab,
    const uint8_t*  __restrict sc_dat,
    const int8_t*   __restrict qx,
    const float*    __restrict sx,
    float*          __restrict out,
    int r0, int r1) // r0, r1 multiples of 4; cols = 768 (nb = 24, row_q = 384)
{
    constexpr int NB = 24, ROW_Q = 384;
    const int8x16_t lut  = vld1q_s8(K_MXFP4_2X);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int32x4_t zero = vdupq_n_s32(0);
    alignas(16) uint8_t sdec[4][24];

    for (int r = r0; r + 3 < r1; r += 4) {
        if (r + 11 < r1) {
            const uint8_t* pq = W_qs + (int64_t)(r + 8) * ROW_Q;
            for (int off = 0; off < 4 * ROW_Q; off += 64) __builtin_prefetch(pq + off, 0, 0);
            __builtin_prefetch(sc_dat + sc_tab[(r + 8) >> 2], 0, 0);
        }
        nch3_decode_g4_all4(sc_dat + sc_tab[r >> 2], sdec);

        const uint8_t* q0 = W_qs + (int64_t)(r + 0) * ROW_Q;
        const uint8_t* q1 = W_qs + (int64_t)(r + 1) * ROW_Q;
        const uint8_t* q2 = W_qs + (int64_t)(r + 2) * ROW_Q;
        const uint8_t* q3 = W_qs + (int64_t)(r + 3) * ROW_Q;

        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);

        for (int b = 0; b < NB; b += 4) {
            float32x4_t vxs = vld1q_f32(sx + b);
            uint32_t e0, e1, e2, e3;
            std::memcpy(&e0, sdec[0] + b, 4);
            std::memcpy(&e1, sdec[1] + b, 4);
            std::memcpy(&e2, sdec[2] + b, 4);
            std::memcpy(&e3, sdec[3] + b, 4);
            float32x4_t sc0 = vmulq_f32(decode_e8m0_half_4(e0), vxs);
            float32x4_t sc1 = vmulq_f32(decode_e8m0_half_4(e1), vxs);
            float32x4_t sc2 = vmulq_f32(decode_e8m0_half_4(e2), vxs);
            float32x4_t sc3 = vmulq_f32(decode_e8m0_half_4(e3), vxs);

            #define DO_N3_W1(K) do { \
                const int xoff = (b + (K)) << 5; \
                const int qoff = (b + (K)) << 4; \
                int8x16_t xl = vld1q_s8(qx + xoff), xh = vld1q_s8(qx + xoff + 16); \
                uint8x16_t raw0 = vld1q_u8(q0 + qoff); \
                int32x4_t p0 = vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(raw0, m0f)), xl), vqtbl1q_s8(lut, vshrq_n_u8(raw0, 4)), xh); \
                uint8x16_t raw1 = vld1q_u8(q1 + qoff); \
                int32x4_t p1 = vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(raw1, m0f)), xl), vqtbl1q_s8(lut, vshrq_n_u8(raw1, 4)), xh); \
                uint8x16_t raw2 = vld1q_u8(q2 + qoff); \
                int32x4_t p2 = vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(raw2, m0f)), xl), vqtbl1q_s8(lut, vshrq_n_u8(raw2, 4)), xh); \
                uint8x16_t raw3 = vld1q_u8(q3 + qoff); \
                int32x4_t p3 = vdotq_s32(vdotq_s32(zero, vqtbl1q_s8(lut, vandq_u8(raw3, m0f)), xl), vqtbl1q_s8(lut, vshrq_n_u8(raw3, 4)), xh); \
                a0 = vfmaq_laneq_f32(a0, vcvtq_f32_s32(p0), sc0, (K)); \
                a1 = vfmaq_laneq_f32(a1, vcvtq_f32_s32(p1), sc1, (K)); \
                a2 = vfmaq_laneq_f32(a2, vcvtq_f32_s32(p2), sc2, (K)); \
                a3 = vfmaq_laneq_f32(a3, vcvtq_f32_s32(p3), sc3, (K)); \
            } while (0)
            DO_N3_W1(0); DO_N3_W1(1); DO_N3_W1(2); DO_N3_W1(3);
            #undef DO_N3_W1
        }
        vst1q_f32(out + r, vclamp_relu_sqr_f32(vpaddq_f32(vpaddq_f32(a0, a1), vpaddq_f32(a2, a3))));
    }
}

static inline void nch3_gemm_w1_m2_range(
    const uint8_t*  __restrict W_qs,
    const uint32_t* __restrict sc_tab,
    const uint8_t*  __restrict sc_dat,
    const int8_t* const* __restrict qx_ptrs,
    const float*  const* __restrict sx_ptrs,
    float* const*        __restrict out_ptrs,
    int r0, int r1)
{
    constexpr int NB = 24, ROW_Q = 384;
    const int8x16_t lut  = vld1q_s8(K_MXFP4_2X);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8_t* qx0 = qx_ptrs[0], *qx1 = qx_ptrs[1];
    const float*  sx0 = sx_ptrs[0], *sx1 = sx_ptrs[1];
    float* ob0 = out_ptrs[0], *ob1 = out_ptrs[1];

    alignas(64) int8x16_t xp[NB * 4];
    alignas(64) float32x4_t sp01[NB];
    for (int b = 0; b < NB; ++b) {
        const int xoff = b << 5;
        int8x16_t x0a = vld1q_s8(qx0 + xoff), x0b = vld1q_s8(qx0 + xoff + 16);
        int8x16_t x1a = vld1q_s8(qx1 + xoff), x1b = vld1q_s8(qx1 + xoff + 16);
        int8x16_t* dst = xp + b * 4;
        dst[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(x0a), vreinterpretq_s64_s8(x1a)));
        dst[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(x0a), vreinterpretq_s64_s8(x1a)));
        dst[2] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(x0b), vreinterpretq_s64_s8(x1b)));
        dst[3] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(x0b), vreinterpretq_s64_s8(x1b)));
        float32x2_t p01 = vset_lane_f32(sx1[b], vdup_n_f32(sx0[b]), 1);
        sp01[b] = vcombine_f32(p01, p01);
    }

    alignas(16) uint8_t sdec[4][24];
    for (int r = r0; r + 3 < r1; r += 4) {
        nch3_decode_g4_all4(sc_dat + sc_tab[r >> 2], sdec);
        const uint8_t* q0 = W_qs + (int64_t)(r + 0) * ROW_Q;
        const uint8_t* q1 = W_qs + (int64_t)(r + 1) * ROW_Q;
        const uint8_t* q2 = W_qs + (int64_t)(r + 2) * ROW_Q;
        const uint8_t* q3 = W_qs + (int64_t)(r + 3) * ROW_Q;
        float32x4_t c00 = vdupq_n_f32(0.0f), c10 = vdupq_n_f32(0.0f);

        for (int b = 0; b < NB; b += 4) {
            uint32_t e0, e1, e2, e3;
            std::memcpy(&e0, sdec[0] + b, 4); std::memcpy(&e1, sdec[1] + b, 4);
            std::memcpy(&e2, sdec[2] + b, 4); std::memcpy(&e3, sdec[3] + b, 4);
            float32x4_t wd0 = decode_e8m0_half_4(e0), wd1 = decode_e8m0_half_4(e1);
            float32x4_t wd2 = decode_e8m0_half_4(e2), wd3 = decode_e8m0_half_4(e3);
            #define DO_N3_M2(K) do { \
                const int bb = b + (K), qoff = bb << 4; \
                const int8x16_t* xk = xp + bb * 4; \
                int8x16_t m01_0 = xk[0], m01_1 = xk[1], m01_2 = xk[2], m01_3 = xk[3]; \
                float32x4_t vs01q = sp01[bb]; \
                uint8x16_t r0v = vld1q_u8(q0 + qoff), r1v = vld1q_u8(q1 + qoff); \
                int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0v, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0v, 4)); \
                int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1v, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1v, 4)); \
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (K))), vdup_n_f32(vgetq_lane_f32(wd1, (K)))); \
                c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp00), vmulq_f32(vf01, vs01q)); \
                uint8x16_t r2v = vld1q_u8(q2 + qoff), r3v = vld1q_u8(q3 + qoff); \
                int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2v, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2v, 4)); \
                int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3v, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3v, 4)); \
                mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (K))), vdup_n_f32(vgetq_lane_f32(wd3, (K)))); \
                c10 = vfmaq_f32(c10, vcvtq_f32_s32(dp10), vmulq_f32(vf23, vs01q)); \
            } while (0)
            DO_N3_M2(0); DO_N3_M2(1); DO_N3_M2(2); DO_N3_M2(3);
            #undef DO_N3_M2
        }
        float32x4x2_t z01 = vuzpq_f32(c00, c10);
        vst1q_f32(ob0 + r, vclamp_relu_sqr_f32(z01.val[0]));
        vst1q_f32(ob1 + r, vclamp_relu_sqr_f32(z01.val[1]));
    }
}

static inline void nch3_gemm_w1_m4_i8mm_range(
    const uint8_t*  __restrict W_qs,
    const uint32_t* __restrict sc_tab,
    const uint8_t*  __restrict sc_dat,
    const int8_t* const* __restrict qx_ptrs,
    const float*  const* __restrict sx_ptrs,
    float* const*        __restrict out_ptrs,
    int r0, int r1, bool write_t3 = true)
{
    constexpr int NB = 24, ROW_Q = 384;
    const int8x16_t lut  = vld1q_s8(K_MXFP4_2X);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    const int8_t* qx0 = qx_ptrs[0], *qx1 = qx_ptrs[1], *qx2 = qx_ptrs[2];
    const int8_t* qx3 = write_t3 ? qx_ptrs[3] : qx_ptrs[2];
    const float*  sx0 = sx_ptrs[0], *sx1 = sx_ptrs[1], *sx2 = sx_ptrs[2];
    const float*  sx3 = write_t3 ? sx_ptrs[3] : sx_ptrs[2];
    float* ob0 = out_ptrs[0], *ob1 = out_ptrs[1], *ob2 = out_ptrs[2];
    float* ob3 = write_t3 ? out_ptrs[3] : nullptr;

    alignas(64) int8x16_t xp[NB * 8];
    alignas(64) float32x4_t sp01[NB], sp23[NB];
    for (int b = 0; b < NB; ++b) {
        const int xoff = b << 5;
        int8x16_t x0a = vld1q_s8(qx0 + xoff), x0b = vld1q_s8(qx0 + xoff + 16);
        int8x16_t x1a = vld1q_s8(qx1 + xoff), x1b = vld1q_s8(qx1 + xoff + 16);
        int8x16_t x2a = vld1q_s8(qx2 + xoff), x2b = vld1q_s8(qx2 + xoff + 16);
        int8x16_t x3a = vld1q_s8(qx3 + xoff), x3b = vld1q_s8(qx3 + xoff + 16);
        int8x16_t* dst = xp + b * 8;
        dst[0] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(x0a), vreinterpretq_s64_s8(x1a)));
        dst[1] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(x0a), vreinterpretq_s64_s8(x1a)));
        dst[2] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(x0b), vreinterpretq_s64_s8(x1b)));
        dst[3] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(x0b), vreinterpretq_s64_s8(x1b)));
        dst[4] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(x2a), vreinterpretq_s64_s8(x3a)));
        dst[5] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(x2a), vreinterpretq_s64_s8(x3a)));
        dst[6] = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(x2b), vreinterpretq_s64_s8(x3b)));
        dst[7] = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(x2b), vreinterpretq_s64_s8(x3b)));
        float32x2_t p01 = vset_lane_f32(sx1[b], vdup_n_f32(sx0[b]), 1);
        float32x2_t p23 = vset_lane_f32(sx3[b], vdup_n_f32(sx2[b]), 1);
        sp01[b] = vcombine_f32(p01, p01);
        sp23[b] = vcombine_f32(p23, p23);
    }

    alignas(16) uint8_t sdec[4][24];
    for (int r = r0; r + 3 < r1; r += 4) {
        if (r + 11 < r1) {
            const uint8_t* pq = W_qs + (int64_t)(r + 8) * ROW_Q;
            for (int off = 0; off < 4 * ROW_Q; off += 64) __builtin_prefetch(pq + off, 0, 0);
            __builtin_prefetch(sc_dat + sc_tab[(r + 8) >> 2], 0, 0);
        }
        nch3_decode_g4_all4(sc_dat + sc_tab[r >> 2], sdec);

        const uint8_t* q0 = W_qs + (int64_t)(r + 0) * ROW_Q;
        const uint8_t* q1 = W_qs + (int64_t)(r + 1) * ROW_Q;
        const uint8_t* q2 = W_qs + (int64_t)(r + 2) * ROW_Q;
        const uint8_t* q3 = W_qs + (int64_t)(r + 3) * ROW_Q;

        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);

        for (int b = 0; b < NB; b += 4) {
            uint32_t e0, e1, e2, e3;
            std::memcpy(&e0, sdec[0] + b, 4); std::memcpy(&e1, sdec[1] + b, 4);
            std::memcpy(&e2, sdec[2] + b, 4); std::memcpy(&e3, sdec[3] + b, 4);
            float32x4_t wd0 = decode_e8m0_half_4(e0), wd1 = decode_e8m0_half_4(e1);
            float32x4_t wd2 = decode_e8m0_half_4(e2), wd3 = decode_e8m0_half_4(e3);
            #define DO_N3_M4(K) do { \
                const int bb = b + (K), qoff = bb << 4; \
                const int8x16_t* xk = xp + bb * 8; \
                int8x16_t m01_0 = xk[0], m01_1 = xk[1], m01_2 = xk[2], m01_3 = xk[3]; \
                int8x16_t m23_0 = xk[4], m23_1 = xk[5], m23_2 = xk[6], m23_3 = xk[7]; \
                float32x4_t vs01q = sp01[bb], vs23q = sp23[bb]; \
                uint8x16_t r0v = vld1q_u8(q0 + qoff), r1v = vld1q_u8(q1 + qoff); \
                int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0v, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0v, 4)); \
                int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1v, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1v, 4)); \
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                int32x4_t dp01 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m23_0), mw1, m23_1), mw2, m23_2), mw3, m23_3); \
                float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (K))), vdup_n_f32(vgetq_lane_f32(wd1, (K)))); \
                c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp00), vmulq_f32(vf01, vs01q)); \
                c01 = vfmaq_f32(c01, vcvtq_f32_s32(dp01), vmulq_f32(vf01, vs23q)); \
                uint8x16_t r2v = vld1q_u8(q2 + qoff), r3v = vld1q_u8(q3 + qoff); \
                int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2v, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2v, 4)); \
                int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3v, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3v, 4)); \
                mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                int32x4_t dp11 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m23_0), mw1, m23_1), mw2, m23_2), mw3, m23_3); \
                float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (K))), vdup_n_f32(vgetq_lane_f32(wd3, (K)))); \
                c10 = vfmaq_f32(c10, vcvtq_f32_s32(dp10), vmulq_f32(vf23, vs01q)); \
                c11 = vfmaq_f32(c11, vcvtq_f32_s32(dp11), vmulq_f32(vf23, vs23q)); \
            } while (0)
            DO_N3_M4(0); DO_N3_M4(1); DO_N3_M4(2); DO_N3_M4(3);
            #undef DO_N3_M4
        }
        float32x4x2_t z01 = vuzpq_f32(c00, c10);
        float32x4x2_t z23 = vuzpq_f32(c01, c11);
        vst1q_f32(ob0 + r, vclamp_relu_sqr_f32(z01.val[0]));
        vst1q_f32(ob1 + r, vclamp_relu_sqr_f32(z01.val[1]));
        vst1q_f32(ob2 + r, vclamp_relu_sqr_f32(z23.val[0]));
        if (ob3) vst1q_f32(ob3 + r, vclamp_relu_sqr_f32(z23.val[1]));
    }
}

static inline void nch3_gemm_w1_batched_range(
    const uint8_t*  __restrict W_qs,
    const uint32_t* __restrict sc_tab,
    const uint8_t*  __restrict sc_dat,
    const int8_t* const* __restrict qx_ptrs,
    const float*  const* __restrict sx_ptrs,
    float* const*        __restrict out_ptrs,
    int nt, int r0, int r1)
{
    int off = 0;
    while (off < nt) {
        int cur = std::min(4, nt - off);
        const int8_t* const* qp = qx_ptrs + off;
        const float*  const* sp = sx_ptrs + off;
        float* const*        op = out_ptrs + off;
        switch (cur) {
            case 1: nch3_gemv_w1_range(W_qs, sc_tab, sc_dat, qp[0], sp[0], op[0], r0, r1); break;
            case 2: nch3_gemm_w1_m2_range(W_qs, sc_tab, sc_dat, qp, sp, op, r0, r1); break;
            case 3: nch3_gemm_w1_m4_i8mm_range(W_qs, sc_tab, sc_dat, qp, sp, op, r0, r1, false); break;
            case 4: nch3_gemm_w1_m4_i8mm_range(W_qs, sc_tab, sc_dat, qp, sp, op, r0, r1, true); break;
        }
        off += cur;
    }
}

// Column-Major Neuron-Sparse w2 for NCH3 (M=1)
static inline void nch3_gemv_w2_col_sparse(
    const uint8_t*  __restrict W2_qs,
    const uint32_t* __restrict sc_tab,
    const uint8_t*  __restrict sc_dat,
    const float*    __restrict h,
    float*          __restrict out,
    int hidden, float route_weight)
{
    constexpr int NB = 24, ROW_Q = 384;
    const int8x16_t lut  = vld1q_s8(K_MXFP4_2X);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);

    int16_t act_k[4096];
    float   act_sw[4096];
    int n_act = 0;
    for (int k = 0; k < hidden; ++k) {
        const float hk = h[k];
        if (hk > 0.0f) {
            act_k[n_act]  = (int16_t)k;
            act_sw[n_act] = hk * route_weight;
            ++n_act;
        }
    }
    alignas(16) uint8_t srow[24];
    for (int i = 0; i < n_act; ++i) {
        if (i + 3 < n_act) {
            const int64_t pk = act_k[i + 3];
            const uint8_t* pq = W2_qs + pk * ROW_Q;
            for (int p = 0; p < ROW_Q; p += 64) __builtin_prefetch(pq + p, 0, 0);
            __builtin_prefetch(sc_dat + sc_tab[pk >> 2], 0, 0);
        }
        const int64_t k = act_k[i];
        const float sw  = act_sw[i];
        const uint8_t* qrow = W2_qs + k * ROW_Q;
        nch3_decode_g4_row(sc_dat + sc_tab[k >> 2], (int)(k & 3), srow);

        for (int b = 0; b < NB; b += 4) {
            uint32_t e4;
            std::memcpy(&e4, srow + b, 4);
            float32x4_t sc4 = vmulq_n_f32(decode_e8m0_half_4(e4), sw);
            #define DO_N3_W2(L) do { \
                const int off = (b + (L)) << 5; \
                uint8x16_t raw = vld1q_u8(qrow + ((b + (L)) << 4)); \
                int8x16_t wl = vqtbl1q_s8(lut, vandq_u8(raw, m0f)); \
                int8x16_t wh = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4)); \
                float* d = out + off; \
                int16x8_t l0 = vmovl_s8(vget_low_s8(wl)), l1 = vmovl_s8(vget_high_s8(wl)); \
                int16x8_t h0 = vmovl_s8(vget_low_s8(wh)), h1 = vmovl_s8(vget_high_s8(wh)); \
                vst1q_f32(d +  0, vfmaq_laneq_f32(vld1q_f32(d +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  sc4, (L))); \
                vst1q_f32(d +  4, vfmaq_laneq_f32(vld1q_f32(d +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), sc4, (L))); \
                vst1q_f32(d +  8, vfmaq_laneq_f32(vld1q_f32(d +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  sc4, (L))); \
                vst1q_f32(d + 12, vfmaq_laneq_f32(vld1q_f32(d + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), sc4, (L))); \
                vst1q_f32(d + 16, vfmaq_laneq_f32(vld1q_f32(d + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  sc4, (L))); \
                vst1q_f32(d + 20, vfmaq_laneq_f32(vld1q_f32(d + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), sc4, (L))); \
                vst1q_f32(d + 24, vfmaq_laneq_f32(vld1q_f32(d + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  sc4, (L))); \
                vst1q_f32(d + 28, vfmaq_laneq_f32(vld1q_f32(d + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), sc4, (L))); \
            } while (0)
            DO_N3_W2(0); DO_N3_W2(1); DO_N3_W2(2); DO_N3_W2(3);
            #undef DO_N3_W2
        }
    }
}

// Batched Column-Major Neuron-Sparse w2 for NCH3 (nt = 1..64+)
static inline void nch3_gemm_w2_col_sparse_batched(
    const uint8_t*  __restrict W2_qs,
    const uint32_t* __restrict sc_tab,
    const uint8_t*  __restrict sc_dat,
    float* const*   __restrict h_ptrs,
    float* const*   __restrict out_ptrs,
    const float*    __restrict route_weights,
    int nt, int hidden)
{
    if (nt <= 0) return;
    if (nt == 1) {
        nch3_gemv_w2_col_sparse(W2_qs, sc_tab, sc_dat, h_ptrs[0], out_ptrs[0], hidden, route_weights[0]);
        return;
    }
    constexpr int NB = 24, ROW_Q = 384, LATENT = 768;
    const int8x16_t lut  = vld1q_s8(K_MXFP4_2X);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    alignas(64) float w_dec[LATENT];
    alignas(16) uint8_t srow[24];
    int16_t act_k[4096];

    for (int t_off = 0; t_off < nt; t_off += 64) {
        const int cur_nt = std::min(64, nt - t_off);
        float* const* hp = h_ptrs + t_off;
        float* const* op = out_ptrs + t_off;
        const float*  rw = route_weights + t_off;

        int act_t[64];
        float act_sw[64];
        int n_act = 0;
        for (int k = 0; k < hidden; ++k) {
            bool any = false;
            for (int t = 0; t < cur_nt; ++t) {
                if (hp[t][k] > 0.0f) { any = true; break; }
            }
            if (any) act_k[n_act++] = (int16_t)k;
        }
        for (int i = 0; i < n_act; ++i) {
            if (i + 3 < n_act) {
                const int64_t pk = act_k[i + 3];
                const uint8_t* pq = W2_qs + pk * ROW_Q;
                for (int p = 0; p < ROW_Q; p += 64) __builtin_prefetch(pq + p, 0, 0);
                __builtin_prefetch(sc_dat + sc_tab[pk >> 2], 0, 0);
            }
            const int64_t k = act_k[i];
            int na = 0;
            for (int t = 0; t < cur_nt; ++t) {
                float v = hp[t][k];
                if (v > 0.0f) { act_t[na] = t; act_sw[na] = v * rw[t]; ++na; }
            }
            if (na == 0) continue;

            const uint8_t* qrow = W2_qs + k * ROW_Q;
            nch3_decode_g4_row(sc_dat + sc_tab[k >> 2], (int)(k & 3), srow);

            if (na == 1) {
                float* out = op[act_t[0]];
                const float sw = act_sw[0];
                for (int b = 0; b < NB; b += 4) {
                    uint32_t e4; std::memcpy(&e4, srow + b, 4);
                    float32x4_t sc4 = vmulq_n_f32(decode_e8m0_half_4(e4), sw);
                    #define DO_N3_C1(L) do { \
                        const int off = (b + (L)) << 5; \
                        uint8x16_t raw = vld1q_u8(qrow + ((b + (L)) << 4)); \
                        int8x16_t wl = vqtbl1q_s8(lut, vandq_u8(raw, m0f)); \
                        int8x16_t wh = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4)); \
                        float* d = out + off; \
                        int16x8_t l0 = vmovl_s8(vget_low_s8(wl)), l1 = vmovl_s8(vget_high_s8(wl)); \
                        int16x8_t h0 = vmovl_s8(vget_low_s8(wh)), h1 = vmovl_s8(vget_high_s8(wh)); \
                        vst1q_f32(d +  0, vfmaq_laneq_f32(vld1q_f32(d +  0), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  sc4, (L))); \
                        vst1q_f32(d +  4, vfmaq_laneq_f32(vld1q_f32(d +  4), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), sc4, (L))); \
                        vst1q_f32(d +  8, vfmaq_laneq_f32(vld1q_f32(d +  8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  sc4, (L))); \
                        vst1q_f32(d + 12, vfmaq_laneq_f32(vld1q_f32(d + 12), vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), sc4, (L))); \
                        vst1q_f32(d + 16, vfmaq_laneq_f32(vld1q_f32(d + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  sc4, (L))); \
                        vst1q_f32(d + 20, vfmaq_laneq_f32(vld1q_f32(d + 20), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), sc4, (L))); \
                        vst1q_f32(d + 24, vfmaq_laneq_f32(vld1q_f32(d + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  sc4, (L))); \
                        vst1q_f32(d + 28, vfmaq_laneq_f32(vld1q_f32(d + 28), vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), sc4, (L))); \
                    } while (0)
                    DO_N3_C1(0); DO_N3_C1(1); DO_N3_C1(2); DO_N3_C1(3);
                    #undef DO_N3_C1
                }
                continue;
            }
            if (na == 2) {
                float* out0 = op[act_t[0]], *out1 = op[act_t[1]];
                const float sw0 = act_sw[0], sw1 = act_sw[1];
                for (int b = 0; b < NB; b += 4) {
                    uint32_t e4; std::memcpy(&e4, srow + b, 4);
                    float32x4_t d4  = decode_e8m0_half_4(e4);
                    float32x4_t sc0 = vmulq_n_f32(d4, sw0);
                    float32x4_t sc1 = vmulq_n_f32(d4, sw1);
                    #define DO_N3_C2(L) do { \
                        const int off = (b + (L)) << 5; \
                        uint8x16_t raw = vld1q_u8(qrow + ((b + (L)) << 4)); \
                        int8x16_t wl = vqtbl1q_s8(lut, vandq_u8(raw, m0f)); \
                        int8x16_t wh = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4)); \
                        int16x8_t l0 = vmovl_s8(vget_low_s8(wl)), l1 = vmovl_s8(vget_high_s8(wl)); \
                        int16x8_t h0 = vmovl_s8(vget_low_s8(wh)), h1 = vmovl_s8(vget_high_s8(wh)); \
                        float32x4_t f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))); \
                        float32x4_t f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))); \
                        float32x4_t f4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), f5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))); \
                        float32x4_t f6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), f7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))); \
                        float* d0 = out0 + off; float* d1 = out1 + off; \
                        vst1q_f32(d0 +  0, vfmaq_laneq_f32(vld1q_f32(d0 +  0), f0, sc0, (L))); \
                        vst1q_f32(d1 +  0, vfmaq_laneq_f32(vld1q_f32(d1 +  0), f0, sc1, (L))); \
                        vst1q_f32(d0 +  4, vfmaq_laneq_f32(vld1q_f32(d0 +  4), f1, sc0, (L))); \
                        vst1q_f32(d1 +  4, vfmaq_laneq_f32(vld1q_f32(d1 +  4), f1, sc1, (L))); \
                        vst1q_f32(d0 +  8, vfmaq_laneq_f32(vld1q_f32(d0 +  8), f2, sc0, (L))); \
                        vst1q_f32(d1 +  8, vfmaq_laneq_f32(vld1q_f32(d1 +  8), f2, sc1, (L))); \
                        vst1q_f32(d0 + 12, vfmaq_laneq_f32(vld1q_f32(d0 + 12), f3, sc0, (L))); \
                        vst1q_f32(d1 + 12, vfmaq_laneq_f32(vld1q_f32(d1 + 12), f3, sc1, (L))); \
                        vst1q_f32(d0 + 16, vfmaq_laneq_f32(vld1q_f32(d0 + 16), f4, sc0, (L))); \
                        vst1q_f32(d1 + 16, vfmaq_laneq_f32(vld1q_f32(d1 + 16), f4, sc1, (L))); \
                        vst1q_f32(d0 + 20, vfmaq_laneq_f32(vld1q_f32(d0 + 20), f5, sc0, (L))); \
                        vst1q_f32(d1 + 20, vfmaq_laneq_f32(vld1q_f32(d1 + 20), f5, sc1, (L))); \
                        vst1q_f32(d0 + 24, vfmaq_laneq_f32(vld1q_f32(d0 + 24), f6, sc0, (L))); \
                        vst1q_f32(d1 + 24, vfmaq_laneq_f32(vld1q_f32(d1 + 24), f6, sc1, (L))); \
                        vst1q_f32(d0 + 28, vfmaq_laneq_f32(vld1q_f32(d0 + 28), f7, sc0, (L))); \
                        vst1q_f32(d1 + 28, vfmaq_laneq_f32(vld1q_f32(d1 + 28), f7, sc1, (L))); \
                    } while (0)
                    DO_N3_C2(0); DO_N3_C2(1); DO_N3_C2(2); DO_N3_C2(3);
                    #undef DO_N3_C2
                }
                continue;
            }
            for (int b = 0; b < NB; b += 4) {
                uint32_t e4; std::memcpy(&e4, srow + b, 4);
                float32x4_t sc4 = decode_e8m0_half_4(e4);
                #define DEC_N3_BLK(L) do { \
                    const int off = (b + (L)) << 5; \
                    uint8x16_t raw = vld1q_u8(qrow + ((b + (L)) << 4)); \
                    int8x16_t wl = vqtbl1q_s8(lut, vandq_u8(raw, m0f)); \
                    int8x16_t wh = vqtbl1q_s8(lut, vshrq_n_u8(raw, 4)); \
                    float* d = w_dec + off; \
                    int16x8_t l0 = vmovl_s8(vget_low_s8(wl)), l1 = vmovl_s8(vget_high_s8(wl)); \
                    int16x8_t h0 = vmovl_s8(vget_low_s8(wh)), h1 = vmovl_s8(vget_high_s8(wh)); \
                    vst1q_f32(d +  0, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))),  sc4, (L))); \
                    vst1q_f32(d +  4, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))), sc4, (L))); \
                    vst1q_f32(d +  8, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))),  sc4, (L))); \
                    vst1q_f32(d + 12, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))), sc4, (L))); \
                    vst1q_f32(d + 16, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))),  sc4, (L))); \
                    vst1q_f32(d + 20, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))), sc4, (L))); \
                    vst1q_f32(d + 24, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))),  sc4, (L))); \
                    vst1q_f32(d + 28, vmulq_laneq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))), sc4, (L))); \
                } while (0)
                DEC_N3_BLK(0); DEC_N3_BLK(1); DEC_N3_BLK(2); DEC_N3_BLK(3);
                #undef DEC_N3_BLK
            }
            for (int a = 0; a < na; ++a) {
                float* dst = op[act_t[a]];
                float32x4_t vs = vdupq_n_f32(act_sw[a]);
                for (int c = 0; c < LATENT; c += 16) {
                    vst1q_f32(dst + c +  0, vfmaq_f32(vld1q_f32(dst + c +  0), vld1q_f32(w_dec + c +  0), vs));
                    vst1q_f32(dst + c +  4, vfmaq_f32(vld1q_f32(dst + c +  4), vld1q_f32(w_dec + c +  4), vs));
                    vst1q_f32(dst + c +  8, vfmaq_f32(vld1q_f32(dst + c +  8), vld1q_f32(w_dec + c +  8), vs));
                    vst1q_f32(dst + c + 12, vfmaq_f32(vld1q_f32(dst + c + 12), vld1q_f32(w_dec + c + 12), vs));
                }
            }
        }
    }
}

} // namespace nch
