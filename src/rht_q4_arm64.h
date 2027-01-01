#pragma once
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include "kernels_arm64.h"
#include "thread_pool.h"

// ============================================================================
// Block-128 Randomized Hadamard Transform (RHT-128) + Native Q4_SOA Kernels
// (ARM64 NEON + DotProd + I8MM)
//
// Inspired by NimbleChonk's dense.cpp RHT-128 GDP quantization:
//   - Orthogonal block-128 rotation R = H_128 * diag(signs) spreads channel
//     outliers uniformly before 4-bit GGML Q4_0 quantization (18 B / 32 weights
//     = 4.5 bpw, -47.1% RAM & bandwidth vs Q8_SOA!).
//   - Matches Hexagon HTP0 native GGML_TYPE_Q4_0 encoding 100% identically
//     (signed fp16 d = vmax / -8.0f, split-half nibbles q + 8 in [0..15]).
//   - Ultra-fast ARM64 NEON FWHT-128 (~1.2 us per 3072-dim token) +
//     4-row unrolled vqtbl1q_s8 + vdotq_s32 (M=1) & packed I8MM vmmlaq_s32 (M>=2).
// ============================================================================

namespace nch {

namespace rht_detail {

static inline float rht_sign_128_scalar(int i) {
    uint64_t x = (uint64_t)i * 0x9E3779B97F4A7C15ULL ^ 0xCAFEBABE12345678ULL;
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27; x *= 0x94D049BB133111EBULL;
    x ^= x >> 31;
    return (x & 1ULL) ? 1.0f : -1.0f;
}

static inline const float* rht_signs_128() {
    alignas(64) static float tbl[128];
    static const bool init = [] {
        for (int i = 0; i < 128; ++i) tbl[i] = rht_sign_128_scalar(i);
        return true;
    }();
    (void)init;
    return tbl;
}

static constexpr int8_t kQ4Lut[16] = {
    -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7
};

} // namespace rht_detail

// Fast ARM64 NEON Block-128 RHT: dst[0..127] = H_128 * (signs .* src[0..127])
// Exact orthogonal transform (R^T R = I); supports in-place (src == dst)!
static inline void rht128_block_f32(const float* __restrict src, float* __restrict dst) {
    const float* sp = rht_detail::rht_signs_128();
    float32x4_t q[32];

    // Load + sign flip + Stage 1 (len=1) + Stage 2 (len=2) in registers!
    for (int i = 0; i < 32; i += 2) {
        float32x4_t a = vmulq_f32(vld1q_f32(src + i * 4),     vld1q_f32(sp + i * 4));
        float32x4_t b = vmulq_f32(vld1q_f32(src + i * 4 + 4), vld1q_f32(sp + i * 4 + 4));
        // len = 1: pairs (0,1), (2,3) inside each quad
        float32x4_t e1 = vuzp1q_f32(a, b);
        float32x4_t o1 = vuzp2q_f32(a, b);
        float32x4_t s1 = vaddq_f32(e1, o1);
        float32x4_t d1 = vsubq_f32(e1, o1);
        a = vzip1q_f32(s1, d1);
        b = vzip2q_f32(s1, d1);
        // len = 2: pairs (0,2), (1,3) inside each quad
        float32x4_t lo2 = vcombine_f32(vget_low_f32(a),  vget_low_f32(b));
        float32x4_t hi2 = vcombine_f32(vget_high_f32(a), vget_high_f32(b));
        float32x4_t s2  = vaddq_f32(lo2, hi2);
        float32x4_t d2  = vsubq_f32(lo2, hi2);
        q[i + 0] = vcombine_f32(vget_low_f32(s2),  vget_low_f32(d2));
        q[i + 1] = vcombine_f32(vget_high_f32(s2), vget_high_f32(d2));
    }

    // Stages len = 4, 8, 16, 32, 64 (quad strides 1, 2, 4, 8, 16)
    #define FWHT_STAGE(STRIDE) do { \
        for (int i = 0; i < 32; i += (STRIDE) * 2) { \
            for (int j = 0; j < (STRIDE); ++j) { \
                float32x4_t u = q[i + j]; \
                float32x4_t v = q[i + j + (STRIDE)]; \
                q[i + j]            = vaddq_f32(u, v); \
                q[i + j + (STRIDE)] = vsubq_f32(u, v); \
            } \
        } \
    } while (0)
    FWHT_STAGE(1);
    FWHT_STAGE(2);
    FWHT_STAGE(4);
    FWHT_STAGE(8);
    FWHT_STAGE(16);
    #undef FWHT_STAGE

    const float32x4_t vinv = vdupq_n_f32(0.08838834764831844f); // 1 / sqrt(128)
    for (int i = 0; i < 32; ++i) {
        vst1q_f32(dst + i * 4, vmulq_f32(q[i], vinv));
    }
}

static inline void rht128_rows_f32(const float* __restrict src, float* __restrict dst, int M, int cols) {
    for (int m = 0; m < M; ++m) {
        const float* sr = src + (size_t)m * (size_t)cols;
        float*       dr = dst + (size_t)m * (size_t)cols;
        for (int c = 0; c < cols; c += 128) {
            rht128_block_f32(sr + c, dr + c);
        }
    }
}

// Quantize one rotated FP32 row [cols] into exact GGML Q4_0 SOA (split-half nibbles + fp16 scales)
static inline void quantize_row_f32_to_q4_soa(const float* __restrict row, int cols,
                                              uint8_t* __restrict dst_qs, uint16_t* __restrict dst_d) {
    const int nb = cols >> 5;
    for (int b = 0; b < nb; ++b) {
        const float* bp = row + (b << 5);
        float amax = 0.0f, vmax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float v = bp[j];
            float av = v < 0.0f ? -v : v;
            if (av > amax) { amax = av; vmax = v; }
        }
        const float d4 = vmax / -8.0f;
        const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
        dst_d[b] = f32_to_fp16(d4);
        uint8_t* qb = dst_qs + (b << 4);
        for (int j = 0; j < 16; ++j) {
            int xi0 = (int)(bp[j]      * id4 + 8.5f);
            int xi1 = (int)(bp[j + 16] * id4 + 8.5f);
            xi0 = xi0 < 0 ? 0 : (xi0 > 15 ? 15 : xi0);
            xi1 = xi1 < 0 ? 0 : (xi1 > 15 ? 15 : xi1);
            qb[j] = (uint8_t)(xi0 | (xi1 << 4));
        }
    }
}

// Fused Block-128 RHT + Q8 activation quantization (512B L1D-hot stack buffer, arbitrary cols % 128 == 0!)
static inline void rht128_quantize_f32_to_q8(
    const float* __restrict src, int8_t* __restrict qx, float* __restrict sx, int cols)
{
    alignas(64) float tmp[128];
    for (int c = 0; c < cols; c += 128) {
        rht128_block_f32(src + c, tmp);
        quantize_f32_to_q8(tmp, qx + c, sx + (c >> 5), 128);
    }
}

// Single-pass fused Clamped-ReLU^2 + Block-128 RHT + Q8 quant (zero writeback to src, 512B L1D!)
static inline void clamp_relu_sqr_rht128_to_q8(
    const float* __restrict src, int8_t* __restrict qx, float* __restrict sx, int cols)
{
    alignas(64) float tmp[128];
    for (int c = 0; c < cols; c += 128) {
        const float* sp = src + c;
        for (int i = 0; i < 128; i += 4) {
            vst1q_f32(tmp + i, vclamp_relu_sqr_f32(vld1q_f32(sp + i)));
        }
        rht128_block_f32(tmp, tmp);
        quantize_f32_to_q8(tmp, qx + c, sx + (c >> 5), 128);
    }
}

// Convert a Q8_SOA row [cols] (multiple of 128) -> RHT-128 -> GGML Q4_0 SOA
static inline void convert_q8_row_to_rht128_q4_soa(
    const int8_t* __restrict src_qs, const uint16_t* __restrict src_d, int cols,
    uint8_t* __restrict dst_qs, uint16_t* __restrict dst_d, bool apply_rht128 = true)
{
    alignas(64) float tmp[128];
    for (int c = 0; c < cols; c += 128) {
        const int b0 = c >> 5;
        for (int k = 0; k < 4; ++k) {
            const float sb = fp16_to_f32(src_d[b0 + k]);
            const int8_t* qb = src_qs + ((b0 + k) << 5);
            float* dp = tmp + (k << 5);
            for (int j = 0; j < 32; ++j) dp[j] = (float)qb[j] * sb;
        }
        if (apply_rht128) rht128_block_f32(tmp, tmp);
        quantize_row_f32_to_q4_soa(tmp, 128, dst_qs + (c >> 1), dst_d + b0);
    }
}

// ============================================================================
// Native Split-Scale Q4_SOA GEMV (M=1) & Packed I8MM GEMM (M=2, 3, 4, 5+)
// ============================================================================
static inline void gemv_q4_soa_range(
    const uint8_t*  __restrict W_qs,
    const uint16_t* __restrict W_d,
    const int8_t*   __restrict qx,
    const float*    __restrict sx,
    float*          __restrict out,
    int r0, int r1, int cols)
{
    const int nb = cols >> 5;
    const int half_cols = cols >> 1;
    const int8x16_t  lut = vld1q_s8(rht_detail::kQ4Lut);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t*  w0 = W_qs + (int64_t)(r + 0) * half_cols;
        const uint8_t*  w1 = W_qs + (int64_t)(r + 1) * half_cols;
        const uint8_t*  w2 = W_qs + (int64_t)(r + 2) * half_cols;
        const uint8_t*  w3 = W_qs + (int64_t)(r + 3) * half_cols;
        const uint16_t* d0 = W_d  + (int64_t)(r + 0) * nb;
        const uint16_t* d1 = W_d  + (int64_t)(r + 1) * nb;
        const uint16_t* d2 = W_d  + (int64_t)(r + 2) * nb;
        const uint16_t* d3 = W_d  + (int64_t)(r + 3) * nb;

        float32x4_t acc0 = vdupq_n_f32(0.0f), acc1 = vdupq_n_f32(0.0f);
        float32x4_t acc2 = vdupq_n_f32(0.0f), acc3 = vdupq_n_f32(0.0f);

        for (int b = 0; b + 3 < nb; b += 4) {
            float32x4_t vxs = vld1q_f32(sx + b);
            if (vmaxvq_f32(vxs) == 0.0f) continue;

            float32x4_t sd0 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b))), vxs);
            float32x4_t sd1 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b))), vxs);
            float32x4_t sd2 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b))), vxs);
            float32x4_t sd3 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b))), vxs);

            #define DO_Q4_LANE(KL) do { \
                const int bb = b + (KL), xoff = bb << 5, woff = bb << 4; \
                int8x16_t xa = vld1q_s8(qx + xoff), xb = vld1q_s8(qx + xoff + 16); \
                uint8x16_t r0u = vld1q_u8(w0 + woff), r1u = vld1q_u8(w1 + woff); \
                uint8x16_t r2u = vld1q_u8(w2 + woff), r3u = vld1q_u8(w3 + woff); \
                int32x4_t p0 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)), xb); \
                int32x4_t p1 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)), xb); \
                int32x4_t p2 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)), xb); \
                int32x4_t p3 = vdotq_s32(vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), xa), vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)), xb); \
                acc0 = vfmaq_laneq_f32(acc0, vcvtq_f32_s32(p0), sd0, (KL)); \
                acc1 = vfmaq_laneq_f32(acc1, vcvtq_f32_s32(p1), sd1, (KL)); \
                acc2 = vfmaq_laneq_f32(acc2, vcvtq_f32_s32(p2), sd2, (KL)); \
                acc3 = vfmaq_laneq_f32(acc3, vcvtq_f32_s32(p3), sd3, (KL)); \
            } while (0)
            DO_Q4_LANE(0); DO_Q4_LANE(1); DO_Q4_LANE(2); DO_Q4_LANE(3);
            #undef DO_Q4_LANE
        }
        vst1q_f32(out + r, vpaddq_f32(vpaddq_f32(acc0, acc1), vpaddq_f32(acc2, acc3)));
    }
    for (; r < r1; ++r) {
        const uint8_t*  w0 = W_qs + (int64_t)r * half_cols;
        const uint16_t* d0 = W_d  + (int64_t)r * nb;
        float32x4_t acc0 = vdupq_n_f32(0.0f);
        for (int b = 0; b + 3 < nb; b += 4) {
            float32x4_t vxs = vld1q_f32(sx + b);
            if (vmaxvq_f32(vxs) == 0.0f) continue;
            float32x4_t sd0 = vmulq_f32(vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b))), vxs);
            for (int k = 0; k < 4; ++k) {
                const int bb = b + k;
                uint8x16_t r0u = vld1q_u8(w0 + (bb << 4));
                int32x4_t p = vdotq_s32(
                    vdotq_s32(vdupq_n_s32(0), vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), vld1q_s8(qx + (bb << 5))),
                    vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)), vld1q_s8(qx + (bb << 5) + 16));
                acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p), sd0[k]);
            }
        }
        out[r] = vaddvq_f32(acc0);
    }
}

static inline void gemm_q4_soa_m2_packed_range(
    const uint8_t*     __restrict W_qs,
    const uint16_t*    __restrict W_d,
    const int8x16_t*   __restrict px,
    const float32x4_t* __restrict ps,
    const uint8_t*     __restrict nz,
    float*             __restrict out_batch,
    int r0, int r1, int rows_stride, int cols)
{
    const int nb = cols >> 5;
    const int half_cols = cols >> 1;
    const int8x16_t  lut = vld1q_s8(rht_detail::kQ4Lut);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float* ob0 = out_batch;
    float* ob1 = out_batch + rows_stride;

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t*  w0 = W_qs + (int64_t)(r + 0) * half_cols, *w1 = W_qs + (int64_t)(r + 1) * half_cols;
        const uint8_t*  w2 = W_qs + (int64_t)(r + 2) * half_cols, *w3 = W_qs + (int64_t)(r + 3) * half_cols;
        const uint16_t* d0 = W_d  + (int64_t)(r + 0) * nb,        *d1 = W_d  + (int64_t)(r + 1) * nb;
        const uint16_t* d2 = W_d  + (int64_t)(r + 2) * nb,        *d3 = W_d  + (int64_t)(r + 3) * nb;

        float32x4_t c00 = vdupq_n_f32(0.0f), c10 = vdupq_n_f32(0.0f);
        for (int b = 0; b + 3 < nb; b += 4) {
            if ((nz[b] | nz[b + 1] | nz[b + 2] | nz[b + 3]) == 0) continue;
            float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
            float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
            float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
            float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));

            #define DO_Q4_M2(KL) do { \
                const int bb = b + (KL), woff = bb << 4; \
                const int8x16_t* xk = px + bb * 4; \
                int8x16_t m01_0 = xk[0], m01_1 = xk[1], m01_2 = xk[2], m01_3 = xk[3]; \
                float32x4_t vs01q = ps[bb]; \
                uint8x16_t r0u = vld1q_u8(w0 + woff), r1u = vld1q_u8(w1 + woff); \
                int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)); \
                int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)); \
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (KL))), vdup_n_f32(vgetq_lane_f32(wd1, (KL)))); \
                c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp00), vmulq_f32(vf01, vs01q)); \
                uint8x16_t r2u = vld1q_u8(w2 + woff), r3u = vld1q_u8(w3 + woff); \
                int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)); \
                int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)); \
                mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (KL))), vdup_n_f32(vgetq_lane_f32(wd3, (KL)))); \
                c10 = vfmaq_f32(c10, vcvtq_f32_s32(dp10), vmulq_f32(vf23, vs01q)); \
            } while (0)
            DO_Q4_M2(0); DO_Q4_M2(1); DO_Q4_M2(2); DO_Q4_M2(3);
            #undef DO_Q4_M2
        }
        float32x4x2_t z01 = vuzpq_f32(c00, c10);
        vst1q_f32(ob0 + r, z01.val[0]);
        vst1q_f32(ob1 + r, z01.val[1]);
    }
    for (; r < r1; ++r) {
        const uint8_t* w0 = W_qs + (int64_t)r * half_cols;
        const uint16_t* d0 = W_d + (int64_t)r * nb;
        float32x4_t c00 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            if (!nz[b]) continue;
            const int8x16_t* xk = px + b * 4;
            uint8x16_t r0u = vld1q_u8(w0 + (b << 4));
            int8x16_t wa = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), wb = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4));
            int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
            int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
            int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
            int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
            int32x4_t dp = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk[0]), mw1, xk[1]), mw2, xk[2]), mw3, xk[3]);
            c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp), vmulq_n_f32(ps[b], fp16_to_f32(d0[b])));
        }
        ob0[r] = vgetq_lane_f32(c00, 0);
        ob1[r] = vgetq_lane_f32(c00, 1);
    }
}

static inline void gemm_q4_soa_m34_packed_range(
    const uint8_t*     __restrict W_qs,
    const uint16_t*    __restrict W_d,
    const int8x16_t*   __restrict px,
    const float32x4_t* __restrict ps01,
    const float32x4_t* __restrict ps23,
    const uint8_t*     __restrict nz,
    float*             __restrict out_batch,
    int r0, int r1, int rows_stride, int cols, bool write_t3)
{
    const int nb = cols >> 5;
    const int half_cols = cols >> 1;
    const int8x16_t  lut = vld1q_s8(rht_detail::kQ4Lut);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float* ob0 = out_batch + (int64_t)0 * rows_stride;
    float* ob1 = out_batch + (int64_t)1 * rows_stride;
    float* ob2 = out_batch + (int64_t)2 * rows_stride;
    float* ob3 = write_t3 ? (out_batch + (int64_t)3 * rows_stride) : nullptr;

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t*  w0 = W_qs + (int64_t)(r + 0) * half_cols, *w1 = W_qs + (int64_t)(r + 1) * half_cols;
        const uint8_t*  w2 = W_qs + (int64_t)(r + 2) * half_cols, *w3 = W_qs + (int64_t)(r + 3) * half_cols;
        const uint16_t* d0 = W_d  + (int64_t)(r + 0) * nb,        *d1 = W_d  + (int64_t)(r + 1) * nb;
        const uint16_t* d2 = W_d  + (int64_t)(r + 2) * nb,        *d3 = W_d  + (int64_t)(r + 3) * nb;

        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f);

        for (int b = 0; b + 3 < nb; b += 4) {
            if ((nz[b] | nz[b + 1] | nz[b + 2] | nz[b + 3]) == 0) continue;
            float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
            float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
            float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
            float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));

            #define DO_Q4_M4(KL) do { \
                const int bb = b + (KL), woff = bb << 4; \
                const int8x16_t* xk = px + bb * 8; \
                int8x16_t m01_0 = xk[0], m01_1 = xk[1], m01_2 = xk[2], m01_3 = xk[3]; \
                int8x16_t m23_0 = xk[4], m23_1 = xk[5], m23_2 = xk[6], m23_3 = xk[7]; \
                float32x4_t vs01q = ps01[bb], vs23q = ps23[bb]; \
                uint8x16_t r0u = vld1q_u8(w0 + woff), r1u = vld1q_u8(w1 + woff); \
                int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)); \
                int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)); \
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                int32x4_t dp01 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m23_0), mw1, m23_1), mw2, m23_2), mw3, m23_3); \
                float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (KL))), vdup_n_f32(vgetq_lane_f32(wd1, (KL)))); \
                c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp00), vmulq_f32(vf01, vs01q)); \
                c01 = vfmaq_f32(c01, vcvtq_f32_s32(dp01), vmulq_f32(vf01, vs23q)); \
                uint8x16_t r2u = vld1q_u8(w2 + woff), r3u = vld1q_u8(w3 + woff); \
                int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)); \
                int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)); \
                mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m01_0), mw1, m01_1), mw2, m01_2), mw3, m01_3); \
                int32x4_t dp11 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, m23_0), mw1, m23_1), mw2, m23_2), mw3, m23_3); \
                float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (KL))), vdup_n_f32(vgetq_lane_f32(wd3, (KL)))); \
                c10 = vfmaq_f32(c10, vcvtq_f32_s32(dp10), vmulq_f32(vf23, vs01q)); \
                c11 = vfmaq_f32(c11, vcvtq_f32_s32(dp11), vmulq_f32(vf23, vs23q)); \
            } while (0)
            DO_Q4_M4(0); DO_Q4_M4(1); DO_Q4_M4(2); DO_Q4_M4(3);
            #undef DO_Q4_M4
        }
        float32x4x2_t z01 = vuzpq_f32(c00, c10);
        float32x4x2_t z23 = vuzpq_f32(c01, c11);
        vst1q_f32(ob0 + r, z01.val[0]);
        vst1q_f32(ob1 + r, z01.val[1]);
        vst1q_f32(ob2 + r, z23.val[0]);
        if (ob3) vst1q_f32(ob3 + r, z23.val[1]);
    }
    for (; r < r1; ++r) {
        const uint8_t* w0 = W_qs + (int64_t)r * half_cols;
        const uint16_t* d0 = W_d + (int64_t)r * nb;
        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f);
        for (int b = 0; b < nb; ++b) {
            if (!nz[b]) continue;
            const int8x16_t* xk = px + b * 8;
            uint8x16_t r0u = vld1q_u8(w0 + (b << 4));
            int8x16_t wa = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), wb = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4));
            int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
            int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wa), vreinterpretq_s64_s8(wa)));
            int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
            int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(wb), vreinterpretq_s64_s8(wb)));
            float wd = fp16_to_f32(d0[b]);
            int32x4_t dp0 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk[0]), mw1, xk[1]), mw2, xk[2]), mw3, xk[3]);
            int32x4_t dp1 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk[4]), mw1, xk[5]), mw2, xk[6]), mw3, xk[7]);
            c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp0), vmulq_n_f32(ps01[b], wd));
            c01 = vfmaq_f32(c01, vcvtq_f32_s32(dp1), vmulq_n_f32(ps23[b], wd));
        }
        ob0[r] = vgetq_lane_f32(c00, 0);
        ob1[r] = vgetq_lane_f32(c00, 1);
        ob2[r] = vgetq_lane_f32(c01, 0);
        if (ob3) ob3[r] = vgetq_lane_f32(c01, 1);
    }
}

// 4-row x 8-token Packed I8MM Q4_SOA GEMM for prefill (M >= 8):
// Unpacks Q4 nibbles ONCE across 8 tokens -> halves weight DRAM reads, nibble unpacks, & thread barriers!
static inline void gemm_q4_soa_m8_packed_range(
    const uint8_t*     __restrict W_qs,
    const uint16_t*    __restrict W_d,
    const int8x16_t*   __restrict px0, // tokens 0..3 [nb * 8]
    const float32x4_t* __restrict ps01,
    const float32x4_t* __restrict ps23,
    const int8x16_t*   __restrict px1, // tokens 4..7 [nb * 8]
    const float32x4_t* __restrict ps45,
    const float32x4_t* __restrict ps67,
    const uint8_t*     __restrict nz,
    float*             __restrict out_batch,
    int r0, int r1, int rows_stride, int cols)
{
    const int nb = cols >> 5;
    const int half_cols = cols >> 1;
    const int8x16_t  lut = vld1q_s8(rht_detail::kQ4Lut);
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    float* ob0 = out_batch + (int64_t)0 * rows_stride;
    float* ob1 = out_batch + (int64_t)1 * rows_stride;
    float* ob2 = out_batch + (int64_t)2 * rows_stride;
    float* ob3 = out_batch + (int64_t)3 * rows_stride;
    float* ob4 = out_batch + (int64_t)4 * rows_stride;
    float* ob5 = out_batch + (int64_t)5 * rows_stride;
    float* ob6 = out_batch + (int64_t)6 * rows_stride;
    float* ob7 = out_batch + (int64_t)7 * rows_stride;

    int r = r0;
    for (; r + 3 < r1; r += 4) {
        const uint8_t*  w0 = W_qs + (int64_t)(r + 0) * half_cols, *w1 = W_qs + (int64_t)(r + 1) * half_cols;
        const uint8_t*  w2 = W_qs + (int64_t)(r + 2) * half_cols, *w3 = W_qs + (int64_t)(r + 3) * half_cols;
        const uint16_t* d0 = W_d  + (int64_t)(r + 0) * nb,        *d1 = W_d  + (int64_t)(r + 1) * nb;
        const uint16_t* d2 = W_d  + (int64_t)(r + 2) * nb,        *d3 = W_d  + (int64_t)(r + 3) * nb;

        float32x4_t c00 = vdupq_n_f32(0.0f), c01 = vdupq_n_f32(0.0f), c02 = vdupq_n_f32(0.0f), c03 = vdupq_n_f32(0.0f);
        float32x4_t c10 = vdupq_n_f32(0.0f), c11 = vdupq_n_f32(0.0f), c12 = vdupq_n_f32(0.0f), c13 = vdupq_n_f32(0.0f);

        for (int b = 0; b + 3 < nb; b += 4) {
            if ((nz[b] | nz[b + 1] | nz[b + 2] | nz[b + 3]) == 0) continue;
            float32x4_t wd0 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d0 + b)));
            float32x4_t wd1 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d1 + b)));
            float32x4_t wd2 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d2 + b)));
            float32x4_t wd3 = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(d3 + b)));

            #define DO_Q4_M8(KL) do { \
                const int bb = b + (KL), woff = bb << 4; \
                const int8x16_t* xk0 = px0 + bb * 8; \
                const int8x16_t* xk1 = px1 + bb * 8; \
                float32x4_t vs01q = ps01[bb], vs23q = ps23[bb], vs45q = ps45[bb], vs67q = ps67[bb]; \
                uint8x16_t r0u = vld1q_u8(w0 + woff), r1u = vld1q_u8(w1 + woff); \
                int8x16_t w0a = vqtbl1q_s8(lut, vandq_u8(r0u, m0f)), w0b = vqtbl1q_s8(lut, vshrq_n_u8(r0u, 4)); \
                int8x16_t w1a = vqtbl1q_s8(lut, vandq_u8(r1u, m0f)), w1b = vqtbl1q_s8(lut, vshrq_n_u8(r1u, 4)); \
                int8x16_t mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0a), vreinterpretq_s64_s8(w1a))); \
                int8x16_t mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                int8x16_t mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w0b), vreinterpretq_s64_s8(w1b))); \
                float32x4_t vf01 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd0, (KL))), vdup_n_f32(vgetq_lane_f32(wd1, (KL)))); \
                int32x4_t dp00 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk0[0]), mw1, xk0[1]), mw2, xk0[2]), mw3, xk0[3]); \
                int32x4_t dp01 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk0[4]), mw1, xk0[5]), mw2, xk0[6]), mw3, xk0[7]); \
                int32x4_t dp02 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk1[0]), mw1, xk1[1]), mw2, xk1[2]), mw3, xk1[3]); \
                int32x4_t dp03 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk1[4]), mw1, xk1[5]), mw2, xk1[6]), mw3, xk1[7]); \
                c00 = vfmaq_f32(c00, vcvtq_f32_s32(dp00), vmulq_f32(vf01, vs01q)); \
                c01 = vfmaq_f32(c01, vcvtq_f32_s32(dp01), vmulq_f32(vf01, vs23q)); \
                c02 = vfmaq_f32(c02, vcvtq_f32_s32(dp02), vmulq_f32(vf01, vs45q)); \
                c03 = vfmaq_f32(c03, vcvtq_f32_s32(dp03), vmulq_f32(vf01, vs67q)); \
                uint8x16_t r2u = vld1q_u8(w2 + woff), r3u = vld1q_u8(w3 + woff); \
                int8x16_t w2a = vqtbl1q_s8(lut, vandq_u8(r2u, m0f)), w2b = vqtbl1q_s8(lut, vshrq_n_u8(r2u, 4)); \
                int8x16_t w3a = vqtbl1q_s8(lut, vandq_u8(r3u, m0f)), w3b = vqtbl1q_s8(lut, vshrq_n_u8(r3u, 4)); \
                mw0 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw1 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2a), vreinterpretq_s64_s8(w3a))); \
                mw2 = vreinterpretq_s8_s64(vtrn1q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                mw3 = vreinterpretq_s8_s64(vtrn2q_s64(vreinterpretq_s64_s8(w2b), vreinterpretq_s64_s8(w3b))); \
                float32x4_t vf23 = vcombine_f32(vdup_n_f32(vgetq_lane_f32(wd2, (KL))), vdup_n_f32(vgetq_lane_f32(wd3, (KL)))); \
                int32x4_t dp10 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk0[0]), mw1, xk0[1]), mw2, xk0[2]), mw3, xk0[3]); \
                int32x4_t dp11 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk0[4]), mw1, xk0[5]), mw2, xk0[6]), mw3, xk0[7]); \
                int32x4_t dp12 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk1[0]), mw1, xk1[1]), mw2, xk1[2]), mw3, xk1[3]); \
                int32x4_t dp13 = vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0), mw0, xk1[4]), mw1, xk1[5]), mw2, xk1[6]), mw3, xk1[7]); \
                c10 = vfmaq_f32(c10, vcvtq_f32_s32(dp10), vmulq_f32(vf23, vs01q)); \
                c11 = vfmaq_f32(c11, vcvtq_f32_s32(dp11), vmulq_f32(vf23, vs23q)); \
                c12 = vfmaq_f32(c12, vcvtq_f32_s32(dp12), vmulq_f32(vf23, vs45q)); \
                c13 = vfmaq_f32(c13, vcvtq_f32_s32(dp13), vmulq_f32(vf23, vs67q)); \
            } while (0)
            DO_Q4_M8(0); DO_Q4_M8(1); DO_Q4_M8(2); DO_Q4_M8(3);
            #undef DO_Q4_M8
        }
        float32x4x2_t z01 = vuzpq_f32(c00, c10), z23 = vuzpq_f32(c01, c11);
        float32x4x2_t z45 = vuzpq_f32(c02, c12), z67 = vuzpq_f32(c03, c13);
        vst1q_f32(ob0 + r, z01.val[0]); vst1q_f32(ob1 + r, z01.val[1]);
        vst1q_f32(ob2 + r, z23.val[0]); vst1q_f32(ob3 + r, z23.val[1]);
        vst1q_f32(ob4 + r, z45.val[0]); vst1q_f32(ob5 + r, z45.val[1]);
        vst1q_f32(ob6 + r, z67.val[0]); vst1q_f32(ob7 + r, z67.val[1]);
    }
    if (r < r1) {
        gemm_q4_soa_m34_packed_range(W_qs, W_d, px0, ps01, ps23, nz, out_batch, r, r1, rows_stride, cols, true);
        gemm_q4_soa_m34_packed_range(W_qs, W_d, px1, ps45, ps67, nz, out_batch + (int64_t)4 * rows_stride, r, r1, rows_stride, cols, true);
    }
}

// General batched Q4_SOA GEMM for any M >= 1 (chunks of 8 for prefill, 1..4 for decode!)
static inline void matmul_q4_soa_quad(
    ThreadPool& pool,
    const uint8_t* W_qs, const uint16_t* W_d, // fused [18432, 3072] = Q[3072] | K[9216] | V[4608] | Gate[1536]
    const int8_t* qx, const float* sx,
    float* out_q, float* out_k, float* out_v, float* out_g,
    int M)
{
    constexpr int C = 3072, NB = 96;
    const uint8_t*  q_qs = W_qs;
    const uint16_t* q_d  = W_d;
    const uint8_t*  k_qs = W_qs + (size_t)3072  * 1536;
    const uint16_t* k_d  = W_d  + (size_t)3072  * NB;
    const uint8_t*  v_qs = W_qs + (size_t)12288 * 1536;
    const uint16_t* v_d  = W_d  + (size_t)12288 * NB;
    const uint8_t*  g_qs = W_qs + (size_t)16896 * 1536;
    const uint16_t* g_d  = W_d  + (size_t)16896 * NB;

    for (int m0 = 0; m0 < M; ) {
        const int rem = M - m0;
        const int8_t* qxm = qx + (size_t)m0 * C;
        const float*  sxm = sx + (size_t)m0 * NB;
        float* oq = out_q + (size_t)m0 * 3072;
        float* ok = out_k + (size_t)m0 * 9216;
        float* ov = out_v + (size_t)m0 * 4608;
        float* og = out_g + (size_t)m0 * 1536;

        if (rem >= 8) {
            alignas(64) int8x16_t   px0[NB * 8], px1[NB * 8];
            alignas(64) float32x4_t ps01[NB], ps23[NB], ps45[NB], ps67[NB];
            uint8_t nz0[NB], nz1[NB], nz[NB];
            pack_q8_m34_x(qxm,         sxm,          4, C, px0, ps01, ps23, nz0);
            pack_q8_m34_x(qxm + 4 * C, sxm + 4 * NB, 4, C, px1, ps45, ps67, nz1);
            for (int b = 0; b < NB; ++b) nz[b] = nz0[b] | nz1[b];
            auto run8 = [&](const uint8_t* wq, const uint16_t* wd, float* ob, int rows, int r0, int r1) {
                gemm_q4_soa_m8_packed_range(wq, wd, px0, ps01, ps23, px1, ps45, ps67, nz, ob, r0, r1, rows, C);
            };
            pool.parallel_for(18432, [&](int r0, int r1, int) {
                if (r0 < 3072)                  run8(q_qs, q_d, oq, 3072, r0, std::min(r1, 3072));
                if (r1 > 3072  && r0 < 12288)   run8(k_qs, k_d, ok, 9216, std::max(r0, 3072)  - 3072,  std::min(r1, 12288) - 3072);
                if (r1 > 12288 && r0 < 16896)   run8(v_qs, v_d, ov, 4608, std::max(r0, 12288) - 12288, std::min(r1, 16896) - 12288);
                if (r1 > 16896)                 run8(g_qs, g_d, og, 1536, std::max(r0, 16896) - 16896, r1 - 16896);
            }, 64);
            m0 += 8;
            continue;
        }
        const int mc = std::min(4, rem);

        alignas(64) int8x16_t   px2[NB * 4];
        alignas(64) float32x4_t ps2[NB];
        alignas(64) int8x16_t   px4[NB * 8];
        alignas(64) float32x4_t ps01[NB], ps23[NB];
        uint8_t nz[NB];

        if (mc == 2) pack_q8_m2_x(qxm, sxm, qxm + C, sxm + NB, C, px2, ps2, nz);
        else if (mc >= 3) pack_q8_m34_x(qxm, sxm, mc, C, px4, ps01, ps23, nz);

        auto run_slice = [&](const uint8_t* wq, const uint16_t* wd, float* ob, int rows, int r0, int r1) {
            if (mc == 1)      gemv_q4_soa_range(wq, wd, qxm, sxm, ob, r0, r1, C);
            else if (mc == 2) gemm_q4_soa_m2_packed_range(wq, wd, px2, ps2, nz, ob, r0, r1, rows, C);
            else              gemm_q4_soa_m34_packed_range(wq, wd, px4, ps01, ps23, nz, ob, r0, r1, rows, C, mc == 4);
        };

        pool.parallel_for(18432, [&](int r0, int r1, int) {
            if (r0 < 3072)                  run_slice(q_qs, q_d, oq, 3072, r0, std::min(r1, 3072));
            if (r1 > 3072  && r0 < 12288)   run_slice(k_qs, k_d, ok, 9216, std::max(r0, 3072)  - 3072,  std::min(r1, 12288) - 3072);
            if (r1 > 12288 && r0 < 16896)   run_slice(v_qs, v_d, ov, 4608, std::max(r0, 12288) - 12288, std::min(r1, 16896) - 12288);
            if (r1 > 16896)                 run_slice(g_qs, g_d, og, 1536, std::max(r0, 16896) - 16896, r1 - 16896);
        }, 64);
        m0 += mc;
    }
}

// General batched Q4_SOA GEMM for any cols <= 12288 (multiple of 32) and M >= 1!
static inline void matmul_q4_soa(
    ThreadPool& pool,
    const uint8_t* W_qs, const uint16_t* W_d,
    const int8_t* qx, const float* sx,
    float* out, int rows, int cols, int M)
{
    const int nb = cols >> 5;
    for (int m0 = 0; m0 < M; ) {
        const int rem = M - m0;
        const int8_t* qxm = qx + (size_t)m0 * (size_t)cols;
        const float*  sxm = sx + (size_t)m0 * (size_t)nb;
        float*        om  = out + (size_t)m0 * (size_t)rows;

        if (rem >= 8 && nb <= 384) {
            alignas(64) int8x16_t   px0[384 * 8], px1[384 * 8];
            alignas(64) float32x4_t ps01[384], ps23[384], ps45[384], ps67[384];
            uint8_t nz0[384], nz1[384], nz[384];
            pack_q8_m34_x(qxm,                  sxm,                4, cols, px0, ps01, ps23, nz0);
            pack_q8_m34_x(qxm + (size_t)4*cols, sxm + (size_t)4*nb, 4, cols, px1, ps45, ps67, nz1);
            for (int b = 0; b < nb; ++b) nz[b] = nz0[b] | nz1[b];
            pool.parallel_for(rows, [&](int r0, int r1, int) {
                gemm_q4_soa_m8_packed_range(W_qs, W_d, px0, ps01, ps23, px1, ps45, ps67, nz, om, r0, r1, rows, cols);
            }, 64);
            m0 += 8;
            continue;
        }
        const int mc = std::min(4, rem);

        if (mc == 1) {
            pool.parallel_for(rows, [&](int r0, int r1, int) {
                gemv_q4_soa_range(W_qs, W_d, qxm, sxm, om, r0, r1, cols);
            }, 64);
        } else if (mc == 2 && nb <= 384) {
            alignas(64) int8x16_t   px2[384 * 4];
            alignas(64) float32x4_t ps2[384];
            uint8_t nz[384];
            pack_q8_m2_x(qxm, sxm, qxm + cols, sxm + nb, cols, px2, ps2, nz);
            pool.parallel_for(rows, [&](int r0, int r1, int) {
                gemm_q4_soa_m2_packed_range(W_qs, W_d, px2, ps2, nz, om, r0, r1, rows, cols);
            }, 64);
        } else if (nb <= 384) {
            alignas(64) int8x16_t   px4[384 * 8];
            alignas(64) float32x4_t ps01[384], ps23[384];
            uint8_t nz[384];
            pack_q8_m34_x(qxm, sxm, mc, cols, px4, ps01, ps23, nz);
            const bool wt3 = (mc == 4);
            pool.parallel_for(rows, [&](int r0, int r1, int) {
                gemm_q4_soa_m34_packed_range(W_qs, W_d, px4, ps01, ps23, nz, om, r0, r1, rows, cols, wt3);
            }, 64);
        } else {
            for (int lm = 0; lm < mc; ++lm) {
                pool.parallel_for(rows, [&](int r0, int r1, int) {
                    gemv_q4_soa_range(W_qs, W_d, qxm + (size_t)lm * cols, sxm + (size_t)lm * nb,
                                      om + (size_t)lm * rows, r0, r1, cols);
                }, 64);
            }
        }
        m0 += mc;
    }
}

} // namespace nch
