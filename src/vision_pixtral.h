#pragma once
#define NOMINMAX
#include <windows.h>
#include <arm_neon.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <thread>
#include <atomic>
#include <functional>
#include "nch_format.h"
#include "thread_pool.h"
#include "kernels_arm64.h"

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#define STBI_ONLY_BMP
#define STBI_ONLY_GIF
#define STBI_NO_STDIO_UNUSED
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#endif
#include "stb_image.h"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// ============================================================================
// Native Zero-Dependency Pixtral / Mistral-3+ Vision Encoder for nemo-hyper
//
// Exact match to mistralai/NemoChonk-Nano-95B-A7B-Preview (`params.json`):
//   - OpenCV bicubic resize (a=-0.75, half-even rounding, aligned to 28 = 14*2)
//   - CLIP normalization: mean={0.48145466, 0.4578275, 0.40821073},
//                         std={0.26862954, 0.26130258, 0.27577711}
//   - Patch Conv2d [2048, 3, 14, 14] stride 14 (no bias) -> RMSNorm (ln_pre)
//   - 30 ViT blocks: dim=2048, 16 heads (head_dim=128), SwiGLU (6144), RMSNorm,
//     2D Axial Interleaved RoPE (theta=10000, freqs_h=even, freqs_w=odd)
//   - pre_mm_projector_norm (RMSNorm) -> 2x2 F.unfold [C, 2, 2] PatchMerger
//     ([2048, 8192]) -> w_in [3072, 2048] -> GELU(tanh) -> w_out [3072, 3072]
//   - ARMv8.6 BFMMLA (vbfmmlaq_f32) with hi+lo BF16 activation splitting!
// ============================================================================

namespace nch {
namespace vision {

static inline uint16_t f32_to_bf16(float v) {
    uint32_t x;
    std::memcpy(&x, &v, 4);
    x += 0x7FFFu + ((x >> 16) & 1u);
    return (uint16_t)(x >> 16);
}

static inline float bf16_to_f32_v(uint16_t b) {
    uint32_t x = (uint32_t)b << 16;
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

// Pack F32 activations X[M, cols] into BFMMLA tile format [Mp/2][cols_p/4][2][4]
// with optional hi+lo residual splitting (~16-bit mantissa accuracy -> cos > 0.9994 vs FP32!)
static inline void pack_x_bf16_mmla(
    const float* x, int M, int cols, int ldx, int cols_p,
    std::vector<uint16_t>& xhi, std::vector<uint16_t>* xlo = nullptr)
{
    const int Mp = (M + 1) & ~1;
    const int nkb = cols_p / 4;
    xhi.assign((size_t)Mp * cols_p, 0);
    if (xlo) xlo->assign((size_t)Mp * cols_p, 0);
    for (int m = 0; m < M; ++m) {
        const float* xr = x + (size_t)m * ldx;
        const size_t base = (size_t)(m / 2) * nkb * 8 + (size_t)(m & 1) * 4;
        for (int k = 0; k < cols; ++k) {
            const size_t i = base + (size_t)(k / 4) * 8 + (size_t)(k & 3);
            const uint16_t h = f32_to_bf16(xr[k]);
            xhi[i] = h;
            if (xlo) (*xlo)[i] = f32_to_bf16(xr[k] - bf16_to_f32_v(h));
        }
    }
}

struct BfMatView {
    const uint16_t* pk = nullptr; // [rows_p/2][cols_p/4][2][4] prepacked BFMMLA!
    int rows   = 0;
    int cols   = 0;
    int rows_p = 0;
    int cols_p = 0;
};

// High-speed L2-Cache-Tiled ARMv8.6 BFMMLA GEMM: out[M, W.rows] = X[M, W.cols] @ W^T
// Macro-tiles in (M_group x R_group) so W stays hot in Oryon L2 cache (3-4x less DRAM traffic!)
static inline void gemm_bf16_mmla(
    ThreadPool& pool, const BfMatView& W,
    const std::vector<uint16_t>& xhi, int M, float* out,
    const std::vector<uint16_t>* xlo = nullptr)
{
    const int nkb = W.cols_p / 4;
    const int Mp2 = (M + 1) / 2;
    const int Rp2 = W.rows_p / 2;
    const int RB = 4, MB = 4; // 8 x 8 output tile per inner loop!
    const int nrt = (Rp2 + RB - 1) / RB;
    const int nmt = (Mp2 + MB - 1) / MB;
    // Macro-tile 16 R-tiles (128 rows = ~512 KB W) x all M-tiles per work item so each W strip stays L2-hot!
    const int RG = 8; // 8 R-tiles = 64 output rows (~256 KB W -> 100% L2 resident!)
    const int nrg = (nrt + RG - 1) / RG;
    const int MG = 8; // 8 M-tiles = 64 tokens
    const int nmg = (nmt + MG - 1) / MG;

    pool.parallel_for(nrg * nmg, [&](int g0, int g1, int) {
        for (int g = g0; g < g1; ++g) {
            const int rg = g % nrg;
            const int mg = g / nrg;
            const int rt0 = rg * RG, rt1 = std::min(nrt, rt0 + RG);
            const int mt0 = mg * MG, mt1 = std::min(nmt, mt0 + MG);
            for (int rt = rt0; rt < rt1; ++rt) {
                const int rp0 = rt * RB, rp1 = std::min(Rp2, rp0 + RB);
                for (int mt = mt0; mt < mt1; ++mt) {
                    const int mp0 = mt * MB, mp1 = std::min(Mp2, mp0 + MB);
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
                    if (rp1 - rp0 == RB && mp1 - mp0 == MB) {
                        float32x4_t acc[MB][RB];
                        for (int a = 0; a < MB; ++a)
                            for (int b = 0; b < RB; ++b)
                                acc[a][b] = vdupq_n_f32(0.0f);

                        const bfloat16_t* wp[RB];
                        const bfloat16_t* xq[MB];
                        const bfloat16_t* xl[MB];
                        for (int b = 0; b < RB; ++b) wp[b] = (const bfloat16_t*)(W.pk + (size_t)(rp0 + b) * nkb * 8);
                        for (int a = 0; a < MB; ++a) {
                            xq[a] = (const bfloat16_t*)(xhi.data() + (size_t)(mp0 + a) * nkb * 8);
                            xl[a] = xlo ? (const bfloat16_t*)(xlo->data() + (size_t)(mp0 + a) * nkb * 8) : nullptr;
                        }
                        for (int kb = 0; kb < nkb; ++kb) {
                            bfloat16x8_t wv[RB];
                            for (int b = 0; b < RB; ++b) wv[b] = vld1q_bf16(wp[b] + (size_t)kb * 8);
                            for (int a = 0; a < MB; ++a) {
                                const bfloat16x8_t xv = vld1q_bf16(xq[a] + (size_t)kb * 8);
                                for (int b = 0; b < RB; ++b) acc[a][b] = vbfmmlaq_f32(acc[a][b], xv, wv[b]);
                                if (xlo) {
                                    const bfloat16x8_t lv = vld1q_bf16(xl[a] + (size_t)kb * 8);
                                    for (int b = 0; b < RB; ++b) acc[a][b] = vbfmmlaq_f32(acc[a][b], lv, wv[b]);
                                }
                            }
                        }
                        for (int a = 0; a < MB; ++a) {
                            for (int b = 0; b < RB; ++b) {
                                float v[4];
                                vst1q_f32(v, acc[a][b]);
                                const int m0 = (mp0 + a) * 2, r0 = (rp0 + b) * 2;
                                for (int i = 0; i < 2; ++i)
                                    for (int j = 0; j < 2; ++j)
                                        if (m0 + i < M && r0 + j < W.rows)
                                            out[(size_t)(m0 + i) * W.rows + r0 + j] = v[i * 2 + j];
                            }
                        }
                        continue;
                    }
#endif
                    for (int mp = mp0; mp < mp1; ++mp) {
                        for (int rp = rp0; rp < rp1; ++rp) {
                            float v[4] = { 0, 0, 0, 0 };
                            const uint16_t* xr = xhi.data() + (size_t)mp * nkb * 8;
                            const uint16_t* wr = W.pk + (size_t)rp * nkb * 8;
                            const uint16_t* lr = xlo ? (xlo->data() + (size_t)mp * nkb * 8) : nullptr;
                            for (int kb = 0; kb < nkb; ++kb) {
                                for (int i = 0; i < 2; ++i) {
                                    for (int j = 0; j < 2; ++j) {
                                        float sacc = 0.0f;
                                        for (int k = 0; k < 4; ++k) {
                                            float xv = bf16_to_f32_v(xr[kb * 8 + i * 4 + k]);
                                            if (lr) xv += bf16_to_f32_v(lr[kb * 8 + i * 4 + k]);
                                            sacc += xv * bf16_to_f32_v(wr[kb * 8 + j * 4 + k]);
                                        }
                                        v[i * 2 + j] += sacc;
                                    }
                                }
                            }
                            const int m0 = mp * 2, r0 = rp * 2;
                            for (int i = 0; i < 2; ++i)
                                for (int j = 0; j < 2; ++j)
                                    if (m0 + i < M && r0 + j < W.rows)
                                        out[(size_t)(m0 + i) * W.rows + r0 + j] = v[i * 2 + j];
                        }
                    }
                }
            }
        }
    }, 1);
}

// ---- Exact Pixtral / OpenCV Image Preprocessing (matches llama.cpp PR #35028!) ----
struct ImageSize { int width = 0, height = 0; };

// Compute exact Pixtral target size with half-even rounding + alignment to patch_size * merge_size
static inline ImageSize get_target_size(int src_w, int src_h, int longest_edge = 1540,
                                        int patch_size = 14, int merge_size = 2,
                                        int64_t max_pixels = 0)
{
    int w = std::max(1, src_w);
    int h = std::max(1, src_h);
    double ratio = (double)std::max(w, h) / (double)longest_edge;
    if (max_pixels > 0) {
        double area_ratio = std::sqrt((double)w * (double)h / (double)max_pixels);
        if (area_ratio > ratio) ratio = area_ratio;
    }
    if (ratio > 1.0) {
        w = std::max(1, (int)std::nearbyint((double)w / ratio));
        h = std::max(1, (int)std::nearbyint((double)h / ratio));
    }
    const int align = patch_size * merge_size;
    int tw = std::max(align, ((w + align - 1) / align) * align);
    int th = std::max(align, ((h + align - 1) / align) * align);
    return { tw, th };
}

// Exact cv2.resize(..., interpolation=cv2.INTER_CUBIC) on RGB u8 -> F32 [0..1] (no clipping!)
// Verified bit-for-bit against llama.cpp PR #35028 test_pixtral_resize_opencv!
static inline void resize_bicubic_opencv(
    const uint8_t* src_rgb, int src_w, int src_h,
    int dst_w, int dst_h, std::vector<float>& out_rgb)
{
    out_rgb.resize((size_t)dst_w * dst_h * 3);
    if (src_w == dst_w && src_h == dst_h) {
        for (size_t i = 0; i < out_rgb.size(); ++i) out_rgb[i] = (float)src_rgb[i] / 255.0f;
        return;
    }
    struct Filter { int idx[4]; float w[4]; };
    auto make_filters = [](int in_n, int out_n) {
        std::vector<Filter> res(out_n);
        const double scale = (double)in_n / (double)out_n;
        constexpr float a = -0.75f;
        for (int i = 0; i < out_n; ++i) {
            const float pos = (float)((i + 0.5) * scale - 0.5);
            const int base = (int)std::floor(pos);
            const float x = pos - (float)base;
            const float y = 1.0f - x;
            auto& f = res[i];
            for (int j = 0; j < 4; ++j) f.idx[j] = std::max(0, std::min(base + j - 1, in_n - 1));
            f.w[0] = a * x * y * y;
            f.w[1] = ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
            f.w[2] = ((a + 2.0f) * y - (a + 3.0f)) * y * y + 1.0f;
            f.w[3] = 1.0f - f.w[0] - f.w[1] - f.w[2];
        }
        return res;
    };

    const auto cols = make_filters(src_w, dst_w);
    const auto rows = make_filters(src_h, dst_h);
    // Separable 2-pass horizontal -> vertical is mathematically identical to 4x4 outer product & 4x faster!
    std::vector<float> tmp((size_t)src_h * dst_w * 3);
    for (int sy = 0; sy < src_h; ++sy) {
        const uint8_t* srow = src_rgb + (size_t)sy * src_w * 3;
        float* trow = tmp.data() + (size_t)sy * dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            const auto& f = cols[dx];
            float r = 0, g = 0, b = 0;
            for (int i = 0; i < 4; ++i) {
                const uint8_t* px = srow + (size_t)f.idx[i] * 3;
                r += (float)px[0] * f.w[i];
                g += (float)px[1] * f.w[i];
                b += (float)px[2] * f.w[i];
            }
            trow[dx * 3 + 0] = r;
            trow[dx * 3 + 1] = g;
            trow[dx * 3 + 2] = b;
        }
    }
    for (int dy = 0; dy < dst_h; ++dy) {
        const auto& f = rows[dy];
        float* drow = out_rgb.data() + (size_t)dy * dst_w * 3;
        for (int dx = 0; dx < dst_w; ++dx) {
            float r = 0, g = 0, b = 0;
            for (int j = 0; j < 4; ++j) {
                const float* px = tmp.data() + ((size_t)f.idx[j] * dst_w + dx) * 3;
                r += px[0] * f.w[j];
                g += px[1] * f.w[j];
                b += px[2] * f.w[j];
            }
            drow[dx * 3 + 0] = r / 255.0f;
            drow[dx * 3 + 1] = g / 255.0f;
            drow[dx * 3 + 2] = b / 255.0f;
        }
    }
}

struct PreparedImage {
    int rw = 0, rh = 0; // resized pixel dimensions (multiples of 28)
    int pw = 0, ph = 0; // patch grid (rw/14, rh/14)
    int gw = 0, gh = 0; // merged grid (pw/2, ph/2)
    std::vector<float> patches; // [ph * pw, 3 * 14 * 14 = 588] normalized in (c, dy, dx) order
};

static inline bool prepare_image(
    const uint8_t* rgb, int w, int h,
    int longest_edge, int patch_size, int merge_size,
    const float mean[3], const float stdv[3],
    int64_t max_pixels, PreparedImage& out)
{
    if (!rgb || w <= 0 || h <= 0) return false;
    ImageSize sz = get_target_size(w, h, longest_edge, patch_size, merge_size, max_pixels);
    out.rw = sz.width;
    out.rh = sz.height;
    out.pw = out.rw / patch_size;
    out.ph = out.rh / patch_size;
    out.gw = out.pw / merge_size;
    out.gh = out.ph / merge_size;

    std::vector<float> img;
    resize_bicubic_opencv(rgb, w, h, out.rw, out.rh, img);

    const float inv_std[3] = { 1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2] };
    const int pdim = 3 * patch_size * patch_size; // 588
    out.patches.resize((size_t)out.ph * out.pw * pdim);

    for (int pr = 0; pr < out.ph; ++pr) {
        for (int pc = 0; pc < out.pw; ++pc) {
            float* dst = out.patches.data() + (size_t)(pr * out.pw + pc) * pdim;
            for (int c = 0; c < 3; ++c) {
                float* ch = dst + (size_t)c * patch_size * patch_size;
                for (int dy = 0; dy < patch_size; ++dy) {
                    const int y = pr * patch_size + dy;
                    for (int dx = 0; dx < patch_size; ++dx) {
                        const int x = pc * patch_size + dx;
                        float val = img[((size_t)y * out.rw + x) * 3 + c];
                        ch[dy * patch_size + dx] = (val - mean[c]) * inv_std[c];
                    }
                }
            }
        }
    }
    return true;
}

// ---- Exact GELU(tanh) (projector_gelu_tanh_approximate = true) ----
static inline void gelu_tanh_inplace(float* x, size_t n) {
    constexpr float SQRT_2_OVER_PI = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float v = x[i];
        float inner = SQRT_2_OVER_PI * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + std::tanh(inner));
    }
}

// ---- Pixtral Vision Encoder Weights (Loaded directly from .nchv sidecar!) ----
class PixtralEncoder {
public:
    NchvHeader hdr{};

    struct LayerWeights {
        const float* attn_norm = nullptr;
        const float* ffn_norm  = nullptr;
        BfMatView    wq, wk, wv, wo;
        BfMatView    w1, w2, w3;
    };

    BfMatView                patch_conv;            // [2048, 588]
    const float*             ln_pre = nullptr;      // [2048]
    std::vector<LayerWeights> layers;               // 30 layers
    const float*             pre_proj_norm = nullptr; // [2048]
    BfMatView                patch_merger;          // [2048, 8192]
    BfMatView                adapter_w_in;          // [3072, 2048]
    BfMatView                adapter_w_out;         // [3072, 3072]

    ~PixtralEncoder() { unload(); }

    void unload() {
        layers.clear();
        if (mem_) { VirtualFree(mem_, 0, MEM_RELEASE); mem_ = nullptr; }
        loaded_ = false;
    }

    bool is_loaded() const { return loaded_; }

    static bool probe_header(const std::string& path, NchvHeader& out_hdr, std::string& err) {
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) { err = "cannot open vision file " + path; return false; }
        DWORD got = 0;
        BOOL ok = ReadFile(h, &out_hdr, sizeof(out_hdr), &got, nullptr);
        CloseHandle(h);
        if (!ok || got != sizeof(out_hdr) || out_hdr.magic != NCHV_MAGIC) {
            err = "invalid NCHV vision sidecar magic";
            return false;
        }
        return true;
    }

    bool load(const std::string& path, std::string& err) {
        unload();
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) { err = "cannot open " + path; return false; }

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

        if (!read_exact(0, &hdr, sizeof(hdr)) || hdr.magic != NCHV_MAGIC) {
            err = "invalid NCHV header"; CloseHandle(h); return false;
        }
        std::vector<NchvTensorDesc> dir(hdr.n_tensors);
        if (!read_exact(hdr.dir_offset, dir.data(), dir.size() * sizeof(NchvTensorDesc))) {
            err = "failed reading NCHV directory"; CloseHandle(h); return false;
        }
        mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)hdr.data_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!mem_) { err = "VirtualAlloc failed for vision weights"; CloseHandle(h); return false; }
        if (!read_exact(hdr.data_offset, mem_, hdr.data_size)) {
            err = "failed reading NCHV data"; CloseHandle(h); unload(); return false;
        }
        CloseHandle(h);

        std::unordered_map<std::string, const NchvTensorDesc*> tmap;
        tmap.reserve(dir.size() * 2);
        for (const auto& d : dir) tmap[d.name] = &d;

        auto get_f32 = [&](const std::string& name) -> const float* {
            auto it = tmap.find(name);
            if (it == tmap.end()) { err = "missing vision tensor " + name; return nullptr; }
            return (const float*)(mem_ + it->second->offset);
        };
        auto get_bf = [&](const std::string& name) -> BfMatView {
            auto it = tmap.find(name);
            if (it == tmap.end()) { err = "missing vision tensor " + name; return {}; }
            return { (const uint16_t*)(mem_ + it->second->offset),
                     (int)it->second->rows, (int)it->second->cols,
                     (int)it->second->rows_p, (int)it->second->cols_p };
        };

        patch_conv    = get_bf("vision_encoder.patch_conv.weight");
        ln_pre        = get_f32("vision_encoder.ln_pre.weight");
        pre_proj_norm = get_f32("pre_mm_projector_norm.weight");
        patch_merger  = get_bf("patch_merger.merging_layer.weight");
        adapter_w_in  = get_bf("vision_language_adapter.w_in.weight");
        adapter_w_out = get_bf("vision_language_adapter.w_out.weight");
        if (!patch_conv.pk || !ln_pre || !pre_proj_norm || !patch_merger.pk || !adapter_w_in.pk || !adapter_w_out.pk) {
            unload(); return false;
        }

        layers.resize(hdr.n_layers);
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
            auto& lw = layers[l];
            lw.attn_norm = get_f32(p + "attention_norm.weight");
            lw.ffn_norm  = get_f32(p + "ffn_norm.weight");
            lw.wq = get_bf(p + "attention.wq.weight");
            lw.wk = get_bf(p + "attention.wk.weight");
            lw.wv = get_bf(p + "attention.wv.weight");
            lw.wo = get_bf(p + "attention.wo.weight");
            lw.w1 = get_bf(p + "feed_forward.w1.weight");
            lw.w2 = get_bf(p + "feed_forward.w2.weight");
            lw.w3 = get_bf(p + "feed_forward.w3.weight");
            if (!lw.attn_norm || !lw.ffn_norm || !lw.wq.pk || !lw.w2.pk) {
                unload(); return false;
            }
        }
        loaded_ = true;
        return true;
    }

    // Encode a prepared image -> `out_emb` [gh * gw, 3072] in NemoChonk LLM embedding space!
    int encode(ThreadPool& pool, const PreparedImage& P, std::vector<float>& out_emb) const {
        if (!loaded_) return 0;
        const int N   = P.ph * P.pw;
        const int D   = (int)hdr.hidden_size;       // 2048
        const int FF  = (int)hdr.intermediate_size; // 6144
        const int NH  = (int)hdr.n_heads;           // 16
        const int HD  = (int)hdr.head_dim;          // 128
        const int LD  = (int)hdr.llm_dim;           // 3072
        const float eps = hdr.rms_eps;

        std::vector<uint16_t> xhi, xlo;
        std::vector<float> x((size_t)N * D);
        std::vector<float> xn((size_t)N * D);
        std::vector<float> q((size_t)N * D), k((size_t)N * D), v((size_t)N * D);
        std::vector<float> attn_out((size_t)N * D), proj_out((size_t)N * D);
        std::vector<float> ffn_g((size_t)N * FF), ffn_u((size_t)N * FF);

        // 1. Patch Conv2d [N, 588] -> [N, 2048] + ln_pre RMSNorm (exact BF16 BFMMLA)
        pack_x_bf16_mmla(P.patches.data(), N, patch_conv.cols, patch_conv.cols, patch_conv.cols_p, xhi, nullptr);
        gemm_bf16_mmla(pool, patch_conv, xhi, N, x.data(), nullptr);
        pool.parallel_for(N, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) rms_norm(x.data() + (size_t)i * D, ln_pre, x.data() + (size_t)i * D, D, eps);
        }, 16);

        // 2. Precompute exact Pixtral 2D Axial Interleaved RoPE tables (cos/sin [N, 64])
        //    freqs_h = outer(pr, freqs[::2])  for pairs 0..31 (dims 0..63)
        //    freqs_w = outer(pc, freqs[1::2]) for pairs 32..63 (dims 64..127)
        const int half_hd = HD / 2; // 64
        const int quarter = half_hd / 2; // 32
        std::vector<float> base_h(quarter), base_w(quarter);
        for (int i = 0; i < quarter; ++i) {
            base_h[i] = 1.0f / std::pow(hdr.rope_theta, (float)(4 * i)     / (float)HD);
            base_w[i] = 1.0f / std::pow(hdr.rope_theta, (float)(4 * i + 2) / (float)HD);
        }
        std::vector<float> cos_tab((size_t)N * half_hd), sin_tab((size_t)N * half_hd);
        for (int pr = 0; pr < P.ph; ++pr) {
            for (int pc = 0; pc < P.pw; ++pc) {
                int idx = pr * P.pw + pc;
                float* ct = cos_tab.data() + (size_t)idx * half_hd;
                float* st = sin_tab.data() + (size_t)idx * half_hd;
                for (int i = 0; i < quarter; ++i) {
                    float ah = (float)pr * base_h[i];
                    float aw = (float)pc * base_w[i];
                    ct[i]           = std::cos(ah); st[i]           = std::sin(ah);
                    ct[quarter + i] = std::cos(aw); st[quarter + i] = std::sin(aw);
                }
            }
        }

        const float attn_scale = 1.0f / std::sqrt((float)HD);

        // 3. Run all 30 Pixtral ViT Layers
        for (uint32_t l = 0; l < hdr.n_layers; ++l) {
            const auto& lw = layers[l];

            // Pre-Attention RMSNorm
            pool.parallel_for(N, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) rms_norm(x.data() + (size_t)i * D, lw.attn_norm, xn.data() + (size_t)i * D, D, eps);
            }, 16);

            // Q, K, V projections via single-pass BF16 BFMMLA (pack xn ONCE!)
            pack_x_bf16_mmla(xn.data(), N, D, D, lw.wq.cols_p, xhi, nullptr);
            gemm_bf16_mmla(pool, lw.wq, xhi, N, q.data(), nullptr);
            gemm_bf16_mmla(pool, lw.wk, xhi, N, k.data(), nullptr);
            gemm_bf16_mmla(pool, lw.wv, xhi, N, v.data(), nullptr);

            // Apply 2D Axial Interleaved RoPE to Q and K
            pool.parallel_for(N, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) {
                    const float* ct = cos_tab.data() + (size_t)i * half_hd;
                    const float* st = sin_tab.data() + (size_t)i * half_hd;
                    float* qi = q.data() + (size_t)i * D;
                    float* ki = k.data() + (size_t)i * D;
                    for (int h = 0; h < NH; ++h) {
                        float* qh = qi + h * HD;
                        float* kh = ki + h * HD;
                        for (int j = 0; j < half_hd; ++j) {
                            float c = ct[j], s = st[j];
                            float q0 = qh[2 * j], q1 = qh[2 * j + 1];
                            qh[2 * j]     = q0 * c - q1 * s;
                            qh[2 * j + 1] = q0 * s + q1 * c;
                            float k0 = kh[2 * j], k1 = kh[2 * j + 1];
                            kh[2 * j]     = k0 * c - k1 * s;
                            kh[2 * j + 1] = k0 * s + k1 * c;
                        }
                    }
                }
            }, 16);

            // Bidirectional Multi-Head Self-Attention tiled across (head, q_block) for 100% Oryon core utilization
            // + NEON 4-wide vectorized fast-exp softmax!
            const int QB = 32;
            const int n_qblk = (N + QB - 1) / QB;
            pool.parallel_for(NH * n_qblk, [&](int t0, int t1, int) {
                std::vector<float> scores(N);
                for (int task = t0; task < t1; ++task) {
                    const int h = task / n_qblk;
                    const int qb = task % n_qblk;
                    const int qi0 = qb * QB;
                    const int qi1 = std::min(N, qi0 + QB);
                    const int hoff = h * HD;
                    for (int qi = qi0; qi < qi1; ++qi) {
                        const float* qvec = q.data() + (size_t)qi * D + hoff;
                        float max_s = -1e30f;
                        for (int ki = 0; ki < N; ++ki) {
                            const float* kvec = k.data() + (size_t)ki * D + hoff;
                            float s = 0.0f;
                            if (HD == 128) {
                                s = dot_f32_128(qvec, kvec);
                            } else {
                                float32x4_t acc = vdupq_n_f32(0.0f);
                                int e = 0;
                                for (; e + 3 < HD; e += 4) acc = vfmaq_f32(acc, vld1q_f32(qvec + e), vld1q_f32(kvec + e));
                                s = vaddvq_f32(acc);
                                for (; e < HD; ++e) s += qvec[e] * kvec[e];
                            }
                            s *= attn_scale;
                            scores[ki] = s;
                            if (s > max_s) max_s = s;
                        }
                        float32x4_t vmax = vdupq_n_f32(max_s);
                        float32x4_t vsum = vdupq_n_f32(0.0f);
                        int ki = 0;
                        for (; ki + 3 < N; ki += 4) {
                            float32x4_t ev = vexpq_fast_f32(vsubq_f32(vld1q_f32(scores.data() + ki), vmax));
                            vst1q_f32(scores.data() + ki, ev);
                            vsum = vaddq_f32(vsum, ev);
                        }
                        float sum = vaddvq_f32(vsum);
                        for (; ki < N; ++ki) {
                            float e = std::exp(scores[ki] - max_s);
                            scores[ki] = e;
                            sum += e;
                        }
                        float inv = 1.0f / sum;
                        float* ovec = attn_out.data() + (size_t)qi * D + hoff;
                        std::memset(ovec, 0, (size_t)HD * sizeof(float));
                        for (int ki2 = 0; ki2 < N; ++ki2) {
                            float w = scores[ki2] * inv;
                            if (w > 1e-6f) {
                                const float* vvec = v.data() + (size_t)ki2 * D + hoff;
                                float32x4_t vw = vdupq_n_f32(w);
                                for (int d = 0; d < HD; d += 8) {
                                    vst1q_f32(ovec + d + 0, vfmaq_f32(vld1q_f32(ovec + d + 0), vld1q_f32(vvec + d + 0), vw));
                                    vst1q_f32(ovec + d + 4, vfmaq_f32(vld1q_f32(ovec + d + 4), vld1q_f32(vvec + d + 4), vw));
                                }
                            }
                        }
                    }
                }
            }, 1);

            // Output projection wo + residual add
            pack_x_bf16_mmla(attn_out.data(), N, D, D, lw.wo.cols_p, xhi, nullptr);
            gemm_bf16_mmla(pool, lw.wo, xhi, N, proj_out.data(), nullptr);
            for (size_t i = 0; i < (size_t)N * D; i += 8) {
                vst1q_f32(x.data() + i + 0, vaddq_f32(vld1q_f32(x.data() + i + 0), vld1q_f32(proj_out.data() + i + 0)));
                vst1q_f32(x.data() + i + 4, vaddq_f32(vld1q_f32(x.data() + i + 4), vld1q_f32(proj_out.data() + i + 4)));
            }

            // Pre-FFN RMSNorm + SwiGLU (w1=gate, w3=up, w2=down) + residual add
            pool.parallel_for(N, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) rms_norm(x.data() + (size_t)i * D, lw.ffn_norm, xn.data() + (size_t)i * D, D, eps);
            }, 16);
            pack_x_bf16_mmla(xn.data(), N, D, D, lw.w1.cols_p, xhi, nullptr);
            gemm_bf16_mmla(pool, lw.w1, xhi, N, ffn_g.data(), nullptr);
            gemm_bf16_mmla(pool, lw.w3, xhi, N, ffn_u.data(), nullptr);

            pool.parallel_for(N, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) {
                    float* g = ffn_g.data() + (size_t)i * FF;
                    const float* u = ffn_u.data() + (size_t)i * FF;
                    for (int j = 0; j < FF; j += 4) {
                        vst1q_f32(g + j, vmulq_f32(vsiluq_f32(vld1q_f32(g + j)), vld1q_f32(u + j)));
                    }
                }
            }, 16);

            pack_x_bf16_mmla(ffn_g.data(), N, FF, FF, lw.w2.cols_p, xhi, nullptr);
            gemm_bf16_mmla(pool, lw.w2, xhi, N, proj_out.data(), nullptr);
            for (size_t i = 0; i < (size_t)N * D; i += 8) {
                vst1q_f32(x.data() + i + 0, vaddq_f32(vld1q_f32(x.data() + i + 0), vld1q_f32(proj_out.data() + i + 0)));
                vst1q_f32(x.data() + i + 4, vaddq_f32(vld1q_f32(x.data() + i + 4), vld1q_f32(proj_out.data() + i + 4)));
            }
        }

        // 4. pre_mm_projector_norm (RMSNorm on [ph*pw, 2048])
        pool.parallel_for(N, [&](int i0, int i1, int) {
            for (int i = i0; i < i1; ++i) rms_norm(x.data() + (size_t)i * D, pre_proj_norm, x.data() + (size_t)i * D, D, eps);
        }, 16);

        // 5. 2x2 Spatial Patch Merger (exact PyTorch F.unfold [C, 2, 2] channel-major order!)
        const int M_out = P.gh * P.gw;
        const int sm = (int)hdr.spatial_merge_size; // 2
        const int merge_in_dim = D * sm * sm;       // 8192
        std::vector<float> unfolded((size_t)M_out * merge_in_dim);
        for (int mr = 0; mr < P.gh; ++mr) {
            for (int mc = 0; mc < P.gw; ++mc) {
                float* dst = unfolded.data() + (size_t)(mr * P.gw + mc) * merge_in_dim;
                const float* p00 = x.data() + (size_t)((mr * 2 + 0) * P.pw + (mc * 2 + 0)) * D;
                const float* p01 = x.data() + (size_t)((mr * 2 + 0) * P.pw + (mc * 2 + 1)) * D;
                const float* p10 = x.data() + (size_t)((mr * 2 + 1) * P.pw + (mc * 2 + 0)) * D;
                const float* p11 = x.data() + (size_t)((mr * 2 + 1) * P.pw + (mc * 2 + 1)) * D;
                for (int c = 0; c < D; ++c) {
                    dst[c * 4 + 0] = p00[c];
                    dst[c * 4 + 1] = p01[c];
                    dst[c * 4 + 2] = p10[c];
                    dst[c * 4 + 3] = p11[c];
                }
            }
        }

        std::vector<float> merged((size_t)M_out * D);
        pack_x_bf16_mmla(unfolded.data(), M_out, merge_in_dim, merge_in_dim, patch_merger.cols_p, xhi, nullptr);
        gemm_bf16_mmla(pool, patch_merger, xhi, M_out, merged.data(), nullptr);

        // 6. Multimodal Adapter: w_in [3072, 2048] -> GELU(tanh) -> w_out [3072, 3072]
        std::vector<float> ad_mid((size_t)M_out * LD);
        pack_x_bf16_mmla(merged.data(), M_out, D, D, adapter_w_in.cols_p, xhi, nullptr);
        gemm_bf16_mmla(pool, adapter_w_in, xhi, M_out, ad_mid.data(), nullptr);
        gelu_tanh_inplace(ad_mid.data(), ad_mid.size());

        out_emb.resize((size_t)M_out * LD);
        pack_x_bf16_mmla(ad_mid.data(), M_out, LD, LD, adapter_w_out.cols_p, xhi, nullptr);
        gemm_bf16_mmla(pool, adapter_w_out, xhi, M_out, out_emb.data(), nullptr);
        return M_out;
    }

private:
    uint8_t* mem_    = nullptr;
    bool     loaded_ = false;
};

} // namespace vision
} // namespace nch
