#pragma once
#include <cstdint>
#include <cstring>

// ============================================================================
// NCH1 Binary Container Format for Mistral 5 / NemoChonk-Nano-95B-A7B-Preview
//
// 4KB-page aligned & 64B cache-line aligned layout engineered for Snapdragon
// X2 Elite Extreme (18-core Oryon ARM64 + Hexagon HTP0 NPU + NVMe QD=16):
//
//   [0 .. 4095]            : NchHeader (4 KB)
//   [tok_offset ..)        : Compact Binary Tekken v15 Tokenizer (~3.5 MB)
//   [dir_offset ..)        : NchTensorDesc[n_tier0_tensors]
//   [tier0_offset ..)      : Tier 0 Dense Trunk + Shared Experts + LM Head
//                            + MTP Dense (~4.55 GB, Q8_SOA + exact F32/BF16)
//   [tier2_offset ..)      : Tier 2 tok_embeddings in Q8_ROW (855.6 MB,
//                            3,264 B/row — RAM resident or 40 us NVMe row read)
//   [tier1_offset ..)      : Tier 1 Routed Experts (29 layers x 512 experts =
//                            14,848 blobs x 3,342,336 B = 49.627 GB):
//                            100% lossless native MXFP4_SOA, exact 816 x 4KB
//                            pages per expert for direct NO_BUFFERING NVMe DMA!
// ============================================================================

namespace nch {

static constexpr uint32_t NCH_MAGIC       = 0x3148434Eu; // "NCH1"
static constexpr uint32_t NCH_VERSION     = 1;
static constexpr uint32_t NCH_VERSION_V2  = 2;           // V2: column-major [4096, 768] w2 for ReLU^2 sparsity!
static constexpr uint32_t NCH_VERSION_V3  = 3;           // V3: lossless compact MXFP4 (dead-unit prune + grp4 E8M0 scale palette!)
static constexpr uint32_t NCH3_BLOB_MAGIC = 0x3348434Eu; // "NCH3"
static constexpr uint32_t NCHV_MAGIC     = 0x5648434Eu; // "NCHV" Pixtral/Mistral-3+ Vision Sidecar
static constexpr uint32_t NCHV_VERSION   = 1;
static constexpr uint64_t NCH_PAGE       = 4096;
static constexpr uint64_t NCH_ALIGN64    = 64;

static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

enum NchDtype : uint32_t {
    DTYPE_F32     = 0,
    DTYPE_BF16    = 1,
    DTYPE_Q8_SOA  = 2, // qs[rows*cols] int8 (64B aligned) + d[rows*(cols/32)] fp16 (64B aligned)
    DTYPE_Q8_ROW  = 3, // per row: qs[cols] int8 followed by d[cols/32] fp16
};

enum NchFfnType : uint8_t {
    FFN_NONE  = 0,
    FFN_DENSE = 1,
    FFN_MOE   = 2,
};

struct BlockMeta {
    uint8_t is_gdp;    // 1 = Gated DeltaProduct (M), 0 = Sparse MQA + DSA (*)
    uint8_t ffn_type;  // 0 = none, 1 = dense (-), 2 = shortcut MoE (E)
    int16_t moe_idx;   // 0..27 for trunk MoE blocks, 28 for MTP, -1 if none
    int16_t attn_idx;  // 0..7 for trunk MQA blocks, 8 for MTP, -1 if GDP
    int16_t gdp_idx;   // 0..31 for GDP blocks, -1 if MQA
};
static_assert(sizeof(BlockMeta) == 8, "BlockMeta must be 8 bytes");

struct NchConfig {
    uint32_t dim;                  // 3072
    uint32_t n_blocks;             // 40 (trunk blocks)
    uint32_t has_mtp;              // 1 (block 40 = MTP)
    uint32_t n_heads;              // 16
    uint32_t n_kv_heads;           // 1
    uint32_t head_dim;             // 256
    uint32_t hidden_dim;           // 12288 (dense MLP)
    uint32_t vocab_size;           // 262144
    uint32_t max_pos_embd;         // 1048576

    // MoE
    uint32_t n_experts;            // 512
    uint32_t n_experts_used;       // 10
    uint32_t n_moe_layers;         // 29 (28 trunk + 1 MTP)
    uint32_t expert_latent_dim;    // 768
    uint32_t expert_hidden_dim;    // 4096
    float    routed_scale;         // 3.16f
    uint32_t router_bias_on_logit; // 0 (score space)

    // GDP (Gated DeltaProduct)
    uint32_t n_gdp_layers;         // 32
    uint32_t gdp_n_heads;          // 24
    uint32_t gdp_k_dim;            // 128
    uint32_t gdp_v_dim;            // 64
    uint32_t gdp_conv_k;           // 4
    uint32_t gdp_householder;      // 3

    // DSA Lightning Indexer
    uint32_t n_mqa_layers;         // 8 (trunk) + 1 MTP
    uint32_t dsa_n_heads;          // 4
    uint32_t dsa_head_dim;         // 128
    uint32_t dsa_topk;             // 2048

    // Norms / Activations / Wide Residual
    uint32_t hc_streams;           // 3
    float    rms_eps;              // 1e-5f
    float    ln_eps;               // 1e-6f
    float    relu_clamp;           // 16.0f
    float    wide_max_forget;      // 0.1f

    // MTP
    uint32_t mtp_depth;            // 3

    // Block descriptors: 0..39 = trunk, 40 = MTP
    BlockMeta blocks[48];
};

// Exact native Split-Scale MXFP4_SOA expert blob geometry (zero padding waste!)
//   w1: [4096, 768]  -> w1_qs = 4096 * 384 = 1,572,864 B, w1_sc = 4096 * 24  = 98,304 B
//   w2: [ 768, 4096] -> w2_qs =  768 * 2048 = 1,572,864 B, w2_sc = 768 * 128 = 98,304 B
//   Total = 3,342,336 B = 816 * 4096 B (exact 4KB multiple!)
struct ExpertBlobLayout {
    uint64_t w1_qs_off;
    uint64_t w1_qs_bytes;
    uint64_t w1_sc_off;
    uint64_t w1_sc_bytes;
    uint64_t w2_qs_off;
    uint64_t w2_qs_bytes;
    uint64_t w2_sc_off;
    uint64_t w2_sc_bytes;
    uint64_t total_bytes;
};

static inline ExpertBlobLayout compute_expert_layout(uint32_t latent_dim, uint32_t hidden_dim) {
    ExpertBlobLayout l{};
    l.w1_qs_off   = 0;
    l.w1_qs_bytes = (uint64_t)hidden_dim * (latent_dim / 2);
    l.w1_sc_off   = l.w1_qs_off + l.w1_qs_bytes;
    l.w1_sc_bytes = (uint64_t)hidden_dim * (latent_dim / 32);
    l.w2_qs_off   = l.w1_sc_off + l.w1_sc_bytes;
    l.w2_qs_bytes = (uint64_t)latent_dim * (hidden_dim / 2);
    l.w2_sc_off   = l.w2_qs_off + l.w2_qs_bytes;
    l.w2_sc_bytes = (uint64_t)latent_dim * (hidden_dim / 32);
    l.total_bytes = align_up(l.w2_sc_off + l.w2_sc_bytes, NCH_PAGE);
    return l;
}

// Q8_SOA tensor size helpers
static inline uint64_t q8_soa_qs_bytes(uint32_t rows, uint32_t cols) {
    return align_up((uint64_t)rows * cols, NCH_ALIGN64);
}
static inline uint64_t q8_soa_d_bytes(uint32_t rows, uint32_t cols) {
    return align_up((uint64_t)rows * (cols / 32) * sizeof(uint16_t), NCH_ALIGN64);
}
static inline uint64_t q8_soa_total_bytes(uint32_t rows, uint32_t cols) {
    return q8_soa_qs_bytes(rows, cols) + q8_soa_d_bytes(rows, cols);
}

// Q8_ROW row size (for tok_embeddings)
static inline uint64_t q8_row_bytes(uint32_t cols) {
    return (uint64_t)cols + (uint64_t)(cols / 32) * sizeof(uint16_t);
}

struct NchTensorDesc {
    char     name[64];
    uint32_t dtype;        // NchDtype
    uint32_t rows;
    uint32_t cols;
    uint32_t reserved;
    uint64_t offset;       // relative to tier0_offset
    uint64_t nbytes;       // total bytes (64B aligned)
    uint64_t scales_off;   // for Q8_SOA: offset of fp16 scales relative to `offset`
};
static_assert(sizeof(NchTensorDesc) == 104, "NchTensorDesc must be 104 bytes");

struct NchTokHeader {
    uint32_t n_special;      // 1000
    uint32_t n_vocab;        // 261144
    uint32_t n_total;        // 262144
    uint32_t str_bytes;      // total concatenated byte buffer size
    // Followed by:
    //   uint8_t  is_control[n_special]
    //   uint32_t offsets[n_total + 1]   (id 0..999 = special, id 1000..262143 = vocab[id-1000])
    //   uint8_t  strings[str_bytes]
};

struct NchHeaderFields {
    uint32_t magic;
    uint32_t version;
    NchConfig cfg;

    uint64_t tok_offset;
    uint64_t tok_size;

    uint64_t dir_offset;
    uint32_t n_tier0_tensors;
    uint32_t reserved0;

    uint64_t tier0_offset;
    uint64_t tier0_size;

    uint64_t tier2_offset;    // tok_embeddings (Q8_ROW)
    uint64_t tier2_size;
    uint64_t tier2_row_bytes; // 3264

    uint64_t tier1_offset;      // routed experts (MXFP4_SOA)
    uint64_t tier1_size;
    uint64_t expert_blob_bytes; // V1/V2: exact blob size (3,342,336); V3: max disk_bytes (RAM slot stride!)
    uint64_t exp_index_offset;  // V3 only (0 in V1/V2): 4KB-aligned Nch3ExpertEntry[total_experts] table
    uint64_t exp_index_size;    // V3 only (0 in V1/V2): byte size of index table (4KB-aligned)
};

// V3 per-expert disk directory entry (16 bytes -> 237 KB for 14,848 experts, 100% RAM resident!)
struct Nch3ExpertEntry {
    uint64_t disk_offset; // relative to hdr.tier1_offset (exact 4KB multiple!)
    uint32_t disk_bytes;  // exact 4KB-aligned NVMe DMA size (<= hdr.expert_blob_bytes)
    uint16_t n_live;      // live hidden units (0..4096)
    uint16_t n_pad;       // (n_live + 3) & ~3
};
static_assert(sizeof(Nch3ExpertEntry) == 16, "Nch3ExpertEntry must be 16 bytes");

// V3 per-expert compact blob header (64 bytes, 64B-aligned at start of every RAM slot!)
struct Nch3BlobHeader {
    uint32_t magic;         // NCH3_BLOB_MAGIC ("NCH3")
    uint16_t n_live;        // live hidden units (0..4096)
    uint16_t n_pad;         // (n_live + 3) & ~3
    uint32_t w1_qs_off;     // 64B-aligned offset of live w1_qs [n_pad * 384]
    uint32_t w2_qs_off;     // 64B-aligned offset of live col-major w2_qs [n_pad * 384]
    uint32_t w1_sc_tab_off; // 64B-aligned offset of uint32_t[n_pad/4] offsets into w1_sc_dat
    uint32_t w1_sc_dat_off; // 64B-aligned offset of grp=4 E8M0 palette-coded w1 scales
    uint32_t w2_sc_tab_off; // 64B-aligned offset of uint32_t[n_pad/4] offsets into w2_sc_dat
    uint32_t w2_sc_dat_off; // 64B-aligned offset of grp=4 E8M0 palette-coded w2 scales
    uint32_t total_bytes;   // exact unpadded compact blob bytes (<= disk_bytes)
    uint32_t reserved[7];
};
static_assert(sizeof(Nch3BlobHeader) == 64, "Nch3BlobHeader must be 64 bytes");

struct NchHeader : NchHeaderFields {
    uint8_t  pad[4096 - sizeof(NchHeaderFields)];
};
static_assert(sizeof(NchHeader) == 4096, "NchHeader must be 4096 bytes");

// ============================================================================
// NCHV Binary Container Format (Sibling Pixtral / Mistral-3+ Vision Sidecar)
//   [0 .. 4095]         : NchvHeader (4 KB)
//   [dir_offset ..)     : NchvTensorDesc[n_tensors]
//   [data_offset ..)    : 64B-aligned F32 norms + BFMMLA-prepacked BF16 weights
//                         (zero extra RAM cost when unloaded / idle!)
// ============================================================================
enum NchvDtype : uint32_t {
    NCHV_F32         = 0,
    NCHV_BF16_RAW    = 1, // row-major BF16 (e.g., patch_conv [2048, 3*14*14])
    NCHV_BF16_BFMMLA = 2, // pre-packed [rows_p/2][cols_p/4][2][4] uint16 for ARMv8.6 vbfmmlaq_f32!
};

struct NchvTensorDesc {
    char     name[96];
    uint32_t dtype;    // NchvDtype
    uint32_t rows;
    uint32_t cols;
    uint32_t rows_p;
    uint32_t cols_p;
    uint32_t reserved;
    uint64_t offset;   // relative to data_offset
    uint64_t nbytes;   // 64B aligned
};
static_assert(sizeof(NchvTensorDesc) == 136, "NchvTensorDesc must be 136 bytes");

struct NchvHeaderFields {
    uint32_t magic;                // NCHV_MAGIC
    uint32_t version;              // NCHV_VERSION
    uint32_t n_layers;             // 30
    uint32_t hidden_size;          // 2048
    uint32_t intermediate_size;    // 6144
    uint32_t n_heads;              // 16
    uint32_t head_dim;             // 128
    uint32_t patch_size;           // 14
    uint32_t spatial_merge_size;   // 2
    uint32_t max_image_size;       // 1540
    uint32_t llm_dim;              // 3072
    uint32_t image_token_id;       // 10
    uint32_t image_break_token_id; // 12
    uint32_t image_end_token_id;   // 13
    float    rope_theta;           // 10000.0f
    float    rms_eps;              // 1e-5f
    float    image_mean[3];        // { 0.48145466f, 0.4578275f, 0.40821073f }
    float    image_std[3];         // { 0.26862954f, 0.26130258f, 0.27577711f }
    uint32_t n_tensors;
    uint32_t reserved0;
    uint64_t dir_offset;
    uint64_t data_offset;
    uint64_t data_size;
};

struct NchvHeader : NchvHeaderFields {
    uint8_t  pad[4096 - sizeof(NchvHeaderFields)];
};
static_assert(sizeof(NchvHeader) == 4096, "NchvHeader must be 4096 bytes");

} // namespace nch
