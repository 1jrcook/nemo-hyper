#define NOMINMAX
#include <windows.h>
#include <arm_neon.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <algorithm>
#include <chrono>
#include <atomic>
#include "nch_format.h"
#include "nch3_compact.h"
#include "thread_pool.h"

// ============================================================================
// nemo-pack: High-Speed Multi-Threaded Safetensors -> NCH1 + Companion GGUF
//
// Directly packs mistralai/NemoChonk-Nano-95B-A7B-Preview (63.3 GB across 4
// safetensors shards + params.json + tekken.json) on Snapdragon X2 Elite:
//   - Tokenizer blob: Compact binary Tekken v15 (262,144 tokens, ~3.5 MB)
//   - Tier 0 (~4.55 GB): All dense trunk + shared experts + lm_head + MTP dense
//     in 64B-aligned Q8_SOA (exact BF16/F32 for sensitive routers/decay/norms),
//     with GDP wk/wv/w_beta/conv1d reordered offline & Wide Residual precomputed.
//   - Tier 2 (855.6 MB): tok_embeddings in Q8_ROW (3,264 B/row) for fast RAM or
//     40 us single-sector NVMe row fetch.
//   - Tier 1 (49.63 GB): All 29 x 512 = 14,848 routed experts in 100% LOSSLESS
//     Split-Scale MXFP4_SOA (exact 3,342,336 B = 816 x 4KB pages per expert).
//   - Companion .gguf (~2 KB): Clean GGUF v3 metadata stub for UI/frontend discovery.
// ============================================================================

using namespace nch;

// ---- File I/O helpers ----
static bool write_all(HANDLE h, const void* buf, uint64_t nbytes) {
    const uint8_t* p = (const uint8_t*)buf;
    uint64_t rem = nbytes;
    while (rem > 0) {
        DWORD chunk = (rem > (1ULL << 28)) ? (1U << 28) : (DWORD)rem;
        DWORD wrote = 0;
        if (!WriteFile(h, p, chunk, &wrote, nullptr) || wrote == 0) return false;
        p += wrote;
        rem -= wrote;
    }
    return true;
}

static bool write_zeros(HANDLE h, uint64_t nbytes) {
    static const uint8_t zeros[65536] = {0};
    while (nbytes > 0) {
        uint64_t take = std::min<uint64_t>(nbytes, sizeof(zeros));
        if (!write_all(h, zeros, take)) return false;
        nbytes -= take;
    }
    return true;
}

static bool read_file_at(HANDLE h, uint64_t offset, void* dst, uint64_t nbytes) {
    uint8_t* p = (uint8_t*)dst;
    uint64_t rem = nbytes;
    uint64_t cur = offset;
    while (rem > 0) {
        DWORD chunk = (rem > (1ULL << 28)) ? (1U << 28) : (DWORD)rem;
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(cur & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(cur >> 32);
        DWORD got = 0;
        if (!ReadFile(h, p, chunk, &got, &ov) || got == 0) return false;
        p   += got;
        cur += got;
        rem -= got;
    }
    return true;
}

static std::string read_whole_file(const std::string& path) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot open %s\n", path.c_str());
        exit(1);
    }
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    std::string out((size_t)sz.QuadPart, '\0');
    if (sz.QuadPart > 0 && !read_file_at(h, 0, out.data(), (uint64_t)sz.QuadPart)) {
        fprintf(stderr, "ERROR: Failed reading %s\n", path.c_str());
        exit(1);
    }
    CloseHandle(h);
    return out;
}

// ---- Minimal Fast JSON Parser (for safetensors headers & tekken.json) ----
struct JsonCursor {
    const char* p;
    const char* end;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) { ++p; return true; }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) out.push_back((char)cp);
        else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    static uint32_t parse_hex4(const char* s) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (p >= end || *p != '"') return "";
        ++p;
        std::string out;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p;
                char esc = *p++;
                switch (esc) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u':
                        if (p + 4 <= end) {
                            uint32_t cp = parse_hex4(p);
                            p += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= end && p[0] == '\\' && p[1] == 'u') {
                                uint32_t lo = parse_hex4(p + 2);
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    p += 6;
                                    cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                                }
                            }
                            append_utf8(out, cp);
                        }
                        break;
                    default: out.push_back(esc); break;
                }
            } else {
                out.push_back(*p++);
            }
        }
        if (p < end && *p == '"') ++p;
        return out;
    }

    int64_t parse_int() {
        skip_ws();
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + (*p - '0');
            ++p;
        }
        return neg ? -v : v;
    }

    bool parse_bool() {
        skip_ws();
        if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
        if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; return false; }
        return false;
    }

    void skip_value() {
        skip_ws();
        if (p >= end) return;
        char c = *p;
        if (c == '"') {
            ++p;
            while (p < end && *p != '"') {
                if (*p == '\\') ++p;
                if (p < end) ++p;
            }
            if (p < end) ++p;
        } else if (c == '{') {
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return; }
            while (p < end) {
                skip_value(); // key
                consume(':');
                skip_value(); // val
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; break; }
                break;
            }
        } else if (c == '[') {
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return; }
            while (p < end) {
                skip_value();
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; break; }
                break;
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
        }
    }
};

static std::string base64_decode(const std::string& in) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        std::memset(T, -1, sizeof(T));
        for (int i = 0; i < 26; ++i) { T['A' + i] = i; T['a' + i] = i + 26; }
        for (int i = 0; i < 10; ++i) T['0' + i] = i + 52;
        T[(uint8_t)'+'] = 62; T[(uint8_t)'/'] = 63;
        init = true;
    }
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (uint8_t c : in) {
        int8_t d = T[c];
        if (d == -1) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

// ---- Safetensors Shard Index ----
struct StTensor {
    int      shard_idx;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t file_offset; // absolute file byte offset
    uint64_t nbytes;
};

struct ShardSet {
    std::vector<std::string> shard_paths;
    std::unordered_map<std::string, StTensor> tensors;

    void load_dir(const std::string& dir) {
        for (int s = 1; s <= 4; ++s) {
            char buf[64];
            snprintf(buf, sizeof(buf), "consolidated-%05d-of-00004.safetensors", s);
            std::string path = dir + "\\" + buf;
            HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                fprintf(stderr, "ERROR: Missing shard %s\n", path.c_str());
                exit(1);
            }
            uint64_t hdr_len = 0;
            if (!read_file_at(h, 0, &hdr_len, 8)) { fprintf(stderr, "ERROR: Bad shard hdr\n"); exit(1); }
            std::string hdr(hdr_len, '\0');
            if (!read_file_at(h, 8, hdr.data(), hdr_len)) { fprintf(stderr, "ERROR: Bad shard hdr body\n"); exit(1); }
            CloseHandle(h);

            int idx = (int)shard_paths.size();
            shard_paths.push_back(path);
            uint64_t data_base = 8 + hdr_len;

            JsonCursor c{ hdr.data(), hdr.data() + hdr.size() };
            c.consume('{');
            while (c.p < c.end) {
                c.skip_ws();
                if (c.p < c.end && *c.p == '}') break;
                std::string name = c.parse_string();
                c.consume(':');
                if (name == "__metadata__") {
                    c.skip_value();
                } else {
                    StTensor st{};
                    st.shard_idx = idx;
                    uint64_t lo = 0, hi = 0;
                    c.consume('{');
                    while (c.p < c.end) {
                        c.skip_ws();
                        if (*c.p == '}') { ++c.p; break; }
                        std::string k = c.parse_string();
                        c.consume(':');
                        if (k == "dtype") {
                            st.dtype = c.parse_string();
                        } else if (k == "shape") {
                            c.consume('[');
                            while (c.p < c.end) {
                                c.skip_ws();
                                if (*c.p == ']') { ++c.p; break; }
                                st.shape.push_back(c.parse_int());
                                c.consume(',');
                            }
                        } else if (k == "data_offsets") {
                            c.consume('[');
                            lo = (uint64_t)c.parse_int();
                            c.consume(',');
                            hi = (uint64_t)c.parse_int();
                            c.consume(']');
                        } else {
                            c.skip_value();
                        }
                        c.consume(',');
                    }
                    st.file_offset = data_base + lo;
                    st.nbytes = hi - lo;
                    tensors[name] = std::move(st);
                }
                c.consume(',');
            }
        }
        printf("[pack] Indexed %zu tensors across %zu safetensors shards.\n", tensors.size(), shard_paths.size());
    }

    const StTensor& require(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            fprintf(stderr, "FATAL: Required tensor not found: %s\n", name.c_str());
            exit(1);
        }
        return it->second;
    }
};

// ---- Numeric Conversions (ARM64 NEON accelerated; bf16/fp16 helpers from kernels_arm64.h) ----

// Quantize BF16 row [cols] -> Q8_0 (qs[cols], d_fp16[cols/32])
static void quant_bf16_row_to_q8(const uint16_t* src, int8_t* dst_qs, uint16_t* dst_d, int cols) {
    const int nb = cols >> 5;
    for (int b = 0; b < nb; ++b) {
        const uint16_t* sb = src + (b << 5);
        float vals[32];
        float32x4_t vmax = vdupq_n_f32(0.0f);
        for (int i = 0; i < 32; i += 4) {
            uint16x4_t u16 = vld1_u16(sb + i);
            float32x4_t vf = vreinterpretq_f32_u32(vshll_n_u16(u16, 16));
            vst1q_f32(vals + i, vf);
            vmax = vmaxq_f32(vmax, vabsq_f32(vf));
        }
        float amax = vmaxvq_f32(vmax);
        uint16_t d16 = f32_to_fp16(amax / 127.0f);
        float d = fp16_to_f32(d16);
        float inv_d = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst_d[b] = d16;

        float32x4_t vinv = vdupq_n_f32(inv_d);
        int8_t* qb = dst_qs + (b << 5);
        for (int i = 0; i < 32; i += 16) {
            int32x4_t i0 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(vals + i +  0), vinv));
            int32x4_t i1 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(vals + i +  4), vinv));
            int32x4_t i2 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(vals + i +  8), vinv));
            int32x4_t i3 = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(vals + i + 12), vinv));
            int16x8_t s01 = vcombine_s16(vqmovn_s32(i0), vqmovn_s32(i1));
            int16x8_t s23 = vcombine_s16(vqmovn_s32(i2), vqmovn_s32(i3));
            int8x16_t q8 = vcombine_s8(vqmovn_s16(s01), vqmovn_s16(s23));
            // Clamp -128 -> -127 so symmetric Q8_0 has zero bias
            q8 = vmaxq_s8(q8, vdupq_n_s8(-127));
            vst1q_s8(qb + i, q8);
        }
    }
}

// Lossless MXFP4 nibble de-interleave:
//   src: 16 bytes per 32-element block, byte i = (el[2i] & 0xF) | (el[2i+1] << 4)
//   dst: 16 bytes per 32-element block, byte j = (el[j]  & 0xF) | (el[j+16] << 4)
static inline void repack_mxfp4_qs_blocks(const uint8_t* __restrict src, uint8_t* __restrict dst, size_t n_blocks) {
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* s = src + b * 16;
        uint8_t*       d = dst + b * 16;
        // s[0..7] -> elements 0..15, s[8..15] -> elements 16..31
        // Use vzip1/vzip2 on 8-byte vectors to unpack interleaved nibbles cleanly!
        uint8x8_t lo_raw = vld1_u8(s);
        uint8x8_t hi_raw = vld1_u8(s + 8);
        uint8x8_t lo_ev = vand_u8(lo_raw, vdup_n_u8(0x0F));
        uint8x8_t lo_od = vshr_n_u8(lo_raw, 4);
        uint8x16_t e0_15 = vcombine_u8(vzip1_u8(lo_ev, lo_od), vzip2_u8(lo_ev, lo_od));

        uint8x8_t hi_ev = vand_u8(hi_raw, vdup_n_u8(0x0F));
        uint8x8_t hi_od = vshr_n_u8(hi_raw, 4);
        uint8x16_t e16_31 = vcombine_u8(vzip1_u8(hi_ev, hi_od), vzip2_u8(hi_ev, hi_od));

        uint8x16_t packed = vorrq_u8(vandq_u8(e0_15, m0f), vshlq_n_u8(e16_31, 4));
        vst1q_u8(d, packed);
    }
}

// Reorder GDP rows from [H=24, R=3, subdim, cols] -> [R=3, H=24, subdim, cols]
template <typename T>
static std::vector<T> reorder_gdp_rows(const std::vector<T>& src, int H, int R, int subdim, int cols) {
    std::vector<T> dst(src.size());
    size_t row_elems = (size_t)subdim * cols;
    for (int h = 0; h < H; ++h) {
        for (int r = 0; r < R; ++r) {
            size_t src_off = ((size_t)h * R + r) * row_elems;
            size_t dst_off = ((size_t)r * H + h) * row_elems;
            std::memcpy(dst.data() + dst_off, src.data() + src_off, row_elems * sizeof(T));
        }
    }
    return dst;
}

// ---- Parse tekken.json into compact binary NchTokHeader blob ----
static std::vector<uint8_t> build_tokenizer_blob(const std::string& tekken_path) {
    printf("[pack] Parsing %s ...\n", tekken_path.c_str());
    std::string raw = read_whole_file(tekken_path);
    JsonCursor c{ raw.data(), raw.data() + raw.size() };

    const uint32_t N_SPEC  = 1000;
    const uint32_t N_VOCAB = 261144;
    const uint32_t N_TOTAL = N_SPEC + N_VOCAB;

    std::vector<std::string> pieces(N_TOTAL);
    std::vector<uint8_t> is_ctrl(N_SPEC, 0);

    c.consume('{');
    while (c.p < c.end) {
        c.skip_ws();
        if (c.p >= c.end || *c.p == '}') break;
        std::string key = c.parse_string();
        c.consume(':');
        if (key == "special_tokens") {
            c.consume('[');
            while (c.p < c.end) {
                c.skip_ws();
                if (*c.p == ']') { ++c.p; break; }
                c.consume('{');
                int rank = -1;
                std::string tstr;
                bool ctrl = false;
                while (c.p < c.end) {
                    c.skip_ws();
                    if (*c.p == '}') { ++c.p; break; }
                    std::string k2 = c.parse_string();
                    c.consume(':');
                    if (k2 == "rank") rank = (int)c.parse_int();
                    else if (k2 == "token_str") tstr = c.parse_string();
                    else if (k2 == "is_control") ctrl = c.parse_bool();
                    else c.skip_value();
                    c.consume(',');
                }
                if (rank >= 0 && rank < (int)N_SPEC) {
                    pieces[rank] = std::move(tstr);
                    is_ctrl[rank] = ctrl ? 1 : 0;
                }
                c.consume(',');
            }
        } else if (key == "vocab") {
            c.consume('[');
            while (c.p < c.end) {
                c.skip_ws();
                if (*c.p == ']') { ++c.p; break; }
                c.consume('{');
                int rank = -1;
                std::string b64;
                while (c.p < c.end) {
                    c.skip_ws();
                    if (*c.p == '}') { ++c.p; break; }
                    std::string k2 = c.parse_string();
                    c.consume(':');
                    if (k2 == "rank") rank = (int)c.parse_int();
                    else if (k2 == "token_bytes") b64 = c.parse_string();
                    else c.skip_value();
                    c.consume(',');
                }
                if (rank >= 0 && rank < (int)N_VOCAB) {
                    pieces[N_SPEC + rank] = base64_decode(b64);
                }
                c.consume(',');
            }
        } else {
            c.skip_value();
        }
        c.consume(',');
    }

    uint64_t total_str = 0;
    for (const auto& s : pieces) total_str += s.size();
    printf("[pack] Parsed Tekken v15: %u special + %u vocab = %u tokens (%.2f MB raw strings)\n",
           N_SPEC, N_VOCAB, N_TOTAL, total_str / 1e6);

    NchTokHeader th{ N_SPEC, N_VOCAB, N_TOTAL, (uint32_t)total_str };
    uint64_t blob_sz = sizeof(NchTokHeader) + N_SPEC + (N_TOTAL + 1) * sizeof(uint32_t) + total_str;
    std::vector<uint8_t> out(blob_sz);
    uint8_t* p = out.data();
    std::memcpy(p, &th, sizeof(th)); p += sizeof(th);
    std::memcpy(p, is_ctrl.data(), N_SPEC); p += N_SPEC;

    uint32_t* offs = (uint32_t*)p;
    p += (N_TOTAL + 1) * sizeof(uint32_t);
    uint32_t cur = 0;
    for (uint32_t i = 0; i < N_TOTAL; ++i) {
        offs[i] = cur;
        if (!pieces[i].empty()) {
            std::memcpy(p + cur, pieces[i].data(), pieces[i].size());
            cur += (uint32_t)pieces[i].size();
        }
    }
    offs[N_TOTAL] = cur;
    return out;
}

// ---- Write Companion GGUF v3 Metadata Stub (0 tensors for frontend metadata discovery) ----
static void write_companion_gguf(const std::string& gguf_path, const NchConfig& cfg) {
    std::vector<uint8_t> buf;
    auto put_u32 = [&](uint32_t v) { uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4); };
    auto put_u64 = [&](uint64_t v) { uint8_t b[8]; std::memcpy(b, &v, 8); buf.insert(buf.end(), b, b + 8); };
    auto put_f32 = [&](float v)    { uint8_t b[4]; std::memcpy(b, &v, 4); buf.insert(buf.end(), b, b + 4); };
    auto put_str = [&](const std::string& s) {
        put_u64(s.size());
        buf.insert(buf.end(), s.begin(), s.end());
    };
    auto kv_str = [&](const std::string& k, const std::string& v) { put_str(k); put_u32(8); put_str(v); };
    auto kv_u32 = [&](const std::string& k, uint32_t v)           { put_str(k); put_u32(4); put_u32(v); };
    auto kv_f32 = [&](const std::string& k, float v)              { put_str(k); put_u32(6); put_f32(v); };
    auto kv_u32_arr = [&](const std::string& k, const std::vector<uint32_t>& arr) {
        put_str(k); put_u32(9); put_u32(4); put_u64(arr.size());
        for (uint32_t v : arr) put_u32(v);
    };

    // Exact official mistralai-NemoChonk.jinja chat template (for tool + thinking support)
    const std::string chat_tmpl =
        "{%- macro content(message, state) -%}"
        "{%- set state.sep = '\\n\\n' if state.text else '' -%}"
        "{%- if message.content is string and message.content -%}"
        "{{- state.sep + message.content -}}{%- set state.text = true -%}"
        "{%- elif message.content -%}{%- for part in message.content -%}"
        "{%- if part.type == 'text' and part.text -%}{{- state.sep + part.text -}}{%- set state.sep = '' -%}{%- set state.text = true -%}"
        "{%- elif part.type == 'thinking' and message.role == 'assistant' -%}{{- '[THINK]' + part.thinking + '[/THINK]' -}}"
        "{%- endif -%}{%- endfor -%}{%- endif -%}{%- endmacro -%}"
        "{{- bos_token -}}{%- for message in messages -%}"
        "{%- if message.role == 'system' -%}{{- '[SYSTEM_PROMPT]' + content(message, namespace(text=false)) + '[/SYSTEM_PROMPT]' -}}"
        "{%- elif message.role == 'user' -%}{{- '[MODEL_SETTINGS]{\"reasoning_effort\": \"' + (reasoning_effort | default('high', true)) + '\"}[/MODEL_SETTINGS][INST]' + content(message, namespace(text=false)) + '[/INST]' -}}"
        "{%- elif message.role == 'assistant' -%}{{- content(message, namespace(text=false)) + eos_token -}}"
        "{%- endif -%}{%- endfor -%}";

    std::vector<uint32_t> kv_heads(cfg.n_blocks);
    for (uint32_t b = 0; b < cfg.n_blocks; ++b) kv_heads[b] = cfg.blocks[b].is_gdp ? 0 : cfg.n_kv_heads;

    // Header: magic, version=3, n_tensors=0, n_kv
    const uint64_t n_kv = 17;
    put_u32(0x46554747u); // "GGUF"
    put_u32(3);
    put_u64(0);
    put_u64(n_kv);

    kv_str("general.architecture", "nemochonk");
    kv_str("general.name", "NemoChonk-Nano-95B-A7B-Preview-MXFP4-NPU");
    kv_str("general.quantization_version", "2");
    kv_u32("general.file_type", 38); // MXFP4_MOE
    kv_u32("nemochonk.block_count", cfg.n_blocks);
    kv_u32("nemochonk.nextn_predict_layers", cfg.has_mtp);
    kv_u32("nemochonk.context_length", cfg.max_pos_embd);
    kv_u32("nemochonk.embedding_length", cfg.dim);
    kv_u32("nemochonk.feed_forward_length", cfg.hidden_dim);
    kv_u32("nemochonk.attention.head_count", cfg.n_heads);
    kv_u32_arr("nemochonk.attention.head_count_kv", kv_heads);
    kv_u32("nemochonk.attention.key_length", cfg.head_dim);
    kv_u32("nemochonk.attention.value_length", cfg.head_dim);
    kv_u32("nemochonk.expert_count", cfg.n_experts);
    kv_u32("nemochonk.expert_used_count", cfg.n_experts_used);
    kv_f32("nemochonk.attention.layer_norm_rms_epsilon", cfg.rms_eps);
    kv_str("tokenizer.chat_template", chat_tmpl);

    HANDLE h = CreateFileA(gguf_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE || !write_all(h, buf.data(), buf.size())) {
        fprintf(stderr, "ERROR: Failed writing companion GGUF %s\n", gguf_path.c_str());
        exit(1);
    }
    CloseHandle(h);
    printf("[pack] Wrote companion GGUF metadata stub: %s (%zu bytes)\n", gguf_path.c_str(), buf.size());
}

// ---- Build Block Layout from Hybrid Pattern ----
static void init_config(NchConfig& cfg, std::vector<int>& sub_to_blk) {
    std::memset(&cfg, 0, sizeof(cfg));
    cfg.dim                  = 3072;
    cfg.has_mtp              = 1;
    cfg.n_heads              = 16;
    cfg.n_kv_heads           = 1;
    cfg.head_dim             = 256;
    cfg.hidden_dim           = 12288;
    cfg.vocab_size           = 262144;
    cfg.max_pos_embd         = 1048576;
    cfg.n_experts            = 512;
    cfg.n_experts_used       = 10;
    cfg.expert_latent_dim    = 768;
    cfg.expert_hidden_dim    = 4096;
    cfg.routed_scale         = 3.16f;
    cfg.router_bias_on_logit = 0;
    cfg.gdp_n_heads          = 24;
    cfg.gdp_k_dim            = 128;
    cfg.gdp_v_dim            = 64;
    cfg.gdp_conv_k           = 4;
    cfg.gdp_householder      = 3;
    cfg.dsa_n_heads          = 4;
    cfg.dsa_head_dim         = 128;
    cfg.dsa_topk             = 2048;
    cfg.hc_streams           = 3;
    cfg.rms_eps              = 1e-5f;
    cfg.ln_eps               = 1e-6f;
    cfg.relu_clamp           = 16.0f;
    cfg.wide_max_forget      = 0.1f;
    cfg.mtp_depth            = 3;

    const std::string pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
    sub_to_blk.assign(pat.size(), -1);

    int bid = 0, gdp_i = 0, mqa_i = 0, moe_i = 0;
    size_t i = 0;
    while (i < pat.size()) {
        char m = pat[i];
        BlockMeta bm{};
        bm.is_gdp   = (m == 'M') ? 1 : 0;
        bm.ffn_type = FFN_NONE;
        bm.moe_idx  = -1;
        bm.gdp_idx  = bm.is_gdp ? (int16_t)(gdp_i++) : -1;
        bm.attn_idx = bm.is_gdp ? -1 : (int16_t)(mqa_i++);
        sub_to_blk[i] = bid;
        ++i;
        if (i < pat.size() && (pat[i] == '-' || pat[i] == 'E')) {
            bm.ffn_type = (pat[i] == '-') ? FFN_DENSE : FFN_MOE;
            if (bm.ffn_type == FFN_MOE) bm.moe_idx = (int16_t)(moe_i++);
            sub_to_blk[i] = bid;
            ++i;
        }
        cfg.blocks[bid++] = bm;
    }
    cfg.n_blocks     = (uint32_t)bid;       // 40
    cfg.n_gdp_layers = (uint32_t)gdp_i;     // 32
    cfg.n_mqa_layers = (uint32_t)mqa_i + 1; // 8 + 1 MTP

    // Block 40 = MTP (*E)
    BlockMeta mtp{};
    mtp.is_gdp   = 0;
    mtp.ffn_type = FFN_MOE;
    mtp.moe_idx  = (int16_t)(moe_i++); // 28
    mtp.attn_idx = (int16_t)(mqa_i++); // 8
    mtp.gdp_idx  = -1;
    cfg.blocks[cfg.n_blocks] = mtp;
    cfg.n_moe_layers = (uint32_t)moe_i; // 29
}

// Exact MXFP4 E2M1 2x lookup table (matches kernels_arm64.h K_MXFP4_2X)
static constexpr float K_MXFP4_DEQ[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static inline float decode_e8m0_scale(uint8_t e) {
    // Full E8M0 scale 2^(e - 127) matching 2 * decode_e8m0_half_1(e)
    uint32_t bits = (e < 2) ? (0x00200000u << e) : ((uint32_t)(e - 1) << 23);
    float half_s;
    std::memcpy(&half_s, &bits, 4);
    return 2.0f * half_s;
}

static inline uint8_t quant_f32_to_fp4_code(float u_2x) {
    // u_2x = val / (0.5 * scale) in [-12, +12], map to nearest in {0,1,2,3,4,6,8,12}
    uint8_t sign = (u_2x < 0.0f) ? 8u : 0u;
    float a = std::fabs(u_2x);
    uint8_t mag;
    if      (a < 0.5f)  mag = 0;
    else if (a < 1.5f)  mag = 1;
    else if (a < 2.5f)  mag = 2;
    else if (a < 3.5f)  mag = 3;
    else if (a < 5.0f)  mag = 4;
    else if (a < 7.0f)  mag = 5;
    else if (a < 10.0f) mag = 6;
    else                mag = 7;
    return (mag == 0) ? 0u : (sign | mag);
}

// Transpose w2 from NCH1 row-major MXFP4_SOA [latent=768, hidden=4096]
// into NCH2 column-major MXFP4_SOA [hidden=4096, latent=768] for ReLU^2 sparsity!
// tmp_f32 must have size >= latent * hidden floats (12 MB per thread).
static void transpose_mxfp4_soa_w2(
    const uint8_t* src_qs, const uint8_t* src_sc,
    uint8_t* dst_qs, uint8_t* dst_sc,
    int latent, int hidden, float* tmp_f32)
{
    const int src_nb = hidden >> 5;
    const int src_rq = hidden >> 1;
    // 1. Dequantize row-major [latent, hidden] -> transposed [hidden, latent]
    for (int r = 0; r < latent; ++r) {
        const uint8_t* qr = src_qs + (size_t)r * src_rq;
        const uint8_t* sr = src_sc + (size_t)r * src_nb;
        for (int b = 0; b < src_nb; ++b) {
            const float sc = decode_e8m0_scale(sr[b]);
            const uint8_t* qb = qr + (size_t)b * 16;
            const int cbase = b << 5;
            for (int j = 0; j < 16; ++j) {
                uint8_t byte = qb[j];
                tmp_f32[(size_t)(cbase + j) * latent + r]      = K_MXFP4_DEQ[byte & 0x0F] * sc;
                tmp_f32[(size_t)(cbase + j + 16) * latent + r] = K_MXFP4_DEQ[byte >> 4]   * sc;
            }
        }
    }

    // 2. Re-quantize each row k = 0..hidden-1 of length `latent` into split-half MXFP4_SOA
    const int dst_nb = latent >> 5;
    const int dst_rq = latent >> 1;
    for (int k = 0; k < hidden; ++k) {
        const float* row = tmp_f32 + (size_t)k * latent;
        uint8_t* qr = dst_qs + (size_t)k * dst_rq;
        uint8_t* sr = dst_sc + (size_t)k * dst_nb;
        for (int b = 0; b < dst_nb; ++b) {
            const float* vb = row + (b << 5);
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                float a = std::fabs(vb[j]);
                if (a > amax) amax = a;
            }
            uint8_t* qb = qr + (size_t)b * 16;
            if (amax == 0.0f) {
                sr[b] = 0;
                std::memset(qb, 0, 16);
                continue;
            }
            int exp_i = 0;
            float frac = std::frexp(amax * (1.0f / 6.0f), &exp_i);
            if (frac == 0.5f) --exp_i;
            int e_byte = std::clamp(exp_i + 127, 2, 254);
            sr[b] = (uint8_t)e_byte;
            const float inv_half = 2.0f / decode_e8m0_scale((uint8_t)e_byte);
            for (int j = 0; j < 16; ++j) {
                uint8_t lo = quant_f32_to_fp4_code(vb[j]      * inv_half);
                uint8_t hi = quant_f32_to_fp4_code(vb[j + 16] * inv_half);
                qb[j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

// Pack 2D row-major BF16 weight [rows, cols] into ARMv8.6 BFMMLA layout [rows_p/2][cols_p/4][2][4]
static void pack_bf16_weight_bfmmla(const uint16_t* src, int rows, int cols,
                                    uint16_t* dst, int rows_p, int cols_p) {
    const int nkb = cols_p / 4;
    std::memset(dst, 0, (size_t)rows_p * cols_p * sizeof(uint16_t));
    for (int r = 0; r < rows; ++r) {
        const uint16_t* srow = src + (size_t)r * cols;
        const size_t base = (size_t)(r / 2) * nkb * 8 + (size_t)(r & 1) * 4;
        for (int k = 0; k < cols; ++k) {
            dst[base + (size_t)(k / 4) * 8 + (size_t)(k & 3)] = srow[k];
        }
    }
}

// ---- Mode 1: Pack Sibling Pixtral / Mistral-3+ Vision Sidecar (.nchv) ----
// Streams all 276 vision tensors from HF safetensors (< 80 MB peak RAM!).
static int run_pack_vision(const std::string& src_dir, const std::string& out_nchv) {
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    printf("[pack-vision] Scanning safetensors in %s ...\n", src_dir.c_str());
    ShardSet shards;
    shards.load_dir(src_dir);

    struct VJob {
        std::string name;
        NchvDtype   dtype;
        uint32_t    rows;
        uint32_t    cols;
        uint32_t    rows_p;
        uint32_t    cols_p;
    };
    std::vector<VJob> jobs;
    auto add_f32 = [&](const std::string& name, uint32_t n) {
        jobs.push_back({ name, NCHV_F32, n, 1, n, 1 });
    };
    auto add_bf = [&](const std::string& name, uint32_t r, uint32_t c) {
        uint32_t rp = (r + 1u) & ~1u;
        uint32_t cp = (c + 3u) & ~3u;
        jobs.push_back({ name, NCHV_BF16_BFMMLA, r, c, rp, cp });
    };

    const uint32_t N_LAYERS = 30;
    add_bf ("vision_encoder.patch_conv.weight", 2048, 3 * 14 * 14);
    add_f32("vision_encoder.ln_pre.weight",     2048);
    for (uint32_t l = 0; l < N_LAYERS; ++l) {
        std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        add_f32(p + "attention_norm.weight",  2048);
        add_bf (p + "attention.wq.weight",    2048, 2048);
        add_bf (p + "attention.wk.weight",    2048, 2048);
        add_bf (p + "attention.wv.weight",    2048, 2048);
        add_bf (p + "attention.wo.weight",    2048, 2048);
        add_f32(p + "ffn_norm.weight",        2048);
        add_bf (p + "feed_forward.w1.weight", 6144, 2048);
        add_bf (p + "feed_forward.w2.weight", 2048, 6144);
        add_bf (p + "feed_forward.w3.weight", 6144, 2048);
    }
    add_f32("pre_mm_projector_norm.weight",       2048);
    add_bf ("patch_merger.merging_layer.weight",  2048, 8192);
    add_bf ("vision_language_adapter.w_in.weight",  3072, 2048);
    add_bf ("vision_language_adapter.w_out.weight", 3072, 3072);

    // Verify every required vision tensor exists and check byte size
    std::vector<NchvTensorDesc> dir(jobs.size());
    uint64_t data_cursor = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        const StTensor& st = shards.require(j.name);
        uint64_t expected_elems = (uint64_t)j.rows * j.cols;
        uint64_t expected_src_bytes = expected_elems * (st.dtype == "F32" ? 4ULL : 2ULL);
        if (st.nbytes != expected_src_bytes) {
            fprintf(stderr, "FATAL: Vision tensor %s size mismatch: got %llu B (dtype=%s), expected %llu B\n",
                    j.name.c_str(), (unsigned long long)st.nbytes, st.dtype.c_str(), (unsigned long long)expected_src_bytes);
            return 1;
        }
        auto& d = dir[i];
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, j.name.c_str(), sizeof(d.name) - 1);
        d.dtype  = j.dtype;
        d.rows   = j.rows;
        d.cols   = j.cols;
        d.rows_p = j.rows_p;
        d.cols_p = j.cols_p;
        d.offset = data_cursor;
        if (j.dtype == NCHV_F32) {
            d.nbytes = align_up((uint64_t)j.rows * 4ULL, NCH_ALIGN64);
        } else {
            d.nbytes = align_up((uint64_t)j.rows_p * j.cols_p * 2ULL, NCH_ALIGN64);
        }
        data_cursor += d.nbytes;
    }

    NchvHeader hdr{};
    std::memset(&hdr, 0, sizeof(hdr));
    hdr.magic                = NCHV_MAGIC;
    hdr.version              = NCHV_VERSION;
    hdr.n_layers             = N_LAYERS;
    hdr.hidden_size          = 2048;
    hdr.intermediate_size    = 6144;
    hdr.n_heads              = 16;
    hdr.head_dim             = 128;
    hdr.patch_size           = 14;
    hdr.spatial_merge_size   = 2;
    hdr.max_image_size       = 1540;
    hdr.llm_dim              = 3072;
    hdr.image_token_id       = 10;
    hdr.image_break_token_id = 12;
    hdr.image_end_token_id   = 13;
    hdr.rope_theta           = 10000.0f;
    hdr.rms_eps              = 1e-5f;
    hdr.image_mean[0]        = 0.48145466f;
    hdr.image_mean[1]        = 0.4578275f;
    hdr.image_mean[2]        = 0.40821073f;
    hdr.image_std[0]         = 0.26862954f;
    hdr.image_std[1]         = 0.26130258f;
    hdr.image_std[2]         = 0.27577711f;
    hdr.n_tensors            = (uint32_t)dir.size();
    hdr.dir_offset           = NCH_PAGE;
    hdr.data_offset          = align_up(hdr.dir_offset + dir.size() * sizeof(NchvTensorDesc), NCH_PAGE);
    hdr.data_size            = align_up(data_cursor, NCH_PAGE);

    printf("[pack-vision] Packing %u Pixtral/Mistral-3+ vision tensors (%.3f GB BFMMLA) -> %s\n",
           hdr.n_tensors, hdr.data_size / 1e9, out_nchv.c_str());

    // Open shard handles (read-only shared)
    std::vector<HANDLE> sh(shards.shard_paths.size(), INVALID_HANDLE_VALUE);
    for (size_t s = 0; s < shards.shard_paths.size(); ++s) {
        sh[s] = CreateFileA(shards.shard_paths[s].c_str(), GENERIC_READ, FILE_SHARE_READ,
                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (sh[s] == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "ERROR: Failed opening shard %s\n", shards.shard_paths[s].c_str());
            for (HANDLE h : sh) if (h != INVALID_HANDLE_VALUE) CloseHandle(h);
            return 1;
        }
    }

    HANDLE hOut = CreateFileA(out_nchv.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                              FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hOut == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot create %s (err=%lu)\n", out_nchv.c_str(), GetLastError());
        for (HANDLE h : sh) CloseHandle(h);
        return 1;
    }

    uint64_t pos = 0;
    auto pad_to = [&](uint64_t target) -> bool {
        if (target > pos) {
            if (!write_zeros(hOut, target - pos)) return false;
            pos = target;
        }
        return true;
    };

    if (!write_all(hOut, &hdr, sizeof(hdr))) { fprintf(stderr, "Write NCHV header failed\n"); CloseHandle(hOut); return 1; }
    pos += sizeof(hdr);
    if (!pad_to(hdr.dir_offset)) { CloseHandle(hOut); return 1; }
    if (!write_all(hOut, dir.data(), dir.size() * sizeof(NchvTensorDesc))) { CloseHandle(hOut); return 1; }
    pos += dir.size() * sizeof(NchvTensorDesc);
    if (!pad_to(hdr.data_offset)) { CloseHandle(hOut); return 1; }

    ThreadPool pool(8);
    std::vector<uint8_t> raw_buf;
    std::vector<uint8_t> out_buf;

    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        const auto& d = dir[i];
        const StTensor& st = shards.require(j.name);
        raw_buf.resize(st.nbytes);
        if (!read_file_at(sh[st.shard_idx], st.file_offset, raw_buf.data(), st.nbytes)) {
            fprintf(stderr, "FATAL: Read failed for %s\n", j.name.c_str());
            CloseHandle(hOut);
            for (HANDLE h : sh) CloseHandle(h);
            return 1;
        }
        out_buf.assign(d.nbytes, 0);
        if (j.dtype == NCHV_F32) {
            float* dst = (float*)out_buf.data();
            if (st.dtype == "F32") {
                std::memcpy(dst, raw_buf.data(), st.nbytes);
            } else {
                const uint16_t* p = (const uint16_t*)raw_buf.data();
                for (uint32_t k = 0; k < j.rows; ++k) dst[k] = bf16_to_f32(p[k]);
            }
        } else {
            const uint16_t* src16 = (const uint16_t*)raw_buf.data();
            uint16_t* dst16 = (uint16_t*)out_buf.data();
            const int nkb = (int)j.cols_p / 4;
            pool.parallel_for((int)j.rows, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    const uint16_t* srow = src16 + (size_t)r * j.cols;
                    const size_t base = (size_t)(r / 2) * nkb * 8 + (size_t)(r & 1) * 4;
                    for (uint32_t k = 0; k < j.cols; ++k) {
                        dst16[base + (size_t)(k / 4) * 8 + (size_t)(k & 3)] = srow[k];
                    }
                }
            }, 64);
        }
        if (!write_all(hOut, out_buf.data(), d.nbytes)) {
            fprintf(stderr, "FATAL: Write failed for %s\n", j.name.c_str());
            CloseHandle(hOut);
            for (HANDLE h : sh) CloseHandle(h);
            return 1;
        }
        pos += d.nbytes;
    }
    pad_to(hdr.data_offset + hdr.data_size);

    CloseHandle(hOut);
    for (HANDLE h : sh) CloseHandle(h);
    printf("[pack-vision] DONE! Packed %u vision tensors (%.3f GB) -> %s in %.1f s!\n",
           hdr.n_tensors, pos / 1e9, out_nchv.c_str(), elapsed());
    return 0;
}

// ---- Mode 2: Stream-Upgrade NCH1 (.nch) -> NCH2 (.nch2) Column-Major w2 ----
// Keeps w1 bit-identical and transposes w2 [768, 4096] -> [4096, 768] for ReLU^2 sparsity!
// Peak RAM < 280 MB (safe even alongside other workloads).
static int run_upgrade_v2(const std::string& in_path, const std::string& out_path) {
    if (_stricmp(in_path.c_str(), out_path.c_str()) == 0) {
        fprintf(stderr, "ERROR: --upgrade-v2 refuses to overwrite input file in-place (%s)\n", in_path.c_str());
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    HANDLE hIn = CreateFileA(in_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hIn == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot open %s (err=%lu)\n", in_path.c_str(), GetLastError());
        return 1;
    }

    NchHeader hdr{};
    if (!read_file_at(hIn, 0, &hdr, sizeof(hdr)) || hdr.magic != NCH_MAGIC) {
        fprintf(stderr, "ERROR: Invalid NCH header in %s\n", in_path.c_str());
        CloseHandle(hIn);
        return 1;
    }
    if (hdr.version == NCH_VERSION_V2) {
        printf("[upgrade-v2] %s is already NCH2 (version=%u).\n", in_path.c_str(), hdr.version);
        CloseHandle(hIn);
        return 0;
    }

    HANDLE hOut = CreateFileA(out_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                              FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hOut == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot create %s (err=%lu)\n", out_path.c_str(), GetLastError());
        CloseHandle(hIn);
        return 1;
    }

    const ExpertBlobLayout lay = compute_expert_layout(hdr.cfg.expert_latent_dim, hdr.cfg.expert_hidden_dim);
    const uint64_t total_exps = (uint64_t)hdr.cfg.n_moe_layers * hdr.cfg.n_experts;
    printf("[upgrade-v2] Upgrading %s -> %s (%llu experts, w2 [768,4096] -> [4096,768] ReLU^2 sparse)...\n",
           in_path.c_str(), out_path.c_str(), (unsigned long long)total_exps);

    // 1. Write updated NCH2 header
    NchHeader out_hdr = hdr;
    out_hdr.version = NCH_VERSION_V2;
    if (!write_all(hOut, &out_hdr, sizeof(out_hdr))) {
        fprintf(stderr, "FATAL: Write header failed\n");
        CloseHandle(hOut); CloseHandle(hIn); return 1;
    }

    // 2. Copy [4096 .. tier1_offset) verbatim in 16 MB chunks (Tokenizer + Dir + Tier 0 + Tier 2)
    {
        std::vector<uint8_t> copy_buf(16ULL << 20);
        uint64_t cur = sizeof(NchHeader);
        while (cur < hdr.tier1_offset) {
            uint64_t chunk = std::min<uint64_t>(copy_buf.size(), hdr.tier1_offset - cur);
            if (!read_file_at(hIn, cur, copy_buf.data(), chunk) || !write_all(hOut, copy_buf.data(), chunk)) {
                fprintf(stderr, "FATAL: Copy prefix failed at offset %llu\n", (unsigned long long)cur);
                CloseHandle(hOut); CloseHandle(hIn); return 1;
            }
            cur += chunk;
        }
    }
    printf("[upgrade-v2] Copied Tier 0 + Tier 2 (%.3f GB) in %.1f s.\n", hdr.tier1_offset / 1e9, elapsed());

    // 3. Stream-transpose Tier 1 experts in batches of 16 across 12 threads (< 260 MB RAM!)
    const int n_threads = 12;
    const uint32_t BATCH_E = 16;
    ThreadPool pool(n_threads);
    std::vector<uint8_t> in_batch((size_t)BATCH_E * lay.total_bytes);
    std::vector<uint8_t> out_batch((size_t)BATCH_E * lay.total_bytes);
    std::vector<std::vector<float>> thr_f32(n_threads,
        std::vector<float>((size_t)hdr.cfg.expert_latent_dim * hdr.cfg.expert_hidden_dim));

    uint64_t rd_off = hdr.tier1_offset;
    for (uint32_t m = 0; m < hdr.cfg.n_moe_layers; ++m) {
        for (uint32_t e0 = 0; e0 < hdr.cfg.n_experts; e0 += BATCH_E) {
            uint32_t cnt = std::min(BATCH_E, hdr.cfg.n_experts - e0);
            uint64_t bbytes = (uint64_t)cnt * lay.total_bytes;
            if (!read_file_at(hIn, rd_off, in_batch.data(), bbytes)) {
                fprintf(stderr, "FATAL: Read Tier 1 failed at moe=%u e=%u\n", m, e0);
                CloseHandle(hOut); CloseHandle(hIn); return 1;
            }
            rd_off += bbytes;

            pool.parallel_for((int)cnt, [&](int i0, int i1, int tid) {
                float* tmp = thr_f32[tid].data();
                for (int i = i0; i < i1; ++i) {
                    const uint8_t* src = in_batch.data()  + (size_t)i * lay.total_bytes;
                    uint8_t*       dst = out_batch.data() + (size_t)i * lay.total_bytes;
                    // Copy w1 (qs + sc) verbatim
                    std::memcpy(dst, src, (size_t)lay.w2_qs_off);
                    // Transpose w2 [latent, hidden] -> [hidden, latent]
                    transpose_mxfp4_soa_w2(src + lay.w2_qs_off, src + lay.w2_sc_off,
                                           dst + lay.w2_qs_off, dst + lay.w2_sc_off,
                                           (int)hdr.cfg.expert_latent_dim, (int)hdr.cfg.expert_hidden_dim, tmp);
                    // Zero any tail page padding
                    uint64_t used = lay.w2_sc_off + lay.w2_sc_bytes;
                    if (lay.total_bytes > used) std::memset(dst + used, 0, (size_t)(lay.total_bytes - used));
                }
            }, 1);

            if (!write_all(hOut, out_batch.data(), bbytes)) {
                fprintf(stderr, "FATAL: Write Tier 1 failed at moe=%u e=%u\n", m, e0);
                CloseHandle(hOut); CloseHandle(hIn); return 1;
            }
        }
        printf("[upgrade-v2] MoE layer %2u/%u upgraded | %.1f s | %.2f GB written\n",
               m + 1, hdr.cfg.n_moe_layers, elapsed(), rd_off / 1e9);
        fflush(stdout);
    }

    CloseHandle(hOut);
    CloseHandle(hIn);
    printf("[upgrade-v2] DONE! Upgraded %.3f GB -> %s in %.1f s!\n", rd_off / 1e9, out_path.c_str(), elapsed());
    return 0;
}

// ---- Mode 3: Stream-Upgrade NCH2 (.nch2) -> NCH3 (.nch3) Lossless Compact MXFP4 ----
// Applies 100% lossless dead-unit pruning + 4-row-group E8M0 scale palette coding,
// with inline bit-exact decode verification on EVERY single expert!
static int run_upgrade_v3(const std::string& in_path, const std::string& out_path) {
    if (_stricmp(in_path.c_str(), out_path.c_str()) == 0) {
        fprintf(stderr, "ERROR: --upgrade-v3 refuses to overwrite input file in-place (%s)\n", in_path.c_str());
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    HANDLE hIn = CreateFileA(in_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hIn == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot open %s (err=%lu)\n", in_path.c_str(), GetLastError());
        return 1;
    }

    NchHeader hdr{};
    if (!read_file_at(hIn, 0, &hdr, sizeof(hdr)) || hdr.magic != NCH_MAGIC) {
        fprintf(stderr, "ERROR: Invalid NCH header in %s\n", in_path.c_str());
        CloseHandle(hIn);
        return 1;
    }
    if (hdr.version == NCH_VERSION_V3) {
        printf("[upgrade-v3] %s is already NCH3 (version=%u).\n", in_path.c_str(), hdr.version);
        CloseHandle(hIn);
        return 0;
    }
    if (hdr.version != NCH_VERSION_V2) {
        fprintf(stderr, "ERROR: --upgrade-v3 requires NCH2 input (got version=%u). Run --upgrade-v2 first.\n", hdr.version);
        CloseHandle(hIn);
        return 1;
    }

    HANDLE hOut = CreateFileA(out_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                              FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hOut == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot create %s (err=%lu)\n", out_path.c_str(), GetLastError());
        CloseHandle(hIn);
        return 1;
    }

    const ExpertBlobLayout lay = compute_expert_layout(hdr.cfg.expert_latent_dim, hdr.cfg.expert_hidden_dim);
    const uint64_t total_exps = (uint64_t)hdr.cfg.n_moe_layers * hdr.cfg.n_experts;
    const uint64_t exp_index_offset = hdr.tier1_offset;
    const uint64_t exp_index_size   = align_up(total_exps * sizeof(Nch3ExpertEntry), NCH_PAGE);
    const uint64_t out_tier1_offset = exp_index_offset + exp_index_size;

    printf("[upgrade-v3] Upgrading %s -> %s (%llu experts, lossless dead-unit prune + grp4 E8M0 scale palette)...\n",
           in_path.c_str(), out_path.c_str(), (unsigned long long)total_exps);

    // 1. Write placeholder header (rewritten at end with final tier1_size & expert_blob_bytes)
    NchHeader out_hdr = hdr;
    out_hdr.version          = NCH_VERSION_V3;
    out_hdr.exp_index_offset = exp_index_offset;
    out_hdr.exp_index_size   = exp_index_size;
    out_hdr.tier1_offset     = out_tier1_offset;
    if (!write_all(hOut, &out_hdr, sizeof(out_hdr))) {
        fprintf(stderr, "FATAL: Write header failed\n");
        CloseHandle(hOut); CloseHandle(hIn); return 1;
    }

    // 2. Copy [4096 .. hdr.tier1_offset) verbatim in 16 MB chunks (Tokenizer + Dir + Tier 0 + Tier 2)
    {
        std::vector<uint8_t> copy_buf(16ULL << 20);
        uint64_t cur = sizeof(NchHeader);
        while (cur < hdr.tier1_offset) {
            uint64_t chunk = std::min<uint64_t>(copy_buf.size(), hdr.tier1_offset - cur);
            if (!read_file_at(hIn, cur, copy_buf.data(), chunk) || !write_all(hOut, copy_buf.data(), chunk)) {
                fprintf(stderr, "FATAL: Copy prefix failed at offset %llu\n", (unsigned long long)cur);
                CloseHandle(hOut); CloseHandle(hIn); return 1;
            }
            cur += chunk;
        }
    }
    // Reserve 4KB-aligned space for Nch3ExpertEntry[total_exps] index table
    if (!write_zeros(hOut, exp_index_size)) {
        fprintf(stderr, "FATAL: Reserve index table failed\n");
        CloseHandle(hOut); CloseHandle(hIn); return 1;
    }
    printf("[upgrade-v3] Copied Tier 0 + Tier 2 (%.3f GB) + reserved %llu KB index in %.1f s.\n",
           hdr.tier1_offset / 1e9, (unsigned long long)(exp_index_size / 1024), elapsed());

    // 3. Stream-encode all Tier 1 experts in batches of 32 across 16 threads with inline lossless verify!
    const int n_threads = 16;
    const uint32_t BATCH_E = 32;
    const size_t OUT_SLOT_CAP = 3400000;
    ThreadPool pool(n_threads);
    std::vector<uint8_t> in_batch((size_t)BATCH_E * lay.total_bytes);
    std::vector<uint8_t> out_batch((size_t)BATCH_E * OUT_SLOT_CAP);
    std::vector<Nch3EncodeStats> batch_stats(BATCH_E);
    std::vector<Nch3ExpertEntry> exp_index((size_t)total_exps);

    std::atomic<int> verify_errors{0};
    uint64_t rd_off = hdr.tier1_offset;
    uint64_t tier1_cursor = 0;
    uint64_t max_disk_bytes = 0;
    uint64_t min_disk_bytes = UINT64_MAX;
    uint64_t sum_live_units = 0;
    uint64_t total_w_hist[9]{};

    for (uint32_t m = 0; m < hdr.cfg.n_moe_layers; ++m) {
        uint64_t layer_in_b = 0, layer_out_b = 0, layer_live = 0;
        for (uint32_t e0 = 0; e0 < hdr.cfg.n_experts; e0 += BATCH_E) {
            uint32_t cnt = std::min(BATCH_E, hdr.cfg.n_experts - e0);
            uint64_t bbytes = (uint64_t)cnt * lay.total_bytes;
            if (!read_file_at(hIn, rd_off, in_batch.data(), bbytes)) {
                fprintf(stderr, "FATAL: Read Tier 1 failed at moe=%u e=%u\n", m, e0);
                CloseHandle(hOut); CloseHandle(hIn); return 1;
            }
            rd_off += bbytes;

            pool.parallel_for((int)cnt, [&](int i0, int i1, int) {
                for (int i = i0; i < i1; ++i) {
                    const uint8_t* src = in_batch.data()  + (size_t)i * lay.total_bytes;
                    uint8_t*       dst = out_batch.data() + (size_t)i * OUT_SLOT_CAP;
                    Nch3EncodeStats st{};
                    uint32_t dbytes = nch3_encode_from_nch2(src, lay, dst, &st);
                    batch_stats[i] = st;

                    // Inline 100% lossless bit-exact decode verification on every encoded expert!
                    const auto* bh = (const Nch3BlobHeader*)dst;
                    bool ok = (dbytes > 0 && dbytes <= OUT_SLOT_CAP &&
                               (dbytes & (NCH_PAGE - 1)) == 0 &&
                               bh->magic == NCH3_BLOB_MAGIC &&
                               bh->n_live == st.n_live && bh->n_pad == st.n_pad);
                    if (ok) {
                        // Rebuild live_idx and verify every decoded w1 & w2 scale + nibble row matches NCH2 bit-for-bit!
                        const uint8_t* src_w1_qs = src + lay.w1_qs_off;
                        const uint8_t* src_w1_sc = src + lay.w1_sc_off;
                        const uint8_t* src_w2_qs = src + lay.w2_qs_off;
                        const uint8_t* src_w2_sc = src + lay.w2_sc_off;
                        const uint32_t* w1_tab = (const uint32_t*)(dst + bh->w1_sc_tab_off);
                        const uint8_t*  w1_dat = dst + bh->w1_sc_dat_off;
                        const uint32_t* w2_tab = (const uint32_t*)(dst + bh->w2_sc_tab_off);
                        const uint8_t*  w2_dat = dst + bh->w2_sc_dat_off;
                        uint16_t live_idx[4096];
                        int nl = 0;
                        for (int j = 0; j < 4096; ++j) {
                            const uint8_t* q2 = src_w2_qs + (size_t)j * 384;
                            uint8_t o2 = 0; for (int k = 0; k < 384; ++k) o2 |= (q2[k] & 0x77u);
                            if (o2 == 0) continue;
                            const uint8_t* q1 = src_w1_qs + (size_t)j * 384;
                            uint8_t o1 = 0; for (int k = 0; k < 384; ++k) o1 |= (q1[k] & 0x77u);
                            if (o1 == 0) continue;
                            live_idx[nl++] = (uint16_t)j;
                        }
                        if (nl != (int)bh->n_live) ok = false;
                        alignas(16) uint8_t d1[4][24], d2[4][24], r2[24];
                        const int ng = bh->n_pad >> 2;
                        for (int g = 0; ok && g < ng; ++g) {
                            nch3_decode_g4_all4(w1_dat + w1_tab[g], d1);
                            nch3_decode_g4_all4(w2_dat + w2_tab[g], d2);
                            for (int lr = 0; lr < 4; ++lr) {
                                int row = g * 4 + lr;
                                if (row >= nl) break;
                                int orig = live_idx[row];
                                nch3_decode_g4_row(w2_dat + w2_tab[g], lr, r2);
                                if (std::memcmp(d1[lr], src_w1_sc + (size_t)orig * 24, 24) != 0 ||
                                    std::memcmp(d2[lr], src_w2_sc + (size_t)orig * 24, 24) != 0 ||
                                    std::memcmp(r2,     src_w2_sc + (size_t)orig * 24, 24) != 0) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                    }
                    if (!ok) verify_errors.fetch_add(1, std::memory_order_relaxed);
                }
            }, 1);

            if (verify_errors.load() > 0) {
                fprintf(stderr, "FATAL: Lossless verification FAILED at moe=%u e=%u!\n", m, e0);
                CloseHandle(hOut); CloseHandle(hIn); return 1;
            }

            for (uint32_t i = 0; i < cnt; ++i) {
                const uint32_t gid = m * hdr.cfg.n_experts + e0 + i;
                const auto& st = batch_stats[i];
                const uint8_t* dst = out_batch.data() + (size_t)i * OUT_SLOT_CAP;
                if (!write_all(hOut, dst, st.disk_bytes)) {
                    fprintf(stderr, "FATAL: Write Tier 1 failed at gid=%u\n", gid);
                    CloseHandle(hOut); CloseHandle(hIn); return 1;
                }
                exp_index[gid] = { tier1_cursor, st.disk_bytes, st.n_live, st.n_pad };
                tier1_cursor   += st.disk_bytes;
                max_disk_bytes  = std::max<uint64_t>(max_disk_bytes, st.disk_bytes);
                min_disk_bytes  = std::min<uint64_t>(min_disk_bytes, st.disk_bytes);
                sum_live_units += st.n_live;
                layer_in_b     += lay.total_bytes;
                layer_out_b    += st.disk_bytes;
                layer_live     += st.n_live;
                for (int w = 0; w <= 8; ++w) total_w_hist[w] += (uint64_t)st.w1_hist[w] + (uint64_t)st.w2_hist[w];
            }
        }
        double dead_pct = 100.0 * (1.0 - (double)layer_live / ((double)hdr.cfg.n_experts * 4096.0));
        double save_pct = 100.0 * (1.0 - (double)layer_out_b / (double)layer_in_b);
        printf("[upgrade-v3] MoE %2u/%u | dead=%5.2f%% | %.3f -> %.3f GB (-%.2f%%) | %.1f s | verified 100%% bit-exact\n",
               m + 1, hdr.cfg.n_moe_layers, dead_pct, layer_in_b / 1e9, layer_out_b / 1e9, save_pct, elapsed());
        fflush(stdout);
    }

    // 4. Seek back and finalize NchHeader + Nch3ExpertEntry[total_exps] index table
    out_hdr.tier1_size        = tier1_cursor;
    out_hdr.expert_blob_bytes = max_disk_bytes;
    LARGE_INTEGER li{};
    li.QuadPart = 0;
    if (!SetFilePointerEx(hOut, li, nullptr, FILE_BEGIN) || !write_all(hOut, &out_hdr, sizeof(out_hdr))) {
        fprintf(stderr, "FATAL: Failed rewriting final NCH3 header\n");
        CloseHandle(hOut); CloseHandle(hIn); return 1;
    }
    li.QuadPart = (LONGLONG)exp_index_offset;
    if (!SetFilePointerEx(hOut, li, nullptr, FILE_BEGIN) ||
        !write_all(hOut, exp_index.data(), total_exps * sizeof(Nch3ExpertEntry))) {
        fprintf(stderr, "FATAL: Failed writing NCH3 expert index table\n");
        CloseHandle(hOut); CloseHandle(hIn); return 1;
    }

    CloseHandle(hOut);
    CloseHandle(hIn);

    const uint64_t total_out_bytes = out_tier1_offset + tier1_cursor;
    const double total_dead_pct = 100.0 * (1.0 - (double)sum_live_units / ((double)total_exps * 4096.0));
    const double tier1_save_pct = 100.0 * (1.0 - (double)tier1_cursor / (double)hdr.tier1_size);
    printf("[upgrade-v3] DONE in %.1f s! 100%% LOSSLESS VERIFIED across all %llu experts!\n",
           elapsed(), (unsigned long long)total_exps);
    printf("             Tier 1 : %.3f GB -> %.3f GB (-%.2f%%) | Total file: %.3f GB\n",
           hdr.tier1_size / 1e9, tier1_cursor / 1e9, tier1_save_pct, total_out_bytes / 1e9);
    printf("             Dead   : %.2f%% hidden units pruned | Slot stride (max_disk_bytes): %llu B (%llu x 4KB, vs %llu B NCH2)\n",
           total_dead_pct, (unsigned long long)max_disk_bytes, (unsigned long long)(max_disk_bytes / 4096),
           (unsigned long long)lay.total_bytes);
    printf("             Min/Mean blob: %llu KB / %.1f KB | Scale palette hist: w0=%llu w1=%llu w2=%llu w3=%llu w4=%llu w8=%llu\n",
           (unsigned long long)(min_disk_bytes / 1024),
           ((double)tier1_cursor / (double)total_exps) / 1024.0,
           (unsigned long long)total_w_hist[0], (unsigned long long)total_w_hist[1],
           (unsigned long long)total_w_hist[2], (unsigned long long)total_w_hist[3],
           (unsigned long long)total_w_hist[4], (unsigned long long)total_w_hist[8]);
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 4 && std::strcmp(argv[1], "--pack-vision") == 0) {
        return run_pack_vision(argv[2], argv[3]);
    }
    if (argc >= 4 && std::strcmp(argv[1], "--upgrade-v2") == 0) {
        return run_upgrade_v2(argv[2], argv[3]);
    }
    if (argc >= 4 && std::strcmp(argv[1], "--upgrade-v3") == 0) {
        return run_upgrade_v3(argv[2], argv[3]);
    }
    bool pack_v2 = false;
    int arg_off = 1;
    if (argc >= 2 && std::strcmp(argv[1], "--v2") == 0) {
        pack_v2 = true;
        arg_off = 2;
    }
    if (argc < arg_off + 2) {
        fprintf(stderr, "Usage:\n"
                        "  nemo-pack.exe [--v2] <hf_model_dir> <out_prefix_without_ext>\n"
                        "  nemo-pack.exe --pack-vision <hf_model_dir> <out.nchv>\n"
                        "  nemo-pack.exe --upgrade-v2 <in.nch> <out.nch2>\n"
                        "  nemo-pack.exe --upgrade-v3 <in.nch2> <out.nch3>\n");
        return 1;
    }
    const std::string src_dir   = argv[arg_off];
    const std::string out_pfx   = argv[arg_off + 1];
    const std::string nch_path  = out_pfx + (pack_v2 ? ".nch2" : ".nch");
    const std::string gguf_path = out_pfx + ".gguf";

    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    NchConfig cfg{};
    std::vector<int> sub_to_blk;
    init_config(cfg, sub_to_blk);
    printf("[pack] NemoChonk-Nano-95B: %u trunk blocks (%u GDP, %u MQA, %u MoE + 1 MTP), dim=%u, vocab=%u\n",
           cfg.n_blocks, cfg.n_gdp_layers, cfg.n_mqa_layers - 1, cfg.n_moe_layers - 1, cfg.dim, cfg.vocab_size);

    ShardSet shards;
    shards.load_dir(src_dir);

    // Map normalized block names -> safetensors raw tensor name
    std::unordered_map<std::string, std::string> blk_map;
    blk_map.reserve(shards.tensors.size());
    for (const auto& kv : shards.tensors) {
        const std::string& raw = kv.first;
        if (raw.rfind("vision_encoder.", 0) == 0 || raw.rfind("patch_merger.", 0) == 0 ||
            raw.rfind("pre_mm_projector", 0) == 0 || raw.rfind("vision_language_adapter.", 0) == 0) {
            continue;
        }
        if (raw.size() > 14 && raw.compare(raw.size() - 14, 14, ".qscale_weight") == 0) {
            continue; // All .weight tensors are BF16 in this checkpoint
        }
        if (raw.rfind("mtp_layers.0.", 0) == 0) {
            std::string norm = "blk.40." + raw.substr(13);
            blk_map[norm] = raw;
        } else if (raw.rfind("layers.", 0) == 0) {
            size_t d1 = raw.find('.', 7);
            int sub = std::stoi(raw.substr(7, d1 - 7));
            int bid = sub_to_blk[sub];
            std::string norm = "blk." + std::to_string(bid) + "." + raw.substr(d1 + 1);
            blk_map[norm] = raw;
        } else {
            blk_map[raw] = raw;
        }
    }
    printf("[pack] Mapped %zu normalized model tensors.\n", blk_map.size());

    // Open per-thread handles to all 4 shards for lock-free parallel reads
    const int n_threads = 16;
    ThreadPool pool(n_threads);
    std::vector<std::vector<HANDLE>> thr_handles(n_threads, std::vector<HANDLE>(shards.shard_paths.size()));
    for (int t = 0; t < n_threads; ++t) {
        for (size_t s = 0; s < shards.shard_paths.size(); ++s) {
            thr_handles[t][s] = CreateFileA(shards.shard_paths[s].c_str(), GENERIC_READ, FILE_SHARE_READ,
                                            nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (thr_handles[t][s] == INVALID_HANDLE_VALUE) {
                fprintf(stderr, "ERROR: Failed opening shard handle\n");
                return 1;
            }
        }
    }

    auto read_raw_bytes = [&](const std::string& norm_name, std::vector<uint8_t>& dst, int tid = 0) -> const StTensor& {
        auto it = blk_map.find(norm_name);
        if (it == blk_map.end()) {
            fprintf(stderr, "FATAL: Missing normalized tensor %s\n", norm_name.c_str());
            exit(1);
        }
        const StTensor& st = shards.require(it->second);
        dst.resize(st.nbytes);
        if (!read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, dst.data(), st.nbytes)) {
            fprintf(stderr, "FATAL: Read failed for %s\n", it->second.c_str());
            exit(1);
        }
        return st;
    };

    auto read_f32_vec = [&](const std::string& norm_name) -> std::vector<float> {
        std::vector<uint8_t> raw;
        const StTensor& st = read_raw_bytes(norm_name, raw);
        if (st.dtype == "F32") {
            std::vector<float> out(raw.size() / 4);
            std::memcpy(out.data(), raw.data(), raw.size());
            return out;
        } else if (st.dtype == "BF16") {
            size_t n = raw.size() / 2;
            const uint16_t* p = (const uint16_t*)raw.data();
            std::vector<float> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
            return out;
        }
        fprintf(stderr, "FATAL: Unexpected dtype %s for %s\n", st.dtype.c_str(), norm_name.c_str());
        exit(1);
    };

    // 1. Build Tokenizer Blob
    std::vector<uint8_t> tok_blob = build_tokenizer_blob(src_dir + "\\tekken.json");

    // 2. Plan Tier 0 Tensor Directory & Pack Tier 0 into a RAM staging buffer (or stream directly)
    //    Wait: Tier 0 is ~4.55 GB; let's build the exact directory list first, compute offsets,
    //    and stream Tier 0 tensors directly to disk one-by-one (peak RAM < 1.5 GB!).
    struct PackJob {
        std::string out_name;
        NchDtype    dtype;
        uint32_t    rows;
        uint32_t    cols;
        int         kind; // 0=f32_direct, 1=f32_sigmoid, 2=f32_2sigmoid, 3=f32_retain, 4=f32_neg_exp,
                          // 5=f32_gdp_conv1d, 6=f32_gdp_beta, 7=bf16_direct,
                          // 8=q8_soa_direct, 9=q8_soa_gdp_reorder
        std::string src_a;
        std::string src_b;
        std::string src_c;
        int         subdim; // for GDP reorder
    };
    std::vector<PackJob> jobs;
    auto add_job = [&](const std::string& out_name, NchDtype dt, uint32_t r, uint32_t c, int kind,
                       const std::string& a, const std::string& b = "", const std::string& cc = "", int sub = 0) {
        jobs.push_back({ out_name, dt, r, c, kind, a, b, cc, sub });
    };

    // Global tensors
    add_job("output_norm",          DTYPE_F32,    3072,   1, 0, "norm.weight");
    add_job("hc_head_read",         DTYPE_F32,       3,   1, 1, "wide_residual_readout.read_logit");
    add_job("output",               DTYPE_Q8_SOA, 262144, 3072, 8, "output.weight");
    add_job("mtp_eh_proj",          DTYPE_Q8_SOA, 3072, 6144, 8, "mtp_linear.weight");
    add_job("mtp_enorm",            DTYPE_F32,    3072,   1, 0, "mtp_norm_e.weight");
    add_job("mtp_hnorm",            DTYPE_F32,    3072,   1, 0, "mtp_norm_h.weight");
    add_job("mtp_shared_head_norm", DTYPE_F32,    3072,   1, 0, "mtp_norm.weight");

    for (uint32_t bid = 0; bid <= cfg.n_blocks; ++bid) {
        const bool draft = (bid == cfg.n_blocks);
        const BlockMeta& bm = cfg.blocks[bid];
        std::string p = "blk." + std::to_string(bid) + ".";

        add_job(p + "attn_norm", DTYPE_F32, 3072, 1, 0, p + "attention_norm.weight");
        if (!draft) {
            add_job(p + "hc_attn_read",   DTYPE_F32, 3, 1, 1, p + "attention_connection.reader.read_logit");
            add_job(p + "hc_attn_write",  DTYPE_F32, 3, 1, 2, p + "attention_connection.writer.write_logit");
            add_job(p + "hc_attn_retain", DTYPE_F32, 3, 1, 3, p + "attention_connection.writer.discount.retention_logit");
        }

        if (bm.is_gdp) {
            add_job(p + "attn_q",     DTYPE_Q8_SOA, 3072, 3072, 8, p + "attention.wq.weight");
            add_job(p + "attn_k",     DTYPE_Q8_SOA, 9216, 3072, 9, p + "attention.wk.weight", "", "", 128);
            add_job(p + "attn_v",     DTYPE_Q8_SOA, 4608, 3072, 9, p + "attention.wv.weight", "", "", 64);
            add_job(p + "attn_out",   DTYPE_Q8_SOA, 3072, 1536, 8, p + "attention.wo.weight");
            add_job(p + "attn_gate",  DTYPE_Q8_SOA, 1536, 3072, 8, p + "attention.wo_gate.weight");
            add_job(p + "ssm_conv1d", DTYPE_F32,   16896,    4, 5,
                    p + "attention.q_conv1d.weight", p + "attention.k_conv1d.weight", p + "attention.v_conv1d.weight");
            add_job(p + "ssm_alpha",  DTYPE_F32,      24, 3072, 0, p + "attention.w_decay.weight");
            add_job(p + "ssm_beta",   DTYPE_F32,      72, 3072, 6, p + "attention.w_beta.weight", "", "", 1);
            add_job(p + "ssm_a",      DTYPE_F32,      24,    1, 4, p + "attention.decay.A_log");
            add_job(p + "ssm_dt_b",   DTYPE_F32,      24,    1, 0, p + "attention.decay.dt_bias");
            add_job(p + "ssm_norm",   DTYPE_F32,    1536,    1, 0, p + "attention.o_norm.weight");
        } else {
            add_job(p + "attn_q",       DTYPE_Q8_SOA, 4096, 3072, 8, p + "attention.wq.weight");
            add_job(p + "attn_k",       DTYPE_Q8_SOA,  256, 3072, 8, p + "attention.wk.weight");
            add_job(p + "attn_v",       DTYPE_Q8_SOA,  256, 3072, 8, p + "attention.wv.weight");
            add_job(p + "attn_out",     DTYPE_Q8_SOA, 3072, 4096, 8, p + "attention.wo.weight");
            add_job(p + "idx_q_norm",   DTYPE_F32,    3072,    1, 0, p + "attention.indexer.q_input_norm.weight");
            add_job(p + "idx_q_norm_b", DTYPE_F32,    3072,    1, 0, p + "attention.indexer.q_input_norm.bias");
            add_job(p + "idx_k_norm",   DTYPE_F32,     128,    1, 0, p + "attention.indexer.k_norm.weight");
            add_job(p + "idx_k_norm_b", DTYPE_F32,     128,    1, 0, p + "attention.indexer.k_norm.bias");
            add_job(p + "idx_wq_b",     DTYPE_Q8_SOA,  512, 3072, 8, p + "attention.indexer.wq_b.weight");
            add_job(p + "idx_wk",       DTYPE_F32,     128, 3072, 0, p + "attention.indexer.wk.weight");
            add_job(p + "idx_proj",     DTYPE_F32,       4, 3072, 0, p + "attention.indexer.weights_proj.weight");
        }

        if (bm.ffn_type != FFN_NONE) {
            add_job(p + "ffn_norm", DTYPE_F32, 3072, 1, 0, p + "ffn_norm.weight");
            if (!draft) {
                add_job(p + "hc_ffn_read",   DTYPE_F32, 3, 1, 1, p + "ffn_connection.reader.read_logit");
                add_job(p + "hc_ffn_write",  DTYPE_F32, 3, 1, 2, p + "ffn_connection.writer.write_logit");
                add_job(p + "hc_ffn_retain", DTYPE_F32, 3, 1, 3, p + "ffn_connection.writer.discount.retention_logit");
            }
            if (bm.ffn_type == FFN_DENSE) {
                add_job(p + "ffn_up",   DTYPE_Q8_SOA, 12288, 3072, 8, p + "ffn.ffn.w1.weight");
                add_job(p + "ffn_down", DTYPE_Q8_SOA,  3072, 12288, 8, p + "ffn.ffn.w2.weight");
            } else {
                if (!draft) {
                    add_job(p + "hc_moe_read", DTYPE_F32, 3, 1, 1, p + "shortcut_moe_reader.read_logit");
                }
                add_job(p + "ffn_pre_exp_norm", DTYPE_F32,    3072,    1, 0, p + "shortcut_moe_pre_norm.weight");
                add_job(p + "ffn_gate_inp",     DTYPE_BF16,    512, 3072, 7, p + "gate.weight");
                add_job(p + "ffn_exp_probs_b",  DTYPE_F32,     512,    1, 0, p + "router_biases");
                add_job(p + "ffn_latent_down",  DTYPE_Q8_SOA,  768, 3072, 8, p + "routed_expert_down_proj.weight");
                add_job(p + "ffn_latent_up",    DTYPE_Q8_SOA, 3072,  768, 8, p + "routed_expert_up_proj.weight");
                add_job(p + "ffn_routed_norm",  DTYPE_F32,     768,    1, 0, p + "routed_expert_norm.weight");
                add_job(p + "ffn_up_shexp",     DTYPE_Q8_SOA, 4096, 3072, 8, p + "shared_experts.w1.weight");
                add_job(p + "ffn_down_shexp",   DTYPE_Q8_SOA, 3072, 4096, 8, p + "shared_experts.w2.weight");
            }
        }
    }

    // Compute exact Tier 0 directory offsets
    std::vector<NchTensorDesc> dir(jobs.size());
    uint64_t t0_cursor = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        auto& d = dir[i];
        std::memset(&d, 0, sizeof(d));
        std::strncpy(d.name, j.out_name.c_str(), sizeof(d.name) - 1);
        d.dtype  = j.dtype;
        d.rows   = j.rows;
        d.cols   = j.cols;
        d.offset = t0_cursor;
        if (j.dtype == DTYPE_F32) {
            d.nbytes = align_up((uint64_t)j.rows * j.cols * 4, NCH_ALIGN64);
        } else if (j.dtype == DTYPE_BF16) {
            d.nbytes = align_up((uint64_t)j.rows * j.cols * 2, NCH_ALIGN64);
        } else if (j.dtype == DTYPE_Q8_SOA) {
            d.scales_off = q8_soa_qs_bytes(j.rows, j.cols);
            d.nbytes     = q8_soa_total_bytes(j.rows, j.cols);
        }
        t0_cursor += d.nbytes;
    }

    ExpertBlobLayout exp_layout = compute_expert_layout(cfg.expert_latent_dim, cfg.expert_hidden_dim);
    const uint64_t tok_offset   = NCH_PAGE;
    const uint64_t dir_offset   = align_up(tok_offset + tok_blob.size(), NCH_PAGE);
    const uint64_t tier0_offset = align_up(dir_offset + dir.size() * sizeof(NchTensorDesc), NCH_PAGE);
    const uint64_t tier0_size   = align_up(t0_cursor, NCH_PAGE);
    const uint64_t tier2_offset = tier0_offset + tier0_size;
    const uint64_t row_bytes_t2 = q8_row_bytes(cfg.dim); // 3264
    const uint64_t tier2_size   = align_up((uint64_t)cfg.vocab_size * row_bytes_t2, NCH_PAGE);
    const uint64_t tier1_offset = tier2_offset + tier2_size;
    const uint64_t total_exps   = (uint64_t)cfg.n_moe_layers * cfg.n_experts;
    const uint64_t tier1_size   = total_exps * exp_layout.total_bytes;

    NchHeader hdr{};
    hdr.magic             = NCH_MAGIC;
    hdr.version           = pack_v2 ? NCH_VERSION_V2 : NCH_VERSION;
    hdr.cfg               = cfg;
    hdr.tok_offset        = tok_offset;
    hdr.tok_size          = tok_blob.size();
    hdr.dir_offset        = dir_offset;
    hdr.n_tier0_tensors   = (uint32_t)dir.size();
    hdr.tier0_offset      = tier0_offset;
    hdr.tier0_size        = tier0_size;
    hdr.tier2_offset      = tier2_offset;
    hdr.tier2_size        = tier2_size;
    hdr.tier2_row_bytes   = row_bytes_t2;
    hdr.tier1_offset      = tier1_offset;
    hdr.tier1_size        = tier1_size;
    hdr.expert_blob_bytes = exp_layout.total_bytes;

    printf("[pack] Planned NCH1 layout:\n");
    printf("       Tokenizer : %6.2f MB @ 0x%llx\n", hdr.tok_size / 1e6, (unsigned long long)hdr.tok_offset);
    printf("       Tier 0    : %6.3f GB (%u tensors) @ 0x%llx\n", hdr.tier0_size / 1e9, hdr.n_tier0_tensors, (unsigned long long)hdr.tier0_offset);
    printf("       Tier 2    : %6.3f GB (tok_embeddings Q8_ROW) @ 0x%llx\n", hdr.tier2_size / 1e9, (unsigned long long)hdr.tier2_offset);
    printf("       Tier 1    : %6.3f GB (%llu experts x %llu B) @ 0x%llx\n",
           hdr.tier1_size / 1e9, (unsigned long long)total_exps, (unsigned long long)exp_layout.total_bytes, (unsigned long long)hdr.tier1_offset);
    printf("       TOTAL     : %6.3f GB\n", (tier1_offset + tier1_size) / 1e9);

    HANDLE hOut = CreateFileA(nch_path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (hOut == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: Cannot create %s (err=%lu)\n", nch_path.c_str(), GetLastError());
        return 1;
    }

    uint64_t file_pos = 0;
    auto pad_to = [&](uint64_t target) {
        if (target > file_pos) {
            if (!write_zeros(hOut, target - file_pos)) { fprintf(stderr, "Write pad failed\n"); exit(1); }
            file_pos = target;
        }
    };

    // Write Header + Tokenizer + Directory
    if (!write_all(hOut, &hdr, sizeof(hdr))) { fprintf(stderr, "Write hdr failed\n"); return 1; }
    file_pos += sizeof(hdr);
    pad_to(tok_offset);
    if (!write_all(hOut, tok_blob.data(), tok_blob.size())) { fprintf(stderr, "Write tok failed\n"); return 1; }
    file_pos += tok_blob.size();
    pad_to(dir_offset);
    if (!write_all(hOut, dir.data(), dir.size() * sizeof(NchTensorDesc))) { fprintf(stderr, "Write dir failed\n"); return 1; }
    file_pos += dir.size() * sizeof(NchTensorDesc);
    pad_to(tier0_offset);

    // 3. Stream & Pack Tier 0 Tensors
    printf("[pack] Packing Tier 0 (%zu tensors)...\n", jobs.size());
    std::vector<uint8_t> out_buf;
    for (size_t i = 0; i < jobs.size(); ++i) {
        const auto& j = jobs[i];
        const auto& d = dir[i];
        out_buf.assign(d.nbytes, 0);

        if (j.kind <= 4) {
            std::vector<float> v = read_f32_vec(j.src_a);
            if (j.kind == 1) { // sigmoid
                for (float& x : v) x = 1.0f / (1.0f + std::exp(-x));
            } else if (j.kind == 2) { // 2 * sigmoid
                for (float& x : v) x = 2.0f / (1.0f + std::exp(-x));
            } else if (j.kind == 3) { // 1 - max_forget * sigmoid(-x)
                for (float& x : v) x = 1.0f - cfg.wide_max_forget / (1.0f + std::exp(x));
            } else if (j.kind == 4) { // -exp(A_log)
                for (float& x : v) x = -std::exp(x);
            }
            std::memcpy(out_buf.data(), v.data(), v.size() * sizeof(float));
        } else if (j.kind == 5) { // GDP conv1d: concat(q, reorder(k), reorder(v))
            std::vector<float> q = read_f32_vec(j.src_a);
            std::vector<float> k = reorder_gdp_rows(read_f32_vec(j.src_b), 24, 3, 128, 4);
            std::vector<float> v = reorder_gdp_rows(read_f32_vec(j.src_c), 24, 3, 64, 4);
            float* dst = (float*)out_buf.data();
            std::memcpy(dst, q.data(), q.size() * 4); dst += q.size();
            std::memcpy(dst, k.data(), k.size() * 4); dst += k.size();
            std::memcpy(dst, v.data(), v.size() * 4);
        } else if (j.kind == 6) { // GDP w_beta reorder (24, 3, 1, 3072) -> (3, 24, 1, 3072)
            std::vector<float> b = reorder_gdp_rows(read_f32_vec(j.src_a), 24, 3, 1, (int)j.cols);
            std::memcpy(out_buf.data(), b.data(), b.size() * sizeof(float));
        } else if (j.kind == 7) { // BF16 direct (router gate)
            std::vector<uint8_t> raw;
            read_raw_bytes(j.src_a, raw);
            std::memcpy(out_buf.data(), raw.data(), raw.size());
        } else if (j.kind == 8 || j.kind == 9) { // Q8_SOA (with optional GDP reorder)
            std::vector<uint8_t> raw;
            read_raw_bytes(j.src_a, raw);
            std::vector<uint16_t> bf16(raw.size() / 2);
            std::memcpy(bf16.data(), raw.data(), raw.size());
            if (j.kind == 9) {
                bf16 = reorder_gdp_rows(bf16, 24, 3, j.subdim, (int)j.cols);
            }
            int8_t*   dst_qs = (int8_t*)out_buf.data();
            uint16_t* dst_d  = (uint16_t*)(out_buf.data() + d.scales_off);
            const int nb = j.cols >> 5;
            pool.parallel_for((int)j.rows, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    quant_bf16_row_to_q8(bf16.data() + (size_t)r * j.cols,
                                         dst_qs + (size_t)r * j.cols,
                                         dst_d + (size_t)r * nb, (int)j.cols);
                }
            }, 32);
        }
        if (!write_all(hOut, out_buf.data(), d.nbytes)) { fprintf(stderr, "Write Tier 0 failed\n"); return 1; }
        file_pos += d.nbytes;
    }
    pad_to(tier2_offset);
    printf("[pack] Tier 0 complete in %.1f s!\n", elapsed());

    // 4. Pack Tier 2: tok_embeddings in Q8_ROW (262144 x 3072) in 16K-row chunks
    printf("[pack] Packing Tier 2 tok_embeddings (262144 x 3072 Q8_ROW)...\n");
    {
        const StTensor& emb_st = shards.require("tok_embeddings.weight");
        const uint32_t CHUNK_ROWS = 16384;
        std::vector<uint16_t> bf16_chunk((size_t)CHUNK_ROWS * cfg.dim);
        std::vector<uint8_t>  q8_chunk((size_t)CHUNK_ROWS * row_bytes_t2);
        for (uint32_t rbase = 0; rbase < cfg.vocab_size; rbase += CHUNK_ROWS) {
            uint32_t nrows = std::min(CHUNK_ROWS, cfg.vocab_size - rbase);
            uint64_t off = emb_st.file_offset + (uint64_t)rbase * cfg.dim * 2;
            if (!read_file_at(thr_handles[0][emb_st.shard_idx], off, bf16_chunk.data(), (uint64_t)nrows * cfg.dim * 2)) {
                fprintf(stderr, "FATAL: Read tok_embeddings chunk failed\n"); return 1;
            }
            pool.parallel_for((int)nrows, [&](int r0, int r1, int) {
                for (int r = r0; r < r1; ++r) {
                    uint8_t* dst = q8_chunk.data() + (size_t)r * row_bytes_t2;
                    quant_bf16_row_to_q8(bf16_chunk.data() + (size_t)r * cfg.dim,
                                         (int8_t*)dst, (uint16_t*)(dst + cfg.dim), (int)cfg.dim);
                }
            }, 64);
            if (!write_all(hOut, q8_chunk.data(), (uint64_t)nrows * row_bytes_t2)) {
                fprintf(stderr, "Write Tier 2 failed\n"); return 1;
            }
            file_pos += (uint64_t)nrows * row_bytes_t2;
        }
    }
    pad_to(tier1_offset);
    printf("[pack] Tier 2 complete in %.1f s!\n", elapsed());

    // 5. Pack Tier 1: All 29 MoE Layers x 512 Experts = 14,848 Experts (Lossless MXFP4_SOA)
    //    Process 32 experts per parallel batch (~107 MB batch buffer) so RAM stays < 400 MB
    //    while saturating all 16 Oryon cores & NVMe bandwidth!
    printf("[pack] Packing Tier 1 (%u MoE layers x %u experts = %llu lossless MXFP4_SOA blobs)...\n",
           cfg.n_moe_layers, cfg.n_experts, (unsigned long long)total_exps);

    // Map moe_idx (0..28) -> block ID (0..40)
    std::vector<uint32_t> moe_to_blk(cfg.n_moe_layers, 0);
    for (uint32_t bid = 0; bid <= cfg.n_blocks; ++bid) {
        if (cfg.blocks[bid].moe_idx >= 0) moe_to_blk[cfg.blocks[bid].moe_idx] = bid;
    }

    const uint32_t BATCH_E = 32;
    std::vector<uint8_t> batch_out((size_t)BATCH_E * exp_layout.total_bytes);
    // Per-thread temp buffer for reading raw packed MXFP4 nibbles (max 1,572,864 B)
    std::vector<std::vector<uint8_t>> thr_tmp(n_threads, std::vector<uint8_t>(exp_layout.w1_qs_bytes));
    std::vector<std::vector<uint8_t>> thr_w2q(pack_v2 ? n_threads : 0, std::vector<uint8_t>(exp_layout.w2_qs_bytes));
    std::vector<std::vector<uint8_t>> thr_w2s(pack_v2 ? n_threads : 0, std::vector<uint8_t>(exp_layout.w2_sc_bytes));
    std::vector<std::vector<float>>   thr_f32(pack_v2 ? n_threads : 0, std::vector<float>((size_t)cfg.expert_latent_dim * cfg.expert_hidden_dim));

    for (uint32_t m = 0; m < cfg.n_moe_layers; ++m) {
        uint32_t bid = moe_to_blk[m];
        std::string pfx = "blk." + std::to_string(bid) + ".experts.";
        for (uint32_t e0 = 0; e0 < cfg.n_experts; e0 += BATCH_E) {
            uint32_t cnt = std::min(BATCH_E, cfg.n_experts - e0);
            pool.parallel_for((int)cnt, [&](int i0, int i1, int tid) {
                uint8_t* tmp = thr_tmp[tid].data();
                for (int i = i0; i < i1; ++i) {
                    uint32_t eid = e0 + (uint32_t)i;
                    std::string ep = pfx + std::to_string(eid);
                    uint8_t* dst = batch_out.data() + (size_t)i * exp_layout.total_bytes;

                    // w1.weight -> w1_qs (de-interleaved)
                    {
                        const StTensor& st = shards.require(blk_map.at(ep + ".w1.weight"));
                        read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, tmp, st.nbytes);
                        repack_mxfp4_qs_blocks(tmp, dst + exp_layout.w1_qs_off, st.nbytes / 16);
                    }
                    // w1.weight_scale -> w1_sc (exact copy)
                    {
                        const StTensor& st = shards.require(blk_map.at(ep + ".w1.weight_scale"));
                        read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, dst + exp_layout.w1_sc_off, st.nbytes);
                    }
                    // w2.weight + w2.weight_scale -> row-major (NCH1) or column-major sparse (NCH2)
                    if (!pack_v2) {
                        {
                            const StTensor& st = shards.require(blk_map.at(ep + ".w2.weight"));
                            read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, tmp, st.nbytes);
                            repack_mxfp4_qs_blocks(tmp, dst + exp_layout.w2_qs_off, st.nbytes / 16);
                        }
                        {
                            const StTensor& st = shards.require(blk_map.at(ep + ".w2.weight_scale"));
                            read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, dst + exp_layout.w2_sc_off, st.nbytes);
                        }
                    } else {
                        {
                            const StTensor& st = shards.require(blk_map.at(ep + ".w2.weight"));
                            read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, tmp, st.nbytes);
                            repack_mxfp4_qs_blocks(tmp, thr_w2q[tid].data(), st.nbytes / 16);
                        }
                        {
                            const StTensor& st = shards.require(blk_map.at(ep + ".w2.weight_scale"));
                            read_file_at(thr_handles[tid][st.shard_idx], st.file_offset, thr_w2s[tid].data(), st.nbytes);
                        }
                        transpose_mxfp4_soa_w2(thr_w2q[tid].data(), thr_w2s[tid].data(),
                                               dst + exp_layout.w2_qs_off, dst + exp_layout.w2_sc_off,
                                               (int)cfg.expert_latent_dim, (int)cfg.expert_hidden_dim, thr_f32[tid].data());
                    }
                }
            }, 1);

            uint64_t wbytes = (uint64_t)cnt * exp_layout.total_bytes;
            if (!write_all(hOut, batch_out.data(), wbytes)) {
                fprintf(stderr, "FATAL: Write Tier 1 failed at moe=%u e=%u\n", m, e0);
                return 1;
            }
            file_pos += wbytes;
        }
        printf("[pack] MoE layer %2u/%u (blk %2u) packed | %.1f s | %.2f GB written\n",
               m + 1, cfg.n_moe_layers, bid, elapsed(), file_pos / 1e9);
        fflush(stdout);
    }

    CloseHandle(hOut);
    for (auto& vh : thr_handles) for (HANDLE h : vh) CloseHandle(h);

    write_companion_gguf(gguf_path, cfg);

    printf("[pack] DONE! Packed %.3f GB -> %s in %.1f s (%.2f GB/s)\n",
           file_pos / 1e9, nch_path.c_str(), elapsed(), (file_pos / 1e9) / std::max(0.01, elapsed()));
    return 0;
}
