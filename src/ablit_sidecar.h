#pragma once
// ============================================================================
// ablit_sidecar.h — Zero-Overhead Load-Time Directional Ablation Sidecar
// ============================================================================
// Applies a tiny (~1 MB) OpenUncensored-format abliteration_edit.safetensors
// (per-block orthonormal refusal basis B.<bid> [3072, R] F32 and per-direction
// strength s.<bid> [R] F32) directly IN-PLACE onto NemoChonk's Tier-0 dense
// residual-writer Q8_SOA weights during model load (BEFORE HTP0 NPU upload,
// GPU upload, or MTP column-major transpose).
//
// Runtime overhead during prefill & decode: EXACTLY 0.00% (identical Q8_SOA
// buffers, identical ARM64 I8MM / HTP0 NPU / Adreno GPU kernels, 0 MB extra RAM).
// ============================================================================

#include "kernels_arm64.h"
#include "thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace nch {

struct AblitBlock {
    int                block_id = -1;
    int                rows     = 0;   // 3072
    int                rank     = 0;   // 1..16 (3 for OpenUncensored v2)
    std::vector<float> B;              // [rows, rank] row-major
    std::vector<float> s;              // [rank]
};

struct AblitSidecar {
    std::string               path;
    uint64_t                  file_hash = 0; // FNV-1a 64-bit hash for prefix-cache isolation
    std::map<int, AblitBlock> blocks;

    bool empty() const { return blocks.empty(); }

    static uint64_t fnv1a_64(const uint8_t* data, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            h ^= (uint64_t)data[i];
            h *= 1099511628211ULL;
        }
        return h ? h : 1ULL;
    }

    // Minimal self-contained JSON scanner for safetensors header entries:
    //   "B.8": {"dtype":"F32","shape":[3072,3],"data_offsets":[0,36864]}
    struct StEntry {
        std::string        dtype;
        std::vector<int64_t> shape;
        uint64_t           off0 = 0;
        uint64_t           off1 = 0;
    };

    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }

    static bool parse_jstr(const std::string& s, size_t& i, std::string& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '\\' && i < s.size()) {
                char e = s[i++];
                if (e == 'n') out.push_back('\n');
                else if (e == 'r') out.push_back('\r');
                else if (e == 't') out.push_back('\t');
                else out.push_back(e);
            } else if (c == '"') {
                return true;
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool parse_int64(const std::string& s, size_t& i, int64_t& out) {
        skip_ws(s, i);
        bool neg = false;
        if (i < s.size() && s[i] == '-') { neg = true; ++i; }
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        int64_t v = 0;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
            v = v * 10 + (s[i++] - '0');
        }
        out = neg ? -v : v;
        return true;
    }

    static void skip_jval(const std::string& s, size_t& i) {
        skip_ws(s, i);
        if (i >= s.size()) return;
        char c = s[i];
        if (c == '"') { std::string tmp; parse_jstr(s, i, tmp); return; }
        if (c == '{' || c == '[') {
            char open = c, close = (c == '{') ? '}' : ']';
            int depth = 0;
            while (i < s.size()) {
                if (s[i] == '"') { std::string tmp; parse_jstr(s, i, tmp); continue; }
                if (s[i] == open) ++depth;
                else if (s[i] == close && --depth == 0) { ++i; return; }
                ++i;
            }
            return;
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']') ++i;
    }

    static bool parse_int_array(const std::string& s, size_t& i, std::vector<int64_t>& out) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '[') return false;
        ++i;
        out.clear();
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        while (i < s.size()) {
            int64_t v = 0;
            if (!parse_int64(s, i, v)) return false;
            out.push_back(v);
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            return false;
        }
        return false;
    }

    static bool parse_entry(const std::string& s, size_t& i, StEntry& e) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '{') return false;
        ++i;
        while (i < s.size()) {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            std::string k;
            if (!parse_jstr(s, i, k)) return false;
            skip_ws(s, i);
            if (i >= s.size() || s[i] != ':') return false;
            ++i;
            if (k == "dtype") {
                if (!parse_jstr(s, i, e.dtype)) return false;
            } else if (k == "shape") {
                if (!parse_int_array(s, i, e.shape)) return false;
            } else if (k == "data_offsets") {
                std::vector<int64_t> offs;
                if (!parse_int_array(s, i, offs) || offs.size() != 2) return false;
                e.off0 = (uint64_t)offs[0];
                e.off1 = (uint64_t)offs[1];
            } else {
                skip_jval(s, i);
            }
            skip_ws(s, i);
            if (i < s.size() && s[i] == ',') { ++i; continue; }
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            return false;
        }
        return false;
    }

    bool load(const std::string& file_path) {
        blocks.clear();
        path = file_path;
        file_hash = 0;

        std::ifstream f(file_path, std::ios::binary | std::ios::ate);
        if (!f) {
            fprintf(stderr, "[ablit] FATAL: cannot open sidecar '%s'\n", file_path.c_str());
            return false;
        }
        const std::streamsize fsize = f.tellg();
        if (fsize < 16 || fsize > 128LL * 1024 * 1024) {
            fprintf(stderr, "[ablit] FATAL: invalid sidecar size %lld bytes\n", (long long)fsize);
            return false;
        }
        std::vector<uint8_t> buf((size_t)fsize);
        f.seekg(0, std::ios::beg);
        if (!f.read((char*)buf.data(), fsize)) {
            fprintf(stderr, "[ablit] FATAL: failed reading sidecar '%s'\n", file_path.c_str());
            return false;
        }
        file_hash = fnv1a_64(buf.data(), buf.size());

        uint64_t hlen = 0;
        std::memcpy(&hlen, buf.data(), 8);
        if (hlen == 0 || 8ULL + hlen > (uint64_t)buf.size()) {
            fprintf(stderr, "[ablit] FATAL: corrupt safetensors header length %llu\n", (unsigned long long)hlen);
            return false;
        }
        std::string hdr((const char*)(buf.data() + 8), (size_t)hlen);
        const uint8_t* payload = buf.data() + 8 + hlen;
        const uint64_t payload_sz = (uint64_t)buf.size() - (8ULL + hlen);

        std::map<std::string, StEntry> entries;
        size_t i = 0;
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != '{') {
            fprintf(stderr, "[ablit] FATAL: invalid safetensors JSON header\n");
            return false;
        }
        ++i;
        while (i < hdr.size()) {
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == '}') break;
            std::string key;
            if (!parse_jstr(hdr, i, key)) { fprintf(stderr, "[ablit] FATAL: bad key in header\n"); return false; }
            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != ':') return false;
            ++i;
            if (key == "__metadata__") {
                skip_jval(hdr, i);
            } else {
                StEntry e;
                if (!parse_entry(hdr, i, e)) { fprintf(stderr, "[ablit] FATAL: bad entry '%s'\n", key.c_str()); return false; }
                entries[key] = std::move(e);
            }
            skip_ws(hdr, i);
            if (i < hdr.size() && hdr[i] == ',') { ++i; continue; }
            if (i < hdr.size() && hdr[i] == '}') break;
            return false;
        }

        auto read_f32 = [&](const StEntry& e, std::vector<float>& dst) -> bool {
            if (e.off1 < e.off0 || e.off1 > payload_sz) return false;
            const uint64_t nbytes = e.off1 - e.off0;
            if (e.dtype == "F32") {
                if (nbytes % 4 != 0) return false;
                dst.resize((size_t)(nbytes / 4));
                std::memcpy(dst.data(), payload + e.off0, (size_t)nbytes);
                return true;
            }
            if (e.dtype == "BF16") {
                if (nbytes % 2 != 0) return false;
                size_t n = (size_t)(nbytes / 2);
                dst.resize(n);
                const uint16_t* p16 = (const uint16_t*)(payload + e.off0);
                for (size_t k = 0; k < n; ++k) {
                    uint32_t u = (uint32_t)p16[k] << 16;
                    std::memcpy(&dst[k], &u, 4);
                }
                return true;
            }
            if (e.dtype == "F16") {
                if (nbytes % 2 != 0) return false;
                size_t n = (size_t)(nbytes / 2);
                dst.resize(n);
                const uint16_t* p16 = (const uint16_t*)(payload + e.off0);
                for (size_t k = 0; k < n; ++k) dst[k] = fp16_to_f32(p16[k]);
                return true;
            }
            return false;
        };

        for (const auto& kv : entries) {
            const std::string& k = kv.first;
            const StEntry& e = kv.second;
            if (k.size() > 2 && k[0] == 'B' && k[1] == '.') {
                int bid = std::atoi(k.c_str() + 2);
                if (bid < 0 || e.shape.size() != 2 || e.shape[0] <= 0 || e.shape[1] <= 0 || e.shape[1] > 32) {
                    fprintf(stderr, "[ablit] FATAL: unexpected shape for %s\n", k.c_str());
                    return false;
                }
                AblitBlock& ab = blocks[bid];
                ab.block_id = bid;
                ab.rows     = (int)e.shape[0];
                ab.rank     = (int)e.shape[1];
                if (!read_f32(e, ab.B) || (int64_t)ab.B.size() != e.shape[0] * e.shape[1]) {
                    fprintf(stderr, "[ablit] FATAL: failed reading %s\n", k.c_str());
                    return false;
                }
            }
        }
        for (auto& kv : blocks) {
            int bid = kv.first;
            AblitBlock& ab = kv.second;
            auto it = entries.find("s." + std::to_string(bid));
            if (it != entries.end()) {
                if (!read_f32(it->second, ab.s)) {
                    fprintf(stderr, "[ablit] FATAL: failed reading s.%d\n", bid);
                    return false;
                }
                if (ab.s.size() == 1 && ab.rank > 1) {
                    ab.s.assign((size_t)ab.rank, ab.s[0]);
                } else if ((int)ab.s.size() != ab.rank) {
                    fprintf(stderr, "[ablit] FATAL: s.%d size %zu != rank %d\n", bid, ab.s.size(), ab.rank);
                    return false;
                }
            } else {
                ab.s.assign((size_t)ab.rank, 1.0f);
            }
        }

        if (blocks.empty()) {
            fprintf(stderr, "[ablit] FATAL: no B.<block> tensors found in '%s'\n", file_path.c_str());
            return false;
        }
        return true;
    }

    // Apply W' = W - B * diag(s * scale_mult) * (B^T * W) IN-PLACE on a Q8_SOA matrix.
    // Returns residual ratio ||B^T W'||_F / ||B^T W||_F (for s=1.15, expected ~0.150).
    static double project_q8_soa_inplace(int8_t* qs, uint16_t* d, int rows, int cols,
                                         const AblitBlock& ab, float scale_mult = 1.0f) {
        if (!qs || !d || rows != ab.rows || (cols & 31) != 0) return -1.0;
        const int R  = ab.rank;
        const int nb = cols >> 5;

        // Pass 1: P[k][c] = sum_{r=0..rows-1} B[r, k] * W[r, c]  (double for zero drift)
        std::vector<double> P((size_t)R * cols, 0.0);
        for (int r = 0; r < rows; ++r) {
            const float* br = ab.B.data() + (size_t)r * R;
            const int8_t*   qrow = qs + (size_t)r * cols;
            const uint16_t* drow = d  + (size_t)r * nb;
            for (int b = 0; b < nb; ++b) {
                const float sc = fp16_to_f32(drow[b]);
                if (sc == 0.0f) continue;
                const int c0 = b << 5;
                for (int k = 0; k < R; ++k) {
                    const double b_sc = (double)br[k] * (double)sc;
                    double* pk = P.data() + (size_t)k * cols + c0;
                    for (int j = 0; j < 32; ++j) {
                        pk[j] += b_sc * (double)qrow[c0 + j];
                    }
                }
            }
        }

        double norm_before_sq = 0.0;
        for (double v : P) norm_before_sq += v * v;

        // Scale P[k][c] by s[k] * scale_mult and convert to float for fast Pass 2
        std::vector<float> Ps((size_t)R * cols);
        for (int k = 0; k < R; ++k) {
            const double sk = (double)ab.s[k] * (double)scale_mult;
            const double* src = P.data()  + (size_t)k * cols;
            float*        dst = Ps.data() + (size_t)k * cols;
            for (int c = 0; c < cols; ++c) dst[c] = (float)(src[c] * sk);
        }

        // Pass 2: W'[r, c] = W[r, c] - sum_k B[r, k] * Ps[k][c], re-quantize per 32-block in-place
        std::vector<double> P_after((size_t)R * cols, 0.0);
        float wbuf[32];
        for (int r = 0; r < rows; ++r) {
            const float* br = ab.B.data() + (size_t)r * R;
            int8_t*   qrow = qs + (size_t)r * cols;
            uint16_t* drow = d  + (size_t)r * nb;
            for (int b = 0; b < nb; ++b) {
                const float sc = fp16_to_f32(drow[b]);
                const int c0 = b << 5;
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    float w = sc * (float)qrow[c0 + j];
                    for (int k = 0; k < R; ++k) {
                        w -= br[k] * Ps[(size_t)k * cols + c0 + j];
                    }
                    wbuf[j] = w;
                    float aw = std::fabs(w);
                    if (aw > amax) amax = aw;
                }
                const uint16_t d16 = f32_to_fp16(amax * (1.0f / 127.0f));
                const float    dsc = fp16_to_f32(d16);
                const float    inv = (dsc > 0.0f) ? (1.0f / dsc) : 0.0f;
                drow[b] = d16;
                for (int j = 0; j < 32; ++j) {
                    int q = (int)std::lrintf(wbuf[j] * inv);
                    if (q > 127) q = 127;
                    else if (q < -127) q = -127;
                    qrow[c0 + j] = (int8_t)q;
                }
                // Measure exact post-quantization residual energy along B
                if (dsc > 0.0f) {
                    for (int k = 0; k < R; ++k) {
                        const double b_sc = (double)br[k] * (double)dsc;
                        double* pk = P_after.data() + (size_t)k * cols + c0;
                        for (int j = 0; j < 32; ++j) {
                            pk[j] += b_sc * (double)qrow[c0 + j];
                        }
                    }
                }
            }
        }

        double norm_after_sq = 0.0;
        for (double v : P_after) norm_after_sq += v * v;
        return (norm_before_sq > 1e-20) ? std::sqrt(norm_after_sq / norm_before_sq) : 0.0;
    }
};

} // namespace nch
