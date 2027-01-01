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
#include <unordered_set>
#include <algorithm>
#include <thread>
#include <atomic>
#include <mutex>
#include <condition_variable>
#include "kernels_arm64.h"
#include "rht_q4_arm64.h"

// ============================================================================
// Direct C++20 Qualcomm Hexagon HTP0 NPU Accelerator (Zero Python, Secure Boot Safe)
//
// Dynamically loads ggml-hexagon.dll + libggml-htp-v81.so / libggml-htp-v85.so
// from --npu-dir or a sibling npu\ directory beside nemo-hyper.exe.
//
// 1-Buffer Zero-Thrash Pinned VMEM Architecture for NemoChonk-Nano-95B:
//   - Packs ALL 32 GDP projections (wq, wk, wv, wo, wo_gate) + ALL 8 Sparse
//     MQA projections + ALL 4 Dense MLPs (~2.64 GB < 3.35 GB HTP0 VMEM!) into
//     ONE single ggml_backend_buffer_t (zero 64-FD descriptor thrashing!).
//   - Fused 4-way GDP QKV+Gate graphs (wq, wk, wv, wo_gate sharing X[M, 3072])
//     and Fused 3-way MQA QKV graphs -> cuts FastRPC dispatches by 4x!
//   - True 3-Way Concurrent Execution: HTP0 NPU executes dense GDP/MQA/MLP
//     projections asynchronously WHILE Oryon CPU computes the mathematically
//     independent Shortcut MoE routed MXFP4 experts AND NVMe streams misses!
// ============================================================================

namespace nch {

class HexagonNpu {
public:
    using ggml_backend_reg_t         = void*;
    using ggml_backend_dev_t         = void*;
    using ggml_backend_t             = void*;
    using ggml_backend_buffer_type_t = void*;
    using ggml_backend_buffer_t      = void*;
    using ggml_context_t             = void*;
    using ggml_tensor_t              = void*;
    using ggml_cgraph_t              = void*;
    struct ggml_init_params { size_t mem_size; void* mem_buffer; bool no_alloc; };

    bool        ready = false;
    bool        supports_q4_0 = false;
    int         npu_min_m = 4;
    uint64_t    uploaded_bytes = 0;
    uint64_t    dispatches = 0;
    std::string fallback_reason;

    ~HexagonNpu() { shutdown(); }

    void shutdown() {
        stop_async_worker();
        for (auto& kv : batch_cache_) {
            if (kv.second.abuf && fn_buf_free_) fn_buf_free_(kv.second.abuf);
            if (kv.second.gctx && fn_free_ctx_) fn_free_ctx_(kv.second.gctx);
        }
        batch_cache_.clear();
        if (dense_wbuf_ && fn_buf_free_) { fn_buf_free_(dense_wbuf_); dense_wbuf_ = nullptr; }
        if (dense_wctx_ && fn_free_ctx_) { fn_free_ctx_(dense_wctx_); dense_wctx_ = nullptr; }
        dense_weights_.clear();
        dense_list_.clear();
        qkv_triples_.clear();
        gdp_quads_.clear();
        gdp_quad_by_q_.clear();
        qkv_triple_by_q_.clear();
        gdp_vgs_.clear();
        split_v_keys_.clear();
        fused_members_.clear();
        pending_dense_.clear();
        if (be_ && fn_be_free_) { fn_be_free_(be_); be_ = nullptr; }
        ready = false;
        uploaded_bytes = 0;
    }

    bool init(const std::string& npu_dir_override = "", int min_m = 4) {
        npu_min_m = min_m;
        std::vector<std::string> dirs;
        if (!npu_dir_override.empty()) dirs.push_back(npu_dir_override);
        char exe_buf[MAX_PATH] = {};
        if (GetModuleFileNameA(nullptr, exe_buf, MAX_PATH) > 0) {
            std::string exe_dir(exe_buf);
            size_t s1 = exe_dir.find_last_of("\\/");
            if (s1 != std::string::npos) {
                std::string parent = exe_dir.substr(0, s1);
                dirs.push_back(parent + "\\npu");
                dirs.push_back(parent);
                size_t s2 = parent.find_last_of("\\/");
                if (s2 != std::string::npos) dirs.push_back(parent.substr(0, s2) + "\\npu");
            }
        }

        std::string found_dir;
        for (const auto& d : dirs) {
            if (GetFileAttributesA((d + "\\ggml-hexagon.dll").c_str()) != INVALID_FILE_ATTRIBUTES) {
                found_dir = d;
                break;
            }
        }
        if (found_dir.empty()) {
            fprintf(stderr, "[npu-htp] ggml-hexagon.dll not found\n");
            return false;
        }

        SetEnvironmentVariableA("GGML_HEXAGON_DEVICES", "1");
        SetEnvironmentVariableA("ADSP_LIBRARY_PATH", found_dir.c_str());
        _putenv_s("GGML_HEXAGON_DEVICES", "1");
        _putenv_s("ADSP_LIBRARY_PATH", found_dir.c_str());
        std::wstring wdir(found_dir.begin(), found_dir.end());
        SetEnvironmentVariableW(L"GGML_HEXAGON_DEVICES", L"1");
        SetEnvironmentVariableW(L"ADSP_LIBRARY_PATH", wdir.c_str());
        _wputenv_s(L"GGML_HEXAGON_DEVICES", L"1");
        _wputenv_s(L"ADSP_LIBRARY_PATH", wdir.c_str());
        std::string env_adsp = "ADSP_LIBRARY_PATH=" + found_dir;
        for (const char* crt_name : { "msvcrt.dll", "ucrtbase.dll" }) {
            if (HMODULE hCrt = LoadLibraryA(crt_name)) {
                auto p_putenv = (int(*)(const char*))GetProcAddress(hCrt, "_putenv");
                if (p_putenv) {
                    p_putenv("GGML_HEXAGON_DEVICES=1");
                    p_putenv(env_adsp.c_str());
                }
            }
        }
        SetDllDirectoryA(found_dir.c_str());

        hBase_ = LoadLibraryA("ggml-base.dll");
        hHex_  = LoadLibraryA("ggml-hexagon.dll");
        if (!hBase_ || !hHex_) {
            fprintf(stderr, "[npu-htp] Failed to load ggml-base/ggml-hexagon (err=%lu)\n", GetLastError());
            return false;
        }

        fn_hex_reg_   = (ggml_backend_reg_t(*)())GetProcAddress(hHex_, "ggml_backend_hexagon_reg");
        fn_reg_dcnt_  = (size_t(*)(ggml_backend_reg_t))GetProcAddress(hBase_, "ggml_backend_reg_dev_count");
        fn_reg_dget_  = (ggml_backend_dev_t(*)(ggml_backend_reg_t, size_t))GetProcAddress(hBase_, "ggml_backend_reg_dev_get");
        fn_dev_name_  = (const char*(*)(ggml_backend_dev_t))GetProcAddress(hBase_, "ggml_backend_dev_name");
        fn_dev_init_  = (ggml_backend_t(*)(ggml_backend_dev_t, const char*))GetProcAddress(hBase_, "ggml_backend_dev_init");
        fn_dev_buft_  = (ggml_backend_buffer_type_t(*)(ggml_backend_dev_t))GetProcAddress(hBase_, "ggml_backend_dev_buffer_type");
        fn_init_      = (ggml_context_t(*)(ggml_init_params))GetProcAddress(hBase_, "ggml_init");
        fn_free_ctx_  = (void(*)(ggml_context_t))GetProcAddress(hBase_, "ggml_free");
        fn_new_t2d_   = (ggml_tensor_t(*)(ggml_context_t, int, int64_t, int64_t))GetProcAddress(hBase_, "ggml_new_tensor_2d");
        fn_mul_mat_   = (ggml_tensor_t(*)(ggml_context_t, ggml_tensor_t, ggml_tensor_t))GetProcAddress(hBase_, "ggml_mul_mat");
        fn_new_graph_ = (ggml_cgraph_t(*)(ggml_context_t))GetProcAddress(hBase_, "ggml_new_graph");
        fn_b_fwd_     = (void(*)(ggml_cgraph_t, ggml_tensor_t))GetProcAddress(hBase_, "ggml_build_forward_expand");
        fn_alloc_buf_ = (ggml_backend_buffer_t(*)(ggml_context_t, ggml_backend_buffer_type_t))GetProcAddress(hBase_, "ggml_backend_alloc_ctx_tensors_from_buft");
        fn_buf_free_  = (void(*)(ggml_backend_buffer_t))GetProcAddress(hBase_, "ggml_backend_buffer_free");
        fn_t_set_     = (void(*)(ggml_tensor_t, const void*, size_t, size_t))GetProcAddress(hBase_, "ggml_backend_tensor_set");
        fn_t_get_     = (void(*)(const ggml_tensor_t, void*, size_t, size_t))GetProcAddress(hBase_, "ggml_backend_tensor_get");
        fn_g_comp_    = (int(*)(ggml_backend_t, ggml_cgraph_t))GetProcAddress(hBase_, "ggml_backend_graph_compute");
        fn_be_free_   = (void(*)(ggml_backend_t))GetProcAddress(hBase_, "ggml_backend_free");
        fn_be_sup_op_ = (bool(*)(ggml_backend_t, const ggml_tensor_t))GetProcAddress(hBase_, "ggml_backend_supports_op");
        fn_dev_sup_op_= (bool(*)(ggml_backend_dev_t, const ggml_tensor_t))GetProcAddress(hBase_, "ggml_backend_dev_supports_op");

        if (!fn_hex_reg_ || !fn_reg_dcnt_ || !fn_dev_init_ || !fn_g_comp_) {
            fprintf(stderr, "[npu-htp] Missing ggml-hexagon exports\n");
            return false;
        }
        ggml_backend_reg_t reg = nullptr;
        try {
            reg = fn_hex_reg_();
        } catch (const std::exception& e) {
            fallback_reason = std::string("HTP0 registry failed: ") + e.what();
            fprintf(stderr, "[npu-htp] %s -> gracefully falling back to Adreno GPU + Oryon CPU!\n", fallback_reason.c_str());
            return false;
        } catch (...) {
            fallback_reason = "HTP0 registry threw exception";
            fprintf(stderr, "[npu-htp] %s -> gracefully falling back to Adreno GPU + Oryon CPU!\n", fallback_reason.c_str());
            return false;
        }
        if (!reg || fn_reg_dcnt_(reg) == 0) {
            fprintf(stderr, "[npu-htp] No Hexagon HTP device found\n");
            return false;
        }
        dev_  = fn_reg_dget_(reg, 0);
        try {
            be_ = fn_dev_init_(dev_, nullptr);
        } catch (const std::exception& e) {
            be_ = nullptr;
            fallback_reason = std::string("HTP0 session unavailable (") + e.what() + ")";
            fprintf(stderr, "[npu-htp] %s -> gracefully falling back to Adreno GPU + Oryon CPU!\n", fallback_reason.c_str());
            return false;
        } catch (...) {
            be_ = nullptr;
            fallback_reason = "HTP0 session open failed (CDSP driver unavailable)";
            fprintf(stderr, "[npu-htp] %s -> gracefully falling back to Adreno GPU + Oryon CPU!\n", fallback_reason.c_str());
            return false;
        }
        if (!be_) {
            fallback_reason = "ggml_backend_dev_init returned null";
            fprintf(stderr, "[npu-htp] ggml_backend_dev_init failed -> gracefully falling back to Adreno GPU + Oryon CPU!\n");
            return false;
        }
        buft_ = fn_dev_buft_(dev_);

        // Probe HTP0 VTCM health BEFORE uploading weights or calling graph_compute!
        // When another process holds exclusive Hexagon HTP0 VTCM,
        // ggml_backend_dev_init() can return a zombie session with vtcm=0 MB which would otherwise
        // abort inside GGML_ASSERT(htp_kparams_solve). Checking supports_op detects vtcm=0 safely!
        auto probe_htp_type = [&](int ggml_type) -> bool {
            if (!fn_be_sup_op_ && !fn_dev_sup_op_) return (ggml_type == 8);
            ggml_context_t pctx = fn_init_({ 512 * 1024, nullptr, true });
            if (!pctx) return false;
            ggml_tensor_t W = fn_new_t2d_(pctx, ggml_type, 3072, 3072);
            ggml_tensor_t X = fn_new_t2d_(pctx, 0 /*GGML_TYPE_F32*/, 3072, 1);
            ggml_tensor_t Y = fn_mul_mat_(pctx, W, X);
            bool ok = true;
            if (fn_be_sup_op_)  ok = ok && fn_be_sup_op_(be_, Y);
            if (fn_dev_sup_op_) ok = ok && fn_dev_sup_op_(dev_, Y);
            fn_free_ctx_(pctx);
            return ok;
        };
        if (!probe_htp_type(8 /*GGML_TYPE_Q8_0*/)) {
            fn_be_free_(be_);
            be_ = nullptr;
            Sleep(350);
            try {
                be_ = fn_dev_init_(dev_, nullptr);
            } catch (...) {
                be_ = nullptr;
            }
            if (!be_ || !probe_htp_type(8 /*GGML_TYPE_Q8_0*/)) {
                if (be_) { fn_be_free_(be_); be_ = nullptr; }
                fallback_reason = "HTP0 VTCM held by another process";
                fprintf(stderr, "[npu-htp] HTP0 VTCM unavailable (another app holds NPU) -> gracefully falling back to Oryon CPU!\n");
                return false;
            }
            buft_ = fn_dev_buft_(dev_);
        }
        supports_q4_0 = probe_htp_type(2 /*GGML_TYPE_Q4_0*/);

        ready = true;
        fallback_reason.clear();
        printf("[npu-htp] Hexagon NPU initialized (%s, min_m=%d, q4_0=%s, dir=%s)\n",
               fn_dev_name_(dev_), npu_min_m, supports_q4_0 ? "on" : "off", found_dir.c_str());
        return true;
    }

    // Queue a dense Q8_SOA matrix [rows, cols] into the single pinned HTP0 VMEM buffer.
    // Default 3.08 GB leaves ~270 MB of HTP0 VMEM free for cached M=1..128 activation graphs.
    struct Q8Part { const int8_t* qs; const uint16_t* d; int rows; };

    bool queue_q8_soa(const int8_t* qs, const uint16_t* d, int rows, int cols,
                      uint64_t max_dense_bytes = 3080ULL * 1000 * 1000) {
        if (!ready || !qs || !d) return false;
        const int nb = cols >> 5;
        const size_t nbytes = (size_t)rows * nb * 34;
        if (pending_bytes_ + nbytes > max_dense_bytes) return false;
        PendingDense pd{};
        pd.qs = qs; pd.d = d; pd.rows = rows; pd.cols = cols;
        pd.nbytes = nbytes; pd.ggml_type = 8 /*GGML_TYPE_Q8_0*/;
        pd.n_parts = 1;
        pd.parts[0] = { qs, d, rows };
        pending_dense_.push_back(pd);
        pending_bytes_ += nbytes;
        return true;
    }

    // Vertically fuse 2..4 Q8_SOA matrices sharing the same input X into ONE single HTP0 Q8_0 tensor!
    // Eliminates 3x-4x redundant HVX X-quantizations, DSP barriers, and small-tensor tail stalls
    // (0.00 MB extra VMEM, 100% bit-exact!).
    bool queue_q8_soa_fused(const Q8Part* parts, int n_parts, int cols,
                            uint64_t max_dense_bytes = 3080ULL * 1000 * 1000) {
        if (!ready || !parts || n_parts < 2 || n_parts > 4 || !parts[0].qs) return false;
        int total_rows = 0;
        for (int p = 0; p < n_parts; ++p) {
            if (!parts[p].qs || !parts[p].d || parts[p].rows <= 0) return false;
            total_rows += parts[p].rows;
        }
        const int nb = cols >> 5;
        const size_t nbytes = (size_t)total_rows * nb * 34;
        if (pending_bytes_ + nbytes > max_dense_bytes) return false;
        PendingDense pd{};
        pd.qs = parts[0].qs; pd.d = parts[0].d;
        pd.rows = total_rows; pd.cols = cols;
        pd.nbytes = nbytes; pd.ggml_type = 8 /*GGML_TYPE_Q8_0*/;
        pd.n_parts = n_parts;
        for (int p = 0; p < n_parts; ++p) pd.parts[p] = parts[p];
        pending_dense_.push_back(pd);
        pending_bytes_ += nbytes;
        return true;
    }

    // Vertically fuse 2..4 Q8_SOA matrices into ONE single HTP0 native Q4_0 tensor (18 B / 32 weights,
    // 1.89x denser than Q8_0!) with optional Block-128 RHT rotation (rht128=true)!
    bool queue_q4_0_fused(const Q8Part* parts, int n_parts, int cols, bool rht128 = false,
                          uint64_t max_dense_bytes = 3080ULL * 1000 * 1000) {
        if (!ready || !parts || n_parts < 2 || n_parts > 4 || !parts[0].qs) return false;
        if (!supports_q4_0) return queue_q8_soa_fused(parts, n_parts, cols, max_dense_bytes);
        int total_rows = 0;
        for (int p = 0; p < n_parts; ++p) {
            if (!parts[p].qs || !parts[p].d || parts[p].rows <= 0) return false;
            total_rows += parts[p].rows;
        }
        const int nb = cols >> 5;
        const size_t nbytes = (size_t)total_rows * nb * 18;
        if (pending_bytes_ + nbytes > max_dense_bytes) return false;
        PendingDense pd{};
        pd.qs = parts[0].qs; pd.d = parts[0].d;
        pd.rows = total_rows; pd.cols = cols;
        pd.nbytes = nbytes; pd.ggml_type = 2 /*GGML_TYPE_Q4_0*/;
        pd.n_parts = n_parts;
        pd.rht128 = rht128 && ((cols & 127) == 0);
        for (int p = 0; p < n_parts; ++p) pd.parts[p] = parts[p];
        pending_dense_.push_back(pd);
        pending_bytes_ += nbytes;
        return true;
    }

    bool is_rht128(const int8_t* qs) const {
        return qs && rht128_keys_.count(qs) > 0;
    }

    // Queue a dense Q8_SOA matrix re-packed on the fly to native Hexagon Q4_0 (18 B / 32 weights = 1.89x denser!).
    // Used for the 28 Shared Experts + 4 Dense MLPs so 100% of the trunk fits in 1 single HTP0 VMEM buffer!
    bool queue_q4_0_from_q8_soa(const int8_t* qs, const uint16_t* d, int rows, int cols,
                                uint64_t max_dense_bytes = 3080ULL * 1000 * 1000) {
        if (!ready || !qs || !d) return false;
        if (!supports_q4_0) return queue_q8_soa(qs, d, rows, cols, max_dense_bytes);
        const int nb = cols >> 5;
        const size_t nbytes = (size_t)rows * nb * 18;
        if (pending_bytes_ + nbytes > max_dense_bytes) return false;
        PendingDense pd{};
        pd.qs = qs; pd.d = d; pd.rows = rows; pd.cols = cols;
        pd.nbytes = nbytes; pd.ggml_type = 2 /*GGML_TYPE_Q4_0*/;
        pd.n_parts = 1;
        pd.parts[0] = { qs, d, rows };
        pending_dense_.push_back(pd);
        pending_bytes_ += nbytes;
        return true;
    }

    static inline uint16_t f32_to_fp16_htp(float v) {
        __fp16 f = (__fp16)v; uint16_t h; std::memcpy(&h, &f, 2); return h;
    }
    static inline float fp16_to_f32_htp(uint16_t h) {
        __fp16 f; std::memcpy(&f, &h, 2); return (float)f;
    }

    int finalize_dense_weights() {
        if (!ready || pending_dense_.empty()) return 0;

        dense_wctx_ = fn_init_({ 12 * 1024 * 1024, nullptr, true });
        if (!dense_wctx_) return 0;

        dense_list_.clear();
        dense_list_.reserve(pending_dense_.size());
        for (const auto& pd : pending_dense_) {
            DenseWeight dw{};
            dw.qs_key = pd.qs;
            dw.W      = fn_new_t2d_(dense_wctx_, pd.ggml_type, pd.cols, pd.rows);
            dw.rows   = pd.rows;
            dw.cols   = pd.cols;
            dense_list_.push_back(dw);
        }

        dense_wbuf_ = fn_alloc_buf_(dense_wctx_, buft_);
        if (!dense_wbuf_) {
            fprintf(stderr, "[npu-htp] WARNING: Single %.2f GB HTP0 buffer alloc failed, retrying at 2.65 GB / 2.15 GB cap...\n",
                    pending_bytes_ / 1e9);
            uint64_t caps[2] = { 2650ULL * 1024 * 1024, 2150ULL * 1024 * 1024 };
            for (int ci = 0; ci < 2 && !dense_wbuf_; ++ci) {
                fn_free_ctx_(dense_wctx_); dense_wctx_ = nullptr; dense_list_.clear();
                size_t kept = 0; uint64_t acc = 0;
                for (const auto& pd : pending_dense_) {
                    if (acc + pd.nbytes > caps[ci]) break;
                    acc += pd.nbytes; kept++;
                }
                pending_dense_.resize(kept);
                dense_wctx_ = fn_init_({ 12 * 1024 * 1024, nullptr, true });
                for (const auto& pd : pending_dense_) {
                    dense_list_.push_back({ pd.qs, fn_new_t2d_(dense_wctx_, pd.ggml_type, pd.cols, pd.rows), pd.rows, pd.cols });
                }
                dense_wbuf_ = fn_alloc_buf_(dense_wctx_, buft_);
            }
            if (!dense_wbuf_) {
                fn_free_ctx_(dense_wctx_); dense_wctx_ = nullptr; dense_list_.clear();
                return 0;
            }
        }

        int n_q8 = 0, n_q4 = 0;
        const int n_pack_thr = std::min(16, std::max(1, (int)std::thread::hardware_concurrency() - 2));
        for (size_t i = 0; i < pending_dense_.size(); ++i) {
            const auto& pd = pending_dense_[i];
            const int nb = pd.cols >> 5;
            tmp_q8_.resize(pd.nbytes);
            uint8_t* dst = tmp_q8_.data();
            if (pd.ggml_type == 8) {
                n_q8++;
                int dst_row = 0;
                const int np = std::max(1, pd.n_parts);
                for (int p = 0; p < np; ++p) {
                    const Q8Part& pt = pd.parts[p];
                    for (int r = 0; r < pt.rows; ++r, ++dst_row) {
                        const int8_t*   rq = pt.qs + (int64_t)r * pd.cols;
                        const uint16_t* rd = pt.d  + (int64_t)r * nb;
                        uint8_t* dr = dst + (size_t)dst_row * nb * 34;
                        for (int b = 0; b < nb; ++b) {
                            std::memcpy(dr + b * 34, &rd[b], 2);
                            std::memcpy(dr + b * 34 + 2, rq + b * 32, 32);
                        }
                    }
                }
            } else {
                // Exact GGML block_q4_0 packing (supports 1..4 fused parts + optional Block-128 RHT!)
                // Parallelized across Oryon cores for <50 ms total load-time packing!
                n_q4++;
                const int np = std::max(1, pd.n_parts);
                int part_row0[5] = {};
                for (int p = 0; p < np; ++p) part_row0[p + 1] = part_row0[p] + pd.parts[p].rows;
                auto pack_rows = [&](int r_beg, int r_end) {
                    alignas(64) float row_f[4096];
                    for (int gr = r_beg; gr < r_end; ++gr) {
                        int pi = 0;
                        while (pi + 1 < np && gr >= part_row0[pi + 1]) ++pi;
                        const Q8Part& pt = pd.parts[pi];
                        const int lr = gr - part_row0[pi];
                        const int8_t*   rq = pt.qs + (int64_t)lr * pd.cols;
                        const uint16_t* rd = pt.d  + (int64_t)lr * nb;
                        uint8_t* dr = dst + (size_t)gr * nb * 18;
                        if (pd.rht128 && pd.cols <= 4096) {
                            for (int b = 0; b < nb; ++b) {
                                const float sb = fp16_to_f32_htp(rd[b]);
                                const int8_t* qb = rq + b * 32;
                                float* fp = row_f + b * 32;
                                for (int j = 0; j < 32; ++j) fp[j] = (float)qb[j] * sb;
                            }
                            for (int c = 0; c < pd.cols; c += 128) rht128_block_f32(row_f + c, row_f + c);
                            for (int b = 0; b < nb; ++b) {
                                const float* bp = row_f + b * 32;
                                float amax = 0.0f, vmax = 0.0f;
                                for (int j = 0; j < 32; ++j) {
                                    float av = bp[j] < 0 ? -bp[j] : bp[j];
                                    if (av > amax) { amax = av; vmax = bp[j]; }
                                }
                                const float d4 = vmax / -8.0f;
                                const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
                                uint16_t d4_h = f32_to_fp16_htp(d4);
                                uint8_t* blk = dr + b * 18;
                                std::memcpy(blk, &d4_h, 2);
                                for (int j = 0; j < 16; ++j) {
                                    int xi0 = (int)(bp[j]      * id4 + 8.5f);
                                    int xi1 = (int)(bp[j + 16] * id4 + 8.5f);
                                    xi0 = xi0 < 0 ? 0 : (xi0 > 15 ? 15 : xi0);
                                    xi1 = xi1 < 0 ? 0 : (xi1 > 15 ? 15 : xi1);
                                    blk[2 + j] = (uint8_t)(xi0 | (xi1 << 4));
                                }
                            }
                        } else {
                            for (int b = 0; b < nb; ++b) {
                                const float sb = fp16_to_f32_htp(rd[b]);
                                const int8_t* qb = rq + b * 32;
                                float amax = 0.0f, vmax = 0.0f;
                                for (int j = 0; j < 32; ++j) {
                                    float v = (float)qb[j] * sb;
                                    float av = v < 0 ? -v : v;
                                    if (av > amax) { amax = av; vmax = v; }
                                }
                                const float d4 = vmax / -8.0f;
                                const float id4 = (d4 != 0.0f) ? (1.0f / d4) : 0.0f;
                                uint16_t d4_h = f32_to_fp16_htp(d4);
                                uint8_t* blk = dr + b * 18;
                                std::memcpy(blk, &d4_h, 2);
                                for (int j = 0; j < 16; ++j) {
                                    float v0 = (float)qb[j]      * sb;
                                    float v1 = (float)qb[j + 16] * sb;
                                    int xi0 = (int)(v0 * id4 + 8.5f);
                                    int xi1 = (int)(v1 * id4 + 8.5f);
                                    xi0 = xi0 < 0 ? 0 : (xi0 > 15 ? 15 : xi0);
                                    xi1 = xi1 < 0 ? 0 : (xi1 > 15 ? 15 : xi1);
                                    blk[2 + j] = (uint8_t)(xi0 | (xi1 << 4));
                                }
                            }
                        }
                    }
                };
                if (n_pack_thr > 1 && pd.rows >= 1024) {
                    std::vector<std::thread> ths;
                    ths.reserve((size_t)n_pack_thr);
                    for (int t = 0; t < n_pack_thr; ++t) {
                        int rb = (int)((int64_t)pd.rows * t / n_pack_thr);
                        int re = (int)((int64_t)pd.rows * (t + 1) / n_pack_thr);
                        ths.emplace_back(pack_rows, rb, re);
                    }
                    for (auto& th : ths) th.join();
                } else {
                    pack_rows(0, pd.rows);
                }
                if (pd.rht128) rht128_keys_.insert(pd.qs);
            }
            fn_t_set_(dense_list_[i].W, tmp_q8_.data(), 0, pd.nbytes);
            dense_weights_[pd.qs] = dense_list_[i];
            uploaded_bytes += pd.nbytes;
        }

        int count = (int)dense_list_.size();
        pending_dense_.clear();
        pending_bytes_ = 0;
        tmp_q8_.clear();
        tmp_q8_.shrink_to_fit();

        // Warm up CDSP SMMU fastrpc_mmap once during load (eliminates first-token stall!)
        if (!dense_list_.empty()) {
            const DenseWeight& dw = dense_list_[0];
            ggml_context_t wctx = fn_init_({ 512 * 1024, nullptr, true });
            if (wctx) {
                ggml_tensor_t X = fn_new_t2d_(wctx, 0 /*F32*/, dw.cols, 1);
                ggml_tensor_t Y = fn_mul_mat_(wctx, dw.W, X);
                ggml_cgraph_t gf = fn_new_graph_(wctx);
                fn_b_fwd_(gf, Y);
                ggml_backend_buffer_t abuf = fn_alloc_buf_(wctx, buft_);
                if (abuf) {
                    std::vector<float> zeros((size_t)dw.cols, 0.0f);
                    fn_t_set_(X, zeros.data(), 0, zeros.size() * sizeof(float));
                    fn_g_comp_(be_, gf);
                    fn_buf_free_(abuf);
                }
                fn_free_ctx_(wctx);
            }
        }
        printf("[npu-htp] Pinned %d dense matrices (%d Q8_0 + %d Q4_0 = %.2f GB) in 1 single HTP0 VMEM buffer!\n",
               count, n_q8, n_q4, uploaded_bytes / 1e9);
        return count;
    }

    bool has_weight(const int8_t* qs) const {
        return ready && dense_weights_.find(qs) != dense_weights_.end();
    }

    // Register a vertically-fused single-tensor GDP_Quad [Q(3072); K(9216); V(4608); Gate(1536)]!
    void register_gdp_quad_fused(const int8_t* q_qs, int q_rows, int k_rows, int v_rows, int g_rows) {
        if (!has_weight(q_qs)) return;
        const auto& dw = dense_weights_[q_qs];
        if (dw.rows != q_rows + k_rows + v_rows + g_rows) return;
        gdp_quad_by_q_[q_qs] = { dw.cols, q_rows, k_rows, v_rows, g_rows, true };
        fused_quad_keys_.insert(q_qs);
    }

    // Register a vertically-fused single-tensor MQA_QKV [Q(4096); K(256); V(256)]!
    void register_qkv_triple_fused(const int8_t* q_qs, int q_rows, int k_rows, int v_rows) {
        if (!has_weight(q_qs)) return;
        const auto& dw = dense_weights_[q_qs];
        if (dw.rows != q_rows + k_rows + v_rows) return;
        qkv_triple_by_q_[q_qs] = { dw.cols, q_rows, k_rows, v_rows, true };
        fused_qkv_keys_.insert(q_qs);
    }

    bool has_fused_quad(const int8_t* q_qs) const { return fused_quad_keys_.count(q_qs) != 0; }
    bool has_fused_qkv(const int8_t* q_qs)  const { return fused_qkv_keys_.count(q_qs) != 0; }

    // Fused 4-way GDP (Q, K, V, Gate) graph sharing ONE X[M, 3072] in 1 FastRPC dispatch!
    void register_gdp_quad(const int8_t* q_qs, const int8_t* k_qs, const int8_t* v_qs, const int8_t* g_qs) {
        if (has_fused_quad(q_qs)) return;
        if (has_weight(q_qs) && has_weight(k_qs) && has_weight(v_qs) && has_weight(g_qs)) {
            gdp_quads_.push_back({ q_qs, k_qs, v_qs, g_qs });
            const auto& dq = dense_weights_[q_qs];
            const auto& dk = dense_weights_[k_qs];
            const auto& dv = dense_weights_[v_qs];
            const auto& dg = dense_weights_[g_qs];
            gdp_quad_by_q_[q_qs] = { dq.cols, dq.rows, dk.rows, dv.rows, dg.rows, false };
            fused_members_.insert(q_qs);
            fused_members_.insert(k_qs);
            fused_members_.insert(v_qs);
            fused_members_.insert(g_qs);
        }
    }

    // Fused 2-way GDP (V, Gate) graph (33.3% of GDP_Quad rows) + standalone V (25.0%)
    // for Bandwidth-Adaptive q* CPU+HTP0 Co-Execution on non-MoE GDP blocks!
    void register_gdp_split_vg(const int8_t* q_qs_key, const int8_t* v_qs, const int8_t* g_qs) {
        if (has_weight(v_qs) && has_weight(g_qs)) {
            gdp_vgs_.push_back({ q_qs_key, v_qs, g_qs });
            split_v_keys_.insert(v_qs);
        }
    }

    // Fused 3-way MQA (Q, K, V) graph sharing ONE X[M, 3072] in 1 FastRPC dispatch!
    void register_qkv_triple(const int8_t* q_qs, const int8_t* k_qs, const int8_t* v_qs) {
        if (has_fused_qkv(q_qs)) return;
        if (has_weight(q_qs) && has_weight(k_qs) && has_weight(v_qs)) {
            qkv_triples_.push_back({ q_qs, k_qs, v_qs });
            const auto& dq = dense_weights_[q_qs];
            const auto& dk = dense_weights_[k_qs];
            const auto& dv = dense_weights_[v_qs];
            qkv_triple_by_q_[q_qs] = { dq.cols, dq.rows, dk.rows, dv.rows, false };
            fused_members_.insert(q_qs);
            fused_members_.insert(k_qs);
            fused_members_.insert(v_qs);
        }
    }

    bool matmul_gdp_vg_f32(const int8_t* q_qs_key, const float* x_f32,
                           float* v_out, float* g_out, int M)
    {
        if (!ready) return false;
        int pm = next_cached_m(M);
        if (pm == 0 || pm > 16) return false;
        BatchCache* bc = get_or_build_batch_cache(pm);
        if (!bc) return false;
        auto it = bc->gdp_vg_graphs.find(q_qs_key);
        if (it == bc->gdp_vg_graphs.end()) return false;
        const GdpVgGraph& gg = it->second;
        if (pm == M) {
            fn_t_set_(gg.X, x_f32, 0, (size_t)M * gg.cols * sizeof(float));
        } else {
            pad_x_.resize((size_t)pm * gg.cols);
            std::memcpy(pad_x_.data(), x_f32, (size_t)M * gg.cols * sizeof(float));
            std::memset(pad_x_.data() + (size_t)M * gg.cols, 0, (size_t)(pm - M) * gg.cols * sizeof(float));
            fn_t_set_(gg.X, pad_x_.data(), 0, (size_t)pm * gg.cols * sizeof(float));
        }
        int st = fn_g_comp_(be_, gg.gf);
        if (st == 0) {
            fn_t_get_(gg.Yv, v_out, 0, (size_t)M * gg.v_rows * sizeof(float));
            fn_t_get_(gg.Yg, g_out, 0, (size_t)M * gg.g_rows * sizeof(float));
            dispatches++;
            return true;
        }
        return false;
    }

    // Max activation tile size cached in HTP0 VMEM.
    // With 2.88 GB dense weights pinned in 3.35 GB VMEM, BatchCache(64) (~266 MB) fits
    // comfortably alongside M=1/4/8, whereas BatchCache(128) (~532 MB) exceeds free VMEM!
    // Any M > MAX_CACHED_M is transparently tiled into <= 64-token HTP0 dispatches.
    static constexpr int MAX_CACHED_M = 64;

    static int next_cached_m(int M) {
        if (M <= 1) return 1;
        if (M == 2) return 2;
        if (M == 3) return 3;
        if (M == 4) return 4;
        if (M <= 8) return 8;
        // On HTP0 HMX, M=64 (1.28 ms) is as fast as M=16 (1.28 ms) and faster than M=32 (1.37 ms)!
        // Collapsing 9..64 -> 64 eliminates ALL BatchCache(16)/(32) thrashing on arbitrary-length prompts!
        if (M <= MAX_CACHED_M) return MAX_CACHED_M;
        return 0;
    }

    bool matmul_gdp_quad_f32(const int8_t* q_qs, const float* x_f32,
                             float* q_out, float* k_out, float* v_out, float* g_out, int M)
    {
        if (!ready || M <= 0) return false;
        auto dit = gdp_quad_by_q_.find(q_qs);
        if (dit == gdp_quad_by_q_.end()) return false;
        const GdpQuadDims& dims = dit->second;
        if (dims.is_fused) {
            const int tot = dims.q_rows + dims.k_rows + dims.v_rows + dims.g_rows;
            fused_y_.resize((size_t)M * (size_t)tot);
            if (!matmul_f32(q_qs, x_f32, fused_y_.data(), tot, dims.cols, M)) return false;
            const int oq = 0, ok = dims.q_rows, ov = ok + dims.k_rows, og = ov + dims.v_rows;
            for (int m = 0; m < M; ++m) {
                const float* ym = fused_y_.data() + (size_t)m * tot;
                std::memcpy(q_out + (size_t)m * dims.q_rows, ym + oq, (size_t)dims.q_rows * sizeof(float));
                std::memcpy(k_out + (size_t)m * dims.k_rows, ym + ok, (size_t)dims.k_rows * sizeof(float));
                std::memcpy(v_out + (size_t)m * dims.v_rows, ym + ov, (size_t)dims.v_rows * sizeof(float));
                std::memcpy(g_out + (size_t)m * dims.g_rows, ym + og, (size_t)dims.g_rows * sizeof(float));
            }
            return true;
        }
        if (M > MAX_CACHED_M) {
            for (int off = 0; off < M; off += MAX_CACHED_M) {
                int sub = std::min(MAX_CACHED_M, M - off);
                if (!matmul_gdp_quad_f32(q_qs,
                                         x_f32 + (size_t)off * dims.cols,
                                         q_out + (size_t)off * dims.q_rows,
                                         k_out + (size_t)off * dims.k_rows,
                                         v_out + (size_t)off * dims.v_rows,
                                         g_out + (size_t)off * dims.g_rows, sub)) {
                    return false;
                }
            }
            return true;
        }
        int pm = next_cached_m(M);
        if (pm == 0) return false;
        BatchCache* bc = get_or_build_batch_cache(pm);
        if (!bc) {
            if (M > 1) {
                int tile = (M > 8) ? 8 : ((M > 4) ? 4 : 1);
                for (int off = 0; off < M; off += tile) {
                    int sub = std::min(tile, M - off);
                    if (!matmul_gdp_quad_f32(q_qs,
                                             x_f32 + (size_t)off * dims.cols,
                                             q_out + (size_t)off * dims.q_rows,
                                             k_out + (size_t)off * dims.k_rows,
                                             v_out + (size_t)off * dims.v_rows,
                                             g_out + (size_t)off * dims.g_rows, sub)) {
                        return false;
                    }
                }
                return true;
            }
            return false;
        }
        auto it = bc->gdp_graphs.find(q_qs);
        if (it == bc->gdp_graphs.end()) return false;
        const GdpQuadGraph& gg = it->second;
        if (pm == M) {
            fn_t_set_(gg.X, x_f32, 0, (size_t)M * gg.cols * sizeof(float));
        } else {
            pad_x_.resize((size_t)pm * gg.cols);
            std::memcpy(pad_x_.data(), x_f32, (size_t)M * gg.cols * sizeof(float));
            std::memset(pad_x_.data() + (size_t)M * gg.cols, 0, (size_t)(pm - M) * gg.cols * sizeof(float));
            fn_t_set_(gg.X, pad_x_.data(), 0, (size_t)pm * gg.cols * sizeof(float));
        }
        int st = fn_g_comp_(be_, gg.gf);
        if (st == 0) {
            fn_t_get_(gg.Yq, q_out, 0, (size_t)M * gg.q_rows * sizeof(float));
            fn_t_get_(gg.Yk, k_out, 0, (size_t)M * gg.k_rows * sizeof(float));
            fn_t_get_(gg.Yv, v_out, 0, (size_t)M * gg.v_rows * sizeof(float));
            fn_t_get_(gg.Yg, g_out, 0, (size_t)M * gg.g_rows * sizeof(float));
            dispatches++;
            return true;
        }
        return false;
    }

    bool matmul_qkv_f32(const int8_t* q_qs, const float* x_f32,
                        float* q_out, float* k_out, float* v_out, int M)
    {
        if (!ready || M <= 0) return false;
        auto dit = qkv_triple_by_q_.find(q_qs);
        if (dit == qkv_triple_by_q_.end()) return false;
        const QkvTripleDims& dims = dit->second;
        if (dims.is_fused) {
            const int tot = dims.q_rows + dims.k_rows + dims.v_rows;
            fused_y_.resize((size_t)M * (size_t)tot);
            if (!matmul_f32(q_qs, x_f32, fused_y_.data(), tot, dims.cols, M)) return false;
            const int oq = 0, ok = dims.q_rows, ov = ok + dims.k_rows;
            for (int m = 0; m < M; ++m) {
                const float* ym = fused_y_.data() + (size_t)m * tot;
                std::memcpy(q_out + (size_t)m * dims.q_rows, ym + oq, (size_t)dims.q_rows * sizeof(float));
                std::memcpy(k_out + (size_t)m * dims.k_rows, ym + ok, (size_t)dims.k_rows * sizeof(float));
                std::memcpy(v_out + (size_t)m * dims.v_rows, ym + ov, (size_t)dims.v_rows * sizeof(float));
            }
            return true;
        }
        if (M > MAX_CACHED_M) {
            for (int off = 0; off < M; off += MAX_CACHED_M) {
                int sub = std::min(MAX_CACHED_M, M - off);
                if (!matmul_qkv_f32(q_qs,
                                    x_f32 + (size_t)off * dims.cols,
                                    q_out + (size_t)off * dims.q_rows,
                                    k_out + (size_t)off * dims.k_rows,
                                    v_out + (size_t)off * dims.v_rows, sub)) {
                    return false;
                }
            }
            return true;
        }
        int pm = next_cached_m(M);
        if (pm == 0) return false;
        BatchCache* bc = get_or_build_batch_cache(pm);
        if (!bc) {
            if (M > 1) {
                int tile = (M > 8) ? 8 : ((M > 4) ? 4 : 1);
                for (int off = 0; off < M; off += tile) {
                    int sub = std::min(tile, M - off);
                    if (!matmul_qkv_f32(q_qs,
                                        x_f32 + (size_t)off * dims.cols,
                                        q_out + (size_t)off * dims.q_rows,
                                        k_out + (size_t)off * dims.k_rows,
                                        v_out + (size_t)off * dims.v_rows, sub)) {
                        return false;
                    }
                }
                return true;
            }
            return false;
        }
        auto it = bc->qkv_graphs.find(q_qs);
        if (it == bc->qkv_graphs.end()) return false;
        const QkvGraph& qg = it->second;
        if (pm == M) {
            fn_t_set_(qg.X, x_f32, 0, (size_t)M * qg.cols * sizeof(float));
        } else {
            pad_x_.resize((size_t)pm * qg.cols);
            std::memcpy(pad_x_.data(), x_f32, (size_t)M * qg.cols * sizeof(float));
            std::memset(pad_x_.data() + (size_t)M * qg.cols, 0, (size_t)(pm - M) * qg.cols * sizeof(float));
            fn_t_set_(qg.X, pad_x_.data(), 0, (size_t)pm * qg.cols * sizeof(float));
        }
        int st = fn_g_comp_(be_, qg.gf);
        if (st == 0) {
            fn_t_get_(qg.Yq, q_out, 0, (size_t)M * qg.q_rows * sizeof(float));
            fn_t_get_(qg.Yk, k_out, 0, (size_t)M * qg.k_rows * sizeof(float));
            fn_t_get_(qg.Yv, v_out, 0, (size_t)M * qg.v_rows * sizeof(float));
            dispatches++;
            return true;
        }
        return false;
    }

    bool matmul_f32(const int8_t* qs_key, const float* x_f32, float* out_f32, int rows, int cols, int M) {
        if (!ready || M <= 0) return false;
        auto it = dense_weights_.find(qs_key);
        if (it == dense_weights_.end()) return false;
        const DenseWeight& dw = it->second;

        if (M > MAX_CACHED_M) {
            for (int off = 0; off < M; off += MAX_CACHED_M) {
                int sub = std::min(MAX_CACHED_M, M - off);
                if (!matmul_f32(qs_key, x_f32 + (size_t)off * cols, out_f32 + (size_t)off * rows, rows, cols, sub)) {
                    return false;
                }
            }
            return true;
        }

        int pm = next_cached_m(M);
        if (pm > 0 && !(pm > 8 && rows > 65536)) {
            BatchCache* bc = get_or_build_batch_cache(pm);
            if (!bc && M > 1) {
                int tile = (M > 8) ? 8 : ((M > 4) ? 4 : 1);
                for (int off = 0; off < M; off += tile) {
                    int sub = std::min(tile, M - off);
                    if (!matmul_f32(qs_key, x_f32 + (size_t)off * cols, out_f32 + (size_t)off * rows, rows, cols, sub)) {
                        return false;
                    }
                }
                return true;
            }
            if (bc) {
                auto git = bc->graphs.find(qs_key);
                if (git != bc->graphs.end()) {
                    const MatGraph& mg = git->second;
                    if (pm == M) {
                        fn_t_set_(mg.X, x_f32, 0, (size_t)M * cols * sizeof(float));
                    } else {
                        pad_x_.resize((size_t)pm * cols);
                        std::memcpy(pad_x_.data(), x_f32, (size_t)M * cols * sizeof(float));
                        std::memset(pad_x_.data() + (size_t)M * cols, 0, (size_t)(pm - M) * cols * sizeof(float));
                        fn_t_set_(mg.X, pad_x_.data(), 0, (size_t)pm * cols * sizeof(float));
                    }
                    int st = fn_g_comp_(be_, mg.gf);
                    if (st == 0) {
                        fn_t_get_(mg.Y, out_f32, 0, (size_t)M * rows * sizeof(float));
                        dispatches++;
                        return true;
                    }
                    return false;
                }
            }
        }

        // One-shot fallback only for huge rows > 65536 when M > 8
        ggml_context_t gctx = fn_init_({ 512 * 1024, nullptr, true });
        ggml_tensor_t X  = fn_new_t2d_(gctx, 0, cols, M);
        ggml_tensor_t Y  = fn_mul_mat_(gctx, dw.W, X);
        ggml_cgraph_t gf = fn_new_graph_(gctx);
        fn_b_fwd_(gf, Y);
        ggml_backend_buffer_t abuf = fn_alloc_buf_(gctx, buft_);
        if (!abuf) { fn_free_ctx_(gctx); return false; }
        fn_t_set_(X, x_f32, 0, (size_t)M * cols * sizeof(float));
        int st = fn_g_comp_(be_, gf);
        if (st == 0) { fn_t_get_(Y, out_f32, 0, (size_t)M * rows * sizeof(float)); dispatches++; }
        fn_buf_free_(abuf);
        fn_free_ctx_(gctx);
        return st == 0;
    }

    inline void notify_async_worker() {
        // 4-state single-atomic WaitOnAddress handoff (0=spin, 2=sleep, 1=work, -1=stop):
        // mathematically eliminates ARM64 Store-Load lost-wakeup races while keeping ~20ns lock-free spin!
        int prev = async_state_.exchange(1, std::memory_order_acq_rel);
        if (prev == 2) {
            WakeByAddressSingle(&async_state_);
        }
    }

    // ---- True Concurrent Async NPU Execution (runs on HTP0 while Oryon CPU runs Routed MXFP4 MoE!) ----
    void start_async_gdp_quad(const int8_t* q_qs, const float* x_f32,
                              float* q_out, float* k_out, float* v_out, float* g_out, int M)
    {
        ensure_async_worker();
        async_job_ = {};
        async_job_.kind   = 2;
        async_job_.qs_key = q_qs;
        async_job_.x_f32  = x_f32;
        async_job_.q_out  = q_out;
        async_job_.k_out  = k_out;
        async_job_.v_out  = v_out;
        async_job_.g_out  = g_out;
        async_job_.M      = M;
        notify_async_worker();
    }

    void start_async_qkv(const int8_t* q_qs, const float* x_f32,
                         float* q_out, float* k_out, float* v_out, int M)
    {
        ensure_async_worker();
        async_job_ = {};
        async_job_.kind   = 3;
        async_job_.qs_key = q_qs;
        async_job_.x_f32  = x_f32;
        async_job_.q_out  = q_out;
        async_job_.k_out  = k_out;
        async_job_.v_out  = v_out;
        async_job_.M      = M;
        notify_async_worker();
    }

    void start_async_matmul(const int8_t* qs_key, const float* x_f32, float* out_f32,
                            int rows, int cols, int M)
    {
        ensure_async_worker();
        async_job_ = {};
        async_job_.kind   = 1;
        async_job_.qs_key = qs_key;
        async_job_.x_f32  = x_f32;
        async_job_.q_out  = out_f32;
        async_job_.rows   = rows;
        async_job_.cols   = cols;
        async_job_.M      = M;
        notify_async_worker();
    }

    // Async Phase-2 Dual-Overlap: run Shared Expert (up -> Clamped ReLU^2 -> down) on HTP0
    // WHILE Oryon CPU runs Phase B deferred NVMe misses + latent_up + bid+1 lookahead router!
    void start_async_shared_expert(const int8_t* up_qs, const int8_t* dn_qs,
                                   const float* x_f32, float* hidden_f32, float* out_f32, int M)
    {
        ensure_async_worker();
        async_job_ = {};
        async_job_.kind    = 4;
        async_job_.qs_key  = up_qs;
        async_job_.qs_key2 = dn_qs;
        async_job_.x_f32   = x_f32;
        async_job_.q_out   = hidden_f32;
        async_job_.k_out   = out_f32;
        async_job_.M       = M;
        notify_async_worker();
    }

    void start_async_gdp_vg(const int8_t* q_qs_key, const float* x_f32,
                            float* v_out, float* g_out, int M)
    {
        ensure_async_worker();
        async_job_ = {};
        async_job_.kind   = 5;
        async_job_.qs_key = q_qs_key;
        async_job_.x_f32  = x_f32;
        async_job_.v_out  = v_out;
        async_job_.g_out  = g_out;
        async_job_.M      = M;
        notify_async_worker();
    }

    bool is_async_busy() const {
        return async_state_.load(std::memory_order_acquire) == 1;
    }

    // Pre-build HTP0 BatchCache graphs for decode batch sizes M=1,2,3,4 once at boot
    // so Turn 1 never suffers 350ms on-demand compile stalls or poisoned SpecController latencies!
    void prewarm_decode_batches() {
        if (!ready) return;
        for (int pm : { 1, 2, 3, 4 }) {
            get_or_build_batch_cache(pm);
        }
    }

    bool wait_async() {
        while (async_state_.load(std::memory_order_acquire) == 1) {
            YieldProcessor();
        }
        return async_job_.ok;
    }

private:
    static bool is_cached_m(int M) {
        return M == 1 || M == 2 || M == 3 || M == 4 || M == 6 || M == 8 || M == 16 || M == 32 || M == 64;
    }

    struct AsyncJob {
        int kind = 0; // 1=matmul, 2=gdp_quad, 3=qkv, 4=shared_expert
        const int8_t* qs_key  = nullptr;
        const int8_t* qs_key2 = nullptr;
        const float*  x_f32   = nullptr;
        float *q_out = nullptr, *k_out = nullptr, *v_out = nullptr, *g_out = nullptr;
        int rows = 0, cols = 0, M = 0;
        bool ok = false;
    };
    std::thread      async_thr_;
    std::atomic<int> async_state_{0}; // 0=idle_spin, 2=sleeping(WaitOnAddress), 1=work, -1=stop
    AsyncJob         async_job_{};

    static inline void apply_clamp_relu_sqr_buf(float* buf, int n) {
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            vst1q_f32(buf + i, vclamp_relu_sqr_f32(vld1q_f32(buf + i)));
        }
        for (; i < n; ++i) {
            buf[i] = clamp_relu_sqr_scalar(buf[i]);
        }
    }

    void ensure_async_worker() {
        if (async_thr_.joinable()) return;
        async_state_.store(0, std::memory_order_relaxed);
        async_thr_ = std::thread([this]() {
            // Pin HTP0 FastRPC dispatcher to dedicated Core 17 (Core 16 = IORING, Cores 0..15 = Oryon pool!)
            SetThreadAffinityMask(GetCurrentThread(), (DWORD_PTR)(1ULL << 17));
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);
            for (;;) {
                int st = async_state_.load(std::memory_order_acquire);
                if (st == 0) {
                    // Hybrid ~200 us spin eliminates kernel wakeup latency between layers!
                    for (int sp = 0; sp < 12000; ++sp) {
                        YieldProcessor();
                        st = async_state_.load(std::memory_order_acquire);
                        if (st != 0) break;
                    }
                }
                if (st == 0) {
                    int expected = 0;
                    if (async_state_.compare_exchange_strong(expected, 2,
                                                             std::memory_order_acq_rel,
                                                             std::memory_order_acquire)) {
                        int wait_val = 2;
                        WaitOnAddress(&async_state_, &wait_val, sizeof(int), INFINITE);
                        expected = 2;
                        async_state_.compare_exchange_strong(expected, 0,
                                                             std::memory_order_acq_rel,
                                                             std::memory_order_acquire);
                    }
                    st = async_state_.load(std::memory_order_acquire);
                }
                if (st < 0) break;
                if (st == 1) {
                    auto& j = async_job_;
                    if (j.kind == 1)      j.ok = matmul_f32(j.qs_key, j.x_f32, j.q_out, j.rows, j.cols, j.M);
                    else if (j.kind == 2) j.ok = matmul_gdp_quad_f32(j.qs_key, j.x_f32, j.q_out, j.k_out, j.v_out, j.g_out, j.M);
                    else if (j.kind == 3) j.ok = matmul_qkv_f32(j.qs_key, j.x_f32, j.q_out, j.k_out, j.v_out, j.M);
                    else if (j.kind == 4) {
                        bool ok1 = matmul_f32(j.qs_key, j.x_f32, j.q_out, 4096, 3072, j.M);
                        if (ok1) {
                            apply_clamp_relu_sqr_buf(j.q_out, j.M * 4096);
                            j.ok = matmul_f32(j.qs_key2, j.q_out, j.k_out, 3072, 4096, j.M);
                        } else {
                            j.ok = false;
                        }
                    }
                    else if (j.kind == 5) {
                        j.ok = matmul_gdp_vg_f32(j.qs_key, j.x_f32, j.v_out, j.g_out, j.M);
                    }
                    int exp1 = 1;
                    async_state_.compare_exchange_strong(exp1, 0,
                                                         std::memory_order_release,
                                                         std::memory_order_relaxed);
                }
            }
        });
    }

    void stop_async_worker() {
        if (!async_thr_.joinable()) return;
        async_state_.store(-1, std::memory_order_release);
        WakeByAddressAll(&async_state_);
        async_thr_.join();
    }

    struct PendingDense {
        const int8_t* qs = nullptr;
        const uint16_t* d = nullptr;
        int rows = 0, cols = 0;
        size_t nbytes = 0;
        int ggml_type = 8;
        int n_parts = 1;
        bool rht128 = false;
        Q8Part parts[4]{};
    };
    struct DenseWeight  { const int8_t* qs_key; ggml_tensor_t W; int rows, cols; };
    struct QkvTriple     { const int8_t *q_qs, *k_qs, *v_qs; };
    struct GdpQuad       { const int8_t *q_qs, *k_qs, *v_qs, *g_qs; };
    struct QkvTripleDims { int cols, q_rows, k_rows, v_rows; bool is_fused = false; };
    struct GdpQuadDims   { int cols, q_rows, k_rows, v_rows, g_rows; bool is_fused = false; };
    struct GdpVgPair    { const int8_t *q_qs_key, *v_qs, *g_qs; };
    struct MatGraph     { ggml_tensor_t X, Y; ggml_cgraph_t gf; };
    struct QkvGraph     { ggml_tensor_t X, Yq, Yk, Yv; ggml_cgraph_t gf; int cols, q_rows, k_rows, v_rows; };
    struct GdpQuadGraph { ggml_tensor_t X, Yq, Yk, Yv, Yg; ggml_cgraph_t gf; int cols, q_rows, k_rows, v_rows, g_rows; };
    struct GdpVgGraph   { ggml_tensor_t X, Yv, Yg; ggml_cgraph_t gf; int cols, v_rows, g_rows; };

    struct BatchCache {
        ggml_context_t        gctx = nullptr;
        ggml_backend_buffer_t abuf = nullptr;
        std::unordered_map<const int8_t*, MatGraph>     graphs;
        std::unordered_map<const int8_t*, QkvGraph>     qkv_graphs;
        std::unordered_map<const int8_t*, GdpQuadGraph> gdp_graphs;
        std::unordered_map<const int8_t*, GdpVgGraph>   gdp_vg_graphs;
    };

    BatchCache* get_or_build_batch_cache(int M) {
        if (!is_cached_m(M)) return nullptr;
        auto it = batch_cache_.find(M);
        if (it != batch_cache_.end()) return &it->second;

        // v3.8: Keep up to 6 cached batch sizes (protecting ALL decode K=0..3 -> M=1,2,3,4 + prefill M=64!)
        // M=1..4 take only ~30 MB total VMEM and protecting all 4 eliminates 1.5s M=2<->M=3 BatchCache thrashing!
        if (batch_cache_.size() >= 6) {
            int evict_m = -1;
            for (const auto& kv : batch_cache_) {
                if (kv.first != 1 && kv.first != 2 && kv.first != 3 && kv.first != 4 && kv.first != 64) {
                    evict_m = kv.first; break;
                }
            }
            if (evict_m < 0) {
                for (const auto& kv : batch_cache_) {
                    if (kv.first != 64) { evict_m = kv.first; break; }
                }
            }
            if (evict_m < 0) evict_m = batch_cache_.begin()->first;
            auto& old = batch_cache_[evict_m];
            if (old.abuf) fn_buf_free_(old.abuf);
            if (old.gctx) fn_free_ctx_(old.gctx);
            batch_cache_.erase(evict_m);
        }

        BatchCache bc{};
        bc.gctx = fn_init_({ 64 * 1024 * 1024, nullptr, true });
        if (!bc.gctx) return nullptr;

        // Share X and Y activation buffers by (cols, rows) to minimize VMEM footprint!
        std::unordered_map<int, ggml_tensor_t> shared_x;
        std::unordered_map<int, ggml_tensor_t> shared_y;
        auto get_x = [&](int cols) -> ggml_tensor_t {
            auto xit = shared_x.find(cols);
            if (xit != shared_x.end()) return xit->second;
            ggml_tensor_t X = fn_new_t2d_(bc.gctx, 0, cols, M);
            shared_x[cols] = X;
            return X;
        };
        auto get_y = [&](int rows) -> ggml_tensor_t {
            auto yit = shared_y.find(rows);
            if (yit != shared_y.end()) return yit->second;
            ggml_tensor_t Y = fn_new_t2d_(bc.gctx, 0, rows, M);
            shared_y[rows] = Y;
            return Y;
        };
        (void)get_y;

        // Individual MatGraphs (share X per cols, individual Y per matrix? Actually Y is created by mul_mat!)
        // Note: To keep activation VMEM tiny (<40 MB even at M=64!), we only build individual MatGraphs
        // for weights NOT covered solely by fused quads, OR all weights if M <= 16.
        // At M=64, 200 tensors x 64 x 4096 x 4B = 200 MB -> fits easily in 3.35 GB VMEM alongside 2.6 GB weights!
        for (const auto& dw : dense_list_) {
            if (M > 8 && dw.rows > 65536) continue;
            // Skip standalone MatGraphs for weights already inside fused GDP quads / MQA triples,
            // EXCEPT non-MoE split V weights at M <= 16 (used for q* 25% co-execution)!
            if (fused_members_.count(dw.qs_key) && !(M <= 16 && split_v_keys_.count(dw.qs_key))) continue;
            ggml_tensor_t X  = get_x(dw.cols);
            ggml_tensor_t Y  = fn_mul_mat_(bc.gctx, dw.W, X);
            ggml_cgraph_t gf = fn_new_graph_(bc.gctx);
            fn_b_fwd_(gf, Y);
            bc.graphs[dw.qs_key] = { X, Y, gf };
        }
        if (M <= 16) {
            for (const auto& gp : gdp_vgs_) {
                const auto& dv = dense_weights_[gp.v_qs];
                const auto& dg = dense_weights_[gp.g_qs];
                ggml_tensor_t X  = get_x(dv.cols);
                ggml_tensor_t Yv = fn_mul_mat_(bc.gctx, dv.W, X);
                ggml_tensor_t Yg = fn_mul_mat_(bc.gctx, dg.W, X);
                ggml_cgraph_t gf = fn_new_graph_(bc.gctx);
                fn_b_fwd_(gf, Yv); fn_b_fwd_(gf, Yg);
                bc.gdp_vg_graphs[gp.q_qs_key] = { X, Yv, Yg, gf, dv.cols, dv.rows, dg.rows };
            }
        }
        for (const auto& qt : qkv_triples_) {
            const auto& dq = dense_weights_[qt.q_qs];
            const auto& dk = dense_weights_[qt.k_qs];
            const auto& dv = dense_weights_[qt.v_qs];
            ggml_tensor_t X  = get_x(dq.cols);
            ggml_tensor_t Yq = fn_mul_mat_(bc.gctx, dq.W, X);
            ggml_tensor_t Yk = fn_mul_mat_(bc.gctx, dk.W, X);
            ggml_tensor_t Yv = fn_mul_mat_(bc.gctx, dv.W, X);
            ggml_cgraph_t gf = fn_new_graph_(bc.gctx);
            fn_b_fwd_(gf, Yq); fn_b_fwd_(gf, Yk); fn_b_fwd_(gf, Yv);
            bc.qkv_graphs[qt.q_qs] = { X, Yq, Yk, Yv, gf, dq.cols, dq.rows, dk.rows, dv.rows };
        }
        for (const auto& gq : gdp_quads_) {
            const auto& dq = dense_weights_[gq.q_qs];
            const auto& dk = dense_weights_[gq.k_qs];
            const auto& dv = dense_weights_[gq.v_qs];
            const auto& dg = dense_weights_[gq.g_qs];
            ggml_tensor_t X  = get_x(dq.cols);
            ggml_tensor_t Yq = fn_mul_mat_(bc.gctx, dq.W, X);
            ggml_tensor_t Yk = fn_mul_mat_(bc.gctx, dk.W, X);
            ggml_tensor_t Yv = fn_mul_mat_(bc.gctx, dv.W, X);
            ggml_tensor_t Yg = fn_mul_mat_(bc.gctx, dg.W, X);
            ggml_cgraph_t gf = fn_new_graph_(bc.gctx);
            fn_b_fwd_(gf, Yq); fn_b_fwd_(gf, Yk); fn_b_fwd_(gf, Yv); fn_b_fwd_(gf, Yg);
            bc.gdp_graphs[gq.q_qs] = { X, Yq, Yk, Yv, Yg, gf, dq.cols, dq.rows, dk.rows, dv.rows, dg.rows };
        }

        bc.abuf = fn_alloc_buf_(bc.gctx, buft_);
        if (!bc.abuf && !batch_cache_.empty()) {
            // Reclaim all cached activation VMEM buffers and retry once before tiling down!
            for (auto& kv : batch_cache_) {
                if (kv.second.abuf) fn_buf_free_(kv.second.abuf);
                if (kv.second.gctx) fn_free_ctx_(kv.second.gctx);
            }
            batch_cache_.clear();
            bc.abuf = fn_alloc_buf_(bc.gctx, buft_);
        }
        if (!bc.abuf) {
            fprintf(stderr, "[npu-htp] WARNING: BatchCache alloc failed for M=%d (will tile down on HTP0)\n", M);
            fn_free_ctx_(bc.gctx);
            return nullptr;
        }
        auto res = batch_cache_.emplace(M, std::move(bc));
        return &res.first->second;
    }

    HMODULE hBase_ = nullptr;
    HMODULE hHex_  = nullptr;

    ggml_backend_reg_t         (*fn_hex_reg_)() = nullptr;
    size_t                     (*fn_reg_dcnt_)(ggml_backend_reg_t) = nullptr;
    ggml_backend_dev_t         (*fn_reg_dget_)(ggml_backend_reg_t, size_t) = nullptr;
    const char*                (*fn_dev_name_)(ggml_backend_dev_t) = nullptr;
    ggml_backend_t             (*fn_dev_init_)(ggml_backend_dev_t, const char*) = nullptr;
    ggml_backend_buffer_type_t (*fn_dev_buft_)(ggml_backend_dev_t) = nullptr;
    ggml_context_t             (*fn_init_)(ggml_init_params) = nullptr;
    void                       (*fn_free_ctx_)(ggml_context_t) = nullptr;
    ggml_tensor_t              (*fn_new_t2d_)(ggml_context_t, int, int64_t, int64_t) = nullptr;
    ggml_tensor_t              (*fn_mul_mat_)(ggml_context_t, ggml_tensor_t, ggml_tensor_t) = nullptr;
    ggml_cgraph_t              (*fn_new_graph_)(ggml_context_t) = nullptr;
    void                       (*fn_b_fwd_)(ggml_cgraph_t, ggml_tensor_t) = nullptr;
    ggml_backend_buffer_t      (*fn_alloc_buf_)(ggml_context_t, ggml_backend_buffer_type_t) = nullptr;
    void                       (*fn_buf_free_)(ggml_backend_buffer_t) = nullptr;
    void                       (*fn_t_set_)(ggml_tensor_t, const void*, size_t, size_t) = nullptr;
    void                       (*fn_t_get_)(const ggml_tensor_t, void*, size_t, size_t) = nullptr;
    int                        (*fn_g_comp_)(ggml_backend_t, ggml_cgraph_t) = nullptr;
    void                       (*fn_be_free_)(ggml_backend_t) = nullptr;
    bool                       (*fn_be_sup_op_)(ggml_backend_t, const ggml_tensor_t) = nullptr;
    bool                       (*fn_dev_sup_op_)(ggml_backend_dev_t, const ggml_tensor_t) = nullptr;

    ggml_backend_dev_t         dev_  = nullptr;
    ggml_backend_t             be_   = nullptr;
    ggml_backend_buffer_type_t buft_ = nullptr;

    ggml_context_t             dense_wctx_ = nullptr;
    ggml_backend_buffer_t      dense_wbuf_ = nullptr;
    std::vector<PendingDense>  pending_dense_;
    uint64_t                   pending_bytes_ = 0;
    std::vector<uint8_t>       tmp_q8_;
    std::vector<DenseWeight>   dense_list_;
    std::vector<QkvTriple>     qkv_triples_;
    std::vector<GdpQuad>       gdp_quads_;
    std::unordered_map<const int8_t*, QkvTripleDims> qkv_triple_by_q_;
    std::unordered_map<const int8_t*, GdpQuadDims>   gdp_quad_by_q_;
    std::vector<GdpVgPair>     gdp_vgs_;
    std::unordered_set<const int8_t*> fused_members_;
    std::unordered_set<const int8_t*> fused_quad_keys_;
    std::unordered_set<const int8_t*> fused_qkv_keys_;
    std::unordered_set<const int8_t*> split_v_keys_;
    std::unordered_set<const int8_t*> rht128_keys_;
    std::vector<float>         pad_x_;
    std::vector<float>         fused_y_;
    std::unordered_map<const int8_t*, DenseWeight> dense_weights_;
    std::unordered_map<int, BatchCache> batch_cache_;
};

} // namespace nch
