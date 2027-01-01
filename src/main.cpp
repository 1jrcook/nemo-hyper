#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "http_server.h"

using namespace nch;

static void print_usage() {
    printf(
        "nemo-hyper v4.2: Zero-Dependency C++20 ARM64 + Hexagon HTP0 NPU + Adreno X2-90 Tri-Engine + NCH3 Compact + 1M Context + Vision Engine\n"
        "Usage:\n"
        "  nemo-hyper.exe -m <model.gguf|model.nch|model.nch2|model.nch3> [options]\n"
        "Options:\n"
        "  --serve                       Start multi-slot OpenAI/llama.cpp HTTP + SSE server\n"
        "  --host <ip>                   Bind host (default 127.0.0.1)\n"
        "  --port <port>                 Bind port (default 8080)\n"
        "  --alias <name>                Model alias in /v1/models\n"
        "  -c <ctx>                      Context length 2048..1048576 (default 32768)\n"
        "  -np <N>                       Concurrent streaming slots 1..8 (default 4)\n"
        "  --decode-share <f>            Sarathi decode share during prefill overlap (default 0.5)\n"
        "  --interleaved-chunk <N>       Prefill chunk cap during live decode overlap (default 32)\n"
        "  --macro-prefill-m <N>         Full-layer sequential macro-prefill chunk 0|512..2048 (default 1024)\n"
        "  -t <threads>                  Oryon CPU threads (default 14 NPU / 16 CPU)\n"
        "  --run-in <ram|hybrid|disk>    Expert residency policy (default hybrid)\n"
        "  --ram-budget-gb <GB>          RAM budget in GB (0 = auto-fit available RAM)\n"
        "  --npu                         Enable Qualcomm Hexagon HTP0 NPU acceleration\n"
        "  --cpu-only                    Disable Hexagon NPU & Adreno GPU\n"
        "  --gpu / --no-gpu              Enable/disable Adreno X2-90 Vulkan Tri-Engine backend (default on)\n"
        "  --npu-dir <path>              Directory containing ggml-hexagon.dll\n"
        "  --npu-min-m <M>               Min batch size for HTP0 offload (default 1)\n"
        "  --npu-split <pct>             Non-MoE GDP HTP0 split (-1=auto q* calib, 0/25/33)\n"
        "  --prefill-chunk <N>           Standard prefill batch chunk size 4..128 (default 128)\n"
        "  --no-lookahead                Disable cross-layer Wide-Residual lookahead prefetch\n"
        "  --spec <auto|mtp|lookup|none> Speculative decoding mode (default auto)\n"
        "  --draft-rows <K>              Max MTP draft depth 1..3 (default 3)\n"
        "  --mtp-shortlist <N>           MTP LM-head shortlist size (default 17384)\n"
        "  --prefix-cache-mb <MB>        Shared CoW PrefixStore RAM cap (default 512)\n"
        "  --prefix-min-free-mb <MB>     System free-RAM guard for PrefixStore (default 1536)\n"
        "  --ctx-cache-dir <dir>         NVMe .nchctx disk context cache directory (optional)\n"
        "  --ctx-cache-gb <GB>           Max NVMe .nchctx disk context cache LRU in GB (default 12)\n"
        "  --mmproj <path.nchv>          Pixtral/Mistral-3+ vision sidecar (auto-discovered if sibling)\n"
        "  --vision-max-pixels <N>       Max vision pixel ceiling (default 2371600 = 1540x1540)\n"
        "  --vision-default-pixels <N>   Default vision pixel budget (default 784000)\n"
        "  --vision-cache-mb <MB>        Encoded image LRU cache budget (default 256)\n"
        "  --vision-idle-s <sec>         Unload vision weights after idle seconds (default 90)\n"
        "  --vision-eager                Load vision sidecar immediately on startup\n"
        "  --ablit <file.safetensors>    Load-time directional ablation sidecar (0%% runtime overhead)\n"
        "  --ablit-scale <float>         Multiplier on sidecar s.<block> strength (default 1.0)\n"
        "  --prompt <text>               Run single-shot CLI chat benchmark\n"
        "  --raw-prompt <text>           Run raw prompt without chat template\n"
        "  --image <path>                Attach a local image (PNG/JPG/BMP) in CLI mode\n"
        "  --max-tokens <N>              Max generated tokens (default 128)\n"
        "  --temp <T>                    Sampling temperature (default 0.0 for CLI)\n"
        "  --reasoning-effort <low|high|max>  Reasoning effort (default low for CLI)\n"
        "  --no-think                    Disable [THINK] reasoning block\n"
        "  --dump-logits <N>             Print top-N logits on prompt for accuracy verification\n"
    );
}

static std::vector<uint8_t> read_binary_file(const std::string& path) {
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return {};
    LARGE_INTEGER sz{};
    GetFileSizeEx(h, &sz);
    std::vector<uint8_t> out((size_t)sz.QuadPart);
    DWORD got = 0;
    if (sz.QuadPart > 0) ReadFile(h, out.data(), (DWORD)sz.QuadPart, &got, nullptr);
    CloseHandle(h);
    out.resize(got);
    return out;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string host = "127.0.0.1";
    int         port = 8080;
    ServerConfig scfg{};
    scfg.alias = "NemoChonk-Nano-95B";
    int         threads = 0; // 0 = auto (14 for NPU+CPU 3-way, 16 for CPU-only)
    std::string run_in = "hybrid";
    double      ram_budget_gb = 0.0;
    bool        enable_npu = true;
    std::string npu_dir;
    int         npu_min_m = 1;
    int         npu_split = -1; // -1 = auto q* live calibration!
    bool        serve = false;
    std::string prompt;
    std::string prompt2;
    std::string cli_image_path;
    std::string preload_heat_path;
    std::string save_heat_path;
    bool        raw_prompt = false;
    int         max_tokens = 128;
    float       temp = 0.0f;
    std::string effort = "low";
    bool        enable_think = true;
    int         dump_logits = 0;
    bool        profile = false;
    bool        bench_ops = false;
    int         verify_macro_n = 0;
    int         bench_macro_diverse_n = 0;
    int         bench_ctx_n = 0;
    int         warm_runs = 1;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "-m" || a == "--model") model_path = next();
        else if (a == "--serve") serve = true;
        else if (a == "--host") host = next();
        else if (a == "--port") port = std::atoi(next().c_str());
        else if (a == "--alias") scfg.alias = next();
        else if (a == "-c" || a == "--ctx-size") scfg.ctx_size = std::atoi(next().c_str());
        else if (a == "-np" || a == "--parallel") scfg.max_slots = std::atoi(next().c_str());
        else if (a == "--decode-share") scfg.decode_share = std::atof(next().c_str());
        else if (a == "--interleaved-chunk") scfg.interleaved_chunk = std::clamp(std::atoi(next().c_str()), 4, 128);
        else if (a == "--macro-prefill-m") scfg.macro_prefill_m = std::atoi(next().c_str());
        else if (a == "-t" || a == "--threads") threads = std::atoi(next().c_str());
        else if (a == "--run-in") run_in = next();
        else if (a == "--ram-budget-gb") ram_budget_gb = std::atof(next().c_str());
        else if (a == "--npu") enable_npu = true;
        else if (a == "--no-npu") enable_npu = false;
        else if (a == "--cpu-only") { enable_npu = false; scfg.enable_gpu = false; }
        else if (a == "--gpu") scfg.enable_gpu = true;
        else if (a == "--no-gpu") scfg.enable_gpu = false;
        else if (a == "--npu-dir") npu_dir = next();
        else if (a == "--npu-min-m") npu_min_m = std::atoi(next().c_str());
        else if (a == "--npu-split") { npu_split = std::atoi(next().c_str()); enable_npu = true; }
        else if (a == "--prefill-chunk") scfg.prefill_chunk = std::atoi(next().c_str());
        else if (a == "--no-lookahead") scfg.enable_lookahead = false;
        else if (a == "--spec") scfg.spec_mode = next();
        else if (a == "--draft-rows" || a == "--dflash-rows") scfg.draft_rows = std::atoi(next().c_str());
        else if (a == "--mtp-shortlist") scfg.mtp_shortlist = std::atoi(next().c_str());
        else if (a == "--prefix-cache-mb") scfg.prefix_cache_mb = (size_t)std::max(64, std::atoi(next().c_str()));
        else if (a == "--prefix-min-free-mb") scfg.prefix_min_free_mb = (size_t)std::max(0, std::atoi(next().c_str()));
        else if (a == "--ctx-cache-dir") scfg.ctx_cache_dir = next();
        else if (a == "--ctx-cache-gb") scfg.ctx_cache_gb = std::max(0.5, std::atof(next().c_str()));
        else if (a == "--mmproj") scfg.mmproj_path = next();
        else if (a == "--vision-max-pixels") scfg.vision_max_pixels = std::atoll(next().c_str());
        else if (a == "--vision-default-pixels") scfg.vision_default_pixels = std::atoll(next().c_str());
        else if (a == "--vision-cache-mb") scfg.vision_cache_mb = (size_t)std::max(16, std::atoi(next().c_str()));
        else if (a == "--vision-idle-s") scfg.vision_idle_s = std::max(0, std::atoi(next().c_str()));
        else if (a == "--vision-eager") scfg.vision_eager = true;
        else if (a == "--ablit") scfg.ablit_path = next();
        else if (a == "--ablit-scale") scfg.ablit_scale = (float)std::atof(next().c_str());
        else if (a == "--prompt") { prompt = next(); raw_prompt = false; }
        else if (a == "--prompt2") { prompt2 = next(); }
        else if (a == "--preload-heat") { preload_heat_path = next(); }
        else if (a == "--save-heat") { save_heat_path = next(); }
        else if (a == "--raw-prompt") { prompt = next(); raw_prompt = true; }
        else if (a == "--image") { cli_image_path = next(); }
        else if (a == "--max-tokens" || a == "-n") max_tokens = std::atoi(next().c_str());
        else if (a == "--temp") temp = (float)std::atof(next().c_str());
        else if (a == "--reasoning-effort") effort = next();
        else if (a == "--no-think") enable_think = false;
        else if (a == "--dump-logits") dump_logits = std::atoi(next().c_str());
        else if (a == "--profile") profile = true;
        else if (a == "--bench-ops") bench_ops = true;
        else if (a == "--verify-macro") verify_macro_n = std::max(16, std::atoi(next().c_str()));
        else if (a == "--bench-macro-diverse") bench_macro_diverse_n = std::max(512, std::atoi(next().c_str()));
        else if (a == "--bench-256k") bench_ctx_n = std::max(4096, std::atoi(next().c_str()));
        else if (a == "--warm-runs") warm_runs = std::max(1, std::atoi(next().c_str()));
        else if (a == "--draft-model") { next(); } // accepted for frontend compat
        else if (a == "-h" || a == "--help") { print_usage(); return 0; }
    }

    if (model_path.empty()) {
        print_usage();
        return 1;
    }

    if (!serve && prompt.empty() && dump_logits == 0 && !bench_ops && verify_macro_n == 0 && bench_macro_diverse_n == 0 && bench_ctx_n == 0) serve = true;
    // In production --serve mode, auto-persist expert heatmap next to the model if --ctx-cache-dir wasn't passed!
    if (serve && scfg.ctx_cache_dir.empty() && scfg.heatmap_path.empty()) {
        size_t sep = model_path.find_last_of("\\/");
        if (sep != std::string::npos) {
            scfg.heatmap_path = model_path.substr(0, sep) + (scfg.ablit_path.empty() ? "\\nemo_heat.bin" : "\\nemo_heat_ablit.bin");
        }
    }
    if (threads <= 0) {
        int hw = (int)std::thread::hardware_concurrency();
        threads = (hw >= 18) ? 16 : std::max(1, hw - 2);
    }

    NemoEngine eng;
    eng.alias = scfg.alias;
    if (!eng.init(model_path, threads, scfg.ctx_size, ram_budget_gb, run_in,
                  enable_npu, npu_dir, npu_min_m, npu_split, scfg.prefill_chunk,
                  scfg.spec_mode, scfg.draft_rows, &scfg)) {
        fprintf(stderr, "[nemo-hyper] Failed to initialize engine.\n");
        return 1;
    }

    if (serve) {
        return HttpServer::run(eng, host, port);
    }

    if (!preload_heat_path.empty()) {
        auto tw0 = std::chrono::steady_clock::now();
        int nw = eng.model.store.warm_all_from_heatmap(preload_heat_path);
        double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        printf("[cli] Pre-warmed %d hot experts from %s in %.2f s (%.2f GB/s)\n",
               nw, preload_heat_path.c_str(), ws,
               ((double)nw * (double)eng.model.store.blob_bytes() / 1e9) / std::max(0.01, ws));
    }

    if (bench_ops) {
        printf("\n=== MICROBENCHMARK: Oryon CPU (t=%d) vs Hexagon HTP0 NPU ===\n", threads);
        const auto& bgdp = eng.model.blocks[0]; // Non-MoE GDP + Dense MLP block (CPU weights committed!)
        const auto& bmqa = eng.model.blocks[3]; // MQA + MoE block (HTP0 only for QKV if NPU on)
        const auto& bmoe = eng.model.blocks[4]; // GDP + MoE block (Shared Expert committed on CPU!)
        eng.scratch.ensure(128, 4096);
        auto& sc = eng.scratch;
        for (size_t i = 0; i < sc.cur.size(); ++i) sc.cur[i] = 0.01f * (float)((i % 19) - 9);
        for (size_t i = 0; i < sc.gdp_out.size(); ++i) sc.gdp_out[i] = 0.01f * (float)((i % 13) - 6);
        std::vector<float> lm_out(4 * 17384);

        int Ms[] = { 1, 2, 3, 4, 8, 16, 32, 64 };
        for (int M : Ms) {
            int iters = (M <= 4) ? 15 : (M <= 16 ? 8 : 4);
            for (int m = 0; m < M; ++m) {
                quantize_f32_to_q8(sc.cur.data() + (size_t)m * 3072, sc.qx_3072.data() + (size_t)m * 3072, sc.sx_3072.data() + (size_t)m * 96, 3072);
            }
            auto bench = [&](auto fn) -> double {
                fn();
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) fn();
                return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
            };
            double cpu_quad = bench([&]() {
                if (bgdp.gdp_q4_wqkvg.qs) {
                    matmul_q4_soa_quad(*eng.pool, bgdp.gdp_q4_wqkvg.qs, bgdp.gdp_q4_wqkvg.d,
                                       sc.qx_3072.data(), sc.sx_3072.data(),
                                       sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
                } else {
                    matmul_q8_soa(*eng.pool, bgdp.attn_q.qs, bgdp.attn_q.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.gdp_q.data(), 3072, 3072, M);
                    matmul_q8_soa(*eng.pool, bgdp.attn_k.qs, bgdp.attn_k.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.gdp_k.data(), 9216, 3072, M);
                    matmul_q8_soa(*eng.pool, bgdp.attn_v.qs, bgdp.attn_v.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.gdp_v.data(), 4608, 3072, M);
                    matmul_q8_soa(*eng.pool, bgdp.attn_gate.qs, bgdp.attn_gate.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.gdp_gate.data(), 1536, 3072, M);
                }
            });
            const auto& ngdp = eng.model.npu.has_weight(bgdp.attn_q.qs) ? bgdp : bmoe;
            double npu_quad = (eng.model.use_npu && eng.model.npu.has_weight(ngdp.attn_q.qs)) ? bench([&]() {
                eng.model.npu.matmul_gdp_quad_f32(ngdp.attn_q.qs, sc.cur.data(), sc.gdp_q.data(), sc.gdp_k.data(), sc.gdp_v.data(), sc.gdp_gate.data(), M);
            }) : 0.0;
            double npu_mqa = eng.model.use_npu ? bench([&]() {
                eng.model.npu.matmul_qkv_f32(bmqa.attn_q.qs, sc.cur.data(), sc.mqa_q.data(), sc.mqa_k.data(), sc.mqa_v.data(), M);
            }) : 0.0;
            double cpu_sh = bench([&]() {
                if (bmoe.ffn_up_shexp_q4.qs && bmoe.ffn_down_shexp_q4.qs) {
                    matmul_q4_soa(*eng.pool, bmoe.ffn_up_shexp_q4.qs, bmoe.ffn_up_shexp_q4.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 4096, 3072, M);
                    for (int m = 0; m < M; ++m) {
                        float* hp = sc.ffn_h.data() + (size_t)m * 4096;
                        for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                        rht128_rows_f32(hp, hp, 1, 4096);
                        quantize_f32_to_q8(hp, sc.qx_4096.data() + (size_t)m * 4096, sc.sx_4096.data() + (size_t)m * 128, 4096);
                    }
                    matmul_q4_soa(*eng.pool, bmoe.ffn_down_shexp_q4.qs, bmoe.ffn_down_shexp_q4.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.sh_out.data(), 3072, 4096, M);
                } else {
                    matmul_q8_soa(*eng.pool, bmoe.ffn_up_shexp.qs, bmoe.ffn_up_shexp.d, sc.qx_3072.data(), sc.sx_3072.data(), sc.ffn_h.data(), 4096, 3072, M);
                    if (bmoe.ffn_down_shexp_col.qs) {
                        for (int m = 0; m < M; ++m) {
                            float* hp = sc.ffn_h.data() + (size_t)m * 4096;
                            for (int i = 0; i < 4096; i += 4) vst1q_f32(hp + i, vclamp_relu_sqr_f32(vld1q_f32(hp + i)));
                        }
                        matmul_q8_col_sparse(*eng.pool, bmoe.ffn_down_shexp_col.qs, bmoe.ffn_down_shexp_col.d, sc.ffn_h.data(), sc.sh_out.data(), 3072, 4096, M);
                    } else {
                        for (int m = 0; m < M; ++m) clamp_relu_sqr_to_q8(sc.ffn_h.data() + (size_t)m * 4096, sc.qx_4096.data() + (size_t)m * 4096, sc.sx_4096.data() + (size_t)m * 128, 4096);
                        matmul_q8_soa(*eng.pool, bmoe.ffn_down_shexp.qs, bmoe.ffn_down_shexp.d, sc.qx_4096.data(), sc.sx_4096.data(), sc.sh_out.data(), 3072, 4096, M);
                    }
                }
            });
            double npu_sh = (eng.model.use_npu && eng.model.npu.has_weight(bmoe.ffn_up_shexp.qs)) ? bench([&]() {
                eng.model.npu.start_async_shared_expert(bmoe.ffn_up_shexp.qs, bmoe.ffn_down_shexp.qs, sc.cur.data(), sc.ffn_h.data(), sc.sh_out.data(), M);
                eng.model.npu.wait_async();
            }) : 0.0;
            double cpu_lm = (M <= 4) ? bench([&]() {
                if (eng.model.split_lm.ready) {
                    eng.model.split_lm.eval_certified(*eng.pool, sc.qx_3072.data(), sc.sx_3072.data(), lm_out.data(), 17384, M, 1);
                } else {
                    matmul_q8_soa(*eng.pool, eng.model.output.qs, eng.model.output.d, sc.qx_3072.data(), sc.sx_3072.data(), lm_out.data(), 17384, 3072, M);
                }
            }) : 0.0;

            printf("M=%3d | GDP_Quad: CPU=%5.2f NPU=%5.2f (%.2fx) | MQA_NPU=%5.2f | SharedExp: CPU=%5.2f NPU=%5.2f | LM17K=%4.2f ms\n",
                   M, cpu_quad, npu_quad, npu_quad > 0 ? cpu_quad / npu_quad : 0.0,
                   npu_mqa, cpu_sh, npu_sh, cpu_lm);
        }
        return 0;
    }

    if (bench_macro_diverse_n > 0) {
        // Real-world diverse non-repetitive token benchmark activating ALL 512 experts per layer!
        const int V = (int)eng.model.hdr.cfg.vocab_size;
        std::vector<int32_t> toks(bench_macro_diverse_n);
        uint64_t rng = 0x517cc1b727220a95ULL;
        toks[0] = 1; // <s>
        for (int i = 1; i < bench_macro_diverse_n; ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            // Diverse real vocabulary tokens (1000..60000) so all 512 routed experts activate across layers!
            toks[i] = 1000 + (int32_t)((rng >> 16) % 59000ULL);
        }
        NemoState st_std, st_mac;
        st_std.init(std::max(eng.ctx_size, bench_macro_diverse_n + 64));
        st_mac.init(std::max(eng.ctx_size, bench_macro_diverse_n + 64));
        std::vector<float> l_std(V, 0.0f), l_mac(V, 0.0f);

        eng.model.prof.enabled = profile;
        eng.model.prof.reset();
        eng.model.split_lm.stat_calls = eng.model.split_lm.stat_rows_eval = eng.model.split_lm.stat_surv_total = 0;
        eng.model.store.mutable_stats().reset_counters();
        auto t0 = std::chrono::steady_clock::now();
        for (int off = 0; off < bench_macro_diverse_n; off += 64) {
            int c = std::min(64, bench_macro_diverse_n - off);
            bool last = (off + c == bench_macro_diverse_n);
            eng.model.forward_batch(*eng.pool, st_std, eng.scratch, toks.data() + off, c,
                                    last ? l_std.data() : nullptr, last ? 1 : 0, nullptr, false, true, nullptr);
        }
        double std_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto ss = eng.model.store.stats();
        if (profile) {
            const auto& p = eng.model.prof;
            printf("[std-prof]   gdp_proj=%.1f gdp_rec=%.1f gdp_wo=%.1f mqa_attn=%.1f dense=%.1f shared=%.1f router=%.1f pf=%.1f moe=%.1f npu_w=%.1f\n",
                   p.gdp_proj_ms, p.gdp_rec_ms, p.gdp_wo_ms, p.mqa_attn_ms, p.dense_ffn_ms, p.shared_exp_ms,
                   p.router_ms - p.prefetch_ms, p.prefetch_ms, p.routed_exp_ms, p.npu_wait_ms);
        }

        eng.model.store.mutable_stats().reset_counters();
        auto t1 = std::chrono::steady_clock::now();
        int mac_chunk = std::clamp(eng.model.macro_prefill_m, 512, 2048);
        for (int off = 0; off < bench_macro_diverse_n; off += mac_chunk) {
            int c = std::min(mac_chunk, bench_macro_diverse_n - off);
            bool last = (off + c == bench_macro_diverse_n);
            eng.model.forward_prefill_macro(*eng.pool, st_mac, eng.scratch, toks.data() + off, c,
                                            last ? l_mac.data() : nullptr);
        }
        eng.model.store.release_macro_buffers();
        double mac_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        auto sm = eng.model.store.stats();

        printf("[bench-macro-diverse] N=%d (diverse tokens, all 512 experts active!)\n", bench_macro_diverse_n);
        printf("  std(M=64)    : %8.1f ms (%6.1f tok/s) | misses=%6llu | SSD_read=%6.2f GB | SSD_wait=%7.1f ms\n",
               std_ms, bench_macro_diverse_n * 1000.0 / std_ms,
               (unsigned long long)ss.expert_misses, ss.ssd_bytes_read / 1e9, ss.ssd_wait_ms);
        printf("  macro(M=%4d): %8.1f ms (%6.1f tok/s) | misses=%6llu | SSD_read=%6.2f GB | SSD_wait=%7.1f ms | speedup=%.2fx | SSD_reduction=%.2fx\n",
               mac_chunk, mac_ms, bench_macro_diverse_n * 1000.0 / mac_ms,
               (unsigned long long)sm.expert_misses, sm.ssd_bytes_read / 1e9, sm.ssd_wait_ms,
               std_ms / std::max(0.1, mac_ms),
               (double)std::max<uint64_t>(1, ss.ssd_bytes_read) / (double)std::max<uint64_t>(1, sm.ssd_bytes_read));
        return 0;
    }

    if (bench_ctx_n > 0) {
        // Massive-Context (64K..256K..1M) live 95B decode + Elastic RAM + Exact BnB DSA benchmark!
        const int target_ctx = std::clamp(bench_ctx_n, 4096, 1048576);
        printf("\n=== MASSIVE-CONTEXT LIVE 95B BENCHMARK (ctx=%d tokens) ===\n", target_ctx);
        auto print_mem = [](const char* tag) {
            MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
            GlobalMemoryStatusEx(&ms);
            printf("[mem:%s] PhysAvail=%.2f / %.2f GB | PageUsed=%.2f / %.2f GB\n",
                   tag, ms.ullAvailPhys / 1e9, ms.ullTotalPhys / 1e9,
                   (ms.ullTotalPageFile - ms.ullAvailPageFile) / 1e9, ms.ullTotalPageFile / 1e9);
        };
        print_mem("before_kv");

        NemoState st;
        st.init(target_ctx + 128);
        // Populate realistic clustered LayerNorm'd idx_k (simulating real document topics!) + int8 K/V across all 8 MQA layers!
        auto tf0 = std::chrono::steady_clock::now();
        std::vector<float> centers(64 * 128);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto randf = [&]() -> float {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            return ((float)((rng >> 40) & 0xFFFFFF) / (float)0x800000) - 1.0f;
        };
        for (int c = 0; c < 64; ++c) {
            float ss = 0.0f;
            for (int d = 0; d < 128; ++d) { float v = randf(); centers[c * 128 + d] = v; ss += v * v; }
            float inv = std::sqrt(128.0f / std::max(ss, 1e-6f));
            for (int d = 0; d < 128; ++d) centers[c * 128 + d] *= inv;
        }
        // Fill pages in parallel across the 8 MQA layers
        eng.pool->parallel_for(8, [&](int a0, int a1, int) {
            alignas(64) float kv_k[256], kv_v[256], ik[128];
            for (int a = a0; a < a1; ++a) {
                uint64_t lrng = 0x9E3779B97F4A7C15ULL * (uint64_t)(a + 1);
                auto lrf = [&]() -> float {
                    lrng = lrng * 6364136223846793005ULL + 1442695040888963407ULL;
                    return ((float)((lrng >> 40) & 0xFFFFFF) / (float)0x800000) - 1.0f;
                };
                for (int d = 0; d < 256; ++d) { kv_k[d] = 0.25f * lrf(); kv_v[d] = 0.25f * lrf(); }
                for (int p = 0; p < target_ctx; ++p) {
                    int c = (p >> 6) & 63; // topic changes per 64-token sub-block (realistic document structure!)
                    const float* ctr = centers.data() + c * 128;
                    for (int d = 0; d < 128; ++d) ik[d] = ctr[d] + 0.18f * lrf();
                    if ((p & 255) == 0) {
                        for (int d = 0; d < 256; ++d) { kv_k[d] = 0.25f * lrf(); kv_v[d] = 0.25f * lrf(); }
                    }
                    st.kv[a].store_kv(p, kv_k, kv_v);
                    st.kv[a].store_idx_k(p, ik);
                }
            }
        }, 1);
        st.cur_pos = target_ctx;
        double fill_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tf0).count();
        size_t kv_bytes = 0;
        for (int a = 0; a < 8; ++a) kv_bytes += st.kv[a].allocated_bytes();
        printf("[bench-256k] Populated %d tokens of int8 Paged KV across 8 MQA layers in %.2f s (KV RAM=%.2f GB, %.0f B/tok)\n",
               target_ctx, fill_s, kv_bytes / 1e9, (double)kv_bytes / (double)target_ctx);

        // Trigger Elastic ExpertStore trim to keep Windows at 0% swap!
        eng.model.store.trim_for_memory_pressure(2.0);
        print_mem("after_kv_and_trim");

        // Warm 1 step + benchmark 16 live decode steps (M=1 and M=4!) at full target_ctx!
        const int V = (int)eng.model.hdr.cfg.vocab_size;
        std::vector<float> logits(4 * V);
        int32_t tok1 = 1056;
        int32_t tok4[4] = { 1056, 2048, 3072, 4096 };
        eng.model.forward_batch(*eng.pool, st, eng.scratch, &tok1, 1, logits.data(), 1);
        st.cur_pos = target_ctx; // keep exact target_ctx for fair apples-to-apples timing

        eng.model.prof.enabled = true;
        eng.model.prof.reset();
        eng.model.split_lm.stat_calls = eng.model.split_lm.stat_rows_eval = eng.model.split_lm.stat_surv_total = 0;
        eng.model.store.mutable_stats().reset_counters();
        auto td0 = std::chrono::steady_clock::now();
        const int steps = 8;
        for (int s = 0; s < steps; ++s) {
            int32_t t = 1056 + s;
            eng.model.forward_batch(*eng.pool, st, eng.scratch, &t, 1, logits.data(), 1);
        }
        double d1_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        const auto& p1 = eng.model.prof;
        double prune1 = p1.dsa_pages_total > 0 ? (100.0 * p1.dsa_pages_pruned / p1.dsa_pages_total) : 0.0;
        printf("[bench-256k] M=1 (%d steps @ %d ctx): %.1f ms/step (%.2f tok/s) | mqa_attn=%.1f ms/step (dsa_prune=%.1f%%) | active_slots=%u/%u\n",
               steps, target_ctx, d1_ms / steps, steps * 1000.0 / d1_ms,
               p1.mqa_attn_ms / steps, prune1,
               eng.model.store.active_slots(), eng.model.store.num_slots());

        eng.model.prof.reset();
        eng.model.split_lm.stat_calls = eng.model.split_lm.stat_rows_eval = eng.model.split_lm.stat_surv_total = 0;
        auto td4 = std::chrono::steady_clock::now();
        for (int s = 0; s < 4; ++s) {
            eng.model.forward_batch(*eng.pool, st, eng.scratch, tok4, 4, logits.data(), 4);
        }
        double d4_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td4).count();
        const auto& p4 = eng.model.prof;
        double prune4 = p4.dsa_pages_total > 0 ? (100.0 * p4.dsa_pages_pruned / p4.dsa_pages_total) : 0.0;
        printf("[bench-256k] M=4 (4 verify steps @ %d ctx): %.1f ms/step (eff ~%.1f tok/s @ 65%% MTP acc) | mqa_attn=%.1f ms/step (%.1f ms/tok, dsa_prune=%.1f%%)\n",
               target_ctx, d4_ms / 4.0, (2.6 * 1000.0) / (d4_ms / 4.0),
               p4.mqa_attn_ms / 4.0, p4.mqa_attn_ms / 16.0, prune4);

        // Release KV & verify Elastic Reclaim returns slabs smoothly!
        st.reset(true);
        eng.model.store.reclaim_committed_slots(5.0);
        print_mem("after_reclaim");
        return 0;
    }

    if (verify_macro_n > 0) {
        const int V = (int)eng.model.hdr.cfg.vocab_size;
        std::vector<int32_t> toks;
        toks.reserve(verify_macro_n);
        std::string seed_s = "<s>[INST]Explain how ARM64 NEON I8MM matrix multiplication and paged KV caches work together to accelerate Mixture-of-Experts language models across long contexts. ";
        auto base_t = eng.model.tokenizer.encode(seed_s, false, true);
        while ((int)toks.size() < verify_macro_n) {
            for (int32_t t : base_t) {
                toks.push_back(t);
                if ((int)toks.size() >= verify_macro_n) break;
            }
        }
        NemoState st_ref, st_ref2, st_mac;
        st_ref.init(std::max(eng.ctx_size, verify_macro_n + 64));
        st_ref2.init(std::max(eng.ctx_size, verify_macro_n + 64));
        st_mac.init(std::max(eng.ctx_size, verify_macro_n + 64));
        std::vector<float> l_ref(V, 0.0f), l_ref2(V, 0.0f), l_mac(V, 0.0f);

        eng.model.store.mutable_stats().reset_counters();
        auto t0 = std::chrono::steady_clock::now();
        for (int off = 0; off < verify_macro_n; off += 64) {
            int c = std::min(64, verify_macro_n - off);
            bool last = (off + c == verify_macro_n);
            eng.model.forward_batch(*eng.pool, st_ref, eng.scratch, toks.data() + off, c,
                                    last ? l_ref.data() : nullptr, last ? 1 : 0, nullptr, false, true, nullptr, -1);
        }
        double ref_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        auto s_ref = eng.model.store.stats();

        // Second identical std(M=64) run to measure baseline multi-thread FP/routing determinism
        for (int off = 0; off < verify_macro_n; off += 64) {
            int c = std::min(64, verify_macro_n - off);
            bool last = (off + c == verify_macro_n);
            eng.model.forward_batch(*eng.pool, st_ref2, eng.scratch, toks.data() + off, c,
                                    last ? l_ref2.data() : nullptr, last ? 1 : 0, nullptr, false, true, nullptr, -1);
        }

        eng.model.store.mutable_stats().reset_counters();
        auto t1 = std::chrono::steady_clock::now();
        eng.model.forward_prefill_macro(*eng.pool, st_mac, eng.scratch, toks.data(), verify_macro_n, l_mac.data(),
                                        nullptr, nullptr, nullptr, -1);
        eng.model.store.release_macro_buffers();
        double mac_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        auto s_mac = eng.model.store.stats();

        auto cmp_logits = [&](const std::vector<float>& a, const std::vector<float>& b,
                              double& out_cos, double& out_max, int& t_a, int& t_b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            out_max = 0.0; t_a = 0; t_b = 0;
            for (int v = 0; v < V; ++v) {
                dot += (double)a[v] * b[v];
                na  += (double)a[v] * a[v];
                nb  += (double)b[v] * b[v];
                out_max = std::max(out_max, std::fabs((double)a[v] - b[v]));
                if (a[v] > a[t_a]) t_a = v;
                if (b[v] > b[t_b]) t_b = v;
            }
            out_cos = dot / (std::sqrt(na * nb) + 1e-12);
        };
        double cos_rr = 0, max_rr = 0, cos_sim = 0, max_err = 0;
        int tr1 = 0, tr2 = 0, top_ref = 0, top_mac = 0;
        cmp_logits(l_ref, l_ref2, cos_rr, max_rr, tr1, tr2);
        cmp_logits(l_ref, l_mac, cos_sim, max_err, top_ref, top_mac);
        printf("[verify-macro] std-vs-std: cos=%.6f max_err=%.5f top1=%d vs %d\n", cos_rr, max_rr, tr1, tr2);
        printf("[verify-macro] N=%d | std(M=64)=%.1f ms (%.1f tok/s, miss=%llu, ssd=%.1fms) vs macro=%.1f ms (%.1f tok/s, %.2fx, miss=%llu, ssd=%.1fms) | cos=%.6f max_err=%.5f top1=%d vs %d\n",
               verify_macro_n,
               ref_ms, verify_macro_n * 1000.0 / ref_ms, (unsigned long long)s_ref.expert_misses, s_ref.ssd_wait_ms,
               mac_ms, verify_macro_n * 1000.0 / mac_ms, ref_ms / std::max(0.1, mac_ms), (unsigned long long)s_mac.expert_misses, s_mac.ssd_wait_ms,
               cos_sim, max_err, top_ref, top_mac);
        return (cos_sim > 0.9995 && top_ref == top_mac) ? 0 : 1;
    }

    // CLI Benchmark / Multimodal Verification Mode
    std::string user_text = prompt;
    if (!cli_image_path.empty() && user_text.find("[IMG]") == std::string::npos) {
        user_text = "[IMG]\n" + user_text;
    }
    std::string full_prompt = user_text;
    if (!raw_prompt) {
        std::vector<ChatMessage> msgs = { { "user", user_text, "", "", {} } };
        full_prompt = format_nemochonk_prompt(msgs, "", effort, enable_think);
    }
    std::vector<int32_t> toks = eng.model.tokenizer.encode(full_prompt, raw_prompt && full_prompt.rfind("<s>", 0) != 0, true);

    GenRequest req{};
    req.prompt_tokens = toks;
    if (!cli_image_path.empty()) {
        std::vector<uint8_t> raw = read_binary_file(cli_image_path);
        if (raw.empty()) {
            fprintf(stderr, "[cli] ERROR: Cannot read image file %s\n", cli_image_path.c_str());
            return 1;
        }
        std::string verr;
        auto emb = eng.vision.encode_or_get(raw, 0, verr);
        if (!emb) {
            fprintf(stderr, "[cli] ERROR: Vision encode failed: %s\n", verr.c_str());
            return 1;
        }
        req.images.push_back(emb);
        if (!mm::expand_images(req.prompt_tokens, req.images, req.vis_lookup, verr)) {
            fprintf(stderr, "[cli] ERROR: Image expansion failed: %s\n", verr.c_str());
            return 1;
        }
    }

    printf("[cli] Prompt (%zu tokens, fmt=%s, ioring=%s): ",
           req.prompt_tokens.size(),
           eng.model.is_v3_compact ? "NCH3" : (eng.model.is_v2_col_w2 ? "NCH2" : "NCH1"),
           eng.model.store.stats().using_ioring ? "on" : "off");
    for (size_t i = 0; i < std::min<size_t>(req.prompt_tokens.size(), 24); ++i) printf("%d ", req.prompt_tokens[i]);
    if (req.prompt_tokens.size() > 24) printf("...");
    printf("\n");
    fflush(stdout);

    if (dump_logits > 0) {
        const int V = (int)eng.model.hdr.cfg.vocab_size;
        std::vector<float> logits(V);
        if (eng.state.max_ctx == 0) eng.state.init(eng.ctx_size);
        eng.state.reset();
        const VisEmbLookup* vis = req.vis_lookup.by_id.empty() ? nullptr : &req.vis_lookup;
        eng.model.forward_batch(*eng.pool, eng.state, eng.scratch, req.prompt_tokens.data(), (int)req.prompt_tokens.size(),
                                logits.data(), 1, nullptr, false, true, vis, dump_logits);
        std::vector<std::pair<float, int32_t>> top;
        top.reserve(V);
        for (int v = 0; v < V; ++v) top.push_back({ logits[v], v });
        std::partial_sort(top.begin(), top.begin() + std::min(dump_logits, V), top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("[cli] Top-%d logits:\n", dump_logits);
        for (int i = 0; i < std::min(dump_logits, V); ++i) {
            printf("  #%d id=%6d logit=%8.4f piece='%s'\n", i + 1, top[i].second, top[i].first,
                   eng.model.tokenizer.decode_token(top[i].second, false).c_str());
        }
        return 0;
    }

    req.max_tokens = max_tokens;
    req.sample.temperature = temp;
    req.is_chat = !raw_prompt;
    req.enable_thinking = enable_think;

    eng.model.prof.enabled = profile;
    int total_runs = prompt2.empty() ? warm_runs : 2;
    for (int run = 0; run < total_runs; ++run) {
        if (run == 1 && !prompt2.empty()) {
            std::string fp2 = prompt2;
            if (!raw_prompt) {
                std::vector<ChatMessage> m2 = { { "user", prompt2, "", "", {} } };
                fp2 = format_nemochonk_prompt(m2, "", effort, enable_think);
            }
            req.prompt_tokens = eng.model.tokenizer.encode(fp2, raw_prompt && fp2.rfind("<s>", 0) != 0, true);
            req.images.clear();
            req.vis_lookup.by_id.clear();
            eng.prefix_store.clear();
            eng.suffix_cache.history_enabled = false;
        } else if (total_runs > 1 && run > 0) {
            eng.prefix_store.clear();
        }
        if (total_runs > 1) printf("\n=== RUN %d / %d ===\n", run + 1, total_runs);
        eng.model.prof.reset();
        eng.model.split_lm.stat_calls = eng.model.split_lm.stat_rows_eval = eng.model.split_lm.stat_surv_total = 0;
        if (run == 0) printf("--- OUTPUT ---\n");
        GenMetrics gm = eng.generate(req, [&](int32_t, const std::string& piece) -> bool {
            if (run == 0) { fwrite(piece.data(), 1, piece.size(), stdout); fflush(stdout); }
            return true;
        });
        printf("\n--- BENCHMARK (run %d) ---\n", run + 1);
        double ptps = gm.prompt_ms > 0.01 ? (gm.prompt_n * 1000.0 / gm.prompt_ms) : 0.0;
        double gtps = gm.predicted_ms > 0.01 ? (gm.predicted_n * 1000.0 / gm.predicted_ms) : 0.0;
        printf("Prompt   : %d tok in %.1f ms (%.2f tok/s)\n", gm.prompt_n, gm.prompt_ms, ptps);
        printf("Generate : %d tok in %.1f ms (%.2f tok/s)\n", gm.predicted_n, gm.predicted_ms, gtps);
        printf("Spec     : %d / %d accepted (%.1f%%)\n", gm.spec_accepted, gm.spec_proposed,
               gm.spec_proposed > 0 ? 100.0 * gm.spec_accepted / gm.spec_proposed : 0.0);
        printf("Cache    : %.1f%% hit | active=%u/%u | SSD wait %.1f ms | lookahead %llu/%llu | s3(prom %llu, ev %llu) | embL1 %llu/%llu | NPU q*=%d%%/%d%% dispatches %llu\n",
               gm.expert_hit_pct,
               eng.model.store.active_slots(), eng.model.store.num_slots(),
               gm.ssd_wait_ms,
               (unsigned long long)eng.model.store.stats().lookahead_hits,
               (unsigned long long)eng.model.store.stats().lookahead_issued,
               (unsigned long long)eng.model.store.stats().s3_promotions,
               (unsigned long long)eng.model.store.stats().s3_prob_evicts,
               (unsigned long long)eng.model.store.stats().emb_l1_hits,
               (unsigned long long)(eng.model.store.stats().emb_l1_hits + eng.model.store.stats().emb_l1_misses),
               eng.model.q_star_m1, eng.model.q_star_m4,
               (unsigned long long)gm.npu_dispatches);
        if (profile) {
            const auto& p = eng.model.prof;
            double dsa_prune = p.dsa_pages_total > 0 ? (100.0 * p.dsa_pages_pruned / p.dsa_pages_total) : 0.0;
            printf("Profile  : gdp_proj=%.1f gdp_rec=%.1f gdp_wo=%.1f | mqa_proj=%.1f mqa_attn=%.1f (dsa_prune=%.1f%%) mqa_wo=%.1f\n",
                   p.gdp_proj_ms, p.gdp_rec_ms, p.gdp_wo_ms, p.mqa_proj_ms, p.mqa_attn_ms, dsa_prune, p.mqa_wo_ms);
            printf("         : dense_ffn=%.1f shared=%.1f router=%.1f (pf_issue=%.1f) routed_moe=%.1f npu_wait=%.1f lm_head=%.1f\n",
                   p.dense_ffn_ms, p.shared_exp_ms, p.router_ms - p.prefetch_ms, p.prefetch_ms, p.routed_exp_ms, p.npu_wait_ms, p.lm_head_ms);
            if (eng.model.split_lm.ready && eng.model.split_lm.stat_calls > 0) {
                printf("         : head2_avg_surv=%.1f / %.0f (%.3f%%, calls=%llu)\n",
                       (double)eng.model.split_lm.stat_surv_total / eng.model.split_lm.stat_calls,
                       (double)eng.model.split_lm.stat_rows_eval / eng.model.split_lm.stat_calls,
                       100.0 * (double)eng.model.split_lm.stat_surv_total / std::max<uint64_t>(1, eng.model.split_lm.stat_rows_eval),
                       (unsigned long long)eng.model.split_lm.stat_calls);
            }
            printf("         : mtp_draft=%.1f (mtp_lmhead=%.1f) mtp_commit=%.1f rollback=%.1f | spec_obs=[%llu,%llu,%llu,%llu] ms=[%.0f,%.0f,%.0f,%.0f]\n",
                   p.mtp_draft_ms, p.mtp_lmhead_ms, p.mtp_commit_ms, p.rollback_ms,
                   (unsigned long long)eng.spec_ctrl.step_obs[0], (unsigned long long)eng.spec_ctrl.step_obs[1],
                   (unsigned long long)eng.spec_ctrl.step_obs[2], (unsigned long long)eng.spec_ctrl.step_obs[3],
                   eng.spec_ctrl.step_ms[0], eng.spec_ctrl.step_ms[1], eng.spec_ctrl.step_ms[2], eng.spec_ctrl.step_ms[3]);
        }
    }
    if (!save_heat_path.empty()) {
        if (eng.model.store.save_heatmap(save_heat_path)) {
            printf("[cli] Saved expert heatmap to %s\n", save_heat_path.c_str());
        }
    }
    return 0;
}
