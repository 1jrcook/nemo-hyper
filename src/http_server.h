#pragma once
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <deque>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <thread>
#include <functional>
#include <chrono>
#include <algorithm>
#include <unordered_set>
#include "nemo_model.h"
#include "spec_mtp.h"
#include "spec_ctrl.h"
#include "prefix_store.h"
#include "chat_nemochonk.h"
#include "sampler.h"
#include "mm_nemo.h"

// ============================================================================
// Multi-Slot Continuous Batching OpenAI / llama.cpp-Compatible HTTP + SSE
// Server for nemo-hyper v2 (JR LocalChat + Multi-Agent + Native Vision!)
//
// Features:
//   - True -np N (default 4, up to 8) Simultaneous Streaming Continuous Batching:
//       * Lazy per-slot allocation (Slot 0 on boot; Slots 1..N-1 on demand ->
//         0 MB extra RAM for single-chat workloads!)
//       * Shared single-pass HTP0 / MoE / LM-head forward_batch_multi() across
//         all active decode slots with isolated per-slot GDP & Paged FP8 KV
//       * Multi-Slot MTP speculative decoding for 1..3 concurrent slots using
//         Exact Lossless Leviathan Rejection Sampling (ICML 2023)
//       * Sarathi interleaved chunked prefill (--decode-share 0.5) so a new
//         long prompt NEVER freezes live streaming chats
//       * Instant client-disconnect cancellation freeing slots on the next tick
//   - Native Pixtral / Mistral-3+ Multimodal Vision (.nchv sidecar):
//       * OpenAI image_url (data:image/...;base64) + detail (low/auto/high)
//       * Lazy load + 256 MB LRU encoded-image cache + automatic idle unload
//       * Negative content-hashed pseudo-IDs -> full PrefixStore & slot reuse!
// ============================================================================

namespace nch {

struct ServerConfig {
    std::string alias                 = "NemoChonk-Nano-95B";
    int         ctx_size              = 32768;
    int         max_slots             = 4;     // -np (1..8)
    double      decode_share          = 0.5;   // Sarathi fairness between decode & prefill
    int         prefill_chunk         = 128;   // Max chunk when no decode overlaps (4..128)
    int         macro_prefill_m       = 1024;  // FreeToken Full-Layer Macro-Prefill chunk (0=off, 512..2048)
    int         interleaved_chunk     = 32;    // Capped prefill chunk while decode slots are live
    size_t      prefix_cache_mb       = 512;   // Shared CoW PrefixStore RAM budget (leaves max RAM for hot MoE experts!)
    size_t      prefix_min_free_mb    = 1536;  // Free-RAM safety floor (evicts older prefixes BEFORE trimming hot experts!)
    std::string ctx_cache_dir;                 // Optional NVMe `.nchctx` disk context cache directory
    std::string heatmap_path;                  // Optional explicit nemo_heat.bin path (auto-defaulted in --serve!)
    double      ctx_cache_gb          = 12.0;  // Max disk cache LRU size in GB
    int         mtp_shortlist         = 17384; // 1000 special + top 16384 BPE ranks
    std::string spec_mode             = "auto";
    int         draft_rows            = 3;
    bool        enable_lookahead      = true;
    bool        enable_gpu            = true;  // v4.0 Default ON: Driver 32.0.187.1 Native UMA + q8_v3 Tri-Engine (--no-gpu fallback)!
    std::string mmproj_path;
    int64_t     vision_max_pixels     = 2371600; // 1540 x 1540
    int64_t     vision_default_pixels = 784000;  // ~1000 merged tokens
    size_t      vision_cache_mb       = 256;
    int         vision_idle_s         = 90;      // Unload ~1.1 GB Pixtral BF16 weights after 90s idle & reclaim hot expert slots!
    bool        vision_eager          = false;
    std::string ablit_path;
    float       ablit_scale           = 1.0f;
};

struct ImageInput {
    std::string url;
    std::string detail; // "low", "high", "auto", or ""
    int64_t     max_pixels = 0;
};

struct GenRequest {
    std::vector<int32_t>     prompt_tokens;
    std::vector<std::shared_ptr<const mm::ImageEmbed>> images;
    VisEmbLookup             vis_lookup;
    int                      max_tokens = 2048;
    SampleParams             sample{};
    std::vector<std::string> stops;
    bool                     is_chat = false;
    bool                     enable_thinking = true;
    int                      reasoning_budget_tokens = -1; // -1 = unlimited, 0 = off, >0 = force [/THINK]
    bool                     return_progress = false;
    std::string              slot_hint; // Optional sticky slot affinity key (e.g. "lead", "agent_client-success", "verifier")
};

struct GenMetrics {
    int      prompt_n = 0;
    int      cached_n = 0;
    double   prompt_ms = 0.0;
    int      predicted_n = 0;
    double   predicted_ms = 0.0;
    int      spec_proposed = 0;
    int      spec_accepted = 0;
    int      slot_id = 0;
    double   expert_hit_pct = 0.0;
    double   ssd_wait_ms = 0.0;
    uint64_t npu_dispatches = 0;
};

// ---- Minimal JSON Escaping & Parsing for OpenAI HTTP API ----
static inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf;
                } else {
                    out.push_back((char)c);
                }
        }
    }
    return out;
}

struct MiniJson {
    const char* p; const char* end;
    void ws() { while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p; }
    bool eat(char c) { ws(); if (p < end && *p == c) { ++p; return true; } return false; }
    static uint32_t hex4(const char* s) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s[i]; v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
        }
        return v;
    }
    static void utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o.push_back((char)cp);
        else if (cp < 0x800) { o.push_back((char)(0xC0|(cp>>6))); o.push_back((char)(0x80|(cp&0x3F))); }
        else if (cp < 0x10000) { o.push_back((char)(0xE0|(cp>>12))); o.push_back((char)(0x80|((cp>>6)&0x3F))); o.push_back((char)(0x80|(cp&0x3F))); }
        else { o.push_back((char)(0xF0|(cp>>18))); o.push_back((char)(0x80|((cp>>12)&0x3F))); o.push_back((char)(0x80|((cp>>6)&0x3F))); o.push_back((char)(0x80|(cp&0x3F))); }
    }
    bool is_num() {
        ws();
        return p < end && ((*p >= '0' && *p <= '9') || *p == '-' || *p == '+');
    }
    std::string str() {
        ws();
        if (p >= end || *p != '"') { skip(); return ""; }
        ++p; std::string o;
        while (p < end && *p != '"') {
            if (*p == '\\' && p + 1 < end) {
                ++p; char e = *p++;
                switch (e) {
                    case '"': o+='"'; break; case '\\': o+='\\'; break; case '/': o+='/'; break;
                    case 'b': o+='\b'; break; case 'f': o+='\f'; break; case 'n': o+='\n'; break;
                    case 'r': o+='\r'; break; case 't': o+='\t'; break;
                    case 'u': if (p+4<=end) {
                        uint32_t cp = hex4(p); p += 4;
                        if (cp>=0xD800 && cp<=0xDBFF && p+6<=end && p[0]=='\\' && p[1]=='u') {
                            uint32_t lo = hex4(p+2);
                            if (lo>=0xDC00 && lo<=0xDFFF) { p += 6; cp = 0x10000 + (((cp-0xD800)<<10)|(lo-0xDC00)); }
                        }
                        utf8(o, cp);
                    } break;
                    default: o += e; break;
                }
            } else o.push_back(*p++);
        }
        if (p < end && *p == '"') ++p;
        return o;
    }
    double num() {
        ws();
        if (!is_num()) { skip(); return 0.0; }
        const char* st = p;
        if (p < end && (*p == '-' || *p == '+')) ++p;
        while (p < end && ((*p >= '0' && *p <= '9') || *p == '.' || *p == 'e' || *p == 'E' || *p == '-' || *p == '+')) ++p;
        return std::strtod(std::string(st, p - st).c_str(), nullptr);
    }
    bool boolean() {
        ws();
        if (p + 4 <= end && std::memcmp(p, "true", 4) == 0) { p += 4; return true; }
        if (p + 5 <= end && std::memcmp(p, "false", 5) == 0) { p += 5; return false; }
        skip(); return false;
    }
    std::string raw_value() {
        ws(); const char* st = p; skip(); return std::string(st, p - st);
    }
    void skip() {
        ws(); if (p >= end) return;
        char c = *p;
        if (c == '"') { str(); }
        else if (c == '{') {
            ++p; if (eat('}')) return;
            while (p < end) {
                const char* before = p;
                skip(); eat(':'); skip();
                if (eat(',')) continue;
                eat('}'); break;
                if (p == before) break;
            }
        } else if (c == '[') {
            ++p; if (eat(']')) return;
            while (p < end) {
                const char* before = p;
                skip();
                if (eat(',')) continue;
                eat(']'); break;
                if (p == before) break;
            }
        } else {
            while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\r' && *p != '\n') ++p;
        }
    }
};

// ---- Low-level Winsock2 Helpers ----
static inline bool net_send_all(SOCKET s, const char* data, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        int n = send(s, data + sent, (int)std::min<size_t>(len - sent, 65536), 0);
        if (n <= 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static inline bool net_send_str(SOCKET s, const std::string& str) {
    return net_send_all(s, str.data(), str.size());
}

static inline bool net_client_disconnected(SOCKET s) {
    if (s == INVALID_SOCKET) return false;
    fd_set rfds;
    FD_ZERO(&rfds);
    FD_SET(s, &rfds);
    timeval tv{0, 0};
    int r = select(0, &rfds, nullptr, nullptr, &tv);
    if (r > 0) {
        char peek = 0;
        int n = recv(s, &peek, 1, MSG_PEEK);
        if (n <= 0) return true;
    }
    return false;
}

static inline void net_send_json(SOCKET s, int code, const std::string& body) {
    const char* reason = (code == 200) ? "OK" : (code == 400 ? "Bad Request" : (code == 404 ? "Not Found" : "Error"));
    std::string hdr = "HTTP/1.1 " + std::to_string(code) + " " + reason + "\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Access-Control-Allow-Headers: *\r\n"
        "Content-Length: " + std::to_string(body.size()) + "\r\n"
        "Connection: close\r\n\r\n";
    net_send_str(s, hdr);
    net_send_str(s, body);
}

static inline std::string format_timings_json(const GenMetrics& gm) {
    char buf[512];
    double ptps = gm.prompt_ms > 0.01 ? (std::max(1, gm.prompt_n - gm.cached_n) * 1000.0 / gm.prompt_ms) : 0.0;
    double gtps = gm.predicted_ms > 0.01 ? (gm.predicted_n * 1000.0 / gm.predicted_ms) : 0.0;
    snprintf(buf, sizeof(buf),
        "{\"prompt_n\":%d,\"prompt_ms\":%.2f,\"prompt_per_second\":%.2f,"
        "\"predicted_n\":%d,\"predicted_ms\":%.2f,\"predicted_per_second\":%.2f,"
        "\"cache_n\":%d,\"cached_n\":%d,\"slot_id\":%d,\"expert_hit_pct\":%.1f,\"ssd_wait_ms\":%.2f}",
        gm.prompt_n, gm.prompt_ms, ptps, gm.predicted_n, gm.predicted_ms, gtps,
        gm.cached_n, gm.cached_n, gm.slot_id, gm.expert_hit_pct, gm.ssd_wait_ms);
    return buf;
}

// ============================================================================
// Active Request & Lazy Per-Slot Continuous Batching Engine
// ============================================================================
struct ActiveRequest {
    GenRequest  gen{};
    SOCKET      cli = INVALID_SOCKET;
    bool        stream = false;
    bool        alive  = true;

    // v3.4 Pre-Warmed Agent Pin Mode & v4.3 Context MMU Absorb Mode
    bool        pin_only     = false;
    std::string pin_id;
    std::string parent_id;
    std::string tier         = "L0";
    bool        persist_disk = true;
    bool        pin_ok       = false;
    int         pin_tokens   = 0;
    int         pin_cached   = 0;
    uint64_t    pin_bytes    = 0;
    double      pin_ms       = 0.0;

    // v4.3 Context MMU: optional auto-expel of an ephemeral L2 scratch branch when generation completes
    bool        expel_after  = false;
    std::string expel_state_id;

    // Optional programmatic callbacks (for CLI / tests without sockets)
    std::function<bool(int32_t, const std::string&)> on_token;
    std::function<bool(int, int)>                    on_progress;

    // Output / completion state
    NemoStreamSplitter splitter;
    std::string        acc_reasoning;
    std::string        acc_content;
    std::string        finish_reason = "stop";
    GenMetrics         metrics{};

    // Synchronization for waiting HTTP handler thread
    std::mutex              done_mu;
    std::condition_variable done_cv;
    bool                    done = false;

    void mark_done() {
        {
            std::lock_guard<std::mutex> lk(done_mu);
            done = true;
        }
        done_cv.notify_all();
    }

    void wait_done() {
        std::unique_lock<std::mutex> lk(done_mu);
        done_cv.wait(lk, [&]() { return done; });
    }
};

struct InferenceSlot {
    enum Phase { IDLE = 0, PREFILL = 1, DECODE = 2 };

    int                          id = 0;
    Phase                        phase = IDLE;
    std::unique_ptr<NemoState>   state;
    std::unique_ptr<MtpDrafter>  mtp;
    std::shared_ptr<ActiveRequest> req;

    // Resident conversation cache for 0-ms same-slot turn continuation!
    std::vector<int32_t>         resident;
    std::vector<float>           resident_h_last;
    uint64_t                     last_use = 0;
    std::string                  owner_hint; // Sticky agent/lane affinity tag (v3.6)
    bool                         sys_anchor_saved = false;

    // Per-turn working buffers (lazily grown on first slot activation)
    Sampler                      sampler{1};
    std::vector<int32_t>         fed_tokens;  // length ALWAYS == state->cur_pos
    std::vector<int32_t>         ctx_tokens;  // prompt + emitted tokens
    std::vector<int32_t>         gen_tokens;
    std::vector<int32_t>         ctx_extra;
    std::unordered_set<int32_t>  ctx_extra_set;
    std::vector<float>           h_last;      // [3072]
    std::vector<float>           h_batch;     // [8 * 3072]
    std::vector<float>           logits;      // [max_logits_rows * V]
    int                          logits_rows_cap = 0;

    int32_t                      next_tok = -1;
    int                          pf_cursor = 0;
    int                          cached_n = 0;
    double                       pf_ms = 0.0;
    std::chrono::steady_clock::time_point t_gen0{};
    bool                         in_think = false;
    bool                         closed_think = false;
    int                          think_tok_count = 0;
    std::string                  full_text;
    int                          spec_proposed = 0;
    int                          spec_accepted = 0;

    // Lock-free telemetry for GET /slots
    std::atomic<bool>            a_processing{false};
    std::atomic<int>             a_n_decoded{0};
    std::atomic<int>             a_n_past{0};
    std::atomic<int>             a_n_prompt_processed{0};
    std::atomic<int>             a_n_prompt_total{0};
    std::atomic<int>             a_n_remain{0};

    void ensure_initialized(const NemoModel& model, int ctx_size, int mtp_shortlist) {
        if (!state) {
            state = std::make_unique<NemoState>();
            state->init(ctx_size);
        }
        if (!mtp && model.hdr.cfg.has_mtp) {
            mtp = std::make_unique<MtpDrafter>();
            mtp->init(model, ctx_size);
            mtp->shortlist_size = mtp_shortlist;
        }
        if (h_last.empty()) h_last.resize(3072, 0.0f);
        if (h_batch.empty()) h_batch.resize(8 * 3072, 0.0f);
        if (resident_h_last.empty()) resident_h_last.resize(3072, 0.0f);
    }

    void ensure_logits(int rows, int V) {
        if (rows > logits_rows_cap) {
            logits.resize((size_t)rows * V);
            logits_rows_cap = rows;
        }
    }

    void add_extra(int32_t tok, int shortlist_size) {
        if (shortlist_size > 0 && tok >= shortlist_size && ctx_extra.size() < 512) {
            if (ctx_extra_set.insert(tok).second) ctx_extra.push_back(tok);
        }
    }
};

class NemoEngine {
public:
    ServerConfig       cfg;
    NemoModel          model;
    NemoState          state;   // Primary Slot 0 alias for CLI / --dump-logits compatibility
    NemoModel::Scratch scratch;
    MtpDrafter         mtp;     // Primary MTP reference for CLI compatibility
    mm::VisionRuntime  vision;
    SuffixCache        suffix_cache;
    SpecController     spec_ctrl;
    PrefixStore        prefix_store;
    ThreadPool*        pool = nullptr;

    std::string alias = "nemo-hyper";
    int         ctx_size = 32768;
    std::mutex  infer_mu;

    // Live cumulative telemetry
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> total_gen_tokens{0};
    std::atomic<bool>     is_processing{false};
    std::atomic<double>   last_gen_tps{0.0};
    std::atomic<double>   last_prompt_tps{0.0};
    std::atomic<uint64_t> shared_prefill_waves{0};

    // Multi-slot continuous batching state
    std::vector<std::unique_ptr<InferenceSlot>> slots_;

    bool init(const std::string& model_path, int n_threads, int ctx,
              double ram_budget_gb, const std::string& run_in,
              bool enable_npu, const std::string& npu_dir, int npu_min_m, int npu_split,
              int prefill_chunk, const std::string& spec_mode, int draft_rows,
              const ServerConfig* scfg = nullptr)
    {
        if (scfg) cfg = *scfg;
        ctx_size = std::clamp(ctx, 2048, 1048576); // v3 unlocks native 256K / 512K / 1M context!
        cfg.ctx_size = ctx_size;
        cfg.max_slots = std::clamp(cfg.max_slots, 1, 8);
        cfg.decode_share = std::clamp(cfg.decode_share, 0.0, 1.0);
        cfg.prefill_chunk = std::clamp(prefill_chunk, 4, 128);
        cfg.macro_prefill_m = (cfg.macro_prefill_m >= 512) ? std::clamp(cfg.macro_prefill_m, 512, 2048) : 0;
        if (!cfg.alias.empty() && alias == "nemo-hyper") alias = cfg.alias;
        else cfg.alias = alias;

        // Configure native Pixtral vision sidecar (with v3 Elastic MEM_DECOMMIT hooks so text-only runs
        // keep maximum hot MoE experts while Vision trims exact 3.8 GB on demand and reclaims when idle!)
        std::string vpath = cfg.mmproj_path;
        if (vpath.empty()) {
            std::string base = model_path;
            for (const char* ext : { ".gguf", ".nch3", ".nch2", ".nch" }) {
                size_t el = std::strlen(ext);
                if (base.size() > el && _stricmp(base.c_str() + base.size() - el, ext) == 0) {
                    base = base.substr(0, base.size() - el);
                    break;
                }
            }
            std::string sib = base + ".nchv";
            if (GetFileAttributesA(sib.c_str()) != INVALID_FILE_ATTRIBUTES) {
                vpath = sib;
            }
        }
        if (!vpath.empty()) {
            vision.max_pixels         = cfg.vision_max_pixels;
            vision.default_pixels     = cfg.vision_default_pixels;
            vision.cache_budget_bytes = cfg.vision_cache_mb * (1024ULL * 1024ULL);
            vision.idle_unload_s      = cfg.vision_idle_s;
            vision.threads            = n_threads;
            // v3.2: Evict excess PrefixStore RAM first, then trim ExpertStore ONLY to 2.0 GB free
            // (Pixtral BF16 is ~1.1 GB -> saves ~750-900 hot expert slots vs v3.1's 4.2 GB over-trim!).
            vision.on_before_load     = [this]() { request_elastic_trim(2.0); };
            vision.on_after_unload    = [this]() { request_elastic_reclaim(); };
            std::string verr;
            if (vision.configure(vpath, cfg.vision_eager, verr)) {
                printf("[nemo-hyper] Vision ready (%s, %s load, elastic-RAM, max_px=%lld, idle=%ds)\n",
                       vpath.c_str(), cfg.vision_eager ? "eager" : "lazy",
                       (long long)vision.max_pixels, vision.idle_unload_s);
            } else {
                fprintf(stderr, "[nemo-hyper] WARNING: Vision sidecar %s unavailable: %s\n", vpath.c_str(), verr.c_str());
            }
        }

        pool = new ThreadPool(n_threads);
        model.prefill_chunk    = cfg.prefill_chunk;
        model.macro_prefill_m  = cfg.macro_prefill_m;
        model.enable_lookahead = cfg.enable_lookahead;
        // v3 Elastic ExpertStore trims on demand when Vision loads or 256K-1M KV grows;
        // only reserve 0.5 GB baseline headroom in auto-fit mode (not explicit --ram-budget-gb!).
        const double baseline_headroom_gb = (ram_budget_gb <= 0.0 && vision.ready() && !cfg.vision_eager) ? 0.5 : 0.0;
        if (!model.load(model_path, ram_budget_gb, run_in, enable_npu, npu_dir, npu_min_m, npu_split, baseline_headroom_gb, cfg.enable_gpu, cfg.ablit_path, cfg.ablit_scale)) {
            return false;
        }

        // When disk .nchctx cache is enabled on tight 18-22 GB budgets, cap RAM PrefixStore at 192 MB
        // so spilled checkpoints stay warm on NVMe while preserving +320 MB (+96 hot experts) of RAM!
        size_t eff_prefix_mb = cfg.prefix_cache_mb;
        if (!cfg.ctx_cache_dir.empty() && ram_budget_gb > 0.0 && ram_budget_gb <= 22.0 && eff_prefix_mb == 512) {
            eff_prefix_mb = 192;
        }
        prefix_store.max_bytes      = eff_prefix_mb * (1024ULL * 1024ULL);
        prefix_store.min_free_bytes = cfg.prefix_min_free_mb * (1024ULL * 1024ULL);
        if (!cfg.ctx_cache_dir.empty()) {
            std::string pdir = cfg.ctx_cache_dir;
            if (model.ablit_hash != 0) {
                char hbuf[32];
                snprintf(hbuf, sizeof(hbuf), "\\ablit_%08x", (unsigned)(model.ablit_hash & 0xffffffffULL));
                pdir += hbuf;
            }
            prefix_store.configure_disk_cache(pdir, cfg.ctx_cache_gb);
            heatmap_path_ = cfg.heatmap_path.empty() ? (pdir + "\\nemo_heat.bin") : cfg.heatmap_path;
        } else if (!cfg.heatmap_path.empty()) {
            heatmap_path_ = cfg.heatmap_path;
        }
        if (!model.store.full_in_ram() && run_in != "disk") {
            std::string load_heat = heatmap_path_;
            if (!load_heat.empty() && GetFileAttributesA(load_heat.c_str()) == INVALID_FILE_ATTRIBUTES &&
                !cfg.ctx_cache_dir.empty() && cfg.heatmap_path.empty()) {
                std::string fallback_heat = cfg.ctx_cache_dir + "\\nemo_heat.bin";
                if (GetFileAttributesA(fallback_heat.c_str()) != INVALID_FILE_ATTRIBUTES) {
                    load_heat = fallback_heat;
                }
            }
            warm_ranked_ = model.store.load_heatmap_ranked(load_heat);
            warm_cursor_ = 0;
            warm_done_logged_ = false;
        }

        spec_ctrl.mode      = SpecController::parse_mode(spec_mode);
        spec_ctrl.max_mtp_k = std::clamp(draft_rows, 1, 3);

        // Create N logical slots; allocate ONLY Slot 0 on boot (Slots 1..N-1 allocated lazily!)
        slots_.clear();
        slots_.reserve(cfg.max_slots);
        for (int i = 0; i < cfg.max_slots; ++i) {
            auto sl = std::make_unique<InferenceSlot>();
            sl->id = i;
            slots_.push_back(std::move(sl));
        }
        slots_[0]->ensure_initialized(model, ctx_size, cfg.mtp_shortlist);
        return true;
    }

    void save_heatmap_now() {
        if (!heatmap_path_.empty()) {
            model.store.save_heatmap(heatmap_path_);
            last_heat_save_toks_ = total_gen_tokens.load(std::memory_order_relaxed);
        }
    }

    ~NemoEngine() {
        stop_scheduler();
        save_heatmap_now();
        delete pool;
        pool = nullptr;
    }

    void start_scheduler() {
        if (sched_running_.exchange(true)) return;
        sched_stop_.store(false, std::memory_order_release);
        sched_thread_ = std::thread([this]() { scheduler_loop(); });
    }

    void stop_scheduler() {
        if (!sched_running_.exchange(false)) return;
        sched_stop_.store(true, std::memory_order_release);
        sched_cv_.notify_all();
        if (sched_thread_.joinable()) sched_thread_.join();
    }

    void submit_request(std::shared_ptr<ActiveRequest> r) {
        if (parked_.load(std::memory_order_acquire)) {
            parked_.store(false, std::memory_order_release);
            elastic_reclaim_.store(true, std::memory_order_release);
        }
        {
            std::lock_guard<std::mutex> lk(queue_mu_);
            pending_queue_.push_back(std::move(r));
        }
        sched_cv_.notify_one();
    }

    // v3.4 Baton Hibernate: save all resident slot states + RAM prefix snapshots (>=256 tok) + heatmap to NVMe!
    struct HibernateResult {
        int      saved_snapshots = 0;
        uint64_t saved_bytes     = 0;
        double   elapsed_ms      = 0.0;
    };
    struct ParkResult {
        bool     parked           = false;
        uint32_t decommitted      = 0;
        double   freed_gb         = 0.0;
        int      saved_snapshots  = 0;
        uint64_t saved_bytes      = 0;
        double   elapsed_ms       = 0.0;
    };
    struct WakeResult {
        bool     parked    = false;
        uint32_t reclaimed = 0;
        double   elapsed_ms = 0.0;
    };

    HibernateResult run_hibernate_on_sched_locked() {
        auto t0 = std::chrono::steady_clock::now();
        for (auto& sl : slots_) {
            if (sl && sl->state && sl->phase == InferenceSlot::IDLE &&
                sl->resident.size() >= 256 && sl->state->cur_pos == (int)sl->resident.size())
            {
                prefix_store.save(sl->resident, *sl->state, sl->mtp.get(), true);
            }
        }
        auto rep = prefix_store.hibernate_all_to_disk(256);
        save_heatmap_now();
        HibernateResult res{};
        res.saved_snapshots = rep.saved;
        res.saved_bytes     = rep.bytes;
        res.elapsed_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[warm] Hibernated %d snapshot(s) (%.1f MB) + heatmap to NVMe in %.1f ms\n",
               res.saved_snapshots, res.saved_bytes / (1024.0 * 1024.0), res.elapsed_ms);
        fflush(stdout);
        return res;
    }

    ParkResult run_park_on_sched_locked(double target_gb) {
        auto t0 = std::chrono::steady_clock::now();
        auto hb = run_hibernate_on_sched_locked();
        prefix_store.evict_to_bytes(0);
        // Release resident slot KV pages so they can be restored from NVMe on wake!
        for (auto& sl : slots_) {
            if (sl && sl->phase == InferenceSlot::IDLE && sl->state) {
                sl->state->reset();
                if (sl->mtp) sl->mtp->reset();
                sl->resident.clear();
            }
        }
        uint32_t min_keep = 64;
        if (target_gb > 0.0 && model.hdr.expert_blob_bytes > 0) {
            double fixed_gb = std::max(0.5, (model.hdr.tier0_size / 1e9));
            double exp_gb = std::max(0.0, target_gb - fixed_gb);
            min_keep = std::max<uint32_t>(32, (uint32_t)(exp_gb * 1e9 / (double)model.hdr.expert_blob_bytes));
        }
        uint32_t want = (model.store.active_slots() > min_keep) ? (model.store.active_slots() - min_keep) : 0;
        uint32_t decomm = model.store.trim_slots(want, min_keep);
        parked_.store(true, std::memory_order_release);
        ParkResult pr{};
        pr.parked          = true;
        pr.decommitted     = decomm;
        pr.freed_gb        = (double)decomm * (double)model.hdr.expert_blob_bytes / 1e9;
        pr.saved_snapshots = hb.saved_snapshots;
        pr.saved_bytes     = hb.saved_bytes;
        pr.elapsed_ms      = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[warm] Soft-parked engine: decommitted %u slabs (%.2f GB freed), saved %d snapshots in %.1f ms\n",
               pr.decommitted, pr.freed_gb, pr.saved_snapshots, pr.elapsed_ms);
        fflush(stdout);
        return pr;
    }

    WakeResult run_wake_on_sched_locked() {
        auto t0 = std::chrono::steady_clock::now();
        parked_.store(false, std::memory_order_release);
        uint32_t rec = model.store.reclaim_committed_slots(2.5, 3.1, 2048);
        if (rec > 0) trigger_live_rewarm_after_reclaim();
        WakeResult wr{};
        wr.parked     = false;
        wr.reclaimed  = rec;
        wr.elapsed_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        printf("[warm] Woke engine: reclaimed %u expert slabs in %.1f ms (streaming hot experts in background)\n",
               wr.reclaimed, wr.elapsed_ms);
        fflush(stdout);
        return wr;
    }

    HibernateResult request_hibernate(int timeout_ms = 2500) {
        if (!sched_running_.load(std::memory_order_acquire)) return run_hibernate_on_sched_locked();
        std::unique_lock<std::mutex> lk(elastic_mu_);
        hib_req_ = true;
        hib_done_ = false;
        sched_cv_.notify_one();
        elastic_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return hib_done_; });
        return last_hib_;
    }

    ParkResult request_park(double target_gb = 4.0, int timeout_ms = 3000) {
        if (!sched_running_.load(std::memory_order_acquire)) return run_park_on_sched_locked(target_gb);
        std::unique_lock<std::mutex> lk(elastic_mu_);
        park_target_gb_ = target_gb;
        park_req_ = true;
        park_done_ = false;
        sched_cv_.notify_one();
        elastic_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return park_done_; });
        return last_park_;
    }

    WakeResult request_wake(int timeout_ms = 2000) {
        if (!sched_running_.load(std::memory_order_acquire)) return run_wake_on_sched_locked();
        std::unique_lock<std::mutex> lk(elastic_mu_);
        wake_req_ = true;
        wake_done_ = false;
        sched_cv_.notify_one();
        elastic_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() { return wake_done_; });
        return last_wake_;
    }

    bool is_parked() const { return parked_.load(std::memory_order_acquire); }

    int active_slot_count() const {
        int c = 0;
        for (const auto& sl : slots_) {
            if (sl->a_processing.load(std::memory_order_relaxed)) ++c;
        }
        return c;
    }

    // Encode attached images and expand `[IMG]` placeholders in `prompt_tokens`
    bool prepare_multimodal(std::vector<int32_t>& prompt_tokens,
                            const std::vector<ImageInput>& img_inputs,
                            std::vector<std::shared_ptr<const mm::ImageEmbed>>& out_imgs,
                            VisEmbLookup& out_vis,
                            std::string& err)
    {
        out_imgs.clear();
        out_vis.by_id.clear();
        if (img_inputs.empty()) return true;
        if (!vision.ready()) {
            err = "This model does not have a vision sidecar (.nchv) configured. Run nemo-pack --pack-vision first.";
            return false;
        }
        out_imgs.reserve(img_inputs.size());
        for (const auto& inp : img_inputs) {
            std::vector<uint8_t> raw;
            if (!mm::image_bytes_from_url(inp.url, raw, err)) return false;
            int64_t req_px = inp.max_pixels;
            if (req_px <= 0) {
                if (inp.detail == "low")       req_px = 262144;
                else if (inp.detail == "high") req_px = vision.max_pixels;
                else                           req_px = vision.default_pixels;
            }
            auto emb = vision.encode_or_get(raw, req_px, err);
            if (!emb) return false;
            out_imgs.push_back(std::move(emb));
        }
        return mm::expand_images(prompt_tokens, out_imgs, out_vis, err,
                                 (int32_t)vision.meta.image_token_id,
                                 (int32_t)vision.meta.image_break_token_id,
                                 (int32_t)vision.meta.image_end_token_id);
    }

    // Synchronous single-request generation driver (used by CLI benchmarks!)
    // Upgraded to Exact Lossless Leviathan Speculative Rejection Sampling + Vision!
    GenMetrics generate(const GenRequest& req,
                        const std::function<bool(int32_t, const std::string&)>& on_token,
                        std::string* out_finish_reason = nullptr,
                        const std::function<bool(int, int)>& on_prompt_progress = nullptr)
    {
        std::lock_guard<std::mutex> lk(infer_mu);
        struct ProcGuard {
            std::atomic<bool>& flag;
            explicit ProcGuard(std::atomic<bool>& f) : flag(f) { flag.store(true, std::memory_order_relaxed); }
            ~ProcGuard() { flag.store(false, std::memory_order_relaxed); }
        } proc_guard(is_processing);

        total_requests.fetch_add(1, std::memory_order_relaxed);
        GenMetrics gm{};
        if (out_finish_reason) *out_finish_reason = "stop";
        if (req.prompt_tokens.empty()) return gm;
        if (state.max_ctx == 0) {
            state.init(ctx_size);
            mtp.init(model, ctx_size);
            mtp.shortlist_size = cfg.mtp_shortlist;
        }

        const auto& prompt = req.prompt_tokens;
        const VisEmbLookup* vis = req.vis_lookup.by_id.empty() ? nullptr : &req.vis_lookup;
        const int V = (int)model.hdr.cfg.vocab_size;
        std::vector<float> logits((size_t)8 * V);
        std::vector<float> h_last(3072);
        std::vector<float> h_batch((size_t)8 * 3072);

        model.store.mutable_stats().reset_counters();
        uint64_t npu_before = model.npu.dispatches;

        // 1. Prefix State Restore
        auto tp0 = std::chrono::steady_clock::now();
        int cached = prefix_store.restore_longest_prefix(prompt, state, &mtp);
        if (cached == 0) {
            state.reset();
            mtp.reset();
        }
        gm.prompt_n = (int)prompt.size();
        gm.cached_n = cached;

        // 2. Chunked / FreeToken Full-Layer Macro-Prefill + Semantic Anchor Checkpointing
        int rem_start = cached;
        int total_p = (int)prompt.size();
        std::vector<float> chunk_h;
        bool used_macro = false;
        if (on_prompt_progress && (cached > 0 || total_p >= 64)) {
            if (!on_prompt_progress(rem_start, total_p)) return gm;
        }

        while (rem_start < total_p) {
            int rem = total_p - rem_start;
            bool do_macro = (model.macro_prefill_m >= 512 && rem >= 512);
            int chunk = do_macro ? std::min(model.macro_prefill_m, rem)
                                 : std::min(model.prefill_chunk, rem);
            // Align chunk end on reusable system+tools boundary (`[/MODEL_SETTINGS]`) when convenient
            if (rem_start == 0 && chunk >= 256) {
                int anc = find_system_anchor_in_range(prompt, 64, chunk - 1);
                if (anc > 0 && (total_p - anc) >= 64) chunk = anc;
            }
            bool run_macro = (do_macro && chunk >= 512);
            if (!run_macro && chunk > model.prefill_chunk) {
                chunk = std::min(model.prefill_chunk, rem);
            }
            bool is_last_chunk = (rem_start + chunk == total_p);
            chunk_h.resize((size_t)chunk * 3072);

            const int lm_tk = Sampler::sample_lm_topk(req.sample);
            const float lm_df = Sampler::sample_delta_floor(req.sample);
            const int32_t* p_fids = nullptr; int p_fn = 0;
            if (req.sample.repeat_penalty != 1.0f && !prompt.empty()) {
                int st = std::max(0, (int)prompt.size() - req.sample.repeat_last_n);
                p_fids = prompt.data() + st; p_fn = (int)prompt.size() - st;
            }
            if (run_macro) {
                used_macro = true;
                model.forward_prefill_macro(*pool, state, scratch,
                                            prompt.data() + rem_start, chunk,
                                            is_last_chunk ? logits.data() : nullptr,
                                            chunk_h.data(), vis,
                                            [&](int bid, int nb) {
                                                if (on_prompt_progress && (bid % 2 == 0 || bid == nb)) {
                                                    int approx = rem_start + (chunk * bid) / std::max(1, nb);
                                                    on_prompt_progress(std::min(approx, total_p), total_p);
                                                }
                                            }, lm_tk, p_fids, p_fn, req.sample.repeat_penalty, lm_df);
            } else {
                bool cache_prefill = (chunk <= 8) || (model.store.active_slots() >= 4096);
                model.forward_batch(*pool, state, scratch,
                                    prompt.data() + rem_start, chunk,
                                    is_last_chunk ? logits.data() : nullptr,
                                    is_last_chunk ? 1 : 0,
                                    chunk_h.data(), false, cache_prefill, vis,
                                    lm_tk, p_fids, p_fn, req.sample.repeat_penalty, lm_df);
                if (state.cur_pos >= 16384 && (state.cur_pos & 16383) < chunk) {
                    handle_memory_pressure(2.0);
                }
            }

            if (mtp.ready && spec_ctrl.mode != SpecMode::None) {
                int mtp_cnt = is_last_chunk ? (chunk - 1) : chunk;
                for (int mo = 0; mo < mtp_cnt; mo += 128) {
                    int mc = std::min(128, mtp_cnt - mo);
                    mtp.commit_kv_batch(*pool, model, scratch, chunk_h.data() + (size_t)mo * 3072,
                                        prompt.data() + rem_start + mo + 1, rem_start + mo, mc, vis);
                }
            }
            if (is_last_chunk) {
                std::memcpy(h_last.data(), chunk_h.data() + (size_t)(chunk - 1) * 3072, 3072 * sizeof(float));
            }
            int prev_pos = rem_start;
            rem_start += chunk;

            // Zero-KV-cost CoW Semantic Anchor at system/tools boundaries or every 32K milestone!
            if (!is_last_chunk && rem_start < ctx_size - 64 &&
                (is_semantic_anchor_end(prompt, rem_start) || (rem_start / 32768) > (prev_pos / 32768)))
            {
                std::vector<int32_t> pref(prompt.begin(), prompt.begin() + rem_start);
                prefix_store.save(pref, state, &mtp, true);
            }
            if (on_prompt_progress && !on_prompt_progress(rem_start, total_p)) {
                if (used_macro) model.store.release_macro_buffers();
                return gm;
            }
        }
        if (used_macro) model.store.release_macro_buffers();
        auto tp1 = std::chrono::steady_clock::now();
        gm.prompt_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();

        if (total_p >= 8 && total_p < ctx_size - 64) {
            prefix_store.save(prompt, state, &mtp, is_semantic_anchor_end(prompt, total_p) || total_p >= 32768);
        }

        // 3. Autoregressive + Lossless Leviathan Speculative Decode Loop
        Sampler sampler(req.sample.seed);
        std::vector<int32_t> ctx_tokens = prompt;
        std::vector<int32_t> gen_tokens;
        gen_tokens.reserve(req.max_tokens);
        suffix_cache.reset_request();

        std::vector<int32_t> ctx_extra;
        std::unordered_set<int32_t> ctx_extra_set;
        auto add_extra = [&](int32_t tok) {
            if (mtp.shortlist_size > 0 && tok >= mtp.shortlist_size && ctx_extra.size() < 512) {
                if (ctx_extra_set.insert(tok).second) ctx_extra.push_back(tok);
            }
        };
        for (int32_t t : prompt) add_extra(t);

        bool in_think_state = false;
        bool closed_think_state = !req.enable_thinking;
        int  think_tok_count = 0;

        int32_t next_tok = sampler.sample(logits.data(), V, req.sample, ctx_tokens);
        std::string full_text;

        auto emit_token = [&](int32_t tok) -> bool {
            if (model.tokenizer.is_eos(tok)) return false;
            if (tok == TekkenTokenizer::TOK_THINK) in_think_state = true;
            else if (tok == TekkenTokenizer::TOK_THINK_END) { in_think_state = false; closed_think_state = true; }
            else if (in_think_state) ++think_tok_count;
            gen_tokens.push_back(tok);
            ctx_tokens.push_back(tok);
            add_extra(tok);
            std::string piece = model.tokenizer.decode_token(tok, false);
            full_text += piece;
            if (!on_token(tok, piece)) return false;
            for (const auto& s : req.stops) {
                if (!s.empty() && full_text.size() >= s.size() &&
                    full_text.compare(full_text.size() - s.size(), s.size(), s) == 0) {
                    return false;
                }
            }
            return (int)gen_tokens.size() < req.max_tokens && state.cur_pos < ctx_size - 8;
        };

        auto tg0 = std::chrono::steady_clock::now();
        bool alive = emit_token(next_tok);

        while (alive) {
            auto step_t0 = std::chrono::steady_clock::now();
            bool near_think_cap = (req.reasoning_budget_tokens > 0 && in_think_state && !closed_think_state &&
                                   think_tok_count + 4 >= req.reasoning_budget_tokens);
            bool hit_think_cap  = (req.reasoning_budget_tokens > 0 && in_think_state && !closed_think_state &&
                                   think_tok_count >= req.reasoning_budget_tokens);

            auto prop = suffix_cache.propose(ctx_tokens, 6);
            SpecDecision dec = spec_ctrl.decide(mtp.ready, prop.count, prop.token_prob);
            if (near_think_cap) { dec.source = SpecSource::None; dec.k = 0; }

            if (dec.source == SpecSource::None || dec.k <= 0 || state.cur_pos + dec.k + 2 >= ctx_size) {
                double ssd_b = model.store.stats().ssd_wait_ms;
                int trunk_pos = state.cur_pos;
                int mtp_prev_pos = trunk_pos - 1;
                if (mtp.ready && spec_ctrl.mode != SpecMode::None && mtp.committed_pos <= mtp_prev_pos) {
                    mtp.commit_kv(*pool, model, scratch, h_last.data(), next_tok, mtp_prev_pos, vis);
                }
                const int32_t* fids = nullptr; int fn = 0;
                if (req.sample.repeat_penalty != 1.0f && !ctx_tokens.empty()) {
                    int st = std::max(0, (int)ctx_tokens.size() - req.sample.repeat_last_n);
                    fids = ctx_tokens.data() + st; fn = (int)ctx_tokens.size() - st;
                }
                const int d_tk = Sampler::sample_lm_topk(req.sample);
                const float d_df = Sampler::sample_delta_floor(req.sample);
                model.forward_batch(*pool, state, scratch, &next_tok, 1,
                                    logits.data(), 1, h_last.data(), false, true, vis,
                                    d_tk, fids, fn, req.sample.repeat_penalty, d_df);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
                double ssd_d = model.store.stats().ssd_wait_ms - ssd_b;
                spec_ctrl.record_outcome(SpecSource::None, 0, 0, ms, ssd_d, model.store.empty_slot_estimate() == 0);
                next_tok = hit_think_cap ? TekkenTokenizer::TOK_THINK_END
                                         : sampler.sample(logits.data(), V, req.sample, ctx_tokens);
                alive = emit_token(next_tok);
            } else {
                double ssd_b = model.store.stats().ssd_wait_ms;
                int K = dec.k;
                int32_t batch_toks[8];
                SampleDist draft_dists[8];
                float draft_probs[8]{};
                bool has_dists = false;
                batch_toks[0] = next_tok;

                int trunk_pos = state.cur_pos;
                int mtp_base  = trunk_pos - 1;
                if (dec.source == SpecSource::Mtp) {
                    if (spec_ctrl.should_confidence_gate()) {
                        auto gate = [&](int d, float p_k, double cum_p, double e_prev) {
                            return spec_ctrl.accept_draft_confidence(d, p_k, cum_p, e_prev);
                        };
                        K = mtp.draft_with_dist_gated(*pool, model, scratch, h_last.data(), next_tok, mtp_base, K,
                                                      req.sample, sampler, ctx_tokens, batch_toks + 1, draft_dists,
                                                      draft_probs, gate, &ctx_extra, vis);
                    } else {
                        K = mtp.draft_with_dist_gated(*pool, model, scratch, h_last.data(), next_tok, mtp_base, K,
                                                      req.sample, sampler, ctx_tokens, batch_toks + 1, draft_dists,
                                                      draft_probs, nullptr, &ctx_extra, vis);
                    }
                    has_dists = true;
                } else {
                    for (int k = 0; k < K; ++k) batch_toks[1 + k] = prop.tokens[k];
                    if (mtp.ready && mtp.committed_pos <= mtp_base) {
                        mtp.commit_kv(*pool, model, scratch, h_last.data(), next_tok, mtp_base, vis);
                    }
                }

                if (K <= 0) {
                    // Confidence gate rejected uncertain depth-0 draft -> fast M=1 trunk pass (zero rollback!)
                    const int32_t* fids = nullptr; int fn = 0;
                    if (req.sample.repeat_penalty != 1.0f && !ctx_tokens.empty()) {
                        int st = std::max(0, (int)ctx_tokens.size() - req.sample.repeat_last_n);
                        fids = ctx_tokens.data() + st; fn = (int)ctx_tokens.size() - st;
                    }
                    const int d_tk = Sampler::sample_lm_topk(req.sample);
                    const float d_df = Sampler::sample_delta_floor(req.sample);
                    model.forward_batch(*pool, state, scratch, &next_tok, 1,
                                        logits.data(), 1, h_last.data(), false, true, vis,
                                        d_tk, fids, fn, req.sample.repeat_penalty, d_df);
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
                    double ssd_d = model.store.stats().ssd_wait_ms - ssd_b;
                    spec_ctrl.record_outcome(SpecSource::None, 0, 0, ms, ssd_d, model.store.empty_slot_estimate() == 0);
                    next_tok = hit_think_cap ? TekkenTokenizer::TOK_THINK_END
                                             : sampler.sample(logits.data(), V, req.sample, ctx_tokens);
                    alive = emit_token(next_tok);
                } else {
                    const int M = 1 + K;
                    std::vector<int32_t> f_ext;
                    const int32_t* fids = nullptr; int fn = 0;
                    if (req.sample.repeat_penalty != 1.0f) {
                        int st = std::max(0, (int)ctx_tokens.size() - req.sample.repeat_last_n);
                        f_ext.assign(ctx_tokens.begin() + st, ctx_tokens.end());
                        for (int k = 0; k < K; ++k) f_ext.push_back(batch_toks[1 + k]);
                        fids = f_ext.data(); fn = (int)f_ext.size();
                    }
                    const int d_tk = Sampler::sample_lm_topk(req.sample);
                    const float d_df = Sampler::sample_delta_floor(req.sample);
                    model.forward_batch(*pool, state, scratch, batch_toks, M,
                                        logits.data(), M, h_batch.data(), true, true, vis,
                                        d_tk, fids, fn, req.sample.repeat_penalty, d_df);

                    int n_accepted = 0;
                    int32_t bonus_tok = -1;
                    for (int i = 0; i < K; ++i) {
                        int32_t out_t = -1;
                        bool acc = sampler.verify_speculative(
                            logits.data() + (size_t)i * V, V, req.sample, ctx_tokens,
                            batch_toks[1 + i], has_dists ? &draft_dists[i] : nullptr, out_t);
                        if (acc) {
                            n_accepted++;
                            if (!emit_token(out_t)) { alive = false; break; }
                        } else {
                            bonus_tok = out_t;
                            break;
                        }
                    }
                    if (alive && bonus_tok < 0) {
                        bonus_tok = sampler.sample(logits.data() + (size_t)K * V, V, req.sample, ctx_tokens);
                    }

                    int n_kept = 1 + n_accepted;
                    model.rollback_spec(*pool, state, trunk_pos, n_kept);

                    if (mtp.ready && n_accepted > 0) {
                        if (n_accepted == 1) {
                            mtp.commit_kv(*pool, model, scratch, h_batch.data(), batch_toks[1], trunk_pos, vis);
                        } else {
                            mtp.commit_kv_batch(*pool, model, scratch, h_batch.data(), batch_toks + 1, trunk_pos, n_accepted, vis);
                        }
                    }
                    std::memcpy(h_last.data(), h_batch.data() + (size_t)n_accepted * 3072, 3072 * sizeof(float));

                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - step_t0).count();
                    double ssd_d = model.store.stats().ssd_wait_ms - ssd_b;
                    gm.spec_proposed += K;
                    gm.spec_accepted += n_accepted;
                    spec_ctrl.record_outcome(dec.source, K, n_accepted, ms, ssd_d, model.store.empty_slot_estimate() == 0);
                    if (dec.source == SpecSource::Mtp && has_dists) {
                        spec_ctrl.observe_confidence(K, n_accepted, draft_probs);
                    }
                    if (dec.source == SpecSource::Lookup) {
                        suffix_cache.observe(K, n_accepted, prop.window, prop.from_history);
                    }

                    if (alive && bonus_tok >= 0) {
                        next_tok = bonus_tok;
                        alive = emit_token(next_tok);
                    }
                }
            }
        }

        auto tg1 = std::chrono::steady_clock::now();
        gm.predicted_n  = (int)gen_tokens.size();
        gm.predicted_ms = std::chrono::duration<double, std::milli>(tg1 - tg0).count();
        if (out_finish_reason && gm.predicted_n >= req.max_tokens) *out_finish_reason = "length";

        suffix_cache.record_output(gen_tokens);
        total_gen_tokens.fetch_add((uint64_t)gm.predicted_n, std::memory_order_relaxed);
        if (gm.predicted_ms > 0.1) last_gen_tps.store(gm.predicted_n * 1000.0 / gm.predicted_ms, std::memory_order_relaxed);
        if (gm.prompt_ms > 0.1)    last_prompt_tps.store(std::max(1, gm.prompt_n - gm.cached_n) * 1000.0 / gm.prompt_ms, std::memory_order_relaxed);

        const auto& cs = model.store.stats();
        uint64_t tot_e = cs.expert_hits + cs.expert_misses;
        gm.expert_hit_pct = tot_e > 0 ? (100.0 * (double)cs.expert_hits / (double)tot_e) : 100.0;
        gm.ssd_wait_ms    = cs.ssd_wait_ms;
        gm.npu_dispatches = model.npu.dispatches - npu_before;
        return gm;
    }

    // Pure static prefix-anchor helpers (public for unit tests!)
    static bool is_semantic_anchor_end(const std::vector<int32_t>& toks, int len) {
        if (len < 16 || len > (int)toks.size()) return false;
        int32_t t = toks[(size_t)(len - 1)];
        return t == TekkenTokenizer::TOK_SYS_END
            || t == TekkenTokenizer::TOK_TOOLS_END
            || t == TekkenTokenizer::TOK_SETTINGS_END
            || t == TekkenTokenizer::TOK_INST_END
            || t == TekkenTokenizer::TOK_TOOL_RES_END;
    }

    // Find the static system+tools+settings anchor inside [lo, hi] (exclusive end indices).
    // Stops at the first `[/MODEL_SETTINGS]` before `[INST]` so multi-chunk system prompts (>1024 tok)
    // AND split static/dynamic system prompts always checkpoint cleanly at the static boundary!
    static int find_system_anchor_in_range(const std::vector<int32_t>& toks, int lo, int hi) {
        int lim = std::min(hi, (int)toks.size());
        int first_settings_end = 0;
        int best_sys = 0;
        for (int i = std::max(1, lo); i <= lim; ++i) {
            int32_t t = toks[(size_t)(i - 1)];
            if (t == TekkenTokenizer::TOK_INST) break;
            if (t == TekkenTokenizer::TOK_SETTINGS_END) {
                first_settings_end = i;
                break;
            }
            if (t == TekkenTokenizer::TOK_TOOLS_END || t == TekkenTokenizer::TOK_SYS_END) {
                best_sys = i;
            }
        }
        return first_settings_end > 0 ? first_settings_end : best_sys;
    }

    // Check whether position `pos` has already crossed the prompt's leading static system anchor
    // (or entered user `[INST]` turns, meaning no further system anchor exists ahead).
    static bool has_passed_system_anchor(const std::vector<int32_t>& toks, int pos) {
        int lim = std::min(pos, (int)toks.size());
        for (int i = 0; i < lim; ++i) {
            int32_t t = toks[(size_t)i];
            if (t == TekkenTokenizer::TOK_SETTINGS_END || t == TekkenTokenizer::TOK_INST) return true;
        }
        return false;
    }

    // Clamp a prefill chunk to land cleanly on:
    //   1. Any static system/tools/settings anchor (even when >1024 tokens across multiple chunks!)
    //   2. `[/INST]` right before trailing `[THINK]` (thinking ON) OR `[THINK][/THINK]` (thinking OFF)
    //      so multi-turn conversations & tool loops hit 100% of prior KV+SSM state in < 1 ms!
    static int adjust_prefill_chunk(const InferenceSlot& sl, const std::vector<int32_t>& prompt, int proposed) {
        const int total_p = (int)prompt.size();
        int chunk = proposed;
        if (!sl.sys_anchor_saved && chunk >= 1) {
            int lo = std::max(64, sl.pf_cursor + 1);
            int hi = sl.pf_cursor + chunk;
            if (hi >= lo) {
                int anc = find_system_anchor_in_range(prompt, lo, hi);
                if (anc > sl.pf_cursor && anc < total_p) {
                    chunk = anc - sl.pf_cursor;
                }
            }
        }
        if (sl.pf_cursor + chunk == total_p && total_p >= 64) {
            if (chunk >= 2 &&
                prompt[total_p - 1] == TekkenTokenizer::TOK_THINK &&
                prompt[total_p - 2] == TekkenTokenizer::TOK_INST_END)
            {
                chunk -= 1;
            } else if (chunk >= 3 &&
                       prompt[total_p - 1] == TekkenTokenizer::TOK_THINK_END &&
                       prompt[total_p - 2] == TekkenTokenizer::TOK_THINK &&
                       prompt[total_p - 3] == TekkenTokenizer::TOK_INST_END)
            {
                chunk -= 2;
            }
        }
        return chunk;
    }

    // Plan one single-slot prefill step cleanly:
    //   - Runs FreeToken Macro-Prefill (`run_macro=true`, SUB_M=64) when `do_macro && chunk >= 512`.
    //   - Whenever a system anchor (`[SYSTEM_PROMPT_END]`/`[/MODEL_SETTINGS]`) or `[/INST][THINK]`
    //     boundary trims a macro chunk below 512, re-clamps strictly to `batch_cap` (<= prefill_chunk)
    //     so `forward_batch` NEVER receives an oversized M > prefill_chunk while still landing
    //     on the exact semantic anchor on the subsequent chunk!
    struct SinglePrefillPlan {
        int  chunk     = 0;
        bool run_macro = false;
    };
    static SinglePrefillPlan plan_single_prefill_chunk(
        const InferenceSlot& sl, const std::vector<int32_t>& prompt,
        int macro_prefill_m, int prefill_chunk, int interleaved_chunk, bool interleaved)
    {
        const int total_p = (int)prompt.size();
        const int rem = std::max(0, total_p - sl.pf_cursor);
        if (rem <= 0) return { 0, false };
        const int batch_cap = std::max(1, interleaved ? std::min(prefill_chunk, interleaved_chunk) : prefill_chunk);
        const bool do_macro = (!interleaved && macro_prefill_m >= 512 && rem >= 512);
        const int max_chunk = do_macro ? macro_prefill_m : batch_cap;
        int chunk = adjust_prefill_chunk(sl, prompt, std::min(max_chunk, rem));
        const bool run_macro = (do_macro && chunk >= 512);
        if (!run_macro && chunk > batch_cap) {
            chunk = adjust_prefill_chunk(sl, prompt, std::min(batch_cap, rem));
            if (chunk > batch_cap) chunk = batch_cap;
        }
        return { chunk, run_macro };
    }

private:

    void handle_memory_pressure(double min_free_gb) {
        // v3.2: Always evict older RAM PrefixStore snapshots BEFORE decommitting hot MoE experts!
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms) && ((double)ms.ullAvailPhys / 1e9) < min_free_gb) {
            prefix_store.evict_to_bytes(160ULL * 1024 * 1024);
        }
        model.store.trim_for_memory_pressure(min_free_gb);
    }

    void trigger_live_rewarm_after_reclaim() {
        auto live_ranked = model.store.build_live_heat_ranked();
        if (!live_ranked.empty()) {
            warm_ranked_ = std::move(live_ranked);
            warm_cursor_ = 0;
            warm_done_logged_ = false;
        }
    }

    void request_elastic_trim(double min_free_gb) {
        if (!sched_running_.load(std::memory_order_acquire)) {
            handle_memory_pressure(min_free_gb);
            return;
        }
        std::unique_lock<std::mutex> lk(elastic_mu_);
        elastic_trim_gb_ = std::max(elastic_trim_gb_, min_free_gb);
        sched_cv_.notify_one();
        elastic_cv_.wait_for(lk, std::chrono::milliseconds(500), [&]() { return elastic_trim_gb_ <= 0.0; });
    }

    void request_elastic_reclaim() {
        if (!sched_running_.load(std::memory_order_acquire)) {
            if (model.store.reclaim_committed_slots(2.5, 3.1, 256) > 0) {
                trigger_live_rewarm_after_reclaim();
            }
            return;
        }
        elastic_reclaim_.store(true, std::memory_order_release);
        sched_cv_.notify_one();
    }

    std::mutex                                 queue_mu_;
    std::condition_variable                    sched_cv_;
    std::deque<std::shared_ptr<ActiveRequest>> pending_queue_;
    std::thread                                sched_thread_;
    std::atomic<bool>                          sched_running_{false};
    std::atomic<bool>                          sched_stop_{false};
    std::mutex                                 elastic_mu_;
    std::condition_variable                    elastic_cv_;
    double                                     elastic_trim_gb_ = 0.0;
    std::atomic<bool>                          elastic_reclaim_{false};
    std::atomic<bool>                          parked_{false};
    bool                                       hib_req_ = false, hib_done_ = false;
    bool                                       park_req_ = false, park_done_ = false;
    double                                     park_target_gb_ = 4.0;
    bool                                       wake_req_ = false, wake_done_ = false;
    HibernateResult                            last_hib_{};
    ParkResult                                 last_park_{};
    WakeResult                                 last_wake_{};
    uint64_t                                   use_counter_ = 0;
    double                                     sched_dec_ms_ = 0.0;
    double                                     sched_pf_ms_ = 0.0;

    // Emit SSE delta chunks for a chat slot
    bool emit_chat_sse(ActiveRequest& r, const std::string& dr, const std::string& dc,
                       const std::vector<StreamToolDelta>& tds)
    {
        if (r.cli == INVALID_SOCKET) return true;
        const std::string esc_alias = json_escape(alias);
        if (!dr.empty() || !dc.empty()) {
            std::string delta = "{";
            if (!dr.empty()) delta += "\"reasoning_content\":\"" + json_escape(dr) + "\"";
            if (!dc.empty()) {
                if (delta.size() > 1) delta += ",";
                delta += "\"content\":\"" + json_escape(dc) + "\"";
            }
            delta += "}";
            std::string ev = "data: {\"id\":\"chatcmpl-nemo\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                             esc_alias + "\",\"choices\":[{\"index\":0,\"delta\":" + delta + ",\"finish_reason\":null}]}\n\n";
            if (!net_send_str(r.cli, ev)) { r.alive = false; return false; }
        }
        for (const auto& td : tds) {
            std::string tcj;
            if (td.is_header) {
                tcj = "[{\"index\":" + std::to_string(td.index) +
                      ",\"id\":\"" + json_escape(td.id) +
                      "\",\"type\":\"function\",\"function\":{\"name\":\"" + json_escape(td.name) +
                      "\",\"arguments\":\"\"}}]";
            } else if (!td.arguments_delta.empty()) {
                tcj = "[{\"index\":" + std::to_string(td.index) +
                      ",\"function\":{\"arguments\":\"" + json_escape(td.arguments_delta) + "\"}}]";
            } else {
                continue;
            }
            std::string ev = "data: {\"id\":\"chatcmpl-nemo\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                             esc_alias + "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":" + tcj +
                             "},\"finish_reason\":null}]}\n\n";
            if (!net_send_str(r.cli, ev)) { r.alive = false; return false; }
        }
        return true;
    }

    void send_slot_progress(InferenceSlot& sl, int processed, int total) {
        sl.a_n_prompt_processed.store(processed, std::memory_order_relaxed);
        sl.a_n_past.store(processed, std::memory_order_relaxed);
        auto& r = *sl.req;
        if (!r.alive) return;
        if (r.on_progress && !r.on_progress(processed, total)) { r.alive = false; return; }
        if (r.stream && r.cli != INVALID_SOCKET && (r.gen.return_progress || total >= 256)) {
            std::string ev = "data: {\"id\":\"chatcmpl-nemo\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                             json_escape(alias) + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":null}],"
                             "\"prompt_progress\":{\"processed\":" + std::to_string(processed) +
                             ",\"total\":" + std::to_string(total) + "}}\n\n";
            if (!net_send_str(r.cli, ev) || net_client_disconnected(r.cli)) r.alive = false;
        }
    }

    // Emit one newly sampled/verified token for slot `sl`. Returns false when generation should end.
    bool slot_emit_token(InferenceSlot& sl, int32_t tok) {
        auto& r = *sl.req;
        if (!r.alive) return false;
        if (model.tokenizer.is_eos(tok)) return false;

        if (tok == TekkenTokenizer::TOK_THINK) sl.in_think = true;
        else if (tok == TekkenTokenizer::TOK_THINK_END) { sl.in_think = false; sl.closed_think = true; }
        else if (sl.in_think) ++sl.think_tok_count;

        sl.gen_tokens.push_back(tok);
        sl.ctx_tokens.push_back(tok);
        sl.add_extra(tok, sl.mtp ? sl.mtp->shortlist_size : 0);

        std::string piece = model.tokenizer.decode_token(tok, false);
        sl.full_text += piece;

        sl.a_n_decoded.store((int)sl.gen_tokens.size(), std::memory_order_relaxed);
        sl.a_n_past.store(sl.state->cur_pos, std::memory_order_relaxed);
        sl.a_n_remain.store(std::max(0, r.gen.max_tokens - (int)sl.gen_tokens.size()), std::memory_order_relaxed);

        if (r.on_token) {
            if (!r.on_token(tok, piece)) { r.alive = false; return false; }
        }
        if (r.cli != INVALID_SOCKET) {
            if (r.gen.is_chat) {
                std::string dr, dc;
                std::vector<StreamToolDelta> tds;
                r.splitter.feed_token(tok, piece, dr, dc, tds);
                if (r.stream) {
                    if (!emit_chat_sse(r, dr, dc, tds)) return false;
                } else {
                    r.acc_reasoning += dr;
                    r.acc_content   += dc;
                }
            } else {
                r.acc_content += piece;
                if (r.stream) {
                    if (!net_send_str(r.cli, "data: {\"content\":\"" + json_escape(piece) + "\",\"stop\":false}\n\n")) {
                        r.alive = false;
                        return false;
                    }
                }
            }
        }

        for (const auto& s : r.gen.stops) {
            if (!s.empty() && sl.full_text.size() >= s.size() &&
                sl.full_text.compare(sl.full_text.size() - s.size(), s.size(), s) == 0) {
                return false;
            }
        }
        if ((int)sl.gen_tokens.size() >= r.gen.max_tokens) {
            r.finish_reason = "length";
            return false;
        }
        if (sl.state->cur_pos >= ctx_size - 8) {
            r.finish_reason = "length";
            return false;
        }
        return true;
    }

    void finish_slot(InferenceSlot& sl, bool send_response) {
        auto r = sl.req;
        if (r) {
            double gen_ms = (!sl.gen_tokens.empty())
                ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - sl.t_gen0).count()
                : 0.0;
            const auto& cs = model.store.stats();
            uint64_t tot_e = cs.expert_hits + cs.expert_misses;

            GenMetrics gm{};
            gm.prompt_n       = (int)r->gen.prompt_tokens.size();
            gm.cached_n       = sl.cached_n;
            gm.prompt_ms      = sl.pf_ms;
            gm.predicted_n    = (int)sl.gen_tokens.size();
            gm.predicted_ms   = gen_ms;
            gm.spec_proposed  = sl.spec_proposed;
            gm.spec_accepted  = sl.spec_accepted;
            gm.slot_id        = sl.id;
            gm.expert_hit_pct = tot_e > 0 ? (100.0 * (double)cs.expert_hits / (double)tot_e) : 100.0;
            gm.ssd_wait_ms    = cs.ssd_wait_ms;
            gm.npu_dispatches = model.npu.dispatches;
            r->metrics        = gm;

            total_requests.fetch_add(1, std::memory_order_relaxed);
            total_gen_tokens.fetch_add((uint64_t)gm.predicted_n, std::memory_order_relaxed);
            if (gm.predicted_ms > 0.1 && gm.predicted_n > 0) {
                last_gen_tps.store(gm.predicted_n * 1000.0 / gm.predicted_ms, std::memory_order_relaxed);
            }
            if (gm.prompt_ms > 0.1) {
                last_prompt_tps.store(std::max(1, gm.prompt_n - gm.cached_n) * 1000.0 / gm.prompt_ms, std::memory_order_relaxed);
            }
            if (sl.gen_tokens.size() >= 5) suffix_cache.record_output(sl.gen_tokens);

            if (send_response && r->alive && r->cli != INVALID_SOCKET) {
                const std::string esc_alias = json_escape(alias);
                if (r->gen.is_chat) {
                    std::string dr, dc;
                    std::vector<StreamToolDelta> tds;
                    r->splitter.finish(dr, dc, tds);
                    if (r->stream) {
                        emit_chat_sse(*r, dr, dc, tds);
                        if (r->splitter.has_tool_calls() && r->finish_reason != "length") {
                            r->finish_reason = "tool_calls";
                        }
                        net_send_str(r->cli,
                            "data: {\"id\":\"chatcmpl-nemo\",\"object\":\"chat.completion.chunk\",\"model\":\"" +
                            esc_alias + "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" +
                            r->finish_reason + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(gm.prompt_n) +
                            ",\"completion_tokens\":" + std::to_string(gm.predicted_n) + ",\"total_tokens\":" +
                            std::to_string(gm.prompt_n + gm.predicted_n) + "},\"timings\":" + format_timings_json(gm) + "}\n\n");
                        net_send_str(r->cli, "data: [DONE]\n\n");
                    } else {
                        r->acc_reasoning += dr;
                        r->acc_content   += dc;
                        const auto& tcalls = r->splitter.tool_calls();
                        if (!tcalls.empty() && r->finish_reason != "length") r->finish_reason = "tool_calls";
                        std::string msg = "{\"role\":\"assistant\",\"content\":\"" + json_escape(r->acc_content) + "\"";
                        if (!r->acc_reasoning.empty()) msg += ",\"reasoning_content\":\"" + json_escape(r->acc_reasoning) + "\"";
                        if (!tcalls.empty()) {
                            msg += ",\"tool_calls\":[";
                            for (size_t i = 0; i < tcalls.size(); ++i) {
                                if (i) msg += ",";
                                msg += "{\"id\":\"" + json_escape(tcalls[i].id) + "\",\"type\":\"function\",\"function\":{\"name\":\"" +
                                       json_escape(tcalls[i].name) + "\",\"arguments\":\"" + json_escape(tcalls[i].arguments_json) + "\"}}";
                            }
                            msg += "]";
                        }
                        msg += "}";
                        std::string resp = "{\"id\":\"chatcmpl-nemo\",\"object\":\"chat.completion\",\"model\":\"" +
                                           esc_alias + "\",\"choices\":[{\"index\":0,\"message\":" + msg +
                                           ",\"finish_reason\":\"" + r->finish_reason + "\"}],\"usage\":{\"prompt_tokens\":" +
                                           std::to_string(gm.prompt_n) + ",\"completion_tokens\":" + std::to_string(gm.predicted_n) +
                                           ",\"total_tokens\":" + std::to_string(gm.prompt_n + gm.predicted_n) +
                                           "},\"timings\":" + format_timings_json(gm) + "}";
                        net_send_json(r->cli, 200, resp);
                    }
                } else {
                    if (r->stream) {
                        net_send_str(r->cli, "data: {\"content\":\"\",\"stop\":true,\"timings\":" + format_timings_json(gm) + "}\n\n");
                    } else {
                        net_send_json(r->cli, 200, "{\"content\":\"" + json_escape(r->acc_content) +
                                      "\",\"stop\":true,\"timings\":" + format_timings_json(gm) + "}");
                    }
                }
            }
        }

        // Preserve exact live resident state for 0-ms same-slot next-turn continuation!
        if (sl.state && (int)sl.fed_tokens.size() == sl.state->cur_pos && sl.state->cur_pos > 0) {
            sl.resident = sl.fed_tokens;
            std::memcpy(sl.resident_h_last.data(), sl.h_last.data(), 3072 * sizeof(float));
        } else {
            sl.resident.clear();
        }
        sl.last_use = ++use_counter_;
        sl.phase = InferenceSlot::IDLE;
        sl.req.reset();
        sl.a_processing.store(false, std::memory_order_relaxed);
        sl.a_n_decoded.store(0, std::memory_order_relaxed);
        sl.a_n_remain.store(0, std::memory_order_relaxed);

        if (r && r->expel_after && !r->expel_state_id.empty()) {
            prefix_store.expel_branch(r->expel_state_id, true);
        }

        if (r) r->mark_done();
        is_processing.store(active_slot_count() > 0, std::memory_order_relaxed);
    }

    // Admit pending requests into best available IDLE slot
    void admit_pending() {
        for (;;) {
            std::shared_ptr<ActiveRequest> r;
            {
                std::lock_guard<std::mutex> lk(queue_mu_);
                if (pending_queue_.empty()) return;
                // Check if any IDLE slot exists before popping
                bool has_idle = false;
                for (const auto& sl : slots_) if (sl->phase == InferenceSlot::IDLE) { has_idle = true; break; }
                if (!has_idle) return;
                r = std::move(pending_queue_.front());
                pending_queue_.pop_front();
            }
            if (!r) continue;
            if (r->gen.prompt_tokens.empty() || !r->alive || net_client_disconnected(r->cli)) {
                r->alive = false;
                r->mark_done();
                continue;
            }

            // Pick best IDLE slot (v3.6 sticky slot_hint affinity + prefix match):
            //   1. Longest exact strict-prefix match against `sl->resident` (0-ms state reuse!)
            //   2. Matching sticky `owner_hint` (keeps Lead / Worker / Verifier on distinct slots!)
            //   3. Unclaimed IDLE slot (empty `owner_hint`) or unallocated IDLE slot when `slot_hint` is set
            //   4. Else already-allocated IDLE slot with oldest `last_use` (LRU)
            //   5. Else first unallocated IDLE slot (lazy init!)
            int best_idx = -1;
            size_t best_res_match = 0;
            for (int i = 0; i < (int)slots_.size(); ++i) {
                auto& sl = *slots_[i];
                if (sl.phase != InferenceSlot::IDLE) continue;
                if (!sl.resident.empty() && sl.resident.size() < r->gen.prompt_tokens.size() &&
                    sl.resident.size() > best_res_match &&
                    std::memcmp(sl.resident.data(), r->gen.prompt_tokens.data(), sl.resident.size() * sizeof(int32_t)) == 0)
                {
                    best_res_match = sl.resident.size();
                    best_idx = i;
                }
            }
            if (best_idx < 0 && !r->gen.slot_hint.empty()) {
                for (int i = 0; i < (int)slots_.size(); ++i) {
                    auto& sl = *slots_[i];
                    if (sl.phase == InferenceSlot::IDLE && sl.owner_hint == r->gen.slot_hint) {
                        best_idx = i;
                        break;
                    }
                }
                if (best_idx < 0) {
                    for (int i = 0; i < (int)slots_.size(); ++i) {
                        auto& sl = *slots_[i];
                        if (sl.phase == InferenceSlot::IDLE && sl.owner_hint.empty()) {
                            best_idx = i;
                            break;
                        }
                    }
                }
            }
            if (best_idx < 0) {
                uint64_t oldest_use = UINT64_MAX;
                for (int i = 0; i < (int)slots_.size(); ++i) {
                    auto& sl = *slots_[i];
                    if (sl.phase != InferenceSlot::IDLE) continue;
                    if (sl.state && sl.last_use < oldest_use) {
                        oldest_use = sl.last_use;
                        best_idx = i;
                    }
                }
            }
            if (best_idx < 0) {
                for (int i = 0; i < (int)slots_.size(); ++i) {
                    if (slots_[i]->phase == InferenceSlot::IDLE) { best_idx = i; break; }
                }
            }

            auto& sl = *slots_[best_idx];
            if (!r->gen.slot_hint.empty()) sl.owner_hint = r->gen.slot_hint;
            sl.ensure_initialized(model, ctx_size, cfg.mtp_shortlist);
            sl.ensure_logits(1, (int)model.hdr.cfg.vocab_size);
            sl.req = r;
            sl.sampler = Sampler(r->gen.sample.seed);
            sl.gen_tokens.clear();
            sl.ctx_tokens = r->gen.prompt_tokens;
            sl.ctx_extra.clear();
            sl.ctx_extra_set.clear();
            int sl_lim = sl.mtp ? sl.mtp->shortlist_size : 0;
            for (int32_t t : r->gen.prompt_tokens) sl.add_extra(t, sl_lim);
            sl.in_think = false;
            sl.closed_think = !r->gen.enable_thinking;
            sl.think_tok_count = 0;
            sl.full_text.clear();
            sl.spec_proposed = 0;
            sl.spec_accepted = 0;
            sl.pf_ms = 0.0;
            sl.next_tok = -1;

            // Prefix restore: 0-ms resident match vs shared PrefixStore
            int cached = 0;
            if (best_res_match > 0 && sl.state->cur_pos == (int)best_res_match) {
                cached = (int)best_res_match;
                // Commit the single boundary token into MTP so MTP KV has zero gap!
                if (sl.mtp && sl.mtp->ready && spec_ctrl.mode != SpecMode::None &&
                    sl.mtp->committed_pos == cached - 1 && cached < (int)r->gen.prompt_tokens.size())
                {
                    const VisEmbLookup* vis = r->gen.vis_lookup.by_id.empty() ? nullptr : &r->gen.vis_lookup;
                    sl.mtp->commit_kv(*pool, model, scratch, sl.resident_h_last.data(),
                                      r->gen.prompt_tokens[cached], cached - 1, vis);
                }
            } else {
                cached = prefix_store.restore_longest_prefix(r->gen.prompt_tokens, *sl.state, sl.mtp.get(), r->pin_only);
                if (cached == 0) {
                    sl.state->reset();
                    if (sl.mtp) sl.mtp->reset();
                }
            }
            sl.cached_n  = cached;
            sl.pf_cursor = cached;
            sl.sys_anchor_saved = has_passed_system_anchor(r->gen.prompt_tokens, cached);
            sl.fed_tokens.assign(r->gen.prompt_tokens.begin(), r->gen.prompt_tokens.begin() + cached);

            // v3.4 / v4.3 pin_only exact hit -> save named branch (RAM CoW + optional NVMe) with 0 prefill tokens!
            if (r->pin_only && cached == (int)r->gen.prompt_tokens.size()) {
                uint64_t pbytes = 0;
                r->pin_ok     = prefix_store.save_named_branch(
                    r->pin_id, r->parent_id, r->tier, sl.fed_tokens, *sl.state, sl.mtp.get(), r->persist_disk, &pbytes);
                r->pin_tokens = cached;
                r->pin_cached = cached;
                r->pin_bytes  = pbytes;
                r->pin_ms     = 0.0;
                finish_slot(sl, false);
                continue;
            }
            sl.phase = InferenceSlot::PREFILL;

            sl.a_processing.store(true, std::memory_order_relaxed);
            sl.a_n_decoded.store(0, std::memory_order_relaxed);
            sl.a_n_past.store(cached, std::memory_order_relaxed);
            sl.a_n_prompt_processed.store(cached, std::memory_order_relaxed);
            sl.a_n_prompt_total.store((int)r->gen.prompt_tokens.size(), std::memory_order_relaxed);
            sl.a_n_remain.store(r->gen.max_tokens, std::memory_order_relaxed);
            is_processing.store(true, std::memory_order_relaxed);

            if (cached > 0 || r->gen.prompt_tokens.size() >= 64) {
                send_slot_progress(sl, cached, (int)r->gen.prompt_tokens.size());
                if (!r->alive) finish_slot(sl, false);
            }
        }
    }

    // Run ONE chunk of prompt prefill for slot `sl`:
    //   - Uses FreeToken Full-Layer Macro-Prefill (M=512..2048) when no decode slot overlaps!
    //   - Seamlessly uses Sarathi-bounded interleaved chunks (M=32) whenever live decode slots overlap!
    void step_prefill(InferenceSlot& sl, bool interleaved) {
        auto tp0 = std::chrono::steady_clock::now();
        auto& r = *sl.req;
        const auto& prompt = r.gen.prompt_tokens;
        const int total_p = (int)prompt.size();
        const SinglePrefillPlan plan = plan_single_prefill_chunk(
            sl, prompt, model.macro_prefill_m, model.prefill_chunk, cfg.interleaved_chunk, interleaved);
        const int chunk = plan.chunk;
        if (chunk <= 0) return;
        const bool is_last = (sl.pf_cursor + chunk == total_p);
        const VisEmbLookup* vis = r.gen.vis_lookup.by_id.empty() ? nullptr : &r.gen.vis_lookup;

        std::vector<float> chunk_h((size_t)chunk * 3072);
        sl.ensure_logits(1, (int)model.hdr.cfg.vocab_size);

        if (plan.run_macro) {
            model.forward_prefill_macro(*pool, *sl.state, scratch,
                                        prompt.data() + sl.pf_cursor, chunk,
                                        is_last ? sl.logits.data() : nullptr,
                                        chunk_h.data(), vis,
                                        [&](int bid, int nb) {
                                            if (bid % 2 == 0 || bid == nb) {
                                                int approx = sl.pf_cursor + (chunk * bid) / std::max(1, nb);
                                                send_slot_progress(sl, std::min(approx, total_p), total_p);
                                            }
                                        });
            if (is_last) model.store.release_macro_buffers();
        } else {
            bool cache_prefill = (chunk <= 8) || (model.store.active_slots() >= 4096);
            model.forward_batch(*pool, *sl.state, scratch,
                                prompt.data() + sl.pf_cursor, chunk,
                                is_last ? sl.logits.data() : nullptr,
                                is_last ? 1 : 0,
                                chunk_h.data(), false, cache_prefill, vis);
            if (sl.state->cur_pos >= 16384 && (sl.state->cur_pos & 16383) < chunk) {
                handle_memory_pressure(2.0);
            }
        }

        if (sl.mtp && sl.mtp->ready && spec_ctrl.mode != SpecMode::None) {
            int mtp_cnt = is_last ? (chunk - 1) : chunk;
            for (int mo = 0; mo < mtp_cnt; mo += 128) {
                int mc = std::min(128, mtp_cnt - mo);
                sl.mtp->commit_kv_batch(*pool, model, scratch, chunk_h.data() + (size_t)mo * 3072,
                                        prompt.data() + sl.pf_cursor + mo + 1, sl.pf_cursor + mo, mc, vis);
            }
        }
        int prev_cursor = sl.pf_cursor;
        sl.fed_tokens.insert(sl.fed_tokens.end(), prompt.begin() + sl.pf_cursor, prompt.begin() + sl.pf_cursor + chunk);
        sl.pf_cursor += chunk;
        if (!sl.sys_anchor_saved && has_passed_system_anchor(prompt, sl.pf_cursor)) {
            sl.sys_anchor_saved = true;
        }

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        sl.pf_ms += ms;
        if (interleaved) sched_pf_ms_ += ms;

        // Zero-KV-cost CoW Semantic Anchor at system/tools boundaries or every 32K milestone!
        if (!is_last && sl.pf_cursor < ctx_size - 64 &&
            (is_semantic_anchor_end(prompt, sl.pf_cursor) || (sl.pf_cursor / 32768) > (prev_cursor / 32768)))
        {
            prefix_store.save(sl.fed_tokens, *sl.state, sl.mtp.get(), true);
        }

        send_slot_progress(sl, sl.pf_cursor, total_p);
        if (!r.alive) {
            model.store.release_macro_buffers();
            finish_slot(sl, false);
            return;
        }

        if (is_last) {
            std::memcpy(sl.h_last.data(), chunk_h.data() + (size_t)(chunk - 1) * 3072, 3072 * sizeof(float));
            if (r.pin_only) {
                uint64_t pbytes = 0;
                r.pin_ok     = prefix_store.save_named_branch(
                    r.pin_id, r.parent_id, r.tier, prompt, *sl.state, sl.mtp.get(), r.persist_disk, &pbytes);
                r.pin_tokens = total_p;
                r.pin_cached = sl.cached_n;
                r.pin_bytes  = pbytes;
                r.pin_ms     = sl.pf_ms;
                model.store.release_macro_buffers();
                finish_slot(sl, false);
                return;
            }
            if (total_p >= 8 && total_p < ctx_size - 64) {
                prefix_store.save(prompt, *sl.state, sl.mtp.get(),
                                  is_semantic_anchor_end(prompt, total_p) || total_p >= 2048);
            }

            // Sample first output token & transition slot to DECODE!
            const int V = (int)model.hdr.cfg.vocab_size;
            sl.next_tok = sl.sampler.sample(sl.logits.data(), V, r.gen.sample, sl.ctx_tokens);
            sl.t_gen0 = std::chrono::steady_clock::now();
            sl.phase = InferenceSlot::DECODE;
            if (!slot_emit_token(sl, sl.next_tok)) {
                finish_slot(sl, true);
            }
        }
    }

    // v3.3 Multi-Slot Shared Prefill (2..8 concurrent prefilling slots in ONE shared wave!):
    //   - Uses Shortest-Remaining-First water-filling into M = model.macro_prefill_m (1024) so
    //     every active MoE expert on NVMe/RAM is read ONCE across all concurrent prefill slots
    //     and short prompts finish immediately with zero head-of-line blocking!
    void step_prefill_multi(const std::vector<InferenceSlot*>& pf_slots) {
        const int n_pf = std::min((int)pf_slots.size(), 8);
        if (n_pf <= 0) return;
        if (n_pf == 1) { step_prefill(*pf_slots[0], false); return; }

        auto tp0 = std::chrono::steady_clock::now();
        int rem_arr[8]{};
        int64_t total_rem = 0;
        for (int i = 0; i < n_pf; ++i) {
            const int tp = (int)pf_slots[i]->req->gen.prompt_tokens.size();
            rem_arr[i] = std::max(0, tp - pf_slots[i]->pf_cursor);
            total_rem += rem_arr[i];
        }
        const bool do_macro = (model.macro_prefill_m >= 512 && total_rem >= 512);
        const int  budget   = do_macro ? model.macro_prefill_m : model.prefill_chunk;

        NemoModel::SharedPrefillPlanItem plan[8]{};
        const int n_packed = NemoModel::plan_shared_prefill(
            rem_arr, n_pf, budget, plan,
            [&](int si, int proposed) -> int {
                auto& sl = *pf_slots[si];
                return adjust_prefill_chunk(sl, sl.req->gen.prompt_tokens, proposed);
            });
        if (n_packed <= 0) return;

        const int V = (int)model.hdr.cfg.vocab_size;
        BatchSlotReq       breqs[8]{};
        InferenceSlot*     packed_slots[8]{};
        int                packed_chunks[8]{};
        bool               packed_is_last[8]{};
        std::vector<float> slot_h[8];
        int total_packed = 0;

        for (int i = 0; i < n_packed; ++i) {
            auto& sl = *pf_slots[plan[i].slot_idx];
            auto& r  = *sl.req;
            const auto& prompt = r.gen.prompt_tokens;
            const int total_p  = (int)prompt.size();
            const int chunk    = plan[i].chunk;
            const bool is_last = (sl.pf_cursor + chunk == total_p);
            const VisEmbLookup* vis = r.gen.vis_lookup.by_id.empty() ? nullptr : &r.gen.vis_lookup;

            packed_slots[i]   = &sl;
            packed_chunks[i]  = chunk;
            packed_is_last[i] = is_last;
            slot_h[i].resize((size_t)chunk * 3072);
            if (is_last) sl.ensure_logits(1, V);

            breqs[i].st                 = sl.state.get();
            breqs[i].tokens             = prompt.data() + sl.pf_cursor;
            breqs[i].count              = chunk;
            breqs[i].compute_logits     = is_last ? 1 : 0;
            breqs[i].out_logits         = is_last ? sl.logits.data() : nullptr;
            breqs[i].out_h              = slot_h[i].data();
            breqs[i].save_spec_rollback = false;
            breqs[i].vis                = vis;
            total_packed += chunk;
        }

        const bool run_macro = (do_macro && total_packed > model.prefill_chunk);
        if (run_macro) {
            model.forward_prefill_macro_multi(
                *pool, scratch, breqs, n_packed,
                [&](int bid, int nb) {
                    if (bid % 2 == 0 || bid == nb) {
                        for (int i = 0; i < n_packed; ++i) {
                            auto& sl = *packed_slots[i];
                            const int tp = (int)sl.req->gen.prompt_tokens.size();
                            int approx = sl.pf_cursor + (packed_chunks[i] * bid) / std::max(1, nb);
                            send_slot_progress(sl, std::min(approx, tp), tp);
                        }
                    }
                });
        } else {
            bool cache_prefill = (total_packed <= 8) || (model.store.active_slots() >= 4096);
            model.forward_batch_multi(*pool, scratch, breqs, n_packed, cache_prefill);
            int max_pos = 0;
            for (int i = 0; i < n_packed; ++i) max_pos = std::max(max_pos, packed_slots[i]->state->cur_pos);
            if (max_pos >= 16384 && (max_pos & 16383) < total_packed) {
                handle_memory_pressure(2.0);
            }
        }

        shared_prefill_waves.fetch_add(1, std::memory_order_relaxed);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        if (ms > 0.1 && total_packed > 0) {
            last_prompt_tps.store(total_packed * 1000.0 / ms, std::memory_order_relaxed);
        }

        bool any_disconnected = false;
        int64_t next_total_rem = 0;

        for (int i = 0; i < n_packed; ++i) {
            auto& sl = *packed_slots[i];
            auto& r  = *sl.req;
            const auto& prompt = r.gen.prompt_tokens;
            const int total_p  = (int)prompt.size();
            const int chunk    = packed_chunks[i];
            const bool is_last = packed_is_last[i];
            const VisEmbLookup* vis = r.gen.vis_lookup.by_id.empty() ? nullptr : &r.gen.vis_lookup;

            if (sl.mtp && sl.mtp->ready && spec_ctrl.mode != SpecMode::None) {
                int mtp_cnt = is_last ? (chunk - 1) : chunk;
                for (int mo = 0; mo < mtp_cnt; mo += 128) {
                    int mc = std::min(128, mtp_cnt - mo);
                    sl.mtp->commit_kv_batch(*pool, model, scratch, slot_h[i].data() + (size_t)mo * 3072,
                                            prompt.data() + sl.pf_cursor + mo + 1, sl.pf_cursor + mo, mc, vis);
                }
            }

            int prev_cursor = sl.pf_cursor;
            sl.fed_tokens.insert(sl.fed_tokens.end(), prompt.begin() + sl.pf_cursor, prompt.begin() + sl.pf_cursor + chunk);
            sl.pf_cursor += chunk;
            if (!sl.sys_anchor_saved && has_passed_system_anchor(prompt, sl.pf_cursor)) {
                sl.sys_anchor_saved = true;
            }
            sl.pf_ms += ms;

            if (!is_last && sl.pf_cursor < ctx_size - 64 &&
                (is_semantic_anchor_end(prompt, sl.pf_cursor) || (sl.pf_cursor / 32768) > (prev_cursor / 32768)))
            {
                prefix_store.save(sl.fed_tokens, *sl.state, sl.mtp.get(), true);
            }

            send_slot_progress(sl, sl.pf_cursor, total_p);
            if (!r.alive) {
                any_disconnected = true;
                finish_slot(sl, false);
                continue;
            }

            if (is_last) {
                std::memcpy(sl.h_last.data(), slot_h[i].data() + (size_t)(chunk - 1) * 3072, 3072 * sizeof(float));
                if (r.pin_only) {
                    uint64_t pbytes = 0;
                    r.pin_ok     = prefix_store.save_named_branch(
                        r.pin_id, r.parent_id, r.tier, prompt, *sl.state, sl.mtp.get(), r.persist_disk, &pbytes);
                    r.pin_tokens = total_p;
                    r.pin_cached = sl.cached_n;
                    r.pin_bytes  = pbytes;
                    r.pin_ms     = sl.pf_ms;
                    finish_slot(sl, false);
                    continue;
                }
                if (total_p >= 8 && total_p < ctx_size - 64) {
                    prefix_store.save(prompt, *sl.state, sl.mtp.get(),
                                      is_semantic_anchor_end(prompt, total_p) || total_p >= 2048);
                }
                sl.next_tok = sl.sampler.sample(sl.logits.data(), V, r.gen.sample, sl.ctx_tokens);
                sl.t_gen0 = std::chrono::steady_clock::now();
                sl.phase = InferenceSlot::DECODE;
                if (!slot_emit_token(sl, sl.next_tok)) {
                    finish_slot(sl, true);
                }
            } else {
                next_total_rem += (total_p - sl.pf_cursor);
            }
        }

        // Release temporary macro buffers once no active slot still needs macro-prefill (or on disconnect)
        if (run_macro) {
            bool any_decoding = false;
            for (const auto& s : slots_) {
                if (s->phase == InferenceSlot::DECODE) { any_decoding = true; break; }
            }
            if (any_disconnected || any_decoding || next_total_rem < 512) {
                model.store.release_macro_buffers();
            }
        }
    }

    // Run ONE multi-slot batched decode tick across all active DECODE slots!
    void step_decode(const std::vector<InferenceSlot*>& dec_slots, bool mixed_with_pf) {
        auto td0 = std::chrono::steady_clock::now();
        const int B = (int)dec_slots.size();
        const int V = (int)model.hdr.cfg.vocab_size;

        if (B == 1) {
            // Single active conversation -> full SuffixCache / MTP Depth 1..3 + Exact Lossless Leviathan!
            InferenceSlot& sl = *dec_slots[0];
            auto& r = *sl.req;
            const VisEmbLookup* vis = r.gen.vis_lookup.by_id.empty() ? nullptr : &r.gen.vis_lookup;
            bool near_think = (r.gen.reasoning_budget_tokens > 0 && sl.in_think && !sl.closed_think &&
                               sl.think_tok_count + 4 >= r.gen.reasoning_budget_tokens);
            bool hit_think  = (r.gen.reasoning_budget_tokens > 0 && sl.in_think && !sl.closed_think &&
                               sl.think_tok_count >= r.gen.reasoning_budget_tokens);

            auto prop = suffix_cache.propose(sl.ctx_tokens, 6);
            SpecDecision dec = spec_ctrl.decide(sl.mtp && sl.mtp->ready, prop.count, prop.token_prob);
            if (near_think) { dec.source = SpecSource::None; dec.k = 0; }

            if (dec.source == SpecSource::None || dec.k <= 0 || sl.state->cur_pos + dec.k + 2 >= ctx_size) {
                double ssd_b = model.store.stats().ssd_wait_ms;
                int trunk_pos = sl.state->cur_pos;
                if (sl.mtp && sl.mtp->ready && spec_ctrl.mode != SpecMode::None && sl.mtp->committed_pos <= trunk_pos - 1) {
                    sl.mtp->commit_kv(*pool, model, scratch, sl.h_last.data(), sl.next_tok, trunk_pos - 1, vis);
                }
                sl.ensure_logits(1, V);
                const int32_t* fids = nullptr; int fn = 0;
                if (r.gen.sample.repeat_penalty != 1.0f && !sl.ctx_tokens.empty()) {
                    int st = std::max(0, (int)sl.ctx_tokens.size() - r.gen.sample.repeat_last_n);
                    fids = sl.ctx_tokens.data() + st; fn = (int)sl.ctx_tokens.size() - st;
                }
                const int d_tk = Sampler::sample_lm_topk(r.gen.sample);
                const float d_df = Sampler::sample_delta_floor(r.gen.sample);
                model.forward_batch(*pool, *sl.state, scratch, &sl.next_tok, 1,
                                    sl.logits.data(), 1, sl.h_last.data(), false, true, vis,
                                    d_tk, fids, fn, r.gen.sample.repeat_penalty, d_df);
                sl.fed_tokens.push_back(sl.next_tok);
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                double ssd_d = model.store.stats().ssd_wait_ms - ssd_b;
                spec_ctrl.record_outcome(SpecSource::None, 0, 0, ms, ssd_d, model.store.empty_slot_estimate() == 0);
                if (mixed_with_pf) sched_dec_ms_ += ms;

                sl.next_tok = hit_think ? TekkenTokenizer::TOK_THINK_END
                                        : sl.sampler.sample(sl.logits.data(), V, r.gen.sample, sl.ctx_tokens);
                if (!slot_emit_token(sl, sl.next_tok)) finish_slot(sl, true);
            } else {
                double ssd_b = model.store.stats().ssd_wait_ms;
                int K = dec.k;
                int32_t batch_toks[8];
                SampleDist draft_dists[8];
                float draft_probs[8]{};
                bool has_dists = false;
                batch_toks[0] = sl.next_tok;
                int trunk_pos = sl.state->cur_pos;
                int mtp_base  = trunk_pos - 1;

                if (dec.source == SpecSource::Mtp) {
                    if (spec_ctrl.should_confidence_gate()) {
                        auto gate = [&](int d, float p_k, double cum_p, double e_prev) {
                            return spec_ctrl.accept_draft_confidence(d, p_k, cum_p, e_prev);
                        };
                        K = sl.mtp->draft_with_dist_gated(*pool, model, scratch, sl.h_last.data(), sl.next_tok, mtp_base, K,
                                                          r.gen.sample, sl.sampler, sl.ctx_tokens,
                                                          batch_toks + 1, draft_dists, draft_probs, gate, &sl.ctx_extra, vis);
                    } else {
                        K = sl.mtp->draft_with_dist_gated(*pool, model, scratch, sl.h_last.data(), sl.next_tok, mtp_base, K,
                                                          r.gen.sample, sl.sampler, sl.ctx_tokens,
                                                          batch_toks + 1, draft_dists, draft_probs, nullptr, &sl.ctx_extra, vis);
                    }
                    has_dists = true;
                } else {
                    for (int k = 0; k < K; ++k) batch_toks[1 + k] = prop.tokens[k];
                    if (sl.mtp && sl.mtp->ready && sl.mtp->committed_pos <= mtp_base) {
                        sl.mtp->commit_kv(*pool, model, scratch, sl.h_last.data(), sl.next_tok, mtp_base, vis);
                    }
                }

                if (K <= 0) {
                    // Confidence gate rejected uncertain depth-0 draft -> fast M=1 trunk pass (zero rollback!)
                    sl.ensure_logits(1, V);
                    const int32_t* fids = nullptr; int fn = 0;
                    if (r.gen.sample.repeat_penalty != 1.0f && !sl.ctx_tokens.empty()) {
                        int st = std::max(0, (int)sl.ctx_tokens.size() - r.gen.sample.repeat_last_n);
                        fids = sl.ctx_tokens.data() + st; fn = (int)sl.ctx_tokens.size() - st;
                    }
                    const int d_tk = Sampler::sample_lm_topk(r.gen.sample);
                    const float d_df = Sampler::sample_delta_floor(r.gen.sample);
                    model.forward_batch(*pool, *sl.state, scratch, &sl.next_tok, 1,
                                        sl.logits.data(), 1, sl.h_last.data(), false, true, vis,
                                        d_tk, fids, fn, r.gen.sample.repeat_penalty, d_df);
                    sl.fed_tokens.push_back(sl.next_tok);
                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    double ssd_d = model.store.stats().ssd_wait_ms - ssd_b;
                    spec_ctrl.record_outcome(SpecSource::None, 0, 0, ms, ssd_d, model.store.empty_slot_estimate() == 0);
                    if (mixed_with_pf) sched_dec_ms_ += ms;

                    sl.next_tok = hit_think ? TekkenTokenizer::TOK_THINK_END
                                            : sl.sampler.sample(sl.logits.data(), V, r.gen.sample, sl.ctx_tokens);
                    if (!slot_emit_token(sl, sl.next_tok)) finish_slot(sl, true);
                } else {
                    const int M = 1 + K;
                    sl.ensure_logits(M, V);
                    std::vector<int32_t> f_ext;
                    const int32_t* fids = nullptr; int fn = 0;
                    if (r.gen.sample.repeat_penalty != 1.0f) {
                        int st = std::max(0, (int)sl.ctx_tokens.size() - r.gen.sample.repeat_last_n);
                        f_ext.assign(sl.ctx_tokens.begin() + st, sl.ctx_tokens.end());
                        for (int k = 0; k < K; ++k) f_ext.push_back(batch_toks[1 + k]);
                        fids = f_ext.data(); fn = (int)f_ext.size();
                    }
                    const int d_tk = Sampler::sample_lm_topk(r.gen.sample);
                    const float d_df = Sampler::sample_delta_floor(r.gen.sample);
                    model.forward_batch(*pool, *sl.state, scratch, batch_toks, M,
                                        sl.logits.data(), M, sl.h_batch.data(), true, true, vis,
                                        d_tk, fids, fn, r.gen.sample.repeat_penalty, d_df);

                    int n_acc = 0;
                    int32_t bonus_tok = -1;
                    bool keep_alive = true;
                    for (int i = 0; i < K; ++i) {
                        int32_t out_t = -1;
                        bool acc = sl.sampler.verify_speculative(
                            sl.logits.data() + (size_t)i * V, V, r.gen.sample, sl.ctx_tokens,
                            batch_toks[1 + i], has_dists ? &draft_dists[i] : nullptr, out_t);
                        if (acc) {
                            ++n_acc;
                            if (!slot_emit_token(sl, out_t)) { keep_alive = false; break; }
                        } else {
                            bonus_tok = out_t;
                            break;
                        }
                    }
                    if (keep_alive && bonus_tok < 0) {
                        bonus_tok = sl.sampler.sample(sl.logits.data() + (size_t)K * V, V, r.gen.sample, sl.ctx_tokens);
                    }

                    int n_kept = 1 + n_acc;
                    model.rollback_spec(*pool, *sl.state, trunk_pos, n_kept);
                    for (int i = 0; i < n_kept; ++i) sl.fed_tokens.push_back(batch_toks[i]);

                    if (sl.mtp && sl.mtp->ready && n_acc > 0) {
                        if (n_acc == 1) sl.mtp->commit_kv(*pool, model, scratch, sl.h_batch.data(), batch_toks[1], trunk_pos, vis);
                        else            sl.mtp->commit_kv_batch(*pool, model, scratch, sl.h_batch.data(), batch_toks + 1, trunk_pos, n_acc, vis);
                    }
                    std::memcpy(sl.h_last.data(), sl.h_batch.data() + (size_t)n_acc * 3072, 3072 * sizeof(float));

                    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                    double ssd_d = model.store.stats().ssd_wait_ms - ssd_b;
                    sl.spec_proposed += K;
                    sl.spec_accepted += n_acc;
                    spec_ctrl.record_outcome(dec.source, K, n_acc, ms, ssd_d, model.store.empty_slot_estimate() == 0);
                    if (dec.source == SpecSource::Mtp && has_dists) {
                        spec_ctrl.observe_confidence(K, n_acc, draft_probs);
                    }
                    if (dec.source == SpecSource::Lookup) suffix_cache.observe(K, n_acc, prop.window, prop.from_history);
                    if (mixed_with_pf) sched_dec_ms_ += ms;

                    if (!keep_alive) {
                        finish_slot(sl, true);
                    } else if (bonus_tok >= 0) {
                        sl.next_tok = bonus_tok;
                        if (!slot_emit_token(sl, sl.next_tok)) finish_slot(sl, true);
                    }
                }
            }
            return;
        }

        // ---- Multi-Slot Continuous Batching (B = 2..8 simultaneous streams!) ----
        // B = 2..3: Multi-Slot MTP (K = 2 for B=2, K = 1 for B=3) + Lossless Leviathan!
        // B >= 4  : Pure batched M = B decode (max throughput per weight byte read!)
        const bool allow_multi_mtp = (B <= 3) && (spec_ctrl.mode == SpecMode::Auto || spec_ctrl.mode == SpecMode::Mtp);
        const int  multi_k_cap     = (B == 2) ? std::min(2, spec_ctrl.max_mtp_k) : 1;

        BatchSlotReq breqs[8]{};
        int32_t      slot_toks[8][8]{};
        SampleDist   slot_dists[8][4]{};
        int          slot_k[8]{};
        int          slot_trunk_pos[8]{};
        bool         slot_hit_think[8]{};

        for (int b = 0; b < B; ++b) {
            InferenceSlot& sl = *dec_slots[b];
            auto& r = *sl.req;
            const VisEmbLookup* vis = r.gen.vis_lookup.by_id.empty() ? nullptr : &r.gen.vis_lookup;
            slot_trunk_pos[b] = sl.state->cur_pos;
            slot_toks[b][0]   = sl.next_tok;

            bool near_think = (r.gen.reasoning_budget_tokens > 0 && sl.in_think && !sl.closed_think &&
                               sl.think_tok_count + 4 >= r.gen.reasoning_budget_tokens);
            slot_hit_think[b] = (r.gen.reasoning_budget_tokens > 0 && sl.in_think && !sl.closed_think &&
                                 sl.think_tok_count >= r.gen.reasoning_budget_tokens);

            int K = 0;
            if (allow_multi_mtp && !near_think && sl.mtp && sl.mtp->ready && sl.state->cur_pos + multi_k_cap + 2 < ctx_size) {
                K = multi_k_cap;
                sl.mtp->draft_with_dist(*pool, model, scratch, sl.h_last.data(), sl.next_tok,
                                        slot_trunk_pos[b] - 1, K, r.gen.sample, sl.sampler, sl.ctx_tokens,
                                        slot_toks[b] + 1, slot_dists[b], &sl.ctx_extra, vis);
            } else if (sl.mtp && sl.mtp->ready && spec_ctrl.mode != SpecMode::None && sl.mtp->committed_pos <= slot_trunk_pos[b] - 1) {
                sl.mtp->commit_kv(*pool, model, scratch, sl.h_last.data(), sl.next_tok, slot_trunk_pos[b] - 1, vis);
            }

            slot_k[b] = K;
            int mb = 1 + K;
            sl.ensure_logits(mb, V);

            breqs[b].st                 = sl.state.get();
            breqs[b].tokens             = slot_toks[b];
            breqs[b].count              = mb;
            breqs[b].compute_logits     = mb;
            breqs[b].out_logits         = sl.logits.data();
            breqs[b].out_h              = (K > 0) ? sl.h_batch.data() : sl.h_last.data();
            breqs[b].save_spec_rollback = (K > 0);
            breqs[b].vis                = vis;
            breqs[b].lm_top_k           = Sampler::sample_lm_topk(r.gen.sample);
            breqs[b].lm_delta_floor     = Sampler::sample_delta_floor(r.gen.sample);
            breqs[b].lm_repeat_penalty  = r.gen.sample.repeat_penalty;
            if (r.gen.sample.repeat_penalty != 1.0f && !sl.ctx_tokens.empty()) {
                int st = std::max(0, (int)sl.ctx_tokens.size() - r.gen.sample.repeat_last_n);
                breqs[b].lm_force_ids = sl.ctx_tokens.data() + st;
                breqs[b].lm_force_n   = (int)sl.ctx_tokens.size() - st;
            }
        }

        // ONE shared trunk + HTP0 + MoE + LM-head pass across ALL B active streams!
        model.forward_batch_multi(*pool, scratch, breqs, B, true);

        double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (mixed_with_pf) sched_dec_ms_ += step_ms;

        // Per-slot independent verification, rollback, and immediate SSE streaming!
        for (int b = 0; b < B; ++b) {
            InferenceSlot& sl = *dec_slots[b];
            auto& r = *sl.req;
            const VisEmbLookup* vis = r.gen.vis_lookup.by_id.empty() ? nullptr : &r.gen.vis_lookup;
            int K = slot_k[b];

            if (K == 0) {
                sl.fed_tokens.push_back(slot_toks[b][0]);
                sl.next_tok = slot_hit_think[b]
                    ? TekkenTokenizer::TOK_THINK_END
                    : sl.sampler.sample(sl.logits.data(), V, r.gen.sample, sl.ctx_tokens);
                if (!slot_emit_token(sl, sl.next_tok)) finish_slot(sl, true);
            } else {
                int n_acc = 0;
                int32_t bonus_tok = -1;
                bool keep_alive = true;
                for (int i = 0; i < K; ++i) {
                    int32_t out_t = -1;
                    bool acc = sl.sampler.verify_speculative(
                        sl.logits.data() + (size_t)i * V, V, r.gen.sample, sl.ctx_tokens,
                        slot_toks[b][1 + i], &slot_dists[b][i], out_t);
                    if (acc) {
                        ++n_acc;
                        if (!slot_emit_token(sl, out_t)) { keep_alive = false; break; }
                    } else {
                        bonus_tok = out_t;
                        break;
                    }
                }
                if (keep_alive && bonus_tok < 0) {
                    bonus_tok = sl.sampler.sample(sl.logits.data() + (size_t)K * V, V, r.gen.sample, sl.ctx_tokens);
                }

                int n_kept = 1 + n_acc;
                model.rollback_spec(*pool, *sl.state, slot_trunk_pos[b], n_kept);
                for (int i = 0; i < n_kept; ++i) sl.fed_tokens.push_back(slot_toks[b][i]);

                if (sl.mtp && sl.mtp->ready && n_acc > 0) {
                    if (n_acc == 1) sl.mtp->commit_kv(*pool, model, scratch, sl.h_batch.data(), slot_toks[b][1], slot_trunk_pos[b], vis);
                    else            sl.mtp->commit_kv_batch(*pool, model, scratch, sl.h_batch.data(), slot_toks[b] + 1, slot_trunk_pos[b], n_acc, vis);
                }
                std::memcpy(sl.h_last.data(), sl.h_batch.data() + (size_t)n_acc * 3072, 3072 * sizeof(float));

                sl.spec_proposed += K;
                sl.spec_accepted += n_acc;
                spec_ctrl.mtp_proposed.fetch_add((uint64_t)K, std::memory_order_relaxed);
                spec_ctrl.mtp_accepted.fetch_add((uint64_t)n_acc, std::memory_order_relaxed);

                if (!keep_alive) {
                    finish_slot(sl, true);
                } else if (bonus_tok >= 0) {
                    sl.next_tok = bonus_tok;
                    if (!slot_emit_token(sl, sl.next_tok)) finish_slot(sl, true);
                }
            }
        }
    }

    void scheduler_loop() {
        while (!sched_stop_.load(std::memory_order_acquire)) {
            // Service pending Elastic RAM trim/reclaim safely at tick boundary (zero pinned experts!)
            {
                double req_trim = 0.0;
                {
                    std::lock_guard<std::mutex> lk(elastic_mu_);
                    req_trim = elastic_trim_gb_;
                }
                if (req_trim > 0.0) {
                    handle_memory_pressure(req_trim);
                    {
                        std::lock_guard<std::mutex> lk(elastic_mu_);
                        elastic_trim_gb_ = 0.0;
                    }
                    elastic_cv_.notify_all();
                }
                if (elastic_reclaim_.exchange(false, std::memory_order_acq_rel) && !parked_.load(std::memory_order_acquire)) {
                    if (model.store.reclaim_committed_slots(2.5, 3.1, 512) > 0) {
                        trigger_live_rewarm_after_reclaim();
                    }
                }
                // v3.4 Warm-State requests (hibernate / soft-park / wake) serviced cleanly at tick boundary
                bool do_hib = false, do_park = false, do_wake = false;
                double park_gb = 4.0;
                {
                    std::lock_guard<std::mutex> lk(elastic_mu_);
                    do_hib  = hib_req_;
                    do_park = park_req_;
                    park_gb = park_target_gb_;
                    do_wake = wake_req_;
                }
                if (do_hib) {
                    auto r = run_hibernate_on_sched_locked();
                    { std::lock_guard<std::mutex> lk(elastic_mu_); last_hib_ = r; hib_req_ = false; hib_done_ = true; }
                    elastic_cv_.notify_all();
                }
                if (do_park) {
                    auto r = run_park_on_sched_locked(park_gb);
                    { std::lock_guard<std::mutex> lk(elastic_mu_); last_park_ = r; park_req_ = false; park_done_ = true; }
                    elastic_cv_.notify_all();
                }
                if (do_wake) {
                    auto r = run_wake_on_sched_locked();
                    { std::lock_guard<std::mutex> lk(elastic_mu_); last_wake_ = r; wake_req_ = false; wake_done_ = true; }
                    elastic_cv_.notify_all();
                }
            }

            admit_pending();

            std::vector<InferenceSlot*> pf_slots;
            std::vector<InferenceSlot*> dec_slots;
            for (auto& sl : slots_) {
                if (sl->phase == InferenceSlot::IDLE) continue;
                if (!sl->req || !sl->req->alive || net_client_disconnected(sl->req->cli)) {
                    if (sl->req) sl->req->alive = false;
                    finish_slot(*sl, false);
                    continue;
                }
                if (sl->phase == InferenceSlot::PREFILL) pf_slots.push_back(sl.get());
                else if (sl->phase == InferenceSlot::DECODE) dec_slots.push_back(sl.get());
            }

            if (pf_slots.empty() && dec_slots.empty()) {
                sched_dec_ms_ = 0.0;
                sched_pf_ms_  = 0.0;

                // v3.2 Automatic Elastic Reclaim (paused while soft-parked!)
                auto now_rc = std::chrono::steady_clock::now();
                if (!parked_.load(std::memory_order_acquire) &&
                    model.store.active_slots() < model.store.num_slots() &&
                    (now_rc - last_reclaim_check_) >= std::chrono::seconds(5))
                {
                    last_reclaim_check_ = now_rc;
                    if (model.store.reclaim_committed_slots(2.5, 3.1, 256) > 0) {
                        trigger_live_rewarm_after_reclaim();
                    }
                }

                // Idle Background Expert Warmer (paused while soft-parked!)
                bool has_pending = false;
                {
                    std::lock_guard<std::mutex> lk(queue_mu_);
                    has_pending = !pending_queue_.empty();
                }
                if (!parked_.load(std::memory_order_acquire) && !has_pending && !sched_stop_.load(std::memory_order_acquire) &&
                    warm_cursor_ < warm_ranked_.size() && model.store.empty_slot_estimate() > 64) {
                    int n_w = model.store.warm_preload_batch(warm_ranked_, warm_cursor_, 16);
                    if (n_w > 0) continue;
                } else if (!warm_done_logged_ && !warm_ranked_.empty() &&
                           (warm_cursor_ >= warm_ranked_.size() || model.store.empty_slot_estimate() <= 64)) {
                    warm_done_logged_ = true;
                    printf("[cache] Idle warmer preloaded %u hot experts into RAM!\n",
                           model.store.stats().warmed_experts);
                    fflush(stdout);
                }

                // Periodically persist updated 60 KB expert heatmap while idle
                uint64_t gtoks = total_gen_tokens.load(std::memory_order_relaxed);
                if (!heatmap_path_.empty() && gtoks >= last_heat_save_toks_ + 256) {
                    model.store.save_heatmap(heatmap_path_);
                    last_heat_save_toks_ = gtoks;
                }

                std::unique_lock<std::mutex> lk(queue_mu_);
                sched_cv_.wait_for(lk, std::chrono::milliseconds(50), [&]() {
                    return sched_stop_.load(std::memory_order_acquire) || !pending_queue_.empty() ||
                           elastic_reclaim_.load(std::memory_order_relaxed) || elastic_trim_gb_ > 0.0 ||
                           hib_req_ || park_req_ || wake_req_;
                });
                continue;
            }

            if (!pf_slots.empty() && !dec_slots.empty()) {
                // Sarathi interleaved scheduling: protect live decode latency while advancing shortest prefill!
                double tot = sched_dec_ms_ + sched_pf_ms_;
                bool want_dec = (cfg.decode_share >= 1.0) ||
                                (cfg.decode_share > 0.0 && (tot <= 0.0 || (sched_dec_ms_ / tot) < cfg.decode_share));
                if (want_dec) {
                    step_decode(dec_slots, true);
                } else {
                    InferenceSlot* best_pf = pf_slots[0];
                    int best_rem = (int)best_pf->req->gen.prompt_tokens.size() - best_pf->pf_cursor;
                    for (size_t i = 1; i < pf_slots.size(); ++i) {
                        int rem_i = (int)pf_slots[i]->req->gen.prompt_tokens.size() - pf_slots[i]->pf_cursor;
                        if (rem_i < best_rem) { best_rem = rem_i; best_pf = pf_slots[i]; }
                    }
                    step_prefill(*best_pf, true);
                }
            } else if (!dec_slots.empty()) {
                sched_dec_ms_ = 0.0;
                sched_pf_ms_  = 0.0;
                step_decode(dec_slots, false);
            } else {
                sched_dec_ms_ = 0.0;
                sched_pf_ms_  = 0.0;
                if (pf_slots.size() >= 2) step_prefill_multi(pf_slots);
                else                      step_prefill(*pf_slots[0], false);
            }
        }

        // Clean shutdown: drain any active or pending requests
        for (auto& sl : slots_) {
            if (sl->phase != InferenceSlot::IDLE) {
                if (sl->req) sl->req->alive = false;
                finish_slot(*sl, false);
            }
        }
        std::lock_guard<std::mutex> lk(queue_mu_);
        while (!pending_queue_.empty()) {
            pending_queue_.front()->alive = false;
            pending_queue_.front()->mark_done();
            pending_queue_.pop_front();
        }
    }

    std::string           heatmap_path_;
    std::vector<uint32_t> warm_ranked_;
    size_t                warm_cursor_ = 0;
    bool                  warm_done_logged_ = false;
    uint64_t              last_heat_save_toks_ = 0;
    std::chrono::steady_clock::time_point last_reclaim_check_{};
};

// ============================================================================
// HTTP + SSE Front-End Server (Multi-Threaded Socket Accept -> Scheduler!)
// ============================================================================
class HttpServer {
public:
    static inline std::atomic<bool>   g_stop_req_{false};
    static inline std::atomic<SOCKET> g_listen_sock_{INVALID_SOCKET};

    static void request_graceful_stop() {
        g_stop_req_.store(true, std::memory_order_release);
        SOCKET s = g_listen_sock_.exchange(INVALID_SOCKET, std::memory_order_acq_rel);
        if (s != INVALID_SOCKET) {
            closesocket(s);
        }
    }

    static BOOL WINAPI console_ctrl_handler(DWORD ctrl_type) {
        if (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT ||
            ctrl_type == CTRL_CLOSE_EVENT || ctrl_type == CTRL_SHUTDOWN_EVENT) {
            request_graceful_stop();
            // Give main loop up to 2.5s to cleanly release HTP0 VTCM & Adreno Vulkan!
            for (int i = 0; i < 50 && g_stop_req_.load(std::memory_order_acquire); ++i) Sleep(50);
            return TRUE;
        }
        return FALSE;
    }

    static int run(NemoEngine& eng, const std::string& host, int port) {
        WSADATA wsa{};
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            fprintf(stderr, "[http] WSAStartup failed\n"); return 1;
        }
        SOCKET ls = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (ls == INVALID_SOCKET) { fprintf(stderr, "[http] socket failed\n"); return 1; }
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, (const char*)&one, sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((u_short)port);
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (bind(ls, (sockaddr*)&addr, sizeof(addr)) == SOCKET_ERROR || listen(ls, 64) == SOCKET_ERROR) {
            fprintf(stderr, "[http] bind/listen failed on %s:%d (err=%d)\n", host.c_str(), port, WSAGetLastError());
            closesocket(ls);
            return 1;
        }

        g_stop_req_.store(false, std::memory_order_release);
        g_listen_sock_.store(ls, std::memory_order_release);
        SetConsoleCtrlHandler(console_ctrl_handler, TRUE);

        eng.start_scheduler();

        printf("[nemo-hyper] HTTP server listening on http://%s:%d (alias=%s, ctx=%d, slots=%d, npu=%s, gpu=%s, vision=%s, spec=%s, ioring=%s, fmt=%s)\n",
               host.c_str(), port, eng.alias.c_str(), eng.ctx_size, eng.cfg.max_slots,
               eng.model.use_npu ? "HTP0" : "off",
               eng.model.use_gpu ? "Adreno" : "off",
               eng.vision.ready() ? "ready" : "off",
               SpecController::mode_name(eng.spec_ctrl.mode),
               eng.model.store.stats().using_ioring ? "on" : "off",
               eng.model.is_v3_compact ? "NCH3" : (eng.model.is_v2_col_w2 ? "NCH2" : "NCH1"));
        fflush(stdout);

        while (!g_stop_req_.load(std::memory_order_acquire)) {
            SOCKET cs = accept(ls, nullptr, nullptr);
            if (cs == INVALID_SOCKET) {
                if (g_stop_req_.load(std::memory_order_acquire)) break;
                continue;
            }
            int nodelay = 1;
            setsockopt(cs, IPPROTO_TCP, TCP_NODELAY, (const char*)&nodelay, sizeof(nodelay));
            std::thread([&eng, cs]() { handle_client(eng, cs); closesocket(cs); }).detach();
        }
        printf("[nemo-hyper] Graceful shutdown: hibernating warm state, saving heatmap & releasing HTP0/Adreno...\n");
        fflush(stdout);
        eng.stop_scheduler();
        eng.run_hibernate_on_sched_locked();
        eng.model.close();
        SOCKET rem = g_listen_sock_.exchange(INVALID_SOCKET, std::memory_order_acq_rel);
        if (rem != INVALID_SOCKET) closesocket(rem);
        WSACleanup();
        g_stop_req_.store(false, std::memory_order_release);
        return 0;
    }

    // Exposed for unit testing multimodal OpenAI message parsing!
    static void parse_messages_json(MiniJson& j, std::vector<ChatMessage>& messages,
                                    std::vector<ImageInput>* out_images = nullptr)
    {
        if (!j.eat('[')) { j.skip(); return; }
        while (j.p < j.end && !j.eat(']')) {
            const char* prev_m = j.p;
            ChatMessage msg{};
            if (j.eat('{')) {
                while (j.p < j.end && !j.eat('}')) {
                    const char* prev_f = j.p;
                    std::string mk = j.str(); j.eat(':');
                    if (mk == "role") msg.role = j.str();
                    else if (mk == "reasoning_content" || mk == "reasoning") msg.reasoning_content = j.str();
                    else if (mk == "tool_call_id") msg.tool_call_id = j.str();
                    else if (mk == "content") {
                        j.ws();
                        if (j.p < j.end && *j.p == '"') {
                            msg.content = j.str();
                        } else if (j.eat('[')) {
                            while (j.p < j.end && !j.eat(']')) {
                                const char* prev_p = j.p;
                                if (j.eat('{')) {
                                    std::string pt, txt;
                                    ImageInput img{};
                                    while (j.p < j.end && !j.eat('}')) {
                                        const char* prev_pk = j.p;
                                        std::string pk = j.str(); j.eat(':');
                                        if (pk == "type") pt = j.str();
                                        else if (pk == "text") txt = j.str();
                                        else if (pk == "max_pixels") {
                                            if (j.is_num()) img.max_pixels = (int64_t)j.num(); else j.skip();
                                        } else if (pk == "image_url" || pk == "image") {
                                            j.ws();
                                            if (j.p < j.end && *j.p == '"') {
                                                img.url = j.str();
                                            } else if (j.eat('{')) {
                                                while (j.p < j.end && !j.eat('}')) {
                                                    const char* prev_ik = j.p;
                                                    std::string ik = j.str(); j.eat(':');
                                                    if (ik == "url") img.url = j.str();
                                                    else if (ik == "detail") img.detail = j.str();
                                                    else if (ik == "max_pixels") {
                                                        if (j.is_num()) img.max_pixels = (int64_t)j.num(); else j.skip();
                                                    } else j.skip();
                                                    j.eat(',');
                                                    if (j.p == prev_ik) break;
                                                }
                                            } else j.skip();
                                        } else j.skip();
                                        j.eat(',');
                                        if (j.p == prev_pk) break;
                                    }
                                    if (pt == "image_url" || pt == "image" || !img.url.empty()) {
                                        msg.content += "[IMG]";
                                        if (out_images && !img.url.empty()) out_images->push_back(std::move(img));
                                    } else if (pt == "text" || (pt.empty() && !txt.empty())) {
                                        msg.content += txt;
                                    }
                                } else j.skip();
                                j.eat(',');
                                if (j.p == prev_p) break;
                            }
                        } else j.skip();
                    } else if (mk == "tool_calls") {
                        if (j.eat('[')) {
                            while (j.p < j.end && !j.eat(']')) {
                                const char* prev_tc = j.p;
                                ToolCallItem tc{};
                                if (j.eat('{')) {
                                    while (j.p < j.end && !j.eat('}')) {
                                        const char* prev_tk = j.p;
                                        std::string tk = j.str(); j.eat(':');
                                        if (tk == "id") tc.id = j.str();
                                        else if (tk == "name") tc.name = j.str();
                                        else if (tk == "arguments") {
                                            j.ws();
                                            if (j.p < j.end && *j.p == '"') tc.arguments_json = j.str();
                                            else if (j.p < j.end && (*j.p == '{' || *j.p == '[')) tc.arguments_json = j.raw_value();
                                            else j.skip();
                                        } else if (tk == "function" && j.eat('{')) {
                                            while (j.p < j.end && !j.eat('}')) {
                                                const char* prev_fk = j.p;
                                                std::string fk = j.str(); j.eat(':');
                                                if (fk == "name") tc.name = j.str();
                                                else if (fk == "arguments") {
                                                    j.ws();
                                                    if (j.p < j.end && *j.p == '"') tc.arguments_json = j.str();
                                                    else if (j.p < j.end && (*j.p == '{' || *j.p == '[')) tc.arguments_json = j.raw_value();
                                                    else j.skip();
                                                } else j.skip();
                                                j.eat(',');
                                                if (j.p == prev_fk) break;
                                            }
                                        } else j.skip();
                                        j.eat(',');
                                        if (j.p == prev_tk) break;
                                    }
                                } else j.skip();
                                if (!tc.name.empty()) msg.tool_calls.push_back(std::move(tc));
                                j.eat(',');
                                if (j.p == prev_tc) break;
                            }
                        } else j.skip();
                    } else j.skip();
                    j.eat(',');
                    if (j.p == prev_f) break;
                }
            } else j.skip();
            if (!msg.role.empty()) messages.push_back(std::move(msg));
            j.eat(',');
            if (j.p == prev_m) break;
        }
    }

private:
    static std::string read_http_request(SOCKET s, std::string& method, std::string& path) {
        std::string raw;
        char buf[8192];
        size_t hdr_end = std::string::npos;
        size_t content_len = 0;
        while (hdr_end == std::string::npos) {
            int n = recv(s, buf, sizeof(buf), 0);
            if (n <= 0) return "";
            raw.append(buf, n);
            hdr_end = raw.find("\r\n\r\n");
            if (raw.size() > 64 * 1024 * 1024) return "";
        }
        std::string hdr = raw.substr(0, hdr_end);
        size_t sp1 = hdr.find(' '), sp2 = (sp1 != std::string::npos) ? hdr.find(' ', sp1 + 1) : std::string::npos;
        if (sp1 == std::string::npos || sp2 == std::string::npos) return "";
        method = hdr.substr(0, sp1);
        path   = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
        size_t qm = path.find('?');
        if (qm != std::string::npos) path = path.substr(0, qm);

        std::string low = hdr;
        for (char& c : low) if (c >= 'A' && c <= 'Z') c += 32;
        size_t cl = low.find("content-length:");
        if (cl != std::string::npos) {
            content_len = (size_t)std::strtoull(low.c_str() + cl + 15, nullptr, 10);
        }
        std::string body = raw.substr(hdr_end + 4);
        while (body.size() < content_len) {
            int n = recv(s, buf, sizeof(buf), 0);
            if (n <= 0) break;
            body.append(buf, n);
        }
        return body;
    }

    static void handle_client(NemoEngine& eng, SOCKET cs) {
        std::string method, path;
        std::string body = read_http_request(cs, method, path);
        if (method.empty()) return;

        if (method == "OPTIONS") {
            net_send_str(cs, "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: *\r\nConnection: close\r\n\r\n");
            return;
        }
        if (path == "/shutdown" && method == "POST") {
            net_send_json(cs, 200, "{\"status\":\"shutting_down\"}");
            request_graceful_stop();
            return;
        }
        if (path == "/v1/state/hibernate" && method == "POST") {
            auto r = eng.request_hibernate(2500);
            char jbuf[256];
            snprintf(jbuf, sizeof(jbuf),
                "{\"ok\":true,\"saved_snapshots\":%d,\"saved_bytes\":%llu,\"elapsed_ms\":%.1f}",
                r.saved_snapshots, (unsigned long long)r.saved_bytes, r.elapsed_ms);
            net_send_json(cs, 200, jbuf);
            return;
        }
        if (path == "/v1/state/pins" && method == "GET") {
            auto pins = eng.prefix_store.list_pins();
            std::string out = "{\"ok\":true,\"parked\":" + std::string(eng.is_parked() ? "true" : "false") + ",\"pins\":[";
            for (size_t i = 0; i < pins.size(); ++i) {
                if (i) out += ",";
                out += "{\"pin_id\":\"" + json_escape(pins[i].pin_id) + "\",\"tokens\":" + std::to_string(pins[i].tokens) +
                       ",\"bytes\":" + std::to_string(pins[i].bytes) + "}";
            }
            out += "]}";
            net_send_json(cs, 200, out);
            return;
        }
        if (path.rfind("/v1/state/pins/", 0) == 0 && method == "DELETE") {
            std::string pid = path.substr(15);
            bool removed = eng.prefix_store.unpin_disk(pid);
            net_send_json(cs, 200, std::string("{\"ok\":true,\"removed\":") + (removed ? "true" : "false") + "}");
            return;
        }
        if (path == "/v1/state/pin" && method == "POST") {
            handle_state_pin(eng, cs, body);
            return;
        }
        if (path == "/v1/state/tree" && method == "GET") {
            handle_state_tree(eng, cs);
            return;
        }
        if (path == "/v1/state/branch" && method == "POST") {
            handle_state_branch_fork(eng, cs, body);
            return;
        }
        if (path == "/v1/state/absorb" && method == "POST") {
            handle_state_absorb(eng, cs, body);
            return;
        }
        if (path.rfind("/v1/state/branch/", 0) == 0 && method == "DELETE") {
            std::string bid = path.substr(17);
            auto rep = eng.prefix_store.expel_branch(bid, true);
            char jbuf[256];
            snprintf(jbuf, sizeof(jbuf),
                "{\"ok\":true,\"id\":\"%s\",\"removed_ram\":%s,\"removed_disk\":%s,\"freed_bytes\":%llu}",
                json_escape(PrefixStore::sanitize_pin_id(bid)).c_str(),
                rep.removed_ram ? "true" : "false",
                rep.removed_disk ? "true" : "false",
                (unsigned long long)rep.freed_bytes);
            net_send_json(cs, 200, jbuf);
            return;
        }
        if ((path == "/v1/park" || path.rfind("/v1/park?", 0) == 0) && method == "POST") {
            double target_gb = 4.0;
            size_t qpos = path.find("target_gb=");
            if (qpos != std::string::npos) target_gb = std::max(0.5, std::atof(path.c_str() + qpos + 10));
            if (!body.empty()) {
                MiniJson j{ body.data(), body.data() + body.size() };
                if (j.eat('{')) {
                    while (j.p < j.end && !j.eat('}')) {
                        const char* prev = j.p;
                        std::string k = j.str(); j.eat(':');
                        if (k == "target_gb" && j.is_num()) target_gb = std::max(0.5, j.num()); else j.skip();
                        j.eat(',');
                        if (j.p == prev) break;
                    }
                }
            }
            auto r = eng.request_park(target_gb, 3000);
            char jbuf[320];
            snprintf(jbuf, sizeof(jbuf),
                "{\"ok\":true,\"parked\":true,\"decommitted_slots\":%u,\"freed_gb\":%.2f,\"saved_snapshots\":%d,\"saved_bytes\":%llu,\"elapsed_ms\":%.1f}",
                r.decommitted, r.freed_gb, r.saved_snapshots, (unsigned long long)r.saved_bytes, r.elapsed_ms);
            net_send_json(cs, 200, jbuf);
            return;
        }
        if (path == "/v1/wake" && method == "POST") {
            auto r = eng.request_wake(2000);
            char jbuf[256];
            snprintf(jbuf, sizeof(jbuf),
                "{\"ok\":true,\"parked\":false,\"reclaimed_slots\":%u,\"elapsed_ms\":%.1f}",
                r.reclaimed, r.elapsed_ms);
            net_send_json(cs, 200, jbuf);
            return;
        }
        if (path == "/health") {
            std::string body_j = "{\"status\":\"ok\",\"engine\":\"nemo-hyper\",\"version\":3,\"format\":\"" +
                std::string(eng.model.is_v3_compact ? "NCH3" : (eng.model.is_v2_col_w2 ? "NCH2" : "NCH1")) +
                "\",\"ctx_size\":" + std::to_string(eng.ctx_size) +
                ",\"npu\":\"" + std::string(eng.model.use_npu ? "HTP0" : "off") +
                "\",\"gpu\":\"" + std::string(eng.model.use_gpu ? "Adreno" : "off") +
                "\",\"q_star\":[" + std::to_string(eng.model.q_star_m1) + "," + std::to_string(eng.model.q_star_m4) +
                "],\"npu_fallback\":\"" + json_escape(eng.model.npu.fallback_reason) +
                "\",\"vision\":\"" + std::string(eng.vision.ready() ? (eng.vision.loaded() ? "loaded" : "ready") : "off") +
                "\",\"slots\":" + std::to_string(eng.cfg.max_slots) +
                ",\"slots_active\":" + std::to_string(eng.active_slot_count()) +
                ",\"parked\":" + std::string(eng.is_parked() ? "true" : "false") +
                ",\"ablit\":" + std::string(eng.model.ablit_hash != 0 ? "true" : "false") + ",\"engine_rev\":\"4.3-mmu\"}";
            net_send_json(cs, 200, body_j);
            return;
        }
        if (path == "/v1/models" || path == "/models") {
            net_send_json(cs, 200, "{\"object\":\"list\",\"data\":[{\"id\":\"" + json_escape(eng.alias) +
                          "\",\"object\":\"model\",\"owned_by\":\"nemo-hyper\",\"vision\":" +
                          (eng.vision.ready() ? "true" : "false") + "}]}");
            return;
        }
        if (path == "/props") {
            char buf[512];
            snprintf(buf, sizeof(buf),
                "{\"default_generation_settings\":{\"n_ctx\":%d},\"model_alias\":\"%s\",\"total_slots\":%d,"
                "\"modalities\":{\"vision\":%s}}",
                eng.ctx_size, json_escape(eng.alias).c_str(), eng.cfg.max_slots,
                eng.vision.ready() ? "true" : "false");
            net_send_json(cs, 200, buf);
            return;
        }
        if (path == "/slots") {
            std::string out = "[";
            for (size_t i = 0; i < eng.slots_.size(); ++i) {
                const auto& sl = *eng.slots_[i];
                if (i) out += ",";
                char buf[256];
                snprintf(buf, sizeof(buf),
                    "{\"id\":%d,\"is_processing\":%s,\"n_decoded\":%d,\"n_past\":%d,"
                    "\"n_prompt_processed\":%d,\"n_prompt_total\":%d,\"n_remain\":%d}",
                    sl.id,
                    sl.a_processing.load(std::memory_order_relaxed) ? "true" : "false",
                    sl.a_n_decoded.load(std::memory_order_relaxed),
                    sl.a_n_past.load(std::memory_order_relaxed),
                    sl.a_n_prompt_processed.load(std::memory_order_relaxed),
                    sl.a_n_prompt_total.load(std::memory_order_relaxed),
                    sl.a_n_remain.load(std::memory_order_relaxed));
                out += buf;
            }
            out += "]";
            net_send_json(cs, 200, out);
            return;
        }
        if (path == "/apply-template") {
            handle_apply_template(cs, body);
            return;
        }
        if (path == "/metrics") {
            const auto& cs_st = eng.model.store.stats();
            uint64_t v_hits = 0, v_misses = 0;
            size_t   v_entries = 0, v_bytes = 0;
            eng.vision.stats(v_hits, v_misses, v_entries, v_bytes);
            double dsa_prune = (eng.model.prof.dsa_pages_total > 0)
                ? (100.0 * (double)eng.model.prof.dsa_pages_pruned / (double)eng.model.prof.dsa_pages_total)
                : 0.0;
            char buf[2048];
            snprintf(buf, sizeof(buf),
                "{\"engine\":\"nemo-hyper\",\"version\":3,\"format\":\"%s\",\"ctx_size\":%d,"
                "\"requests\":%llu,\"gen_tokens\":%llu,"
                "\"last_gen_tps\":%.2f,\"last_prompt_tps\":%.2f,"
                "\"npu\":\"%s\",\"q_star_m1\":%d,\"q_star_m4\":%d,\"npu_dispatches\":%llu,\"npu_fallback\":\"%s\","
                "\"gpu\":\"%s\",\"gpu_lm_pct\":[%d,%d],\"gpu_moe_gdp\":[%d,%d],\"gpu_dispatches\":%llu,"
                "\"expert_slots\":%u,\"active_expert_slots\":%u,\"decommitted_expert_slots\":%u,\"expert_total\":%u,\"warmed_experts\":%u,"
                "\"ioring\":%s,\"lookahead_hits\":%llu,\"macro_prefill_m\":%d,\"shared_prefill_waves\":%llu,"
                "\"mtp_accepted\":%llu,\"mtp_proposed\":%llu,"
                "\"total_slots\":%d,\"slots_active\":%d,"
                "\"prefix_cache_mb\":%.1f,\"cow_shared_pages\":%zu,\"disk_ctx_hits\":%llu,\"disk_ctx_mb\":%.1f,"
                "\"disk_pinned_entries\":%zu,\"disk_pinned_mb\":%.1f,\"parked\":%s,"
                "\"dsa_prune_pct\":%.1f,"
                "\"vision_ready\":%s,\"vision_loaded\":%s,\"vision_hits\":%llu,\"vision_misses\":%llu}",
                eng.model.is_v3_compact ? "NCH3" : (eng.model.is_v2_col_w2 ? "NCH2" : "NCH1"),
                eng.ctx_size,
                (unsigned long long)eng.total_requests.load(std::memory_order_relaxed),
                (unsigned long long)eng.total_gen_tokens.load(std::memory_order_relaxed),
                eng.last_gen_tps.load(std::memory_order_relaxed),
                eng.last_prompt_tps.load(std::memory_order_relaxed),
                eng.model.use_npu ? "HTP0" : "off",
                eng.model.q_star_m1, eng.model.q_star_m4,
                (unsigned long long)eng.model.npu.dispatches,
                json_escape(eng.model.npu.fallback_reason).c_str(),
                eng.model.use_gpu ? "Adreno" : "off",
                eng.model.gpu.lm_pct_m1, eng.model.gpu.lm_pct_m4,
                (int)eng.model.gpu.use_for_moe_gdp_m1, (int)eng.model.gpu.use_for_moe_gdp_m4,
                (unsigned long long)eng.model.gpu.dispatches,
                cs_st.cached_slots, cs_st.active_slots, cs_st.decommitted_slots, cs_st.total_experts, cs_st.warmed_experts,
                cs_st.using_ioring ? "true" : "false",
                (unsigned long long)cs_st.lookahead_hits,
                eng.model.macro_prefill_m,
                (unsigned long long)eng.shared_prefill_waves.load(std::memory_order_relaxed),
                (unsigned long long)eng.spec_ctrl.mtp_accepted.load(std::memory_order_relaxed),
                (unsigned long long)eng.spec_ctrl.mtp_proposed.load(std::memory_order_relaxed),
                eng.cfg.max_slots, eng.active_slot_count(),
                eng.prefix_store.used_bytes() / (1024.0 * 1024.0),
                eng.prefix_store.cow_shared_pages(),
                (unsigned long long)eng.prefix_store.disk_hits(),
                eng.prefix_store.disk_used_bytes() / (1024.0 * 1024.0),
                eng.prefix_store.disk_pinned_entries(),
                eng.prefix_store.disk_pinned_bytes() / (1024.0 * 1024.0),
                eng.is_parked() ? "true" : "false",
                dsa_prune,
                eng.vision.ready() ? "true" : "false",
                eng.vision.loaded() ? "true" : "false",
                (unsigned long long)v_hits, (unsigned long long)v_misses);
            net_send_json(cs, 200, buf);
            return;
        }
        if (path == "/tokenize") {
            MiniJson j{ body.data(), body.data() + body.size() };
            std::string content;
            if (j.eat('{')) {
                while (j.p < j.end && !j.eat('}')) {
                    const char* prev = j.p;
                    std::string k = j.str(); j.eat(':');
                    if (k == "content") content = j.str(); else j.skip();
                    j.eat(',');
                    if (j.p == prev) break;
                }
            }
            auto ids = eng.model.tokenizer.encode(content, false, true);
            std::string out = "{\"tokens\":[";
            for (size_t i = 0; i < ids.size(); ++i) { if (i) out += ","; out += std::to_string(ids[i]); }
            out += "]}";
            net_send_json(cs, 200, out);
            return;
        }
        if (path == "/v1/chat/completions" || path == "/chat/completions") {
            handle_chat(eng, cs, body);
            return;
        }
        if (path == "/completion" || path == "/v1/completions") {
            handle_completion(eng, cs, body);
            return;
        }
        net_send_json(cs, 404, "{\"error\":\"not found\"}");
    }

    static void handle_state_pin(NemoEngine& eng, SOCKET cs, const std::string& body) {
        MiniJson j{ body.data(), body.data() + body.size() };
        std::string pin_id, prompt_raw, system_str, tools_raw, effort = "high";
        std::vector<ChatMessage> messages;
        bool enable_thinking = true;
        if (j.eat('{')) {
            while (j.p < j.end && !j.eat('}')) {
                const char* prev = j.p;
                std::string k = j.str(); j.eat(':');
                if (k == "pin_id" || k == "id") pin_id = j.str();
                else if (k == "prompt") prompt_raw = j.str();
                else if (k == "system") system_str = j.str();
                else if (k == "messages") parse_messages_json(j, messages, nullptr);
                else if (k == "tools") tools_raw = j.raw_value();
                else if (k == "reasoning_effort") effort = j.str();
                else if (k == "enable_thinking") enable_thinking = j.boolean();
                else j.skip();
                j.eat(',');
                if (j.p == prev) break;
            }
        }
        pin_id = PrefixStore::sanitize_pin_id(pin_id);
        if (pin_id.empty()) {
            net_send_json(cs, 400, "{\"ok\":false,\"error\":\"pin_id is required\"}");
            return;
        }
        if (prompt_raw.empty()) {
            if (system_str.empty()) {
                for (const auto& m : messages) if (m.role == "system") { system_str = m.content; break; }
            }
            if (!messages.empty() && messages.back().role != "system") {
                prompt_raw = format_nemochonk_prompt(messages, tools_raw, effort, enable_thinking);
            } else {
                prompt_raw = format_nemochonk_prefix(system_str, tools_raw, effort, enable_thinking);
            }
        }
        auto toks = eng.model.tokenizer.encode(prompt_raw, false, true);
        if (toks.size() < 4 || (int)toks.size() >= eng.ctx_size - 64) {
            net_send_json(cs, 400, "{\"ok\":false,\"error\":\"prefix token count out of range\"}");
            return;
        }
        // Fast path: already pinned or cached in RAM -> 0 prefill!
        uint64_t existing_bytes = 0;
        if (eng.prefix_store.pin_existing_if_present(pin_id, toks, &existing_bytes)) {
            char jbuf[320];
            snprintf(jbuf, sizeof(jbuf),
                "{\"ok\":true,\"pin_id\":\"%s\",\"tokens\":%zu,\"cached\":%zu,\"bytes\":%llu,\"elapsed_ms\":0.0,\"already_warm\":true}",
                json_escape(pin_id).c_str(), toks.size(), toks.size(), (unsigned long long)existing_bytes);
            net_send_json(cs, 200, jbuf);
            return;
        }
        auto ar = std::make_shared<ActiveRequest>();
        ar->cli = INVALID_SOCKET;
        ar->pin_only = true;
        ar->pin_id   = pin_id;
        ar->gen.prompt_tokens = std::move(toks);
        ar->gen.max_tokens = 1;
        eng.submit_request(ar);
        ar->wait_done();
        char jbuf[384];
        snprintf(jbuf, sizeof(jbuf),
            "{\"ok\":%s,\"pin_id\":\"%s\",\"tokens\":%d,\"cached\":%d,\"bytes\":%llu,\"elapsed_ms\":%.1f,\"already_warm\":false}",
            ar->pin_ok ? "true" : "false", json_escape(pin_id).c_str(), ar->pin_tokens, ar->pin_cached,
            (unsigned long long)ar->pin_bytes, ar->pin_ms);
        net_send_json(cs, ar->pin_ok ? 200 : 500, jbuf);
    }

    static void handle_state_tree(NemoEngine& eng, SOCKET cs) {
        auto nodes = eng.prefix_store.list_tree();
        char hdr[320];
        snprintf(hdr, sizeof(hdr),
            "{\"ok\":true,\"engine_rev\":\"4.3-mmu\",\"ram_used_mb\":%.2f,\"cow_shared_pages\":%zu,"
            "\"disk_used_mb\":%.2f,\"disk_hits\":%llu,\"ram_entries\":%zu,\"nodes\":[",
            eng.prefix_store.used_bytes() / (1024.0 * 1024.0),
            eng.prefix_store.cow_shared_pages(),
            eng.prefix_store.disk_used_bytes() / (1024.0 * 1024.0),
            (unsigned long long)eng.prefix_store.disk_hits(),
            eng.prefix_store.ram_entries());
        std::string out(hdr);
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (i) out += ",";
            out += "{\"id\":\"" + json_escape(nodes[i].id) +
                   "\",\"parent_id\":\"" + json_escape(nodes[i].parent_id) +
                   "\",\"tier\":\"" + json_escape(nodes[i].tier) +
                   "\",\"tokens\":" + std::to_string(nodes[i].tokens) +
                   ",\"bytes\":" + std::to_string(nodes[i].bytes) +
                   ",\"in_ram\":" + (nodes[i].in_ram ? "true" : "false") +
                   ",\"on_disk\":" + (nodes[i].on_disk ? "true" : "false") + "}";
        }
        out += "]}";
        net_send_json(cs, 200, out);
    }

    static void handle_state_branch_fork(NemoEngine& eng, SOCKET cs, const std::string& body) {
        MiniJson j{ body.data(), body.data() + body.size() };
        std::string base_id, target_id, tier = "L2";
        bool persist = false;
        if (j.eat('{')) {
            while (j.p < j.end && !j.eat('}')) {
                const char* prev = j.p;
                std::string k = j.str(); j.eat(':');
                if (k == "base_id" || k == "parent_id") base_id = j.str();
                else if (k == "target_id" || k == "id") target_id = j.str();
                else if (k == "tier") tier = j.str();
                else if (k == "persist") persist = j.boolean();
                else j.skip();
                j.eat(',');
                if (j.p == prev) break;
            }
        }
        base_id = PrefixStore::sanitize_pin_id(base_id);
        target_id = PrefixStore::sanitize_pin_id(target_id);
        if (base_id.empty() || target_id.empty()) {
            net_send_json(cs, 400, "{\"ok\":false,\"error\":\"base_id and target_id are required\"}");
            return;
        }
        size_t toks = 0;
        uint64_t bytes = 0;
        bool ok = eng.prefix_store.fork_branch(base_id, target_id, tier, persist, &toks, &bytes);
        if (!ok) {
            net_send_json(cs, 404, "{\"ok\":false,\"error\":\"base_id not found in RAM or NVMe store\"}");
            return;
        }
        char jbuf[384];
        snprintf(jbuf, sizeof(jbuf),
            "{\"ok\":true,\"id\":\"%s\",\"parent_id\":\"%s\",\"tier\":\"%s\",\"tokens\":%zu,\"bytes\":%llu,\"elapsed_ms\":0.0,\"persisted\":%s}",
            json_escape(target_id).c_str(), json_escape(base_id).c_str(), json_escape(tier).c_str(),
            toks, (unsigned long long)bytes, persist ? "true" : "false");
        net_send_json(cs, 200, jbuf);
    }

    template <typename Tok>
    static void append_special_toks(const Tok& tok, std::vector<int32_t>& out, const char* special) {
        auto t = tok.encode(special, false, true);
        out.insert(out.end(), t.begin(), t.end());
    }

    template <typename Tok>
    static void append_raw_toks(const Tok& tok, std::vector<int32_t>& out, const std::string& text) {
        if (text.empty()) return;
        auto t = tok.encode(text, false, false);
        out.insert(out.end(), t.begin(), t.end());
    }

    static void handle_state_absorb(NemoEngine& eng, SOCKET cs, const std::string& body) {
        MiniJson j{ body.data(), body.data() + body.size() };
        std::string base_id, target_id, tier = "L1", append_text, prompt_raw, system_str, tools_raw, effort = "high";
        std::vector<ChatMessage> messages;
        bool enable_thinking = true;
        bool persist = true;
        if (j.eat('{')) {
            while (j.p < j.end && !j.eat('}')) {
                const char* prev = j.p;
                std::string k = j.str(); j.eat(':');
                if (k == "base_id" || k == "parent_id") base_id = j.str();
                else if (k == "target_id" || k == "id" || k == "pin_id") target_id = j.str();
                else if (k == "tier") tier = j.str();
                else if (k == "persist") persist = j.boolean();
                else if (k == "append_text" || k == "delta_text") append_text = j.str();
                else if (k == "prompt") prompt_raw = j.str();
                else if (k == "system") system_str = j.str();
                else if (k == "messages") parse_messages_json(j, messages, nullptr);
                else if (k == "tools") tools_raw = j.raw_value();
                else if (k == "reasoning_effort") effort = j.str();
                else if (k == "enable_thinking") enable_thinking = j.boolean();
                else j.skip();
                j.eat(',');
                if (j.p == prev) break;
            }
        }
        base_id   = PrefixStore::sanitize_pin_id(base_id);
        target_id = PrefixStore::sanitize_pin_id(target_id);
        if (target_id.empty()) {
            net_send_json(cs, 400, "{\"ok\":false,\"error\":\"target_id is required\"}");
            return;
        }

        std::vector<int32_t> toks;
        size_t base_tok_len = 0;
        if (!base_id.empty()) {
            if (!eng.prefix_store.get_state_tokens(base_id, toks)) {
                net_send_json(cs, 404, "{\"ok\":false,\"error\":\"base_id not found in RAM or NVMe store\"}");
                return;
            }
            base_tok_len = toks.size();
            if (!append_text.empty()) {
                append_special_toks(eng.model.tokenizer, toks, "[SYSTEM_PROMPT]");
                append_raw_toks(eng.model.tokenizer, toks, append_text);
                append_special_toks(eng.model.tokenizer, toks, "[/SYSTEM_PROMPT]");
            } else if (!messages.empty()) {
                // Format incremental messages with real Tekken special tokens while keeping raw bodies safe!
                for (const auto& m : messages) {
                    if (m.role == "user") {
                        append_special_toks(eng.model.tokenizer, toks, "[INST]");
                        append_raw_toks(eng.model.tokenizer, toks, m.content);
                        append_special_toks(eng.model.tokenizer, toks, "[/INST]");
                    } else if (m.role == "assistant") {
                        append_raw_toks(eng.model.tokenizer, toks, m.content);
                        append_special_toks(eng.model.tokenizer, toks, "</s>");
                    } else if (m.role == "system") {
                        append_special_toks(eng.model.tokenizer, toks, "[SYSTEM_PROMPT]");
                        append_raw_toks(eng.model.tokenizer, toks, m.content);
                        append_special_toks(eng.model.tokenizer, toks, "[/SYSTEM_PROMPT]");
                    }
                }
            }
        } else {
            if (prompt_raw.empty()) {
                if (system_str.empty()) {
                    for (const auto& m : messages) if (m.role == "system") { system_str = m.content; break; }
                }
                if (!messages.empty() && messages.back().role != "system") {
                    prompt_raw = format_nemochonk_prompt(messages, tools_raw, effort, enable_thinking);
                } else {
                    prompt_raw = format_nemochonk_prefix(system_str, tools_raw, effort, enable_thinking);
                }
                if (!append_text.empty()) prompt_raw += append_text;
            }
            toks = eng.model.tokenizer.encode(prompt_raw, false, true);
        }

        if (toks.size() < 4 || (int)toks.size() >= eng.ctx_size - 64) {
            net_send_json(cs, 400, "{\"ok\":false,\"error\":\"absorbed state token count out of range\"}");
            return;
        }

        // Fast 0ms path if no new tokens were appended onto an existing base_id!
        if (!base_id.empty() && toks.size() == base_tok_len) {
            size_t ft = 0; uint64_t fb = 0;
            if (eng.prefix_store.fork_branch(base_id, target_id, tier, persist, &ft, &fb)) {
                char jbuf[384];
                snprintf(jbuf, sizeof(jbuf),
                    "{\"ok\":true,\"id\":\"%s\",\"parent_id\":\"%s\",\"tier\":\"%s\",\"tokens\":%zu,\"cached\":%zu,\"delta_tokens\":0,\"bytes\":%llu,\"elapsed_ms\":0.0,\"persisted\":%s}",
                    json_escape(target_id).c_str(), json_escape(base_id).c_str(), json_escape(tier).c_str(),
                    ft, ft, (unsigned long long)fb, persist ? "true" : "false");
                net_send_json(cs, 200, jbuf);
                return;
            }
        }

        auto ar = std::make_shared<ActiveRequest>();
        ar->cli          = INVALID_SOCKET;
        ar->pin_only     = true;
        ar->pin_id       = target_id;
        ar->parent_id    = base_id;
        ar->tier         = tier;
        ar->persist_disk = persist;
        ar->gen.prompt_tokens = std::move(toks);
        ar->gen.max_tokens = 1;
        eng.submit_request(ar);
        ar->wait_done();
        int delta_toks = std::max(0, ar->pin_tokens - ar->pin_cached);
        char jbuf[448];
        snprintf(jbuf, sizeof(jbuf),
            "{\"ok\":%s,\"id\":\"%s\",\"parent_id\":\"%s\",\"tier\":\"%s\",\"tokens\":%d,\"cached\":%d,\"delta_tokens\":%d,\"bytes\":%llu,\"elapsed_ms\":%.1f,\"persisted\":%s}",
            ar->pin_ok ? "true" : "false", json_escape(target_id).c_str(), json_escape(base_id).c_str(),
            json_escape(tier).c_str(), ar->pin_tokens, ar->pin_cached, delta_toks,
            (unsigned long long)ar->pin_bytes, ar->pin_ms, persist ? "true" : "false");
        net_send_json(cs, ar->pin_ok ? 200 : 500, jbuf);
    }

    static void handle_apply_template(SOCKET cs, const std::string& body) {
        MiniJson j{ body.data(), body.data() + body.size() };
        std::vector<ChatMessage> messages;
        std::string tools_raw;
        std::string effort = "high";
        bool enable_thinking = true;
        if (j.eat('{')) {
            while (j.p < j.end && !j.eat('}')) {
                const char* prev = j.p;
                std::string k = j.str(); j.eat(':');
                if (k == "messages") parse_messages_json(j, messages, nullptr);
                else if (k == "tools") tools_raw = j.raw_value();
                else if (k == "reasoning_effort") effort = j.str();
                else if (k == "enable_thinking") enable_thinking = j.boolean();
                else if (k == "chat_template_kwargs" && j.eat('{')) {
                    while (j.p < j.end && !j.eat('}')) {
                        const char* prev_ck = j.p;
                        std::string ck = j.str(); j.eat(':');
                        if (ck == "enable_thinking") enable_thinking = j.boolean();
                        else if (ck == "reasoning_effort") effort = j.str();
                        else j.skip();
                        j.eat(',');
                        if (j.p == prev_ck) break;
                    }
                } else j.skip();
                j.eat(',');
                if (j.p == prev) break;
            }
        }
        std::string prompt = format_nemochonk_prompt(messages, tools_raw, effort, enable_thinking);
        net_send_json(cs, 200, "{\"prompt\":\"" + json_escape(prompt) + "\"}");
    }

    static void handle_chat(NemoEngine& eng, SOCKET cs, const std::string& body) {
        MiniJson j{ body.data(), body.data() + body.size() };
        std::vector<ChatMessage> messages;
        std::vector<ImageInput>  img_inputs;
        std::string tools_raw;
        std::string effort = "high";
        bool stream = false;
        bool enable_thinking = true;
        int64_t top_max_pixels = 0;
        std::string state_id, append_user, append_text;
        bool expel_after = false;

        auto ar = std::make_shared<ActiveRequest>();
        ar->cli = cs;
        ar->gen.is_chat = true;
        ar->gen.max_tokens = 32768;

        if (j.eat('{')) {
            while (j.p < j.end && !j.eat('}')) {
                const char* prev = j.p;
                std::string k = j.str(); j.eat(':');
                if (k == "messages") {
                    parse_messages_json(j, messages, &img_inputs);
                } else if (k == "tools") { tools_raw = j.raw_value(); }
                else if (k == "state_id") { state_id = PrefixStore::sanitize_pin_id(j.str()); }
                else if (k == "append_user") { append_user = j.str(); }
                else if (k == "append_text") { append_text = j.str(); }
                else if (k == "expel_after") { expel_after = j.boolean(); }
                else if (k == "stream") { stream = j.boolean(); }
                else if (k == "return_progress") { ar->gen.return_progress = j.boolean(); }
                else if (k == "max_pixels") { if (j.is_num()) top_max_pixels = (int64_t)j.num(); else j.skip(); }
                else if (k == "max_tokens" || k == "max_completion_tokens" || k == "n_predict") {
                    if (j.is_num()) { int v = (int)j.num(); if (v > 0) ar->gen.max_tokens = v; }
                    else j.skip();
                } else if (k == "temperature") {
                    if (j.is_num()) ar->gen.sample.temperature = (float)j.num(); else j.skip();
                } else if (k == "top_p") {
                    if (j.is_num()) ar->gen.sample.top_p = (float)j.num(); else j.skip();
                } else if (k == "top_k") {
                    if (j.is_num()) ar->gen.sample.top_k = (int)j.num(); else j.skip();
                } else if (k == "min_p") {
                    if (j.is_num()) ar->gen.sample.min_p = (float)j.num(); else j.skip();
                } else if (k == "repeat_penalty") {
                    if (j.is_num()) ar->gen.sample.repeat_penalty = (float)j.num(); else j.skip();
                } else if (k == "seed") {
                    if (j.is_num()) ar->gen.sample.seed = (uint64_t)j.num(); else j.skip();
                } else if (k == "reasoning_budget_tokens" || k == "thinking_budget_tokens") {
                    if (j.is_num()) { int b = (int)j.num(); if (b >= 0) ar->gen.reasoning_budget_tokens = b; }
                    else j.skip();
                } else if (k == "reasoning_effort") { effort = j.str(); }
                else if (k == "enable_thinking") { enable_thinking = j.boolean(); }
                else if (k == "slot_hint" || k == "agent_id") { ar->gen.slot_hint = j.str(); }
                else if (k == "chat_template_kwargs" && j.eat('{')) {
                    while (j.p < j.end && !j.eat('}')) {
                        const char* prev_ck = j.p;
                        std::string ck = j.str(); j.eat(':');
                        if (ck == "enable_thinking") enable_thinking = j.boolean();
                        else if (ck == "reasoning_effort") effort = j.str();
                        else j.skip();
                        j.eat(',');
                        if (j.p == prev_ck) break;
                    }
                } else if (k == "stop") {
                    j.ws();
                    if (j.p < j.end && *j.p == '"') ar->gen.stops.push_back(j.str());
                    else if (j.eat('[')) {
                        while (j.p < j.end && !j.eat(']')) {
                            const char* prev_s = j.p;
                            ar->gen.stops.push_back(j.str());
                            j.eat(',');
                            if (j.p == prev_s) break;
                        }
                    } else j.skip();
                } else j.skip();
                j.eat(',');
                if (j.p == prev) break;
            }
        }

        if (ar->gen.reasoning_budget_tokens == 0) enable_thinking = false;
        if (effort == "off" || effort == "none") enable_thinking = false;
        ar->stream = stream;
        ar->gen.enable_thinking = enable_thinking;

        if (top_max_pixels > 0) {
            for (auto& im : img_inputs) if (im.max_pixels <= 0) im.max_pixels = top_max_pixels;
        }

        // Context MMU v4.3: Direct `state_id` binding -> zero re-transmission of base context!
        if (!state_id.empty()) {
            ar->expel_after = expel_after;
            ar->expel_state_id = state_id;
            std::vector<int32_t> base_toks;
            if (eng.prefix_store.get_state_tokens(state_id, base_toks) && !base_toks.empty() &&
                (!append_user.empty() || !append_text.empty() || messages.empty()))
            {
                if (!append_text.empty()) {
                    append_special_toks(eng.model.tokenizer, base_toks, "[SYSTEM_PROMPT]");
                    append_raw_toks(eng.model.tokenizer, base_toks, append_text);
                    append_special_toks(eng.model.tokenizer, base_toks, "[/SYSTEM_PROMPT]");
                }
                if (!append_user.empty()) {
                    append_special_toks(eng.model.tokenizer, base_toks, "[INST]");
                    append_raw_toks(eng.model.tokenizer, base_toks, append_user);
                    append_special_toks(eng.model.tokenizer, base_toks, "[/INST]");
                    if (!enable_thinking) {
                        append_special_toks(eng.model.tokenizer, base_toks, "[THINK][/THINK]");
                    }
                } else if (append_text.empty()) {
                    // Always append at least 1 delimiter token so `restore_longest_prefix` gets a strict-prefix 100% cache hit!
                    append_special_toks(eng.model.tokenizer, base_toks, enable_thinking ? "[/INST]" : "[/THINK]");
                }
                ar->gen.prompt_tokens = std::move(base_toks);
            } else {
                std::string prompt = format_nemochonk_prompt(messages, tools_raw, effort, enable_thinking);
                ar->gen.prompt_tokens = eng.model.tokenizer.encode(prompt, false, true);
            }
        } else {
            std::string prompt = format_nemochonk_prompt(messages, tools_raw, effort, enable_thinking);
            ar->gen.prompt_tokens = eng.model.tokenizer.encode(prompt, false, true);
        }

        if (!img_inputs.empty()) {
            std::string verr;
            if (!eng.prepare_multimodal(ar->gen.prompt_tokens, img_inputs, ar->gen.images, ar->gen.vis_lookup, verr)) {
                net_send_json(cs, 400, "{\"error\":{\"message\":\"" + json_escape(verr) + "\",\"type\":\"invalid_request_error\"}}");
                return;
            }
        }
        if ((int)ar->gen.prompt_tokens.size() >= eng.ctx_size - 8) {
            net_send_json(cs, 400, "{\"error\":{\"message\":\"prompt exceeds context length\",\"type\":\"invalid_request_error\"}}");
            return;
        }

        if (stream) {
            if (!net_send_str(cs, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")) {
                return;
            }
        }

        eng.submit_request(ar);
        ar->wait_done();
    }

    static void handle_completion(NemoEngine& eng, SOCKET cs, const std::string& body) {
        MiniJson j{ body.data(), body.data() + body.size() };
        std::string prompt;
        std::vector<ImageInput> img_inputs;
        bool stream = false;

        auto ar = std::make_shared<ActiveRequest>();
        ar->cli = cs;
        ar->gen.is_chat = false;
        ar->gen.max_tokens = 2048;

        if (j.eat('{')) {
            while (j.p < j.end && !j.eat('}')) {
                const char* prev = j.p;
                std::string k = j.str(); j.eat(':');
                if (k == "prompt") prompt = j.str();
                else if (k == "stream") stream = j.boolean();
                else if (k == "n_predict" || k == "max_tokens") {
                    if (j.is_num()) ar->gen.max_tokens = std::max(1, (int)j.num()); else j.skip();
                } else if (k == "temperature") { if (j.is_num()) ar->gen.sample.temperature = (float)j.num(); else j.skip(); }
                else if (k == "top_p") { if (j.is_num()) ar->gen.sample.top_p = (float)j.num(); else j.skip(); }
                else if (k == "top_k") { if (j.is_num()) ar->gen.sample.top_k = (int)j.num(); else j.skip(); }
                else if (k == "min_p") { if (j.is_num()) ar->gen.sample.min_p = (float)j.num(); else j.skip(); }
                else if (k == "repeat_penalty") { if (j.is_num()) ar->gen.sample.repeat_penalty = (float)j.num(); else j.skip(); }
                else if (k == "seed") { if (j.is_num()) ar->gen.sample.seed = (uint64_t)j.num(); else j.skip(); }
                else if (k == "image_data" && j.eat('[')) {
                    while (j.p < j.end && !j.eat(']')) {
                        const char* prev_id = j.p;
                        if (j.eat('{')) {
                            ImageInput img{};
                            while (j.p < j.end && !j.eat('}')) {
                                const char* prev_ik = j.p;
                                std::string ik = j.str(); j.eat(':');
                                if (ik == "data") img.url = j.str();
                                else j.skip();
                                j.eat(',');
                                if (j.p == prev_ik) break;
                            }
                            if (!img.url.empty()) img_inputs.push_back(std::move(img));
                        } else j.skip();
                        j.eat(',');
                        if (j.p == prev_id) break;
                    }
                } else if (k == "stop") {
                    j.ws();
                    if (j.p < j.end && *j.p == '"') ar->gen.stops.push_back(j.str());
                    else if (j.eat('[')) {
                        while (j.p < j.end && !j.eat(']')) {
                            const char* prev_s = j.p;
                            ar->gen.stops.push_back(j.str());
                            j.eat(',');
                            if (j.p == prev_s) break;
                        }
                    } else j.skip();
                } else j.skip();
                j.eat(',');
                if (j.p == prev) break;
            }
        }

        ar->stream = stream;
        ar->gen.prompt_tokens = eng.model.tokenizer.encode(prompt, prompt.rfind("<s>", 0) != 0, true);
        if (!img_inputs.empty()) {
            std::string verr;
            if (!eng.prepare_multimodal(ar->gen.prompt_tokens, img_inputs, ar->gen.images, ar->gen.vis_lookup, verr)) {
                net_send_json(cs, 400, "{\"error\":{\"message\":\"" + json_escape(verr) + "\",\"type\":\"invalid_request_error\"}}");
                return;
            }
        }

        if (stream) {
            if (!net_send_str(cs, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n")) {
                return;
            }
        }

        eng.submit_request(ar);
        ar->wait_done();
    }
};

} // namespace nch
