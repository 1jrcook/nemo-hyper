#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <list>
#include <memory>
#include <mutex>
#include <atomic>
#include <thread>
#include <chrono>
#include <functional>
#include "vision_pixtral.h"
#include "nemo_model.h"

// ============================================================================
// Multimodal Image Runtime for nemo-hyper
//
// Features:
//   - Base64 / data-URL decoding (never fetches remote URLs!)
//   - Lazy-loading .nchv Pixtral sidecar (0 GB RAM during text-only runs!)
//   - Automatic idle unload (--vision-idle-s 600 default)
//   - 256 MB LRU encoded-image cache (multi-turn agent loops referencing the
//     same screenshot cost 0 ms!)
//   - Negative content-hashed pseudo-ID expansion (`[IMG]` -> gh x gw rows
//     delimited by `[IMG_BREAK]` (12) and `[IMG_END]` (13)) so PrefixStore
//     and multi-slot residency cache vision KV/GDP identically to text!
// ============================================================================

namespace nch {
namespace mm {

static inline bool base64_decode(const std::string& in, std::vector<uint8_t>& out) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        std::memset(T, -1, sizeof(T));
        const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; ++i) T[(uint8_t)a[i]] = (int8_t)i;
        T[(uint8_t)'-'] = 62;
        T[(uint8_t)'_'] = 63;
        init = true;
    }
    out.clear();
    out.reserve(in.size() * 3 / 4);
    uint32_t acc = 0;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=') break;
        if (c == '\r' || c == '\n' || c == ' ' || c == '\t') continue;
        int v = T[c];
        if (v < 0) return false;
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((uint8_t)((acc >> bits) & 0xFF));
        }
    }
    return !out.empty();
}

static inline bool image_bytes_from_url(const std::string& url, std::vector<uint8_t>& out, std::string& err) {
    std::string b64 = url;
    if (url.rfind("data:", 0) == 0) {
        size_t comma = url.find(',');
        if (comma == std::string::npos || url.substr(0, comma).find(";base64") == std::string::npos) {
            err = "image data URL must be base64";
            return false;
        }
        b64 = url.substr(comma + 1);
    } else if (url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0 || url.rfind("file:", 0) == 0) {
        err = "remote/file image URLs are not fetched; send a data:image/...;base64 URL";
        return false;
    }
    if (!base64_decode(b64, out)) {
        err = "image is not valid base64";
        return false;
    }
    return true;
}

static inline uint64_t hash64(const uint8_t* p, size_t n, uint64_t seed) {
    uint64_t h = 1469598103934665603ULL ^ seed;
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    h ^= (uint64_t)n; h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33; h *= 0xc4ceb9fe1a85ec53ULL; h ^= h >> 33;
    return h;
}

// Negative content-hashed pseudo-ID for image token i (never >= 0, never clashes with Tekken IDs!)
static inline int32_t pseudo_id(uint64_t h, int i) {
    uint64_t x = h + 0x9E3779B97F4A7C15ULL * (uint64_t)(i + 1);
    x ^= x >> 31; x *= 0xbf58476d1ce4e5b9ULL; x ^= x >> 29;
    return -1 - (int32_t)(x & 0x7FFFFFFE);
}

struct ImageEmbed {
    uint64_t hash = 0;
    int gh = 0, gw = 0; // merged spatial grid (tokens = gh * gw)
    int src_w = 0, src_h = 0, rw = 0, rh = 0;
    double encode_ms = 0.0;
    std::vector<float> emb; // [gh * gw * 3072]

    int tokens() const { return gh * gw; }
};

class VisionRuntime {
public:
    bool    ready() const { return !path_.empty(); }
    bool    loaded() const { return loaded_.load(std::memory_order_acquire); }
    int64_t max_pixels     = 2371600; // 1540 x 1540 full Pixtral ceiling
    int64_t default_pixels = 784000;  // ~1000 merged tokens -> crisp UI/code screenshots (~1.8 s)
    size_t  cache_budget_bytes = (size_t)256 << 20;
    int     threads        = 0;
    int     idle_unload_s  = 600;
    double  load_ms        = 0.0;
    uint64_t loads         = 0;
    uint64_t unloads       = 0;
    NchvHeader meta{};
    std::function<void()> on_before_load;
    std::function<void()> on_after_unload;

    ~VisionRuntime() {
        stop_.store(true, std::memory_order_release);
        if (reaper_.joinable()) reaper_.join();
        delete pool_;
        pool_ = nullptr;
    }

    bool configure(const std::string& path, bool eager, std::string& err) {
        if (!vision::PixtralEncoder::probe_header(path, meta, err)) return false;
        path_ = path;
        if (eager) {
            std::lock_guard<std::mutex> lk(enc_mu_);
            if (!load_locked(err)) { path_.clear(); return false; }
        }
        if (idle_unload_s > 0 && !reaper_.joinable()) {
            reaper_ = std::thread([this]() { reap_loop(); });
        }
        return true;
    }

    std::shared_ptr<const ImageEmbed> encode_or_get(
        const std::vector<uint8_t>& bytes, int64_t req_max_px, std::string& err, bool* was_cached = nullptr)
    {
        const int64_t mp = (req_max_px > 0) ? std::min(req_max_px, max_pixels) : std::min(default_pixels, max_pixels);
        const uint64_t h = hash64(bytes.data(), bytes.size(), (uint64_t)mp);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto it = lru_.begin(); it != lru_.end(); ++it) {
                if ((*it)->hash == h) {
                    auto e = *it;
                    lru_.erase(it);
                    lru_.push_front(e);
                    ++hits_;
                    if (was_cached) *was_cached = true;
                    return e;
                }
            }
        }
        if (was_cached) *was_cached = false;

        std::lock_guard<std::mutex> enc_lk(enc_mu_);
        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            for (auto& e : lru_) {
                if (e->hash == h) { ++hits_; if (was_cached) *was_cached = true; return e; }
            }
        }
        if (!load_locked(err)) return nullptr;
        last_use_ = std::chrono::steady_clock::now();

        auto t0 = std::chrono::steady_clock::now();
        int w = 0, hh = 0, ch = 0;
        uint8_t* px = stbi_load_from_memory(bytes.data(), (int)bytes.size(), &w, &hh, &ch, 3);
        if (!px) {
            err = std::string("image decode failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown");
            return nullptr;
        }
        vision::PreparedImage P;
        bool ok = vision::prepare_image(px, w, hh, (int)enc_.hdr.max_image_size,
                                        (int)enc_.hdr.patch_size, (int)enc_.hdr.spatial_merge_size,
                                        enc_.hdr.image_mean, enc_.hdr.image_std, mp, P);
        stbi_image_free(px);
        if (!ok) { err = "invalid image dimensions"; return nullptr; }

        auto e = std::make_shared<ImageEmbed>();
        e->hash = h; e->src_w = w; e->src_h = hh;
        e->rw = P.rw; e->rh = P.rh;
        e->gh = P.gh; e->gw = P.gw;

        if (!pool_) {
            int nt = (threads > 0) ? threads : (int)std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
            pool_ = new ThreadPool(nt);
        }
        int n = enc_.encode(*pool_, P, e->emb);
        if (n <= 0) { err = "vision encode failed"; return nullptr; }
        e->encode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        last_use_ = std::chrono::steady_clock::now();
        ++misses_;

        {
            std::lock_guard<std::mutex> lk(cache_mu_);
            lru_.push_front(e);
            bytes_ += e->emb.size() * sizeof(float);
            while (bytes_ > cache_budget_bytes && lru_.size() > 1) {
                bytes_ -= lru_.back()->emb.size() * sizeof(float);
                lru_.pop_back();
            }
        }
        printf("[vision] Encoded %dx%d -> %dx%d (%dx%d = %d tokens) in %.0f ms\n",
               w, hh, P.rw, P.rh, P.gw, P.gh, n, e->encode_ms);
        fflush(stdout);
        return e;
    }

    void stats(uint64_t& hits, uint64_t& misses, size_t& entries, size_t& bytes) const {
        std::lock_guard<std::mutex> lk(cache_mu_);
        hits = hits_; misses = misses_; entries = lru_.size(); bytes = bytes_;
    }

private:
    bool load_locked(std::string& err) {
        if (loaded_.load(std::memory_order_acquire)) return true;
        if (path_.empty()) { err = "no vision model configured"; return false; }
        if (on_before_load) on_before_load();
        auto t0 = std::chrono::steady_clock::now();
        if (!enc_.load(path_, err)) return false;
        load_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ++loads;
        loaded_.store(true, std::memory_order_release);
        last_use_ = std::chrono::steady_clock::now();
        printf("[vision] Pixtral sidecar loaded in %.0f ms (%.2f GB BF16 BFMMLA)\n",
               load_ms, enc_.hdr.data_size / 1e9);
        fflush(stdout);
        return true;
    }

    void reap_loop() {
        while (!stop_.load(std::memory_order_acquire)) {
            for (int i = 0; i < 20 && !stop_.load(std::memory_order_acquire); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(250));
            }
            if (stop_.load(std::memory_order_acquire) || !loaded_.load(std::memory_order_acquire)) continue;
            std::unique_lock<std::mutex> lk(enc_mu_, std::try_to_lock);
            if (!lk.owns_lock() || !loaded_.load(std::memory_order_acquire)) continue;
            if (std::chrono::steady_clock::now() - last_use_ < std::chrono::seconds(idle_unload_s)) continue;
            enc_.unload();
            loaded_.store(false, std::memory_order_release);
            ++unloads;
            if (on_after_unload) on_after_unload();
            printf("[vision] Pixtral sidecar unloaded after %d s idle (0 GB RAM; LRU cache kept)\n", idle_unload_s);
            fflush(stdout);
        }
    }

    std::string path_;
    std::atomic<bool> loaded_{false}, stop_{false};
    std::chrono::steady_clock::time_point last_use_{};
    std::thread reaper_;
    vision::PixtralEncoder enc_;
    ThreadPool* pool_ = nullptr;
    std::mutex enc_mu_;
    mutable std::mutex cache_mu_;
    std::list<std::shared_ptr<const ImageEmbed>> lru_;
    size_t bytes_ = 0;
    uint64_t hits_ = 0, misses_ = 0;
};

// Expand each `[IMG]` (id=10) placeholder token in `ids` into:
//   ([pseudo_id] * gw + [IMG_BREAK(12)]) * (gh - 1) + [pseudo_id] * gw + [IMG_END(13)]
// and populate `vis_lookup` mapping every negative pseudo-ID -> float[3072] vision vector!
static inline bool expand_images(
    std::vector<int32_t>& ids,
    const std::vector<std::shared_ptr<const ImageEmbed>>& imgs,
    VisEmbLookup& vis_lookup,
    std::string& err,
    int32_t img_tok = 10, int32_t img_break_tok = 12, int32_t img_end_tok = 13)
{
    vis_lookup.by_id.clear();
    if (imgs.empty()) return true;

    size_t n_img = 0;
    for (int32_t t : ids) if (t == img_tok) ++n_img;
    if (n_img != imgs.size()) {
        err = "prompt has " + std::to_string(n_img) + " [IMG] placeholders but " + std::to_string(imgs.size()) + " images";
        return false;
    }

    std::vector<int32_t> out;
    size_t extra = 0;
    for (const auto& e : imgs) extra += (size_t)e->gh * (size_t)(e->gw + 1);
    out.reserve(ids.size() + extra);

    size_t idx_img = 0;
    for (int32_t t : ids) {
        if (t != img_tok) { out.push_back(t); continue; }
        const ImageEmbed& e = *imgs[idx_img++];
        int k = 0;
        for (int r = 0; r < e.gh; ++r) {
            for (int c = 0; c < e.gw; ++c) {
                int32_t pid = pseudo_id(e.hash, k);
                out.push_back(pid);
                vis_lookup.by_id[pid] = e.emb.data() + (size_t)k * 3072;
                ++k;
            }
            out.push_back((r + 1 < e.gh) ? img_break_tok : img_end_tok);
        }
    }
    ids.swap(out);
    return true;
}

} // namespace mm
} // namespace nch
