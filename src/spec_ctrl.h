#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// ============================================================================
// Adaptive Speculation Controller (NemoChonk Built-In MTP Depth 1..3 +
// Zero-Compute Cross-Request Suffix / Prompt Lookup K = 1..6)
// ============================================================================

namespace nch {

class SuffixCache {
public:
    static constexpr std::array<uint32_t, 3> kWindows = {6, 4, 2};
    static constexpr size_t kMaxDrafts       = 6;
    static constexpr size_t kHistoryCapacity = 65536;
    static constexpr size_t kHistoryMask     = kHistoryCapacity - 1;
    static constexpr int32_t kSentinel       = -1;

    struct Proposal {
        int count = 0;
        int window = 0;
        bool from_history = false;
        float token_prob = 0.0f;
        int32_t tokens[kMaxDrafts]{};
    };

    bool enabled = true;
    bool history_enabled = true;

    void reset_request() {
        for (auto& t : tables_) t.clear();
        indexed_ = 0;
        indexed_last_ = kSentinel;
    }

    void index_context(const std::vector<int32_t>& ctx) {
        if (!enabled || ctx.size() < 2) return;
        const size_t end = ctx.size() - 1;
        if (indexed_ > end || (indexed_ > 0 && ctx[indexed_ - 1] != indexed_last_)) reset_request();
        for (size_t pos = indexed_; pos < end; ++pos) {
            for (size_t w = 0; w < kWindows.size(); ++w) {
                const uint32_t len = kWindows[w];
                if (pos + 1 < len) continue;
                tables_[w].insert(window_hash(ctx.data() + pos + 1 - len, len), (uint32_t)pos);
            }
        }
        if (end > indexed_) { indexed_ = end; indexed_last_ = ctx[end - 1]; }
    }

    void record_output(const std::vector<int32_t>& tokens) {
        if (!enabled || !history_enabled || tokens.size() < 5) return;
        if (history_ring_.empty()) history_ring_.assign(kHistoryCapacity, kSentinel);
        auto push = [&](int32_t tok) { history_ring_[history_total_ & kHistoryMask] = tok; ++history_total_; };
        push(kSentinel);
        const uint64_t start = history_total_;
        for (int32_t t : tokens) push(t);
        const uint64_t finish = history_total_;
        for (uint64_t pos = start; pos + 1 < finish; ++pos) {
            for (size_t w = 0; w < kWindows.size(); ++w) {
                const uint32_t len = kWindows[w];
                if (pos + 1 < start + len) continue;
                int32_t tmp[8];
                for (uint32_t j = 0; j < len; ++j) tmp[j] = history_ring_[(pos + 1 - len + j) & kHistoryMask];
                history_tables_[w].insert(window_hash(tmp, len), pos);
            }
        }
    }

    Proposal propose(const std::vector<int32_t>& ctx, int max_drafts) {
        Proposal out{};
        if (!enabled || max_drafts <= 0 || ctx.size() < 2) return out;
        const int cap = std::min(max_drafts, (int)kMaxDrafts);
        index_context(ctx);
        const size_t n = ctx.size();
        for (size_t w = 0; w < kWindows.size(); ++w) {
            const uint32_t len = kWindows[w];
            if (n < len) continue;
            const uint32_t end1 = tables_[w].find(window_hash(ctx.data() + n - len, len));
            if (end1 == 0) continue;
            const size_t pos = (size_t)(end1 - 1);
            if (pos + 1 >= n || pos + 1 < len) continue;
            if (std::memcmp(ctx.data() + pos + 1 - len, ctx.data() + n - len, len * sizeof(int32_t)) != 0) continue;
            size_t match = len;
            while (match < 128 && pos + 1 > match && n > match && ctx[pos - match] == ctx[n - 1 - match]) ++match;
            const int avail = (int)std::min<size_t>((size_t)cap, n - 1 - pos);
            if (avail <= 0) continue;
            out.count = avail; out.window = (int)len; out.from_history = false;
            out.token_prob = (float)compute_prob(hits_[w], misses_[w], match, 1.0, 3.0);
            for (int j = 0; j < avail; ++j) out.tokens[j] = ctx[pos + 1 + (size_t)j];
            return out;
        }
        if (!history_enabled || history_ring_.empty() || history_total_ < 4) return out;
        const uint64_t oldest = history_total_ > kHistoryCapacity ? history_total_ - kHistoryCapacity : 0;
        for (size_t w = 0; w < kWindows.size(); ++w) {
            const uint32_t len = kWindows[w];
            if (n < len) continue;
            const uint64_t end1 = history_tables_[w].find(window_hash(ctx.data() + n - len, len));
            if (end1 == 0) continue;
            const uint64_t pos = end1 - 1;
            if (pos + 1 >= history_total_ || pos + 1 < oldest + len) continue;
            bool ok = true;
            for (uint32_t j = 0; j < len; ++j) {
                if (history_ring_[(pos + 1 - len + j) & kHistoryMask] != ctx[n - len + j]) { ok = false; break; }
            }
            if (!ok) continue;
            size_t match = len;
            while (match < 128 && pos >= oldest + match && n > match) {
                int32_t ht = history_ring_[(pos - match) & kHistoryMask];
                if (ht == kSentinel || ht != ctx[n - 1 - match]) break;
                ++match;
            }
            int avail = 0;
            for (int j = 0; j < cap && pos + 1 + (uint64_t)j < history_total_; ++j) {
                int32_t tok = history_ring_[(pos + 1 + (uint64_t)j) & kHistoryMask];
                if (tok == kSentinel) break;
                out.tokens[avail++] = tok;
            }
            if (avail <= 0) continue;
            out.count = avail; out.window = (int)len; out.from_history = true;
            out.token_prob = (float)compute_prob(hist_hits_[w], hist_misses_[w], match, 1.0, 4.0);
            return out;
        }
        return out;
    }

    void observe(int proposed, int accepted, int window, bool from_history) {
        if (proposed <= 0) return;
        int wi = -1;
        for (size_t i = 0; i < kWindows.size(); ++i) if ((int)kWindows[i] == window) { wi = (int)i; break; }
        if (wi < 0) return;
        double& h = from_history ? hist_hits_[wi] : hits_[wi];
        double& m = from_history ? hist_misses_[wi] : misses_[wi];
        h = h * 0.9 + (double)accepted;
        m = m * 0.9 + (double)(accepted < proposed ? 1 : 0);
    }

private:
    struct WindowTable {
        std::vector<uint64_t> keys; std::vector<uint32_t> ends; size_t size = 0;
        void insert(uint64_t key, uint32_t end) {
            if ((size + 1) * 2 > keys.size()) {
                auto ok = std::move(keys); auto oe = std::move(ends);
                size_t cap = std::max<size_t>(4096, ok.size() * 2);
                keys.assign(cap, 0); ends.assign(cap, 0); size = 0;
                for (size_t i = 0; i < ok.size(); ++i) if (oe[i] != 0) insert(ok[i], oe[i] - 1);
            }
            const size_t mask = keys.size() - 1;
            for (size_t s = (size_t)key & mask;; s = (s + 1) & mask) {
                if (ends[s] == 0) { keys[s] = key; ends[s] = end + 1; ++size; return; }
                if (keys[s] == key) { ends[s] = end + 1; return; }
            }
        }
        uint32_t find(uint64_t key) const noexcept {
            if (keys.empty()) return 0;
            const size_t mask = keys.size() - 1;
            for (size_t s = (size_t)key & mask;; s = (s + 1) & mask) {
                if (ends[s] == 0) return 0;
                if (keys[s] == key) return ends[s];
            }
        }
        void clear() noexcept { std::fill(keys.begin(), keys.end(), 0); std::fill(ends.begin(), ends.end(), 0); size = 0; }
    };
    struct HistoryTable {
        static constexpr size_t kSets = 16384, kWays = 4;
        struct Slot { uint64_t key = 0; uint64_t end1 = 0; };
        std::vector<Slot> slots;
        void insert(uint64_t key, uint64_t end) {
            if (slots.empty()) slots.resize(kSets * kWays);
            const size_t base = (size_t)(key & (kSets - 1)) * kWays;
            size_t victim = base; uint64_t min_e = slots[base].end1;
            for (size_t w = 0; w < kWays; ++w) {
                Slot& s = slots[base + w];
                if (s.end1 != 0 && s.key == key) { s.end1 = end + 1; return; }
                if (s.end1 < min_e) { min_e = s.end1; victim = base + w; }
            }
            slots[victim] = {key, end + 1};
        }
        uint64_t find(uint64_t key) const noexcept {
            if (slots.empty()) return 0;
            const size_t base = (size_t)(key & (kSets - 1)) * kWays;
            for (size_t w = 0; w < kWays; ++w) {
                const Slot& s = slots[base + w];
                if (s.end1 != 0 && s.key == key) return s.end1;
            }
            return 0;
        }
    };
    static inline uint64_t window_hash(const int32_t* toks, uint32_t len) {
        uint64_t h = 0x9e3779b97f4a7c15ULL ^ len;
        for (uint32_t i = 0; i < len; ++i) { h ^= (uint32_t)toks[i]; h *= 0xff51afd7ed558ccdULL; h ^= h >> 32; }
        return h;
    }
    static inline double compute_prob(double h, double m, size_t match, double ph, double pm) {
        double bonus = (match > 8) ? (double)(match - 8) : 0.0;
        return std::clamp((h + ph + bonus) / (h + m + ph + pm + bonus), 0.05, 0.97);
    }

    std::array<WindowTable, 3>  tables_;
    std::array<HistoryTable, 3> history_tables_;
    std::array<double, 3> hits_{0,0,0}, misses_{0,0,0}, hist_hits_{0,0,0}, hist_misses_{0,0,0};
    size_t indexed_ = 0;
    int32_t indexed_last_ = kSentinel;
    std::vector<int32_t> history_ring_;
    uint64_t history_total_ = 0;
};

enum class SpecMode { Auto, Lookup, Mtp, None };
enum class SpecSource { None = 0, Mtp = 1, Lookup = 2 };
struct SpecDecision { SpecSource source = SpecSource::None; int k = 0; };

class SpecController {
public:
    SpecMode mode = SpecMode::Auto;
    int      max_mtp_k = 3; // NemoChonk MTP natively trained to depth 3!
    double   mtp_accept_ewma = 0.72;
    double   ewma_succ = 7.2;
    double   ewma_trials = 10.0;
    double   base_ms = 43.0;
    double   token_share = 0.12;
    double   mtp_draft_ms = 1.0;

    // v3.1 Online Throughput-Bandit state:
    //   - Per-depth conditional acceptance p_depth[0..2] (models real depth-1/2/3 decay!)
    //   - Measured EWMA wall-clock latency step_ms_[0..3] for K = 0..3
    double   p_depth[3] = { 0.72, 0.62, 0.54 };
    double   step_ms[4] = { 43.0, 48.0, 53.0, 58.0 };
    uint64_t depth_obs[3] = { 0, 0, 0 };
    uint64_t step_obs[4]  = { 0, 0, 0, 0 };
    double   ssd_wait_ewma_ = 0.0;
    bool     steady_high_ssd_ = false;
    bool     was_steady_ = false;
    double   conf_cal_ = 0.92;   // Online calibration factor: empirical_acc / draft_p_top1
    mutable uint64_t decide_ticks_ = 0;

    std::atomic<uint64_t> mtp_steps{0}, mtp_proposed{0}, mtp_accepted{0};
    std::atomic<uint64_t> lookup_steps{0}, lookup_accepted{0}, plain_steps{0};

    static SpecMode parse_mode(const std::string& s) {
        if (s == "auto") return SpecMode::Auto;
        if (s == "lookup" || s == "suffix") return SpecMode::Lookup;
        if (s == "mtp" || s == "dflash2") return SpecMode::Mtp;
        if (s == "none" || s == "off") return SpecMode::None;
        return SpecMode::Auto;
    }
    static const char* mode_name(SpecMode m) {
        switch (m) {
            case SpecMode::Auto: return "auto";
            case SpecMode::Lookup: return "lookup";
            case SpecMode::Mtp: return "mtp";
            case SpecMode::None: return "none";
        }
        return "auto";
    }

    double expected_tokens_geom(double p, int k) const {
        double sum = 1.0, run = 1.0;
        for (int i = 0; i < k; ++i) { run *= p; sum += run; }
        return sum;
    }

    // Exact conditional expected tokens for MTP depth k = 1..3: 1 + p0 + p0*p1 + p0*p1*p2
    double expected_tokens_mtp(int k) const {
        double sum = 1.0, run = 1.0;
        for (int i = 0; i < k && i < 3; ++i) {
            run *= p_depth[i];
            sum += run;
        }
        return sum;
    }

    // v3.8 Confidence-Gated Dynamic MTP (K in {0, 1, 2, 3}):
    // Active under Auto mode on SSD-bound tight-RAM regimes (18-22 GB) where verifying a
    // doomed low-confidence draft token wastes +30-40 ms of NVMe reads + pollutes expert cache!
    bool should_confidence_gate() const {
        return mode == SpecMode::Auto && steady_high_ssd_;
    }

    // Closed-form throughput-optimal confidence gate for drafting depth `d` (0, 1, 2):
    //   Accepts drafting token `d` iff marginal expected token gain exceeds marginal latency ratio:
    //     (E_prev + cal * cum_p_after) / T_{d+1} > E_prev / T_d
    //   where T_0..T_3 are REAL measured EWMA step latencies!
    bool accept_draft_confidence(int d, float p_k, double cum_p_before, double e_prev) const {
        if (d < 0 || d >= 3) return false;
        const bool extreme_ssd = (ssd_wait_ewma_ >= 26.0); // 16-20 GB heavy SSD-bound vs 24 GB light SSD
        const double slope = extreme_ssd ? 0.34 : 0.22;
        const double t0 = std::max(10.0, (step_obs[0] >= 2)
            ? step_ms[0]
            : ((step_obs[1] >= 2) ? (step_ms[1] / (1.0 + (extreme_ssd ? 0.34 : 0.14))) : step_ms[0]));
        const double t_prev = (step_obs[d] >= 2) ? step_ms[d] : (t0 * (1.0 + slope * d));
        const double t_cur  = (step_obs[d + 1] >= 2) ? step_ms[d + 1] : (t0 * (1.0 + slope * (d + 1)));
        // Compare against BOTH immediate previous depth AND best observed lower depth (e.g. K=1!)
        // so a noisy high T_2 never tricks d=2 into accepting an even slower K=3!
        double best_prev_rate = e_prev / std::max(10.0, t_prev);
        if (d >= 2 && step_obs[1] >= 2) {
            double e1 = 1.0 + p_depth[0];
            best_prev_rate = std::max(best_prev_rate, e1 / std::max(10.0, step_ms[1]));
        }
        const double p_eff = std::clamp((double)p_k * conf_cal_, 0.02, 0.99);
        const double cum_after = cum_p_before * p_eff;
        const double req_from_best = best_prev_rate * t_cur - e_prev;
        const double cost_ratio = std::clamp((t_cur - t_prev) / std::max(10.0, t_prev), 0.05, 0.95);
        const double req = std::max(e_prev * cost_ratio, req_from_best);
        const double min_floor = (d == 0) ? (extreme_ssd ? 0.22 : 0.10) : ((d == 1) ? 0.34 : 0.42);
        const double max_ceil  = (d == 0) ? (extreme_ssd ? 0.65 : 0.32) : 1.01;
        const double thresh = std::clamp(req, min_floor, max_ceil);
        return cum_after >= thresh;
    }

    void observe_confidence(int proposed, int accepted, const float* draft_probs) {
        if (proposed <= 0 || !draft_probs) return;
        const int lim = std::min(proposed, 3);
        for (int d = 0; d < lim; ++d) {
            double pred = std::clamp((double)draft_probs[d], 0.15, 0.99);
            double obs  = (d < accepted) ? 1.0 : 0.0;
            double ratio = std::clamp(obs / pred, 0.40, 1.35);
            conf_cal_ = std::clamp(conf_cal_ * 0.94 + ratio * 0.06, 0.70, 1.15);
            if (d >= accepted) break;
        }
    }

    SpecDecision decide(bool mtp_ready, int lookup_avail, float lookup_prob) const {
        if (mode == SpecMode::None) return {SpecSource::None, 0};
        if (mode == SpecMode::Mtp) {
            return mtp_ready ? SpecDecision{SpecSource::Mtp, std::clamp(max_mtp_k, 1, 3)} : SpecDecision{SpecSource::None, 0};
        }
        if (mode == SpecMode::Lookup) {
            if (lookup_avail > 0 && lookup_prob >= 0.35f) {
                int bk = 1; double br = 0;
                for (int k = 1; k <= std::min(lookup_avail, 6); ++k) {
                    double r = expected_tokens_geom(lookup_prob, k) / (step_ms[0] * (1.0 + token_share * k));
                    if (r > br) { br = r; bk = k; }
                }
                return {SpecSource::Lookup, bk};
            }
            return {SpecSource::None, 0};
        }

        // Auto Online Throughput-Bandit: arbitrate Plain vs MTP(1..max_mtp_k) vs Lookup(1..6)
        // using REAL measured ms/step and REAL per-depth conditional acceptance!
        ++decide_ticks_;
        SpecDecision best{SpecSource::None, 0};
        double best_rate = 1.0 / std::max(5.0, step_ms[0]);

        const int k_cap = std::clamp(max_mtp_k, 1, 3);
        if (mtp_ready) {
            if (should_confidence_gate()) {
                // In SSD-bound regime, delegate exact per-token K in {0, 1, 2, 3} to live
                // MTP softmax confidence gating (zero wasted NVMe reads on uncertain tokens,
                // while unlocking K=2..3 on high-confidence streaks!).
                best = {SpecSource::Mtp, k_cap};
                best_rate = std::max(best_rate, expected_tokens_mtp(1) / std::max(5.0, step_ms[1]));
            } else {
                int best_k = 0;
                double best_mtp_rate = best_rate;
                const double eff_share = steady_high_ssd_ ? 0.28 : token_share;
                for (int k = 1; k <= k_cap; ++k) {
                    double est_ms = (step_obs[k] >= 2)
                        ? step_ms[k]
                        : (step_ms[0] * (1.0 + eff_share * k) + mtp_draft_ms * k);
                    double rate = expected_tokens_mtp(k) / std::max(5.0, est_ms);
                    if (rate > best_mtp_rate * 1.01) {
                        best_mtp_rate = rate;
                        best_k = k;
                    }
                }
                if (best_k > 0) {
                    if ((decide_ticks_ % 24ULL) == 0 && k_cap >= 2) {
                        int probe_k = (best_k < k_cap) ? (best_k + 1) : (best_k - 1);
                        if (probe_k >= 1 && probe_k <= k_cap) best_k = probe_k;
                    }
                    best_rate = best_mtp_rate;
                    best = {SpecSource::Mtp, best_k};
                } else if ((decide_ticks_ % 16ULL) == 0) {
                    best = {SpecSource::Mtp, 1};
                }
            }
        }
        if (lookup_avail > 0) {
            double p = std::clamp((double)lookup_prob, 0.05, 0.97);
            for (int k = 1; k <= std::min(lookup_avail, 6); ++k) {
                double est_ms = (k <= 3 && step_obs[k] >= 2)
                    ? std::max(5.0, step_ms[k] - mtp_draft_ms * k)
                    : (step_ms[0] * (1.0 + token_share * k));
                double rate = expected_tokens_geom(p, k) / est_ms;
                if (rate > best_rate * 1.04) { best_rate = rate; best = {SpecSource::Lookup, k}; }
            }
        }
        return best;
    }

    void record_outcome(SpecSource src, int proposed, int accepted, double elapsed_ms,
                        double ssd_wait_ms = 0.0, bool steady_state = false) {
        // During initial cold-start warmup, discount transient NVMe fills (20% weight) so one-time misses
        // don't disable MTP; once RAM cache is full (steady_state), include 85% of real NVMe wait so
        // the bandit picks the exact wall-clock throughput-maximizing K (1..3) for 18-20 GB budgets!
        // When RAM cache transitions from cold warmup (empty slots) -> steady-state full cache,
        // reset step_obs so K=1/2/3 are measured apples-to-apples under true 85% SSD weighting!
        if (steady_state && !was_steady_) {
            was_steady_ = true;
            for (int k = 0; k < 4; ++k) step_obs[k] = 0;
        }
        const double ssd_w = steady_state ? 0.85 : 0.20;
        ssd_wait_ewma_ = (ssd_wait_ewma_ <= 0.0) ? ssd_wait_ms : (ssd_wait_ewma_ * 0.75 + ssd_wait_ms * 0.25);
        steady_high_ssd_ = steady_state && (ssd_wait_ewma_ > 8.0);
        double eff_ms = (ssd_wait_ms > 0.0 && elapsed_ms > ssd_wait_ms)
            ? std::max(5.0, (elapsed_ms - ssd_wait_ms) + ssd_w * ssd_wait_ms)
            : elapsed_ms;

        if (src == SpecSource::Mtp) {
            mtp_steps.fetch_add(1, std::memory_order_relaxed);
            mtp_proposed.fetch_add((uint64_t)proposed, std::memory_order_relaxed);
            mtp_accepted.fetch_add((uint64_t)accepted, std::memory_order_relaxed);

            int trials = std::min(accepted + 1, proposed);
            ewma_succ   = ewma_succ   * 0.92 + (double)accepted;
            ewma_trials = ewma_trials * 0.92 + (double)trials;
            mtp_accept_ewma = std::clamp(ewma_succ / std::max(1.0, ewma_trials), 0.10, 0.96);

            // Update per-depth conditional acceptance probabilities (faster initial alpha for quick convergence!)
            const int lim = std::min(proposed, 3);
            for (int d = 0; d < lim; ++d) {
                const double ap = (depth_obs[d] < 6) ? 0.25 : 0.10;
                if (d < accepted) {
                    p_depth[d] = std::clamp(p_depth[d] * (1.0 - ap) + ap * 1.0, 0.05, 0.98);
                    ++depth_obs[d];
                } else {
                    p_depth[d] = std::clamp(p_depth[d] * (1.0 - ap) + ap * 0.0, 0.05, 0.98);
                    ++depth_obs[d];
                    break; // higher depths were never reached on this step!
                }
            }
            if (proposed >= 1 && proposed <= 3 && eff_ms > 5.0 && eff_ms < 5000.0) {
                // Guard against one-time Turn-1 HTP0 first-dispatch graph-init spikes (~350-500ms)
                // poisoning step_ms[1..3] and locking out profitable K=2/K=3!
                const double base_ref = std::max(30.0, step_ms[0]);
                const double init_cap = std::max(140.0, base_ref * (1.0 + 0.55 * (double)proposed));
                if (step_obs[proposed] == 0) {
                    if (eff_ms <= init_cap) {
                        step_ms[proposed] = eff_ms;
                        ++step_obs[proposed];
                    }
                } else {
                    const double am = (step_obs[proposed] < 4) ? 0.45 : 0.15;
                    double clamped = std::clamp(eff_ms, step_ms[proposed] * 0.5, step_ms[proposed] * 1.6);
                    step_ms[proposed] = step_ms[proposed] * (1.0 - am) + clamped * am;
                    ++step_obs[proposed];
                }
                // Keep unobserved step_ms[0] anchored to current power-state / context speed
                // so a stale hardcoded 55ms prior never falsely beats real battery/256K K=3 latency!
                if (step_obs[0] == 0 && step_obs[proposed] > 0) {
                    double est0 = step_ms[proposed] / (1.0 + token_share * (double)proposed);
                    step_ms[0] = est0;
                    base_ms    = est0;
                }
            }
        } else if (src == SpecSource::Lookup) {
            lookup_steps.fetch_add(1, std::memory_order_relaxed);
            lookup_accepted.fetch_add((uint64_t)accepted, std::memory_order_relaxed);
        } else {
            plain_steps.fetch_add(1, std::memory_order_relaxed);
            if (eff_ms > 5.0 && eff_ms < 5000.0) {
                if (step_obs[0] == 0) {
                    step_ms[0] = eff_ms;
                } else {
                    double clamped = std::clamp(eff_ms, step_ms[0] * 0.5, step_ms[0] * 1.8);
                    step_ms[0] = step_ms[0] * 0.85 + clamped * 0.15;
                }
                base_ms = step_ms[0];
                ++step_obs[0];
            }
        }
    }
};

} // namespace nch
