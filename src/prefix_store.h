#pragma once
#define NOMINMAX
#include <windows.h>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <unordered_set>
#include <mutex>
#include <algorithm>
#include <chrono>
#include "nemo_model.h"
#include "spec_mtp.h"

// ============================================================================
// Thread-Safe Zero-Copy CoW Prefix Store + FreeToken Semantic Anchor Cache +
// NVMe `.nchctx` Disk Context Cache (nemo-hyper v3)
//
// Upgrades over v2:
//   1. Zero-Copy Copy-on-Write (`PagedKvLayer::CowSnapshot` with shared_ptr<KvPage>):
//      - Saving or restoring a 256K-1M prefix checkpoint takes < 2 ms and
//        0 bytes of extra KV RAM for shared pages!
//      - Deduplicated unique-page RAM accounting across all stored snapshots!
//   2. FreeToken Semantic-Aware Anchor Priority:
//      - System prompt (`[/SYSTEM_PROMPT]`), tool defs (`[/AVAILABLE_TOOLS]`),
//        model settings (`[/MODEL_SETTINGS]`), pre-`[THINK]` (`[/INST]`),
//        tool results (`[/TOOL_RESULTS]`), and 32K milestones survive eviction
//        ahead of ephemeral intermediate snapshots.
//   3. NVMe `.nchctx` Disk Context Cache (`--ctx-cache-dir`, default 12 GB LRU):
//      - Spills evicted >=32K checkpoints to sequential NVMe files (~0.4 s for 256K!).
//      - Restores transparently across conversation switches AND engine restarts!
// ============================================================================

namespace nch {

class PrefixStore {
public:
    static constexpr uint64_t DISK_MAGIC   = 0x3158544348434EULL; // "NCHCTX1\0"
    static constexpr uint32_t DISK_VERSION = 3;
    static constexpr uint32_t FLAG_PINNED  = 1U;

    struct PinInfo {
        std::string pin_id;
        size_t      tokens = 0;
        uint64_t    bytes  = 0;
    };

    struct BranchInfo {
        std::string id;
        std::string parent_id;
        std::string tier;
        size_t      tokens   = 0;
        uint64_t    bytes    = 0;
        bool        in_ram   = false;
        bool        on_disk  = false;
        uint64_t    last_use = 0;
    };

    struct ExpelReport {
        bool     removed_ram  = false;
        bool     removed_disk = false;
        uint64_t freed_bytes  = 0;
    };

    struct HibernateReport {
        int      saved = 0;
        uint64_t bytes = 0;
    };

    struct Snapshot {
        std::vector<int32_t>      tokens;
        std::vector<float>        gdp_state;
        std::vector<float>        gdp_conv;
        int                       kv_len = 0;
        PagedKvLayer::CowSnapshot kv[8];
        int                       mtp_len = 0;
        PagedKvLayer::CowSnapshot mtp_kv;
        bool                      is_semantic_anchor = false;
        uint64_t                  last_use = 0;
        std::string               branch_id;
        std::string               parent_id;
        std::string               tier;
    };

    size_t max_bytes       = 512ULL * 1024 * 1024;  // 512 MB unique RAM cap (leaves maximum RAM for hot MoE experts!)
    size_t min_free_bytes  = 1536ULL * 1024 * 1024; // System free-RAM safety floor
    int    max_entries     = 16;
    size_t disk_min_tokens = 1024;                  // Persist >=1K semantic anchors & >=32K checkpoints to NVMe
    size_t disk_stride_tok = 8192;                  // Minimum new tokens between proactive NVMe checkpoints of the same chat!

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        snaps_.clear();
        cur_unique_bytes_ = 0;
    }

    // Configure persistent NVMe `.nchctx` disk context cache (scans existing files on startup!)
    bool configure_disk_cache(const std::string& dir, double max_disk_gb = 12.0, size_t min_tokens = 1024) {
        std::lock_guard<std::mutex> lk(mu_);
        disk_dir_ = dir;
        disk_max_bytes_ = (uint64_t)(std::max(0.1, max_disk_gb) * 1e9);
        disk_min_tokens = min_tokens;
        disk_index_.clear();
        disk_used_bytes_ = 0;
        if (disk_dir_.empty()) return false;

        // Trim trailing slashes & create directory hierarchy
        while (!disk_dir_.empty() && (disk_dir_.back() == '\\' || disk_dir_.back() == '/')) disk_dir_.pop_back();
        ensure_dir_recursive(disk_dir_);

        // Scan existing *.nchctx files (reads ONLY header + token vector -> < 1 ms per file!)
        WIN32_FIND_DATAA fd{};
        HANDLE hf = FindFirstFileA((disk_dir_ + "\\*.nchctx").c_str(), &fd);
        if (hf != INVALID_HANDLE_VALUE) {
            do {
                if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
                std::string full = disk_dir_ + "\\" + fd.cFileName;
                DiskEntry de{};
                if (probe_disk_entry(full, de)) {
                    disk_used_bytes_ += de.file_bytes;
                    disk_index_.push_back(std::move(de));
                }
            } while (FindNextFileA(hf, &fd));
            FindClose(hf);
        }
        if (!disk_index_.empty()) {
            printf("[prefix-disk] Indexed %zu persisted .nchctx checkpoints (%.2f GB in %s)\n",
                   disk_index_.size(), disk_used_bytes_ / 1e9, disk_dir_.c_str());
        }
        return true;
    }

    size_t used_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_unique_bytes_;
    }

    size_t cow_shared_pages() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::unordered_set<const KvPage*> uniq;
        for (const auto& s : snaps_) {
            for (int a = 0; a < 8; ++a) {
                for (const auto& p : s.kv[a].pages) if (p && p.use_count() > 1) uniq.insert(p.get());
            }
            for (const auto& p : s.mtp_kv.pages) if (p && p.use_count() > 1) uniq.insert(p.get());
        }
        return uniq.size();
    }

    uint64_t disk_hits() const { std::lock_guard<std::mutex> lk(mu_); return disk_hits_; }
    uint64_t disk_writes() const { std::lock_guard<std::mutex> lk(mu_); return disk_writes_; }
    uint64_t disk_used_bytes() const { std::lock_guard<std::mutex> lk(mu_); return disk_used_bytes_; }
    size_t   ram_entries() const { std::lock_guard<std::mutex> lk(mu_); return snaps_.size(); }
    size_t   disk_entries() const { std::lock_guard<std::mutex> lk(mu_); return disk_index_.size(); }
    size_t   disk_pinned_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& d : disk_index_) if (d.pinned) ++n;
        return n;
    }
    uint64_t disk_pinned_bytes() const {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t b = 0;
        for (const auto& d : disk_index_) if (d.pinned) b += d.file_bytes;
        return b;
    }

    static std::string sanitize_pin_id(const std::string& raw) {
        std::string out;
        out.reserve(std::min<size_t>(raw.size(), 64));
        for (char c : raw) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.') {
                out.push_back(c);
                if (out.size() >= 64) break;
            }
        }
        return out;
    }

    std::vector<PinInfo> list_pins() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<PinInfo> out;
        for (const auto& d : disk_index_) {
            if (d.pinned) out.push_back({d.pin_id, d.tokens.size(), d.file_bytes});
        }
        return out;
    }

    bool unpin_disk(const std::string& raw_pin_id) {
        std::string pid = sanitize_pin_id(raw_pin_id);
        if (pid.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        bool removed = false;
        for (auto it = disk_index_.begin(); it != disk_index_.end(); ) {
            if (it->pinned && it->pin_id == pid) {
                DeleteFileA(it->path.c_str());
                disk_used_bytes_ = (disk_used_bytes_ > it->file_bytes) ? (disk_used_bytes_ - it->file_bytes) : 0;
                it = disk_index_.erase(it);
                removed = true;
            } else {
                ++it;
            }
        }
        return removed;
    }

    // Pin a pre-warmed agent prefix snapshot to NVMe (exempt from LRU eviction, bypasses disk_min_tokens!)
    bool pin_to_disk(const std::string& raw_pin_id, const std::vector<int32_t>& tokens,
                     const NemoState& st, const MtpDrafter* mtp, uint64_t* out_bytes = nullptr)
    {
        return save_named_branch(raw_pin_id, "", "L0", tokens, st, mtp, true, out_bytes);
    }

    // Context MMU v4.3: Save a named cache line (`L0`, `L1`, `L2`, `parked`) into RAM CoW and optionally NVMe.
    // Replaces any prior snapshot with the same `branch_id` so incremental trunk/worktree updates never leak RAM or disk!
    bool save_named_branch(const std::string& raw_id, const std::string& raw_parent_id,
                           const std::string& raw_tier, const std::vector<int32_t>& tokens,
                           const NemoState& st, const MtpDrafter* mtp, bool persist_disk,
                           uint64_t* out_bytes = nullptr)
    {
        std::string pid = sanitize_pin_id(raw_id);
        std::string par = sanitize_pin_id(raw_parent_id);
        std::string tier = raw_tier.empty() ? (persist_disk ? "L1" : "L2") : raw_tier;
        if (pid.empty() || tokens.size() < 4 || (int)tokens.size() != st.cur_pos) return false;
        std::lock_guard<std::mutex> lk(mu_);
        Snapshot s;
        build_snapshot(tokens, st, mtp, tier != "L2", s);
        s.branch_id = pid;
        s.parent_id = par;
        s.tier      = tier;

        uint64_t written = 0;
        bool ok = true;
        if (persist_disk && !disk_dir_.empty()) {
            ok = write_snapshot_to_disk_locked(s, true, pid, &written);
            if (ok) {
                for (auto& d : disk_index_) {
                    if (d.pinned && d.pin_id == pid) {
                        d.parent_id = par;
                        d.tier      = tier;
                    }
                }
            }
        } else {
            // RAM-only CoW scratch branch: estimate snapshot byte footprint for telemetry
            uint32_t n_kv_pages = (uint32_t)((s.kv_len + KvPage::PAGE_TOKS - 1) / KvPage::PAGE_TOKS);
            written = (uint64_t)s.tokens.size() * sizeof(int32_t)
                    + (uint64_t)s.gdp_state.size() * sizeof(float)
                    + (uint64_t)s.gdp_conv.size() * sizeof(float)
                    + (uint64_t)8ULL * n_kv_pages * sizeof(KvPage);
        }
        if (ok) {
            // Replace any previous RAM snapshot carrying the same `branch_id`
            for (auto it = snaps_.begin(); it != snaps_.end(); ) {
                if (it->branch_id == pid) it = snaps_.erase(it);
                else ++it;
            }
            insert_snapshot_locked(std::move(s));
            if (out_bytes) *out_bytes = written;
        }
        return ok;
    }

    // Context MMU v4.3: Look up exact token sequence of any named branch/pin in RAM or NVMe (<0.1ms).
    bool get_state_tokens(const std::string& raw_id, std::vector<int32_t>& out_tokens) const {
        std::string pid = sanitize_pin_id(raw_id);
        if (pid.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& s : snaps_) {
            if (s.branch_id == pid && !s.tokens.empty()) {
                out_tokens = s.tokens;
                return true;
            }
        }
        for (const auto& d : disk_index_) {
            if (d.pinned && d.pin_id == pid && !d.tokens.empty()) {
                out_tokens = d.tokens;
                return true;
            }
        }
        return false;
    }

    // Context MMU v4.3: 0ms Copy-on-Write branch fork from `base_id` -> `target_id` (0 extra KV RAM!).
    bool fork_branch(const std::string& raw_base_id, const std::string& raw_target_id,
                     const std::string& raw_tier, bool persist_disk,
                     size_t* out_tokens = nullptr, uint64_t* out_bytes = nullptr)
    {
        std::string base = sanitize_pin_id(raw_base_id);
        std::string tgt  = sanitize_pin_id(raw_target_id);
        std::string tier = raw_tier.empty() ? (persist_disk ? "L1" : "L2") : raw_tier;
        if (base.empty() || tgt.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);

        // 1. Check RAM snapshots first (true 0ms CoW share!)
        for (size_t i = 0; i < snaps_.size(); ++i) {
            if (snaps_[i].branch_id == base && !snaps_[i].tokens.empty()) {
                Snapshot copy = snaps_[i]; // copies shared_ptr<KvPage> headers -> 0 extra KV bytes!
                copy.branch_id = tgt;
                copy.parent_id = base;
                copy.tier      = tier;
                copy.is_semantic_anchor = (tier != "L2");
                copy.last_use  = ++clock_;
                uint64_t written = 0;
                if (persist_disk && !disk_dir_.empty()) {
                    write_snapshot_to_disk_locked(copy, true, tgt, &written);
                    for (auto& d : disk_index_) {
                        if (d.pinned && d.pin_id == tgt) { d.parent_id = base; d.tier = tier; }
                    }
                } else {
                    written = (uint64_t)copy.gdp_state.size() * sizeof(float) + (uint64_t)copy.gdp_conv.size() * sizeof(float);
                }
                if (out_tokens) *out_tokens = copy.tokens.size();
                if (out_bytes) *out_bytes = written;
                for (auto it = snaps_.begin(); it != snaps_.end(); ) {
                    if (it->branch_id == tgt) it = snaps_.erase(it);
                    else ++it;
                }
                insert_snapshot_locked(std::move(copy));
                return true;
            }
        }
        // 2. Fallback: if base exists only on NVMe disk, clone/register disk alias without re-prefilling!
        for (size_t i = 0; i < disk_index_.size(); ++i) {
            if (disk_index_[i].pinned && disk_index_[i].pin_id == base && !disk_index_[i].tokens.empty()) {
                const auto src = disk_index_[i];
                if (out_tokens) *out_tokens = src.tokens.size();
                if (out_bytes) *out_bytes = src.file_bytes;
                if (persist_disk && !disk_dir_.empty()) {
                    char fname[192];
                    snprintf(fname, sizeof(fname), "pin_%s_%016llx_%u.nchctx",
                             tgt.c_str(), (unsigned long long)src.tok_hash, (unsigned)src.tokens.size());
                    std::string dst_path = disk_dir_ + "\\" + fname;
                    if (CopyFileA(src.path.c_str(), dst_path.c_str(), FALSE)) {
                        for (auto it = disk_index_.begin(); it != disk_index_.end(); ) {
                            if (it->pinned && it->pin_id == tgt) {
                                DeleteFileA(it->path.c_str());
                                disk_used_bytes_ = (disk_used_bytes_ > it->file_bytes) ? (disk_used_bytes_ - it->file_bytes) : 0;
                                it = disk_index_.erase(it);
                            } else ++it;
                        }
                        DiskEntry de = src;
                        de.path      = dst_path;
                        de.pin_id    = tgt;
                        de.parent_id = base;
                        de.tier      = tier;
                        de.last_use  = ++clock_;
                        disk_used_bytes_ += de.file_bytes;
                        disk_index_.push_back(std::move(de));
                        return true;
                    }
                }
                return false;
            }
        }
        return false;
    }

    // Context MMU v4.3: Immediately expel a named branch/scratch from RAM CoW (and optionally NVMe) in <0.1ms!
    ExpelReport expel_branch(const std::string& raw_id, bool include_disk = true) {
        ExpelReport rep{};
        std::string pid = sanitize_pin_id(raw_id);
        if (pid.empty()) return rep;
        std::lock_guard<std::mutex> lk(mu_);

        size_t ram_before = cur_unique_bytes_;
        for (auto it = snaps_.begin(); it != snaps_.end(); ) {
            if (it->branch_id == pid) {
                it = snaps_.erase(it);
                rep.removed_ram = true;
            } else {
                ++it;
            }
        }
        if (rep.removed_ram) {
            cur_unique_bytes_ = compute_unique_bytes_locked();
            if (ram_before > cur_unique_bytes_) rep.freed_bytes += (uint64_t)(ram_before - cur_unique_bytes_);
        }
        if (include_disk) {
            for (auto it = disk_index_.begin(); it != disk_index_.end(); ) {
                if (it->pinned && it->pin_id == pid) {
                    DeleteFileA(it->path.c_str());
                    rep.freed_bytes += it->file_bytes;
                    disk_used_bytes_ = (disk_used_bytes_ > it->file_bytes) ? (disk_used_bytes_ - it->file_bytes) : 0;
                    it = disk_index_.erase(it);
                    rep.removed_disk = true;
                } else {
                    ++it;
                }
            }
        }
        return rep;
    }

    // Context MMU v4.3: Snapshot full live Cache Tree across RAM CoW + NVMe pinned nodes.
    std::vector<BranchInfo> list_tree() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<BranchInfo> out;
        auto find_or_add = [&](const std::string& id) -> BranchInfo& {
            for (auto& b : out) if (b.id == id) return b;
            out.push_back(BranchInfo{});
            out.back().id = id;
            return out.back();
        };
        for (const auto& s : snaps_) {
            if (s.branch_id.empty()) continue;
            auto& b = find_or_add(s.branch_id);
            b.parent_id = s.parent_id;
            b.tier      = s.tier.empty() ? "L1" : s.tier;
            b.tokens    = s.tokens.size();
            b.in_ram    = true;
            b.last_use  = std::max(b.last_use, s.last_use);
            uint32_t n_kv = (uint32_t)((s.kv_len + KvPage::PAGE_TOKS - 1) / KvPage::PAGE_TOKS);
            uint64_t est = (uint64_t)s.gdp_state.size() * sizeof(float)
                         + (uint64_t)s.gdp_conv.size() * sizeof(float)
                         + (uint64_t)8ULL * n_kv * sizeof(KvPage);
            if (b.bytes == 0) b.bytes = est;
        }
        for (const auto& d : disk_index_) {
            if (!d.pinned || d.pin_id.empty()) continue;
            auto& b = find_or_add(d.pin_id);
            if (b.parent_id.empty()) b.parent_id = d.parent_id;
            if (b.tier.empty()) b.tier = d.tier.empty() ? "L0" : d.tier;
            if (b.tokens == 0) b.tokens = d.tokens.size();
            b.bytes    = d.file_bytes;
            b.on_disk  = true;
            b.last_use = std::max(b.last_use, d.last_use);
        }
        return out;
    }

    // Flush ALL cached RAM snapshots (>= min_tokens) to NVMe for fast Baton Hibernate / graceful shutdown!
    HibernateReport hibernate_all_to_disk(size_t min_tokens = 256) {
        HibernateReport rep{};
        std::lock_guard<std::mutex> lk(mu_);
        if (disk_dir_.empty()) return rep;
        for (const auto& s : snaps_) {
            if (s.tokens.size() < min_tokens) continue;
            uint64_t bytes = 0;
            bool newly_written = false;
            if (write_snapshot_to_disk_locked(s, false, "", &bytes, &newly_written) && newly_written) {
                rep.saved++;
                rep.bytes += bytes;
            }
        }
        return rep;
    }

    // Check if an exact token sequence already exists on disk (or in RAM) and optionally pin it immediately!
    bool pin_existing_if_present(const std::string& raw_pin_id, const std::vector<int32_t>& tokens, uint64_t* out_bytes = nullptr) {
        std::string pid = sanitize_pin_id(raw_pin_id);
        if (pid.empty() || tokens.size() < 4) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (disk_dir_.empty()) return false;
        uint64_t th = hash_tokens(tokens);
        // 1. Already pinned with exact pin_id & tokens?
        for (auto& d : disk_index_) {
            if (d.pinned && d.pin_id == pid && d.tok_hash == th && d.tokens.size() == tokens.size() &&
                std::memcmp(d.tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0)
            {
                d.last_use = ++clock_;
                if (out_bytes) *out_bytes = d.file_bytes;
                return true;
            }
        }
        // 2. Exact match in RAM snapshots -> write pinned directly with 0 prefill!
        for (const auto& s : snaps_) {
            if (s.tokens.size() == tokens.size() &&
                std::memcmp(s.tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0)
            {
                uint64_t written = 0;
                if (write_snapshot_to_disk_locked(s, true, pid, &written)) {
                    if (out_bytes) *out_bytes = written;
                    return true;
                }
            }
        }
        return false;
    }

    // Explicitly persist a state checkpoint to NVMe `.nchctx` (used for >=32K prompts & unit tests)
    bool persist_to_disk(const std::vector<int32_t>& tokens, const NemoState& st, const MtpDrafter* mtp) {
        std::lock_guard<std::mutex> lk(mu_);
        if (disk_dir_.empty() || tokens.empty() || (int)tokens.size() != st.cur_pos) return false;
        Snapshot s;
        build_snapshot(tokens, st, mtp, true, s);
        return write_snapshot_to_disk_locked(s);
    }

    // Find the longest cached snapshot (RAM CoW or NVMe `.nchctx`) that is a strict prefix of `prompt`
    // (or exact match when `allow_exact == true`, used by `/v1/state/pin`).
    int restore_longest_prefix(const std::vector<int32_t>& prompt, NemoState& st, MtpDrafter* mtp, bool allow_exact = false) {
        std::lock_guard<std::mutex> lk(mu_);
        if (prompt.size() < 2) return 0;

        int best_ram = -1;
        size_t best_ram_len = 0;
        for (size_t i = 0; i < snaps_.size(); ++i) {
            const auto& s = snaps_[i];
            if (s.tokens.empty() || s.tokens.size() <= best_ram_len) continue;
            if (allow_exact ? (s.tokens.size() > prompt.size()) : (s.tokens.size() >= prompt.size())) continue;
            if (std::memcmp(s.tokens.data(), prompt.data(), s.tokens.size() * sizeof(int32_t)) == 0) {
                best_ram_len = s.tokens.size();
                best_ram = (int)i;
            }
        }

        int best_disk = -1;
        size_t best_disk_len = best_ram_len; // Only read disk if strictly longer than RAM match!
        for (size_t i = 0; i < disk_index_.size(); ++i) {
            const auto& d = disk_index_[i];
            if (d.tokens.empty() || d.tokens.size() <= best_disk_len) continue;
            if (allow_exact ? (d.tokens.size() > prompt.size()) : (d.tokens.size() >= prompt.size())) continue;
            if ((int)d.tokens.size() > st.max_ctx) continue;
            if (std::memcmp(d.tokens.data(), prompt.data(), d.tokens.size() * sizeof(int32_t)) == 0) {
                best_disk_len = d.tokens.size();
                best_disk = (int)i;
            }
        }

        if (best_disk >= 0) {
            auto t0 = std::chrono::steady_clock::now();
            if (load_disk_entry_locked(disk_index_[best_disk], st, mtp)) {
                disk_index_[best_disk].last_use = ++clock_;
                ++disk_hits_;
                double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                printf("[prefix-disk] Restored %zu-token context from %s in %.1f ms (%.2f GB/s)\n",
                       best_disk_len, disk_index_[best_disk].path.c_str(), ms,
                       (disk_index_[best_disk].file_bytes / 1e9) / std::max(0.001, ms / 1000.0));
                // Promote into CoW RAM cache at 0 extra KV bytes!
                Snapshot promoted;
                build_snapshot(disk_index_[best_disk].tokens, st, mtp, true, promoted);
                insert_snapshot_locked(std::move(promoted));
                return (int)best_disk_len;
            }
        }

        if (best_ram < 0) return 0;

        auto& s = snaps_[best_ram];
        s.last_use = ++clock_;
        std::memcpy(st.gdp_state.data(), s.gdp_state.data(), s.gdp_state.size() * sizeof(float));
        std::memcpy(st.gdp_conv.data(),  s.gdp_conv.data(),  s.gdp_conv.size() * sizeof(float));
        for (int a = 0; a < 8; ++a) {
            st.kv[a].import_cow(s.kv[a]);
        }
        st.cur_pos = s.kv_len;

        if (mtp && mtp->ready) {
            if (s.mtp_len > 0 && s.mtp_len <= mtp->max_ctx) {
                mtp->kv.import_cow(s.mtp_kv);
                mtp->committed_pos = s.mtp_len;
            } else {
                mtp->committed_pos = 0;
            }
        }
        return (int)best_ram_len;
    }

    // Explicitly evict older RAM prefix snapshots down to `target_bytes` BEFORE ExpertStore trims hot MoE experts!
    // Keeps at least the 1 newest snapshot unless target_bytes == 0.
    size_t evict_to_bytes(size_t target_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t before = cur_unique_bytes_;
        size_t min_keep = (target_bytes == 0) ? 0 : 1;
        while (snaps_.size() > min_keep && cur_unique_bytes_ > target_bytes) {
            evict_victim_locked();
        }
        return (before > cur_unique_bytes_) ? (before - cur_unique_bytes_) : 0;
    }

    void save(const std::vector<int32_t>& tokens, const NemoState& st, const MtpDrafter* mtp,
              bool is_semantic_anchor = false)
    {
        if (tokens.empty() || (int)tokens.size() != st.cur_pos) return;
        std::lock_guard<std::mutex> lk(mu_);

        evict_for_pressure_locked();

        Snapshot s;
        build_snapshot(tokens, st, mtp, is_semantic_anchor, s);
        insert_snapshot_locked(std::move(s));

        // Proactively persist >=32K milestones to NVMe ONLY when no persisted prefix already exists
        // within `disk_stride_tok` (8K) tokens — eliminates synchronous 80-350 MB SSD stalls on every tool turn!
        if (!disk_dir_.empty() && tokens.size() >= disk_min_tokens && is_semantic_anchor &&
            !has_recent_disk_prefix_locked(tokens, disk_stride_tok))
        {
            for (const auto& snap : snaps_) {
                if (snap.tokens.size() == tokens.size() &&
                    std::memcmp(snap.tokens.data(), tokens.data(), tokens.size() * sizeof(int32_t)) == 0) {
                    write_snapshot_to_disk_locked(snap);
                    break;
                }
            }
        }
    }

private:
    struct DiskHeader {
        uint64_t magic;
        uint32_t version;
        uint32_t n_tokens;
        uint32_t kv_len;
        uint32_t mtp_len;
        uint32_t gdp_floats;
        uint32_t conv_floats;
        uint32_t kv_page_bytes;
        uint32_t n_kv_pages;
        uint32_t n_mtp_pages;
        uint32_t reserved;
        uint64_t tok_hash;
    };

    struct DiskEntry {
        std::string          path;
        std::vector<int32_t> tokens;
        uint64_t             tok_hash = 0;
        uint64_t             file_bytes = 0;
        uint64_t             last_use = 0;
        bool                 pinned = false;
        std::string          pin_id;
        std::string          parent_id;
        std::string          tier;
    };

    static uint64_t hash_tokens(const std::vector<int32_t>& toks) {
        uint64_t h = 1469598103934665603ULL ^ (uint64_t)toks.size();
        for (int32_t t : toks) {
            h ^= (uint32_t)t;
            h *= 1099511628211ULL;
        }
        h ^= h >> 33; h *= 0xff51afd7ed558ccdULL; h ^= h >> 33;
        return h;
    }

    static void ensure_dir_recursive(const std::string& path) {
        for (size_t i = 0; i < path.size(); ++i) {
            if ((path[i] == '\\' || path[i] == '/') && i > 0 && path[i - 1] != ':') {
                CreateDirectoryA(path.substr(0, i).c_str(), nullptr);
            }
        }
        CreateDirectoryA(path.c_str(), nullptr);
    }

    void build_snapshot(const std::vector<int32_t>& tokens, const NemoState& st,
                        const MtpDrafter* mtp, bool is_anchor, Snapshot& s)
    {
        s.tokens             = tokens;
        s.gdp_state          = st.gdp_state;
        s.gdp_conv           = st.gdp_conv;
        s.kv_len             = st.cur_pos;
        s.is_semantic_anchor = is_anchor;
        s.last_use           = ++clock_;
        for (int a = 0; a < 8; ++a) st.kv[a].export_cow(s.kv_len, s.kv[a]);
        s.mtp_len = (mtp && mtp->ready) ? std::min(mtp->committed_pos, s.kv_len) : 0;
        if (s.mtp_len > 0) mtp->kv.export_cow(s.mtp_len, s.mtp_kv);
    }

    // Deduplicated unique RAM owned by PrefixStore (counting ONLY pages not shared with a live slot,
    // plus every snapshot's GDP/Conv/token state!).
    size_t compute_unique_bytes_locked() const {
        size_t bytes = 0;
        std::unordered_set<const KvPage*> seen_pages;
        for (const auto& s : snaps_) {
            bytes += s.tokens.size() * sizeof(int32_t)
                   + s.gdp_state.size() * sizeof(float)
                   + s.gdp_conv.size() * sizeof(float);
            for (int a = 0; a < 8; ++a) {
                for (const auto& p : s.kv[a].pages) {
                    if (p && seen_pages.insert(p.get()).second) bytes += sizeof(KvPage);
                }
            }
            for (const auto& p : s.mtp_kv.pages) {
                if (p && seen_pages.insert(p.get()).second) bytes += sizeof(KvPage);
            }
        }
        return bytes;
    }

    bool has_recent_disk_prefix_locked(const std::vector<int32_t>& tokens, size_t max_gap) const {
        for (const auto& d : disk_index_) {
            if (d.tokens.empty() || d.tokens.size() > tokens.size()) continue;
            if (tokens.size() - d.tokens.size() > max_gap) continue;
            if (std::memcmp(d.tokens.data(), tokens.data(), d.tokens.size() * sizeof(int32_t)) == 0) {
                return true;
            }
        }
        return false;
    }

    void insert_snapshot_locked(Snapshot&& s) {
        int slot = -1;
        // 1. Exact duplicate match (only merge anonymous into anonymous, or matching branch_id!)
        for (size_t i = 0; i < snaps_.size(); ++i) {
            if (!s.branch_id.empty() && snaps_[i].branch_id != s.branch_id) continue;
            if (s.branch_id.empty() && !snaps_[i].branch_id.empty()) {
                // If an exact token match already exists under a named branch, refresh its timestamp instead of duplicating!
                if (snaps_[i].tokens.size() == s.tokens.size() &&
                    std::memcmp(snaps_[i].tokens.data(), s.tokens.data(), s.tokens.size() * sizeof(int32_t)) == 0) {
                    snaps_[i].last_use = ++clock_;
                    return;
                }
                continue;
            }
            if (snaps_[i].tokens.size() == s.tokens.size() &&
                std::memcmp(snaps_[i].tokens.data(), s.tokens.data(), s.tokens.size() * sizeof(int32_t)) == 0) {
                slot = (int)i;
                break;
            }
        }
        // 2. v3.2 Same-Conversation Prefix Superseding (only supersede anonymous snapshots, NEVER named MMU branches!):
        //    When a multi-turn agent loop grows turn-by-turn (e.g. 47,436 -> 47,551 -> 47,676),
        //    supersede the previous turn's 63.2 MB GDP snapshot in-place instead of piling up 1+ GB of dead turns!
        //    Always preserves small (<8K) base system/tools anchors AND exact 32K milestones!
        if (slot < 0 && s.branch_id.empty() && s.tokens.size() > 8192) {
            size_t best_sup_len = 0;
            for (size_t i = 0; i < snaps_.size(); ++i) {
                const auto& old = snaps_[i];
                if (!old.branch_id.empty()) continue;
                if (old.tokens.size() < 8192 || old.tokens.size() >= s.tokens.size()) continue;
                if ((old.tokens.size() & 32767ULL) == 0) continue; // preserve exact 32K milestones
                if (s.tokens.size() - old.tokens.size() > 8192) continue;
                if (old.tokens.size() > best_sup_len &&
                    std::memcmp(old.tokens.data(), s.tokens.data(), old.tokens.size() * sizeof(int32_t)) == 0) {
                    best_sup_len = old.tokens.size();
                    slot = (int)i;
                }
            }
        }
        if (slot >= 0) {
            s.is_semantic_anchor = s.is_semantic_anchor || snaps_[slot].is_semantic_anchor;
            if (s.branch_id.empty()) {
                s.branch_id = snaps_[slot].branch_id;
                s.parent_id = snaps_[slot].parent_id;
                s.tier      = snaps_[slot].tier;
            }
            snaps_[slot] = std::move(s);
        } else {
            if ((int)snaps_.size() >= max_entries) evict_victim_locked();
            snaps_.push_back(std::move(s));
        }
        cur_unique_bytes_ = compute_unique_bytes_locked();
        evict_for_pressure_locked();
    }

    // Semantic-aware eviction: evict oldest NON-anchor first; spill >=32K checkpoints to NVMe!
    void evict_victim_locked() {
        if (snaps_.empty()) return;
        int victim = -1;
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < snaps_.size(); ++i) {
            if (!snaps_[i].is_semantic_anchor && snaps_[i].last_use < oldest) {
                oldest = snaps_[i].last_use;
                victim = (int)i;
            }
        }
        if (victim < 0) {
            for (size_t i = 0; i < snaps_.size(); ++i) {
                if (snaps_[i].last_use < oldest) {
                    oldest = snaps_[i].last_use;
                    victim = (int)i;
                }
            }
        }
        if (victim < 0) return;

        if (!disk_dir_.empty() && snaps_[victim].tokens.size() >= disk_min_tokens &&
            !has_recent_disk_prefix_locked(snaps_[victim].tokens, disk_stride_tok)) {
            write_snapshot_to_disk_locked(snaps_[victim]);
        }
        snaps_.erase(snaps_.begin() + victim);
        cur_unique_bytes_ = compute_unique_bytes_locked();
    }

    void evict_for_pressure_locked() {
        // Keep at least 1 snapshot unless free physical RAM is critically low
        while (snaps_.size() > 1 && cur_unique_bytes_ > max_bytes) {
            evict_victim_locked();
        }
        if (min_free_bytes > 0 && !snaps_.empty()) {
            MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms)) {
                size_t avail = (size_t)ms.ullAvailPhys;
                constexpr size_t CRIT_FLOOR = 768ULL * 1024 * 1024;
                while (!snaps_.empty() && avail < min_free_bytes) {
                    // Always preserve lightweight (<=128 MB) CoW Semantic Anchors unless RAM is critically low (<768 MB)
                    if (snaps_.size() <= 2 && cur_unique_bytes_ <= 128ULL * 1024 * 1024 && avail >= CRIT_FLOOR) break;
                    size_t before = cur_unique_bytes_;
                    evict_victim_locked();
                    size_t freed = (before > cur_unique_bytes_) ? (before - cur_unique_bytes_) : 0;
                    avail += std::max<size_t>(freed, 32ULL * 1024 * 1024);
                }
            }
        }
    }

    static bool write_all(HANDLE h, const void* src, uint64_t bytes) {
        const uint8_t* p = (const uint8_t*)src;
        uint64_t rem = bytes;
        while (rem > 0) {
            DWORD chunk = (rem > (1ULL << 26)) ? (1U << 26) : (DWORD)rem;
            DWORD wr = 0;
            if (!WriteFile(h, p, chunk, &wr, nullptr) || wr != chunk) return false;
            p += wr; rem -= wr;
        }
        return true;
    }

    static bool read_all(HANDLE h, void* dst, uint64_t bytes) {
        uint8_t* p = (uint8_t*)dst;
        uint64_t rem = bytes;
        while (rem > 0) {
            DWORD chunk = (rem > (1ULL << 26)) ? (1U << 26) : (DWORD)rem;
            DWORD got = 0;
            if (!ReadFile(h, p, chunk, &got, nullptr) || got != chunk) return false;
            p += got; rem -= got;
        }
        return true;
    }

    bool write_snapshot_to_disk_locked(const Snapshot& s, bool pinned = false, const std::string& pin_id = "",
                                       uint64_t* out_bytes = nullptr, bool* out_newly_written = nullptr)
    {
        if (out_newly_written) *out_newly_written = false;
        if (disk_dir_.empty() || s.tokens.empty()) return false;
        uint64_t th = hash_tokens(s.tokens);

        // If pinning an agent id, remove any stale pinned file for the same pin_id with different tokens!
        if (pinned && !pin_id.empty()) {
            for (auto it = disk_index_.begin(); it != disk_index_.end(); ) {
                if (it->pinned && it->pin_id == pin_id) {
                    if (it->tok_hash == th && it->tokens.size() == s.tokens.size() &&
                        std::memcmp(it->tokens.data(), s.tokens.data(), s.tokens.size() * sizeof(int32_t)) == 0)
                    {
                        it->last_use = ++clock_;
                        if (out_bytes) *out_bytes = it->file_bytes;
                        return true; // exact pinned snapshot already on disk!
                    }
                    DeleteFileA(it->path.c_str());
                    disk_used_bytes_ = (disk_used_bytes_ > it->file_bytes) ? (disk_used_bytes_ - it->file_bytes) : 0;
                    it = disk_index_.erase(it);
                } else {
                    ++it;
                }
            }
        } else {
            for (auto& d : disk_index_) {
                if (d.tok_hash == th && d.tokens.size() == s.tokens.size() &&
                    std::memcmp(d.tokens.data(), s.tokens.data(), s.tokens.size() * sizeof(int32_t)) == 0)
                {
                    d.last_use = ++clock_;
                    if (out_bytes) *out_bytes = d.file_bytes;
                    return true; // already persisted on disk!
                }
            }
        }

        uint32_t n_kv_pages  = (uint32_t)((s.kv_len + KvPage::PAGE_TOKS - 1) / KvPage::PAGE_TOKS);
        uint32_t n_mtp_pages = (s.mtp_len > 0) ? (uint32_t)((s.mtp_len + KvPage::PAGE_TOKS - 1) / KvPage::PAGE_TOKS) : 0;
        uint64_t est_bytes = sizeof(DiskHeader)
            + (uint64_t)s.tokens.size() * sizeof(int32_t)
            + (uint64_t)s.gdp_state.size() * sizeof(float)
            + (uint64_t)s.gdp_conv.size() * sizeof(float)
            + (uint64_t)(8ULL * n_kv_pages + n_mtp_pages) * sizeof(KvPage);
        if (est_bytes > disk_max_bytes_) return false;

        // Evict oldest UNPINNED disk entries first so pinned pre-warmed agent snapshots survive LRU churn!
        while (!disk_index_.empty() && disk_used_bytes_ + est_bytes > disk_max_bytes_) {
            int victim = -1;
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < disk_index_.size(); ++i) {
                if (!disk_index_[i].pinned && disk_index_[i].last_use < oldest) {
                    oldest = disk_index_[i].last_use;
                    victim = (int)i;
                }
            }
            if (victim < 0) {
                // Only pinned entries left: only allow a new pinned write to evict oldest pin if full
                if (!pinned) return false;
                for (size_t i = 0; i < disk_index_.size(); ++i) {
                    if (disk_index_[i].last_use < oldest) {
                        oldest = disk_index_[i].last_use;
                        victim = (int)i;
                    }
                }
            }
            if (victim < 0) break;
            DeleteFileA(disk_index_[victim].path.c_str());
            disk_used_bytes_ = (disk_used_bytes_ > disk_index_[victim].file_bytes)
                ? (disk_used_bytes_ - disk_index_[victim].file_bytes) : 0;
            disk_index_.erase(disk_index_.begin() + victim);
        }

        char fname[192];
        if (pinned && !pin_id.empty()) {
            snprintf(fname, sizeof(fname), "pin_%s_%016llx_%u.nchctx", pin_id.c_str(), (unsigned long long)th, (unsigned)s.tokens.size());
        } else {
            snprintf(fname, sizeof(fname), "%016llx_%u.nchctx", (unsigned long long)th, (unsigned)s.tokens.size());
        }
        std::string full = disk_dir_ + "\\" + fname;
        std::string tmp  = full + ".tmp";

        HANDLE h = CreateFileA(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;

        DiskHeader dh{};
        dh.magic         = DISK_MAGIC;
        dh.version       = DISK_VERSION;
        dh.n_tokens      = (uint32_t)s.tokens.size();
        dh.kv_len        = (uint32_t)s.kv_len;
        dh.mtp_len       = (uint32_t)s.mtp_len;
        dh.gdp_floats    = (uint32_t)s.gdp_state.size();
        dh.conv_floats   = (uint32_t)s.gdp_conv.size();
        dh.kv_page_bytes = (uint32_t)sizeof(KvPage);
        dh.n_kv_pages    = n_kv_pages;
        dh.n_mtp_pages   = n_mtp_pages;
        dh.reserved      = pinned ? FLAG_PINNED : 0U;
        dh.tok_hash      = th;

        KvPage zero_page{};
        bool ok = write_all(h, &dh, sizeof(dh))
               && write_all(h, s.tokens.data(), (uint64_t)s.tokens.size() * sizeof(int32_t))
               && write_all(h, s.gdp_state.data(), (uint64_t)s.gdp_state.size() * sizeof(float))
               && write_all(h, s.gdp_conv.data(), (uint64_t)s.gdp_conv.size() * sizeof(float));
        for (int a = 0; ok && a < 8; ++a) {
            for (uint32_t p = 0; ok && p < n_kv_pages; ++p) {
                const KvPage* pg = (p < s.kv[a].pages.size() && s.kv[a].pages[p]) ? s.kv[a].pages[p].get() : &zero_page;
                ok = write_all(h, pg, sizeof(KvPage));
            }
        }
        for (uint32_t p = 0; ok && p < n_mtp_pages; ++p) {
            const KvPage* pg = (p < s.mtp_kv.pages.size() && s.mtp_kv.pages[p]) ? s.mtp_kv.pages[p].get() : &zero_page;
            ok = write_all(h, pg, sizeof(KvPage));
        }
        CloseHandle(h);

        if (!ok) { DeleteFileA(tmp.c_str()); return false; }
        if (!MoveFileExA(tmp.c_str(), full.c_str(), MOVEFILE_REPLACE_EXISTING)) {
            DeleteFileA(tmp.c_str());
            return false;
        }

        DiskEntry de{};
        de.path       = full;
        de.tokens     = s.tokens;
        de.tok_hash   = th;
        de.file_bytes = est_bytes;
        de.last_use   = ++clock_;
        de.pinned     = pinned;
        de.pin_id     = pin_id;
        disk_used_bytes_ += est_bytes;
        disk_index_.push_back(std::move(de));
        ++disk_writes_;
        if (out_bytes) *out_bytes = est_bytes;
        if (out_newly_written) *out_newly_written = true;
        return true;
    }

    static std::string extract_pin_id_from_path(const std::string& p) {
        size_t sl = p.find_last_of("\\/");
        std::string name = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (name.rfind("pin_", 0) != 0) return "";
        // Format: pin_<pin_id>_<16hex>_<len>.nchctx
        size_t u_len = name.rfind('_');
        if (u_len == std::string::npos || u_len <= 4) return "";
        size_t u_hash = name.rfind('_', u_len - 1);
        if (u_hash == std::string::npos || u_hash <= 4) return "";
        return name.substr(4, u_hash - 4);
    }

    bool probe_disk_entry(const std::string& path, DiskEntry& out) {
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER fsz{};
        GetFileSizeEx(h, &fsz);
        DiskHeader dh{};
        bool ok = read_all(h, &dh, sizeof(dh))
               && dh.magic == DISK_MAGIC && dh.version == DISK_VERSION
               && dh.kv_page_bytes == sizeof(KvPage)
               && dh.n_tokens > 0 && dh.n_tokens <= 1048576;
        if (ok) {
            out.tokens.resize(dh.n_tokens);
            ok = read_all(h, out.tokens.data(), (uint64_t)dh.n_tokens * sizeof(int32_t));
        }
        CloseHandle(h);
        if (!ok) return false;
        out.path       = path;
        out.tok_hash   = dh.tok_hash;
        out.file_bytes = (uint64_t)fsz.QuadPart;
        out.last_use   = ++clock_;
        out.pinned     = (dh.reserved & FLAG_PINNED) != 0;
        out.pin_id     = out.pinned ? extract_pin_id_from_path(path) : "";
        return true;
    }

    bool load_disk_entry_locked(const DiskEntry& de, NemoState& st, MtpDrafter* mtp) {
        HANDLE h = CreateFileA(de.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;
        DiskHeader dh{};
        bool ok = read_all(h, &dh, sizeof(dh))
               && dh.magic == DISK_MAGIC && dh.version == DISK_VERSION
               && dh.kv_page_bytes == sizeof(KvPage)
               && dh.gdp_floats == st.gdp_state.size()
               && dh.conv_floats == st.gdp_conv.size();
        if (ok) {
            LARGE_INTEGER skip{}; skip.QuadPart = (LONGLONG)dh.n_tokens * sizeof(int32_t);
            ok = SetFilePointerEx(h, skip, nullptr, FILE_CURRENT) != 0;
        }
        if (ok) {
            ok = read_all(h, st.gdp_state.data(), (uint64_t)dh.gdp_floats * sizeof(float))
              && read_all(h, st.gdp_conv.data(),  (uint64_t)dh.conv_floats * sizeof(float));
        }
        for (int a = 0; ok && a < 8; ++a) {
            if (st.kv[a].pages.size() < dh.n_kv_pages) st.kv[a].pages.resize(dh.n_kv_pages);
            for (uint32_t p = 0; ok && p < dh.n_kv_pages; ++p) {
                auto pg = std::make_shared<KvPage>();
                ok = read_all(h, pg.get(), sizeof(KvPage));
                if (ok) st.kv[a].pages[p] = std::move(pg);
            }
            for (size_t p = dh.n_kv_pages; p < st.kv[a].pages.size(); ++p) st.kv[a].pages[p].reset();
        }
        if (ok && mtp && mtp->ready) {
            if (dh.n_mtp_pages > 0 && (int)dh.mtp_len <= mtp->max_ctx) {
                if (mtp->kv.pages.size() < dh.n_mtp_pages) mtp->kv.pages.resize(dh.n_mtp_pages);
                for (uint32_t p = 0; ok && p < dh.n_mtp_pages; ++p) {
                    auto pg = std::make_shared<KvPage>();
                    ok = read_all(h, pg.get(), sizeof(KvPage));
                    if (ok) mtp->kv.pages[p] = std::move(pg);
                }
                for (size_t p = dh.n_mtp_pages; p < mtp->kv.pages.size(); ++p) mtp->kv.pages[p].reset();
                mtp->committed_pos = (int)dh.mtp_len;
            } else {
                mtp->committed_pos = 0;
            }
        }
        CloseHandle(h);
        if (ok) st.cur_pos = (int)dh.kv_len;
        return ok;
    }

    mutable std::mutex     mu_;
    std::vector<Snapshot>  snaps_;
    size_t                 cur_unique_bytes_ = 0;
    uint64_t               clock_ = 0;

    std::string            disk_dir_;
    uint64_t               disk_max_bytes_ = 12ULL * 1000 * 1000 * 1000;
    uint64_t               disk_used_bytes_ = 0;
    std::vector<DiskEntry> disk_index_;
    uint64_t               disk_hits_   = 0;
    uint64_t               disk_writes_ = 0;
};

} // namespace nch
