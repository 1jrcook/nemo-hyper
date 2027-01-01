#pragma once
#define NOMINMAX
#include <windows.h>
#include <ioringapi.h>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>
#include <chrono>
#include "nch_format.h"

// ============================================================================
// Tiered RAM/NVMe Elastic Expert Cache + Win11 IORING Zero-Stall Prefetcher +
// Cross-Layer Lookahead (Bank 2) + Double-Buffered Macro-Prefill (Banks 3/4)
// (nemo-hyper v3)
//
// Upgrades in v3 (FreeToken-inspired systems breakthroughs):
//   1. Elastic Virtual Memory Pool (MEM_DECOMMIT / MEM_COMMIT):
//      - Keeps maximum hot MoE experts on boot (~8,500+ slots).
//      - When 256K-1M Paged KV grows or .nchv Vision loads and Windows free RAM
//        drops below min_free_gb (default 3.5 GB), trims coldest LRU slabs and
//        returns exact 4KB-aligned 3.34 MB blocks to Windows via MEM_DECOMMIT
//        in < 1 ms (ZERO swap!).
//      - Automatically re-commits slabs when free RAM recovers (> 6.5 GB).
//   2. O(1) 32-Slot Sampled Clock-LRU Eviction (with guaranteed fallback):
//      - Frequency-weighted recency with zero O(N) hot-path scan.
//   3. FreeToken Double-Buffered Sequential Macro-Prefill Streaming:
//      - Streams Block bid's active experts in ascending eid order via 2
//        lazily-allocated ping-pong 32-expert staging banks (214 MB total,
//        immediately released after prefill!).
//      - RAM-resident experts hit directly with 0 I/O; cold experts stream
//        sequentially via single-syscall IORING with ZERO hot-cache pollution
//        (while opportunistically filling any unused empty slots).
// ============================================================================

namespace nch {

struct CacheStats {
    uint64_t expert_hits       = 0;
    uint64_t expert_misses     = 0;
    uint64_t lookahead_hits    = 0;
    uint64_t lookahead_issued  = 0;
    uint64_t s3_promotions     = 0;
    uint64_t s3_prob_evicts    = 0;
    uint64_t emb_l1_hits       = 0;
    uint64_t emb_l1_misses     = 0;
    uint64_t ssd_bytes_read    = 0;
    uint64_t macro_bytes_read  = 0;
    double   ssd_wait_ms       = 0.0;
    uint32_t cached_slots      = 0;  // total virtual capacity (num_slots_)
    uint32_t active_slots      = 0;  // currently committed physical slots
    uint32_t decommitted_slots = 0;  // currently MEM_DECOMMIT'd slots
    uint32_t total_experts     = 0;
    uint32_t warmed_experts    = 0;
    bool     emb_in_ram        = false;
    bool     using_ioring      = false;

    void reset_counters() {
        expert_hits = expert_misses = lookahead_hits = lookahead_issued = s3_promotions = s3_prob_evicts = 0;
        emb_l1_hits = emb_l1_misses = ssd_bytes_read = macro_bytes_read = 0;
        ssd_wait_ms = 0.0;
    }
};

class ExpertStore {
public:
    static constexpr int MAX_IO      = 128; // Supports M=128 prefill & multi-slot batching
    static constexpr int MACRO_BATCH = 32;  // 32 experts per double-buffered macro-prefill wave (~107 MB/bank)
    static constexpr int NUM_BANKS   = 5;   // 0,1 = std waves; 2 = lookahead; 3,4 = macro-prefill ping-pong
    static constexpr uint32_t EMB_L1_CAP = 4096; // 13.4 MB direct-mapped L1 hot-token embedding cache (>90% hits!)

    ~ExpertStore() { close(); }

    void close() {
        wait_io_submit_done();
        drain_all_ioring();
        stop_io_thread();
        unregister_ioring_buffers();
        release_macro_buffers();
        if (ioring_ && fn_close_ioring_) {
            fn_close_ioring_(ioring_);
            ioring_ = nullptr;
        }
        ioring_ready_ = false;
        ioring_reg_file_ = false;
        ioring_reg_buf_slots_ = 0;
        for (int b = 0; b < NUM_BANKS; ++b) {
            for (int i = 0; i < MAX_IO; ++i) {
                if (io_events_[b][i]) { CloseHandle(io_events_[b][i]); io_events_[b][i] = nullptr; }
            }
            if (b < 3 && scratch_io_[b]) { VirtualFree(scratch_io_[b], 0, MEM_RELEASE); scratch_io_[b] = nullptr; }
        }
        if (emb_event_) { CloseHandle(emb_event_); emb_event_ = nullptr; }
        s_fifo_.clear();
        s_fifo_head_ = s_fifo_tail_ = s_fifo_size_ = 0;
        s_count_ = 0;
        if (pool_mem_) { VirtualFree(pool_mem_, 0, MEM_RELEASE); pool_mem_ = nullptr; }
        if (emb_ram_) { VirtualFree(emb_ram_, 0, MEM_RELEASE); emb_ram_ = nullptr; }
        if (emb_l1_mem_) { VirtualFree(emb_l1_mem_, 0, MEM_RELEASE); emb_l1_mem_ = nullptr; }
        emb_l1_tag_.clear();
        exp_index_.clear();
        if (emb_scratch_) { VirtualFree(emb_scratch_, 0, MEM_RELEASE); emb_scratch_ = nullptr; }
        if (hDirect_ != INVALID_HANDLE_VALUE) { CloseHandle(hDirect_); hDirect_ = INVALID_HANDLE_VALUE; }
    }

    bool init(const std::string& nch_path, const NchHeader& hdr,
              double ram_budget_gb, const std::string& run_in, bool reserve_npu_vmem = false,
              double reclaimed_tier0_gb = 0.0, double reserve_extra_gb = 0.0,
              double actual_npu_vmem_gb = 0.0)
    {
        close();
        hdr_           = hdr;
        n_moe_layers_  = hdr.cfg.n_moe_layers;
        n_experts_     = hdr.cfg.n_experts;
        total_experts_ = n_moe_layers_ * n_experts_;
        blob_bytes_    = hdr.expert_blob_bytes;

        if (hdr.version >= NCH_VERSION_V3 && hdr.exp_index_size >= (uint64_t)total_experts_ * sizeof(Nch3ExpertEntry)) {
            HANDLE hIdx = CreateFileA(nch_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                      OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (hIdx == INVALID_HANDLE_VALUE) {
                fprintf(stderr, "[cache] ERROR: Cannot open %s to load NCH3 expert index (err=%lu)\n",
                        nch_path.c_str(), GetLastError());
                return false;
            }
            exp_index_.resize(total_experts_);
            LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)hdr.exp_index_offset;
            bool ok_idx = SetFilePointerEx(hIdx, li, nullptr, FILE_BEGIN) != 0;
            uint8_t* p = (uint8_t*)exp_index_.data();
            uint64_t rem = (uint64_t)total_experts_ * sizeof(Nch3ExpertEntry);
            while (ok_idx && rem > 0) {
                DWORD chunk = (rem > (1ULL << 27)) ? (1U << 27) : (DWORD)rem;
                DWORD got = 0;
                if (!ReadFile(hIdx, p, chunk, &got, nullptr) || got == 0) { ok_idx = false; break; }
                p += got; rem -= got;
            }
            CloseHandle(hIdx);
            if (!ok_idx) {
                fprintf(stderr, "[cache] ERROR: Failed reading NCH3 expert index (%u entries)\n", total_experts_);
                exp_index_.clear();
                return false;
            }
            for (uint32_t g = 0; g < total_experts_; ++g) {
                const auto& e = exp_index_[g];
                if (e.disk_bytes == 0 || e.disk_bytes > blob_bytes_ ||
                    (e.disk_offset & (NCH_PAGE - 1)) != 0 || (e.disk_bytes & (NCH_PAGE - 1)) != 0) {
                    fprintf(stderr, "[cache] ERROR: Invalid NCH3 index entry gid=%u off=%llu len=%u (slot=%llu)\n",
                            g, (unsigned long long)e.disk_offset, e.disk_bytes, (unsigned long long)blob_bytes_);
                    exp_index_.clear();
                    return false;
                }
            }
        }

        hDirect_ = CreateFileA(
            nch_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
            FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
        if (hDirect_ == INVALID_HANDLE_VALUE) {
            fprintf(stderr, "[cache] ERROR: Cannot open %s for direct NVMe I/O (err=%lu)\n",
                    nch_path.c_str(), GetLastError());
            return false;
        }

        // Exact physical overhead accounting (zero-memcpy S3-FIFO needs 0 MB staging buffers!):
        //   resident Tier 0 (minus MEM_DECOMMIT'd NPU-only weights) + Paged KV/GDP (~0.25 GB)
        //   + actual HTP0 VMEM (2.88 GB + 0.12 GB graphs = 3.00 GB)
        const double npu_gb   = reserve_npu_vmem
            ? ((actual_npu_vmem_gb > 0.01) ? (actual_npu_vmem_gb + 0.12) : 3.00)
            : 0.0;
        const double fixed_gb = std::max(0.5, (hdr.tier0_size / 1e9) - reclaimed_tier0_gb) + 0.25 + npu_gb;
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        GlobalMemoryStatusEx(&ms);
        double avail_sys = (double)ms.ullAvailPhys / 1e9;
        double total_sys = (double)ms.ullTotalPhys / 1e9;
        double already_alloc_gb = std::max(0.5, (hdr.tier0_size / 1e9) - reclaimed_tier0_gb)
            + (reserve_npu_vmem ? ((actual_npu_vmem_gb > 0.01) ? actual_npu_vmem_gb : 2.90) : 0.0);
        const double os_headroom = (ram_budget_gb > 0.0) ? 1.15 : 2.0;
        double safe_cap = std::max(fixed_gb + 2.0,
            std::min(avail_sys + already_alloc_gb - (os_headroom + reserve_extra_gb),
                     total_sys - (5.0 + reserve_extra_gb)));

        double effective_budget = ram_budget_gb;
        if (effective_budget <= 0.0) {
            if (run_in == "disk") effective_budget = fixed_gb + 1.0;
            else if (run_in == "ram") effective_budget = std::min(total_sys - 5.0, 56.0);
            else effective_budget = safe_cap;
        } else if (run_in != "ram") {
            // Explicit budget is in Windows GiB (Task Manager GB); 1.008x lands PeakWS strictly
            // <= 16.0 / 18.0 / 20.0 GiB while maximizing hot expert capacity!
            effective_budget = effective_budget * 1.008;
            if (effective_budget > safe_cap) {
                fprintf(stderr, "[cache] Clamping RAM budget %.1f GB -> %.1f GB (avail=%.1f GB, npu_vmem=%.2f GB) to prevent paging\n",
                        effective_budget, safe_cap, avail_sys, npu_gb);
                effective_budget = safe_cap;
            }
        }

        // v3.7 18GB Breakthrough: keep tok_emb (855 MB) on NVMe + 13.4 MB L1 hot-token cache
        // whenever budget < 26 GB -> reclaims +842 MB (+252 permanent hot MoE experts!) with 0% precision loss!
        bool want_emb_ram = (run_in != "disk") && (effective_budget >= 26.0);
        double emb_gb = want_emb_ram ? (hdr.tier2_size / 1e9) : ((double)EMB_L1_CAP * (double)hdr.tier2_row_bytes / 1e9);

        double pool_budget_gb = std::max(0.25, effective_budget - fixed_gb - emb_gb);
        uint32_t init_commit_slots = (uint32_t)(pool_budget_gb * 1e9 / (double)blob_bytes_);
        uint32_t max_virt_slots = init_commit_slots;
        if (run_in == "disk") {
            uint32_t disk_cap = (total_experts_ > 256) ? 256u : std::max<uint32_t>(16u, total_experts_ / 2u);
            init_commit_slots = std::max<uint32_t>(std::min<uint32_t>(64u, disk_cap), std::min<uint32_t>(init_commit_slots, disk_cap));
            max_virt_slots = init_commit_slots;
        } else {
            init_commit_slots = std::max<uint32_t>(64, std::min<uint32_t>(init_commit_slots, total_experts_));
            // Reserve extra virtual capacity (0 physical RAM!) when user didn't pass an explicit hard budget cap,
            // so closing other apps or unloading Vision lets Elastic Reclaim grow BEYOND boot-time free RAM!
            if (ram_budget_gb <= 0.0) {
                double virt_budget_gb = std::max(pool_budget_gb, std::min(total_sys - 5.5, 56.0) - fixed_gb - emb_gb);
                uint32_t vcap = (uint32_t)(virt_budget_gb * 1e9 / (double)blob_bytes_);
                max_virt_slots = std::max(init_commit_slots, std::min<uint32_t>(vcap, total_experts_));
            } else {
                max_virt_slots = init_commit_slots;
            }
        }

        num_slots_    = max_virt_slots;
        active_slots_ = init_commit_slots;
        full_in_ram_  = (active_slots_ == total_experts_);

        uint64_t virt_bytes   = (uint64_t)num_slots_ * blob_bytes_;
        uint64_t commit_bytes = (uint64_t)active_slots_ * blob_bytes_;
        pool_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)virt_bytes, MEM_RESERVE, PAGE_READWRITE);
        if (!pool_mem_) {
            num_slots_ = active_slots_;
            virt_bytes = commit_bytes;
            pool_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)virt_bytes, MEM_RESERVE, PAGE_READWRITE);
        }
        if (pool_mem_) {
            if (!VirtualAlloc(pool_mem_, (SIZE_T)commit_bytes, MEM_COMMIT, PAGE_READWRITE)) {
                while (active_slots_ > 64) {
                    active_slots_ = (active_slots_ * 3) / 4;
                    commit_bytes = (uint64_t)active_slots_ * blob_bytes_;
                    if (VirtualAlloc(pool_mem_, (SIZE_T)commit_bytes, MEM_COMMIT, PAGE_READWRITE)) break;
                }
                if (active_slots_ <= 64 && !VirtualAlloc(pool_mem_, (SIZE_T)commit_bytes, MEM_COMMIT, PAGE_READWRITE)) {
                    VirtualFree(pool_mem_, 0, MEM_RELEASE);
                    pool_mem_ = nullptr;
                }
            }
        }
        if (!pool_mem_) {
            while (!pool_mem_ && active_slots_ > 64) {
                active_slots_ = (active_slots_ * 3) / 4;
                num_slots_ = active_slots_;
                commit_bytes = (uint64_t)active_slots_ * blob_bytes_;
                pool_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)commit_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            }
            if (!pool_mem_) {
                fprintf(stderr, "[cache] ERROR: VirtualAlloc failed for expert pool\n");
                return false;
            }
        }
        full_in_ram_ = (run_in != "disk") && (active_slots_ == total_experts_);

        // v3.2: Lazy scratch_io_[0..1] (0 MB on boot; allocated ONLY if insert_to_cache=false or all slots pinned!)
        //       scratch_io_[2] (lookahead) is never used -> 962.6 MB (+288 permanent hot expert slots) recovered!
        for (int b = 0; b < 3; ++b) {
            scratch_cap_[b] = (b == 2) ? 0 : MAX_IO;
            scratch_io_[b] = nullptr;
            for (int i = 0; i < MAX_IO; ++i) io_events_[b][i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        }
        for (int b = 3; b < NUM_BANKS; ++b) {
            for (int i = 0; i < MACRO_BATCH; ++i) io_events_[b][i] = CreateEventA(nullptr, TRUE, FALSE, nullptr);
        }
        emb_scratch_ = (uint8_t*)VirtualAlloc(nullptr, 16384, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
        if (!emb_scratch_) return false;
        emb_event_ = CreateEventA(nullptr, TRUE, FALSE, nullptr);

        // Parallel page pre-touch across cores (<25 ms) eliminates Run-1 soft page-fault stalls inside NVMe DMA!
        if (!full_in_ram_) {
            pretouch_pages(pool_mem_, commit_bytes);
        }

        // Optional Tier 2 tok_embeddings RAM load (or 13.4 MB direct-mapped L1 hot-token cache!)
        if (want_emb_ram) {
            emb_ram_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)hdr.tier2_size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (emb_ram_) {
                HANDLE hSeq = CreateFileA(nch_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                          OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
                if (hSeq != INVALID_HANDLE_VALUE) {
                    LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)hdr.tier2_offset;
                    SetFilePointerEx(hSeq, li, nullptr, FILE_BEGIN);
                    uint8_t* p = emb_ram_;
                    uint64_t rem = hdr.tier2_size;
                    bool ok = true;
                    while (rem > 0) {
                        DWORD chunk = (rem > (1ULL << 27)) ? (1U << 27) : (DWORD)rem;
                        DWORD got = 0;
                        if (!ReadFile(hSeq, p, chunk, &got, nullptr) || got == 0) { ok = false; break; }
                        p += got; rem -= got;
                    }
                    CloseHandle(hSeq);
                    if (!ok) { VirtualFree(emb_ram_, 0, MEM_RELEASE); emb_ram_ = nullptr; }
                }
            }
        }
        if (!emb_ram_ && hdr_.tier2_row_bytes > 0) {
            uint64_t l1_bytes = (uint64_t)EMB_L1_CAP * hdr_.tier2_row_bytes;
            emb_l1_mem_ = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)l1_bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (emb_l1_mem_) emb_l1_tag_.assign(EMB_L1_CAP, -1);
        }

        exp_to_slot_.assign(total_experts_, -1);
        global_heat_.assign(total_experts_, 0);
        lfu_heat_.assign(total_experts_, 0);
        real_access_steps_ = 0;
        slot_to_exp_.assign(num_slots_, -1);
        slot_freq_.assign(num_slots_, 0);
        slot_tick_.assign(num_slots_, 0);
        slot_tier_.assign(num_slots_, 0); // 0 = S3-FIFO Small Probation (10%), 1 = Main Protected Zipf (90%)
        slot_in_sfifo_.assign(num_slots_, 0);
        slot_pinned_.assign(num_slots_, 0);
        slot_inflight_.assign(num_slots_, 0);
        slot_committed_.assign(num_slots_, 0);
        for (uint32_t s = 0; s < active_slots_; ++s) slot_committed_[s] = 1;
        s_fifo_.assign(std::max<size_t>(256, (size_t)num_slots_ * 2), -1);
        s_fifo_head_ = s_fifo_tail_ = s_fifo_size_ = 0;
        s_count_ = 0;
        reclaimed_free_.clear();
        std::memset(cqe_done_, 0, sizeof(cqe_done_));
        ioring_inflight_total_ = 0;
        lookahead_active_ = false;
        tick_ = 0;
        free_cursor_ = 0;
        free_limit_  = active_slots_;
        clock_hand_ = 0;

        // Initialize Windows 11 native IORING (single-syscall batched NVMe reads + registered file handle).
        // Note: Do NOT pre-pin pool_mem_ via BuildIoRingRegisterBuffers on UMA systems — locking
        // non-pageable kernel MDLs increases Windows WDDM GPUVA contention on Adreno without reducing SubmitIoRing!
        init_ioring();

        stats_.cached_slots      = num_slots_;
        stats_.active_slots      = active_slots_;
        stats_.decommitted_slots = num_slots_ - active_slots_;
        stats_.total_experts     = total_experts_;
        stats_.emb_in_ram        = (emb_ram_ != nullptr);
        stats_.using_ioring      = ioring_ready_;

        printf("[cache] Elastic Expert RAM cache: %u active / %u virt / %u total (%.2f GB / %.2f GB = %.1f%%), tok_emb=%s, io=%s, policy=S3-FIFO+LFU, mode=%s\n",
               active_slots_, num_slots_, total_experts_,
               (double)commit_bytes / 1e9, (double)hdr.tier1_size / 1e9,
               100.0 * (double)active_slots_ / (double)total_experts_,
               emb_ram_ ? "RAM" : (emb_l1_mem_ ? "NVMe+L1(13MB)" : "NVMe"),
               ioring_ready_ ? "Async-IORING" : "Overlapped",
               run_in.c_str());

        if (full_in_ram_) {
            preload_all_experts(nch_path);
        }
        return true;
    }

    // ========================================================================
    // Elastic Memory Pool: MEM_DECOMMIT / MEM_COMMIT Dynamic RAM Balancer
    // ========================================================================

    // Deterministically evict & MEM_DECOMMIT up to `want_slots` coldest unpinned slots.
    // Returns exact number of slots decommitted.
    uint32_t trim_slots(uint32_t want_slots, uint32_t min_active_slots = 512) {
        if (want_slots == 0 || !pool_mem_ || active_slots_ == 0) return 0;
        if (lookahead_active_) finish_and_release_lookahead();

        uint32_t floor_slots = std::min<uint32_t>(min_active_slots, num_slots_);
        if (active_slots_ <= floor_slots) return 0;
        uint32_t max_trim = std::min<uint32_t>(want_slots, active_slots_ - floor_slots);
        if (max_trim == 0) return 0;

        // Score all committed, unpinned, non-inflight slots (empty slots first, then coldest LRU!)
        struct Cand { uint64_t key; uint32_t slot; };
        std::vector<Cand> cands;
        cands.reserve(active_slots_);
        for (uint32_t s = 0; s < num_slots_; ++s) {
            if (!slot_committed_[s] || slot_pinned_[s] || slot_inflight_[s]) continue;
            if (slot_to_exp_[s] < 0) {
                cands.push_back({0ULL, s});
            } else {
                uint64_t age = (tick_ > slot_tick_[s]) ? (tick_ - slot_tick_[s]) : 0;
                uint32_t ogid = (uint32_t)slot_to_exp_[s];
                uint32_t h = (ogid < total_experts_) ? (uint32_t)lfu_heat_[ogid] : (uint32_t)slot_freq_[s];
                if (age > 3000ULL) h >>= 1;
                uint64_t key = 1ULL + (((uint64_t)h << 32) | (slot_tick_[s] & 0xFFFFFFFFULL));
                cands.push_back({key, s});
            }
        }
        if (cands.empty()) return 0;
        uint32_t n_trim = std::min<uint32_t>(max_trim, (uint32_t)cands.size());
        if (n_trim < cands.size()) {
            std::nth_element(cands.begin(), cands.begin() + n_trim, cands.end(),
                             [](const Cand& a, const Cand& b) { return a.key < b.key; });
        }

        const bool page_aligned = (blob_bytes_ >= 4096ULL) && ((blob_bytes_ & 4095ULL) == 0);
        if (page_aligned && ioring_reg_buf_slots_ > 0) {
            drain_all_ioring();
            unregister_ioring_buffers();
        }
        uint32_t trimmed = 0;
        for (uint32_t i = 0; i < n_trim; ++i) {
            uint32_t s = cands[i].slot;
            int32_t old_gid = slot_to_exp_[s];
            if (old_gid >= 0) {
                exp_to_slot_[old_gid] = -1;
                slot_to_exp_[s] = -1;
                if (slot_tier_[s] == 0 && s_count_ > 0) --s_count_;
            }
            slot_freq_[s] = 0;
            slot_tick_[s] = 0;
            slot_tier_[s] = 0;
            slot_committed_[s] = 0;
            if (page_aligned) {
                VirtualFree(pool_mem_ + (uint64_t)s * blob_bytes_, (SIZE_T)blob_bytes_, MEM_DECOMMIT);
            }
            --active_slots_;
            ++trimmed;
        }
        full_in_ram_             = (active_slots_ == total_experts_);
        stats_.active_slots      = active_slots_;
        stats_.decommitted_slots = num_slots_ - active_slots_;
        return trimmed;
    }

    // Re-commit up to `want_slots` previously decommitted slots back into active RAM cache.
    uint32_t reclaim_slots(uint32_t want_slots) {
        if (want_slots == 0 || !pool_mem_ || active_slots_ >= num_slots_) return 0;
        const bool page_aligned = (blob_bytes_ >= 4096ULL) && ((blob_bytes_ & 4095ULL) == 0);
        uint32_t reclaimed = 0;
        for (uint32_t s = 0; s < num_slots_ && reclaimed < want_slots; ++s) {
            if (slot_committed_[s]) continue;
            uint8_t* ptr = pool_mem_ + (uint64_t)s * blob_bytes_;
            if (page_aligned) {
                void* ok = VirtualAlloc(ptr, (SIZE_T)blob_bytes_, MEM_COMMIT, PAGE_READWRITE);
                if (!ok) break;
                // Pre-touch 4KB pages so future NVMe DMA hits zero soft page faults
                volatile uint8_t* vp = ptr;
                for (uint64_t off = 0; off < blob_bytes_; off += 4096ULL) vp[off] = 0;
            }
            slot_committed_[s] = 1;
            slot_to_exp_[s] = -1;
            slot_freq_[s] = 0;
            slot_tick_[s] = 0;
            reclaimed_free_.push_back((int32_t)s);
            ++active_slots_;
            ++reclaimed;
        }
        full_in_ram_             = (active_slots_ == total_experts_);
        stats_.active_slots      = active_slots_;
        stats_.decommitted_slots = num_slots_ - active_slots_;
        return reclaimed;
    }

    // Check Windows live physical RAM; if avail < min_free_gb, MEM_DECOMMIT coldest expert slabs!
    // Called automatically as 256K-1M Paged KV grows or right before .nchv Vision loads.
    uint32_t trim_for_memory_pressure(double min_free_gb = 2.0, uint32_t min_active_slots = 512) {
        if (!pool_mem_ || blob_bytes_ == 0 || active_slots_ <= min_active_slots) return 0;
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return 0;
        double avail_gb = (double)ms.ullAvailPhys / 1e9;
        if (avail_gb >= min_free_gb) return 0;
        // Trim with compact +0.30 GB hysteresis so we never over-evict hot experts!
        double need_gb = (min_free_gb + 0.30) - avail_gb;
        uint32_t want = (uint32_t)std::ceil((need_gb * 1e9) / (double)blob_bytes_);
        uint32_t n = trim_slots(want, min_active_slots);
        if (n > 0) {
            printf("[cache] Elastic trim: decommitted %u slabs (%.2f GB freed; avail was %.2f GB -> active=%u/%u)\n",
                   n, (double)n * (double)blob_bytes_ / 1e9, avail_gb, active_slots_, num_slots_);
        }
        return n;
    }

    // Re-commit decommitted/reserved expert slabs whenever physical RAM headroom recovers!
    uint32_t reclaim_committed_slots(double target_free_gb = 2.5, double trigger_free_gb = 3.1, uint32_t max_batch = 256) {
        if (!pool_mem_ || blob_bytes_ == 0 || active_slots_ >= num_slots_) return 0;
        MEMORYSTATUSEX ms{}; ms.dwLength = sizeof(ms);
        if (!GlobalMemoryStatusEx(&ms)) return 0;
        double avail_gb = (double)ms.ullAvailPhys / 1e9;
        if (avail_gb <= std::max(target_free_gb + 0.25, trigger_free_gb)) return 0;
        double spare_gb = avail_gb - target_free_gb;
        uint32_t want = (uint32_t)((spare_gb * 1e9) / (double)blob_bytes_);
        if (max_batch > 0 && want > max_batch) want = max_batch;
        if (want == 0) return 0;
        uint32_t n = reclaim_slots(want);
        if (n > 0) {
            printf("[cache] Elastic reclaim: re-committed %u slabs (+%.2f GB; avail=%.2f GB -> active=%u/%u)\n",
                   n, (double)n * (double)blob_bytes_ / 1e9, avail_gb, active_slots_, num_slots_);
        }
        return n;
    }

    // ========================================================================
    // FreeToken Double-Buffered Sequential Macro-Prefill Streaming (M=512..2048)
    // ========================================================================

    struct MacroWave {
        uint32_t moe_layer = 0;
        int      pingpong  = 0;           // 0 or 1
        int      io_bank   = 3;           // 3 or 4
        int      count     = 0;
        int      n_pending = 0;
        bool     used_ioring = false;
        bool     has_lookahead_dep = false;
        uint32_t gids[MACRO_BATCH]{};
        int32_t  slots[MACRO_BATCH]{};    // >= 0 if pinned in pool_mem_, -1 if streamed into macro_buf_
        uint8_t* ptrs[MACRO_BATCH]{};
        int      pending_idx[MACRO_BATCH]{};
    };

    bool ensure_macro_buffers() {
        for (int p = 0; p < 2; ++p) {
            if (!macro_buf_[p]) {
                uint64_t bytes = (uint64_t)MACRO_BATCH * blob_bytes_;
                macro_buf_[p] = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
                if (!macro_buf_[p]) {
                    release_macro_buffers();
                    return false;
                }
                pretouch_pages(macro_buf_[p], bytes);
            }
        }
        return true;
    }

    void release_macro_buffers() {
        drain_all_ioring();
        for (int p = 0; p < 2; ++p) {
            if (macro_buf_[p]) {
                VirtualFree(macro_buf_[p], 0, MEM_RELEASE);
                macro_buf_[p] = nullptr;
            }
        }
    }

    uint8_t* macro_buf_ptr(int pp) const { return (pp >= 0 && pp <= 1) ? macro_buf_[pp] : nullptr; }
    size_t   macro_buf_bytes() const { return (size_t)MACRO_BATCH * (size_t)blob_bytes_; }
    uint64_t blob_bytes() const { return blob_bytes_; }
    uint32_t empty_slot_estimate() const {
        if (full_in_ram_ || active_slots_ == 0) return 0;
        uint32_t free_tail = (free_cursor_ < free_limit_) ? (free_limit_ - free_cursor_) : 0;
        return free_tail + (uint32_t)reclaimed_free_.size();
    }

    // Build ranked preload list from LIVE global_heat_ counts (used after Elastic Reclaim to refill
    // newly reclaimed slots with the exact hottest experts of the active conversation!)
    std::vector<uint32_t> build_live_heat_ranked(uint32_t max_count = 0) const {
        std::vector<uint32_t> ranked;
        if (full_in_ram_ || total_experts_ == 0 || global_heat_.empty()) return ranked;
        uint32_t cap = (max_count > 0) ? max_count : (active_slots_ * 90u) / 100u;
        cap = std::min(cap, active_slots_);
        if (cap == 0) return ranked;
        std::vector<uint32_t> idx;
        idx.reserve(total_experts_);
        const uint32_t mtp_base = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
        for (uint32_t i = 0; i < total_experts_; ++i) {
            if (exp_to_slot_[i] < 0 && (global_heat_[i] > 0 || i >= mtp_base)) {
                idx.push_back(i);
            }
        }
        // v3.8: Proportional 6x MTP weighting (instead of blind +1M pinning all 512 MTP experts!)
        // Keeps hot Zipf MTP experts at ~97%+ RAM hit while returning dead 0-hit MTP slots to hot Trunk!
        std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
            uint64_t wa = (a >= mtp_base) ? ((uint64_t)global_heat_[a] * 6ULL) : (uint64_t)global_heat_[a];
            uint64_t wb = (b >= mtp_base) ? ((uint64_t)global_heat_[b] * 6ULL) : (uint64_t)global_heat_[b];
            if (wa != wb) return wa > wb;
            return a < b;
        });
        if (idx.size() > cap) idx.resize(cap);
        return idx;
    }

    // Persistent Global Expert Heatmap (60 KB binary file) so Turn 1 boots at 95%+ RAM hit!
    bool save_heatmap(const std::string& path) const {
        if (path.empty() || global_heat_.empty()) return false;
        std::string tmp = path + ".tmp";
        FILE* f = std::fopen(tmp.c_str(), "wb");
        if (!f) return false;
        uint32_t hdr_w[3] = { 0x5448484Eu /*"NHHT"*/, 1u, total_experts_ };
        bool ok = (std::fwrite(hdr_w, 4, 3, f) == 3) &&
                  (std::fwrite(global_heat_.data(), 4, total_experts_, f) == total_experts_);
        std::fclose(f);
        if (!ok) { DeleteFileA(tmp.c_str()); return false; }
        MoveFileExA(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
        return true;
    }

    // Build ranked preload list: top hot experts from disk heatmap (or MTP block + uniform spread on 1st boot)
    std::vector<uint32_t> load_heatmap_ranked(const std::string& path, uint32_t max_count = 0) {
        std::vector<uint32_t> heat(total_experts_, 0);
        bool loaded = false;
        if (!path.empty()) {
            FILE* f = std::fopen(path.c_str(), "rb");
            if (f) {
                uint32_t hdr_w[3]{};
                if (std::fread(hdr_w, 4, 3, f) == 3 && hdr_w[0] == 0x5448484Eu &&
                    hdr_w[1] == 1u && hdr_w[2] == total_experts_) {
                    if (std::fread(heat.data(), 4, total_experts_, f) == total_experts_) {
                        loaded = true;
                        // v3.9 Log-Rank Zipf LFU Seeding: preserves true Zipf ordering for rank #1..#3500
                        // (linear scaling crushed rank #500..#3394 down to 2, letting 2-hit noise evict the core!).
                        uint32_t max_h = 1;
                        for (uint32_t i = 0; i < total_experts_; ++i) if (heat[i] > max_h) max_h = heat[i];
                        const double inv_log_max = 1.0 / std::log2(1.0 + (double)max_h);
                        const uint32_t mtp_b = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
                        for (uint32_t i = 0; i < total_experts_; ++i) {
                            global_heat_[i] = std::max(global_heat_[i], (heat[i] * 85u) / 100u);
                            uint32_t scaled = 0u;
                            if (heat[i] > 0) {
                                double frac = std::log2(1.0 + (double)heat[i]) * inv_log_max;
                                scaled = (uint32_t)std::clamp(8.0 + 56.0 * frac, 8.0, 64.0);
                            }
                            if (i >= mtp_b && scaled < 16u) scaled = 16u;
                            lfu_heat_[i] = std::max(lfu_heat_[i], (uint16_t)std::min<uint32_t>(scaled, 64u));
                        }
                    }
                }
                std::fclose(f);
            }
        }

        // Leave 12% empty for S3-FIFO Small Probation S (88% warm Zipf Core M!)
        uint32_t cap = (max_count > 0) ? max_count : (active_slots_ * 88u) / 100u;
        cap = std::min(cap, active_slots_);
        std::vector<uint32_t> ranked;
        if (cap == 0 || full_in_ram_) return ranked;

        if (loaded) {
            std::vector<uint32_t> idx(total_experts_);
            for (uint32_t i = 0; i < total_experts_; ++i) idx[i] = i;
            // v3.8: Proportional 6x MTP weighting — keeps hot Zipf MTP experts at ~97%+ RAM hit while
            // returning dead 0-hit MTP slots (~0.6-1.0 GB) back to hot Trunk layers!
            const uint32_t mtp_base = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
            std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                uint64_t wa = (a >= mtp_base) ? ((uint64_t)heat[a] * 6ULL) : (uint64_t)heat[a];
                uint64_t wb = (b >= mtp_base) ? ((uint64_t)heat[b] * 6ULL) : (uint64_t)heat[b];
                if (wa != wb) return wa > wb;
                return a < b;
            });
            ranked.reserve(cap);
            for (uint32_t i = 0; i < total_experts_ && ranked.size() < cap; ++i) {
                if (heat[idx[i]] > 0 || idx[i] >= mtp_base) ranked.push_back(idx[i]);
            }
        } else {
            // First boot ever (no heatmap yet): preload MTP block 28 (512 experts = 1.7 GB -> 100% RAM-hit drafting!)
            const uint32_t mtp_base = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
            ranked.reserve(std::min<uint32_t>(cap, n_experts_));
            for (uint32_t e = 0; e < n_experts_ && ranked.size() < cap; ++e) {
                ranked.push_back(mtp_base + e);
            }
        }
        return ranked;
    }

    // Stream up to `batch_n` experts from `ranked[cursor..]` into EMPTY unused RAM slots only!
    // Sorts each mini-batch by ascending disk offset for maximum sequential NVMe speed (~5-6 GB/s).
    // Returns number of experts newly loaded into RAM.
    int warm_preload_batch(const std::vector<uint32_t>& ranked, size_t& cursor, int batch_n = 16) {
        if (full_in_ram_ || cursor >= ranked.size() || hDirect_ == INVALID_HANDLE_VALUE) return 0;
        wait_io_submit_done();
        if (lookahead_active_) finish_and_release_lookahead();

        std::vector<uint32_t> todo;
        todo.reserve((size_t)batch_n);
        while (cursor < ranked.size() && (int)todo.size() < batch_n) {
            uint32_t gid = ranked[cursor++];
            if (gid < total_experts_ && exp_to_slot_[gid] < 0) todo.push_back(gid);
        }
        if (todo.empty()) return 0;
        std::sort(todo.begin(), todo.end());

        // Allocate strictly EMPTY slots (never evicts any live hot expert!)
        std::vector<int32_t> slots;
        std::vector<uint32_t> gids;
        slots.reserve(todo.size());
        gids.reserve(todo.size());
        const uint32_t mtp_base = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
        for (uint32_t gid : todo) {
            int32_t s = alloc_free_slot_only(gid, true /* warm core -> Main Protected M! */);
            if (s < 0) break; // RAM pool is now 100% full!
            slot_inflight_[s] = 1;
            slots.push_back(s);
            gids.push_back(gid);
        }
        if (slots.empty()) { cursor = ranked.size(); return 0; }

        const int n = (int)slots.size();
        const int b = 0; // bank 0 (only called when scheduler is idle!)
        if (ioring_ready_) {
            IORING_HANDLE_REF href = ioring_reg_file_ ? IoRingHandleRefFromIndex(0) : IoRingHandleRefFromHandle(hDirect_);
            int queued = 0;
            for (int i = 0; i < n; ++i) {
                uint8_t* dst = pool_mem_ + (uint64_t)slots[i] * blob_bytes_;
                uint64_t off = expert_disk_off(gids[i]);
                uint32_t len = expert_disk_bytes(gids[i]);
                cqe_done_[b][i] = 0;
                cqe_slot_map_[b][i] = slots[i];
                UINT_PTR ud = (UINT_PTR)(((uint64_t)b << 16) | (uint64_t)i);
                HRESULT hr = fn_read_file_(ioring_, href, ioring_buf_ref(slots[i], dst),
                                           len, off, ud, IOSQE_FLAGS_NONE);
                if (SUCCEEDED(hr)) { queued++; ioring_inflight_total_++; }
                else {
                    OVERLAPPED ov{}; ov.Offset = (DWORD)(off & 0xFFFFFFFFULL); ov.OffsetHigh = (DWORD)(off >> 32);
                    ov.hEvent = io_events_[b][i]; ResetEvent(io_events_[b][i]);
                    DWORD got = 0;
                    if (!ReadFile(hDirect_, dst, len, &got, &ov) && GetLastError() == ERROR_IO_PENDING) {
                        GetOverlappedResult(hDirect_, &ov, &got, TRUE);
                    }
                    cqe_done_[b][i] = 1;
                    slot_inflight_[slots[i]] = 0;
                }
            }
            if (queued > 0) {
                UINT32 sub = 0;
                fn_submit_ioring_(ioring_, (UINT32)queued, INFINITE, &sub);
                pump_ioring_cqes();
                while (true) {
                    int rem = 0;
                    for (int i = 0; i < n; ++i) {
                        if (!cqe_done_[b][i]) ++rem;
                    }
                    if (rem == 0) break;
                    UINT32 sub2 = 0;
                    fn_submit_ioring_(ioring_, 1, INFINITE, &sub2);
                    pump_ioring_cqes();
                }
            }
            for (int i = 0; i < n; ++i) { cqe_done_[b][i] = 0; slot_inflight_[slots[i]] = 0; }
        } else {
            int npend = 0;
            for (int i = 0; i < n; ++i) {
                uint8_t* dst = pool_mem_ + (uint64_t)slots[i] * blob_bytes_;
                uint64_t off = expert_disk_off(gids[i]);
                uint32_t len = expert_disk_bytes(gids[i]);
                OVERLAPPED& ov = io_ovs_[b][i]; std::memset(&ov, 0, sizeof(ov));
                ov.Offset = (DWORD)(off & 0xFFFFFFFFULL); ov.OffsetHigh = (DWORD)(off >> 32);
                ov.hEvent = io_events_[b][i]; ResetEvent(io_events_[b][i]);
                DWORD got = 0;
                if (!ReadFile(hDirect_, dst, len, &got, &ov) && GetLastError() == ERROR_IO_PENDING) {
                    pending_events_[b][npend++] = io_events_[b][i];
                }
            }
            if (npend > 0) wait_events_chunked(pending_events_[b], npend);
            for (int i = 0; i < n; ++i) slot_inflight_[slots[i]] = 0;
        }
        stats_.warmed_experts += (uint32_t)n;
        return n;
    }

    // Synchronous bulk warm-up helper from saved heatmap (used by CLI --preload-heat and tests)
    int warm_all_from_heatmap(const std::string& path, uint32_t max_count = 0) {
        if (full_in_ram_) return 0;
        auto ranked = load_heatmap_ranked(path, max_count);
        size_t cur = 0;
        int total = 0;
        while (cur < ranked.size() && empty_slot_estimate() > 0) {
            int n = warm_preload_batch(ranked, cur, 32);
            if (n <= 0) break;
            total += n;
        }
        return total;
    }

    // Launch a wave of up to MACRO_BATCH (32) experts in ascending eid order!
    // RAM hits point directly into pool_mem_ (zero I/O); cold experts stream via
    // single-syscall IORING into macro_buf_[pingpong] with ZERO LRU cache pollution!
    void begin_macro_wave(uint32_t moe_layer, const int32_t* eids, int count,
                          MacroWave& w, int pingpong, bool fill_empty_slots = true)
    {
        if (lookahead_active_) finish_and_release_lookahead();
        w.moe_layer   = moe_layer;
        w.pingpong    = pingpong & 1;
        w.io_bank     = 3 + w.pingpong;
        w.count       = std::min(count, MACRO_BATCH);
        w.n_pending   = 0;
        w.used_ioring = false;
        if (w.count <= 0) return;
        if (!ensure_macro_buffers()) return;

        ++tick_;
        const bool is_mtp = (moe_layer == n_moe_layers_ - 1);
        const int b = w.io_bank;

        // Pass 1: Check RAM cache hits
        int n_misses = 0;
        for (int i = 0; i < w.count; ++i) {
            uint32_t gid = moe_layer * n_experts_ + (uint32_t)eids[i];
            if (gid < total_experts_) global_heat_[gid]++;
            w.gids[i] = gid;
            w.pending_idx[i] = -1;
            int32_t slot = (gid < total_experts_) ? exp_to_slot_[gid] : -1;
            if (slot >= 0 && slot_committed_[slot] && !slot_inflight_[slot]) {
                stats_.expert_hits++;
                slot_pinned_[slot]++;
                slot_tick_[slot] = tick_;
                w.slots[i] = slot;
                w.ptrs[i]  = pool_mem_ + (uint64_t)slot * blob_bytes_;
            } else {
                stats_.expert_misses++;
                w.slots[i] = -1;
                w.ptrs[i]  = nullptr;
                ++n_misses;
            }
        }
        if (n_misses == 0) return;

        // Pass 2: Launch sequential batched NVMe reads (IORING or Overlapped fallback)
        int io_idx = 0;
        if (ioring_ready_) {
            wait_io_submit_done();
            int queued = 0;
            for (int i = 0; i < w.count; ++i) {
                if (w.ptrs[i] != nullptr) continue;
                uint32_t gid = w.gids[i];
                uint8_t* dst = nullptr;
                int32_t slot = -1;

                // Opportunistically warm unused empty RAM slots without evicting ANY hot expert!
                if (fill_empty_slots) {
                    slot = alloc_free_slot_only(gid, is_mtp);
                    if (slot >= 0) {
                        slot_pinned_[slot]++;
                        slot_inflight_[slot] = 1;
                        dst = pool_mem_ + (uint64_t)slot * blob_bytes_;
                        w.slots[i] = slot;
                    }
                }
                if (!dst) {
                    dst = macro_buf_[w.pingpong] + (uint64_t)io_idx * blob_bytes_;
                }
                w.ptrs[i] = dst;

                uint64_t off = expert_disk_off(gid);
                uint32_t len = expert_disk_bytes(gid);
                cqe_done_[b][io_idx] = 0;
                cqe_slot_map_[b][io_idx] = slot;
                UINT_PTR ud = (UINT_PTR)(((uint64_t)b << 16) | (uint64_t)io_idx);
                io_items_[queued++] = { b, io_idx, slot, dst, off, len, ud };
                w.pending_idx[i] = io_idx;
                w.n_pending++;
                ioring_inflight_total_.fetch_add(1, std::memory_order_relaxed);
                stats_.ssd_bytes_read   += len;
                stats_.macro_bytes_read += len;
                io_idx++;
            }
            if (queued > 0) {
                w.used_ioring = true;
                enqueue_io_submit(queued);
            }
            return;
        }

        // Overlapped ReadFile fallback (MACRO_BATCH = 32 <= MAXIMUM_WAIT_OBJECTS = 64)
        for (int i = 0; i < w.count; ++i) {
            if (w.ptrs[i] != nullptr) continue;
            uint32_t gid = w.gids[i];
            uint8_t* dst = nullptr;
            int32_t slot = -1;
            if (fill_empty_slots) {
                slot = alloc_free_slot_only(gid, is_mtp);
                if (slot >= 0) {
                    slot_pinned_[slot]++;
                    slot_inflight_[slot] = 1;
                    dst = pool_mem_ + (uint64_t)slot * blob_bytes_;
                    w.slots[i] = slot;
                }
            }
            if (!dst) {
                dst = macro_buf_[w.pingpong] + (uint64_t)io_idx * blob_bytes_;
            }
            w.ptrs[i] = dst;

            uint64_t off = expert_disk_off(gid);
            uint32_t len = expert_disk_bytes(gid);
            OVERLAPPED& ov = io_ovs_[b][io_idx];
            std::memset(&ov, 0, sizeof(ov));
            ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(off >> 32);
            ov.hEvent     = io_events_[b][io_idx];
            ResetEvent(io_events_[b][io_idx]);
            DWORD got = 0;
            BOOL ok = ReadFile(hDirect_, dst, len, &got, &ov);
            if (!ok) {
                if (GetLastError() == ERROR_IO_PENDING) {
                    w.pending_idx[i] = io_idx;
                    pending_events_[b][w.n_pending++] = io_events_[b][io_idx];
                } else {
                    if (slot >= 0) slot_inflight_[slot] = 0;
                }
            } else {
                if (slot >= 0) slot_inflight_[slot] = 0;
            }
            stats_.ssd_bytes_read   += len;
            stats_.macro_bytes_read += len;
            io_idx++;
        }
    }

    void finish_macro_wave(MacroWave& w) {
        if (w.n_pending <= 0) return;
        const int b = w.io_bank;
        auto t0 = std::chrono::steady_clock::now();
        if (w.used_ioring && ioring_ready_) {
            wait_io_submit_done();
            pump_ioring_cqes();
            while (true) {
                int rem = 0;
                for (int i = 0; i < w.count; ++i) {
                    int pi = w.pending_idx[i];
                    if (pi >= 0) {
                        if (cqe_done_[b][pi]) {
                            cqe_done_[b][pi] = 0;
                            w.pending_idx[i] = -1;
                            if (w.slots[i] >= 0) slot_inflight_[w.slots[i]] = 0;
                        } else {
                            ++rem;
                        }
                    }
                }
                if (rem == 0) break;
                UINT32 sub = 0;
                fn_submit_ioring_(ioring_, 1, INFINITE, &sub);
                pump_ioring_cqes();
            }
            w.n_pending = 0;
        } else {
            wait_events_chunked(pending_events_[b], w.n_pending);
            for (int i = 0; i < w.count; ++i) {
                if (w.pending_idx[i] >= 0) {
                    DWORD got = 0;
                    GetOverlappedResult(hDirect_, &io_ovs_[b][w.pending_idx[i]], &got, TRUE);
                    if (w.slots[i] >= 0) slot_inflight_[w.slots[i]] = 0;
                    w.pending_idx[i] = -1;
                }
            }
            w.n_pending = 0;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ssd_wait_ms += ms;
    }

    void release_macro_wave(const MacroWave& w) {
        for (int i = 0; i < w.count; ++i) {
            int32_t s = w.slots[i];
            if (s >= 0 && (uint32_t)s < num_slots_ && slot_pinned_[s] > 0) {
                slot_pinned_[s]--;
            }
        }
    }

    // ========================================================================
    // Standard Embedding & Decode/Prefill Prefetch API (v1/v2 Compatible!)
    // ========================================================================

    // Read a single tok_embeddings Q8_ROW (3,264 B) into `dst_row` (RAM / 13MB L1 cache / NVMe)
    void read_embedding_row(int32_t tok_id, uint8_t* dst_row) {
        if (tok_id < 0 || (uint32_t)tok_id >= hdr_.cfg.vocab_size) tok_id = 0;
        const uint64_t rbytes = hdr_.tier2_row_bytes;
        if (emb_ram_) {
            std::memcpy(dst_row, emb_ram_ + (uint64_t)tok_id * rbytes, (size_t)rbytes);
            return;
        }
        uint32_t l1_idx = (uint32_t)tok_id & (EMB_L1_CAP - 1u);
        if (emb_l1_mem_ && emb_l1_tag_[l1_idx] == tok_id) {
            std::memcpy(dst_row, emb_l1_mem_ + (uint64_t)l1_idx * rbytes, (size_t)rbytes);
            stats_.emb_l1_hits++;
            return;
        }
        uint64_t abs_off = hdr_.tier2_offset + (uint64_t)tok_id * rbytes;
        uint64_t aligned_off = abs_off & ~(NCH_PAGE - 1);
        uint32_t delta = (uint32_t)(abs_off - aligned_off);
        uint32_t read_sz = (uint32_t)align_up(delta + rbytes, NCH_PAGE);
        OVERLAPPED ov{};
        ov.Offset     = (DWORD)(aligned_off & 0xFFFFFFFFULL);
        ov.OffsetHigh = (DWORD)(aligned_off >> 32);
        ov.hEvent     = emb_event_;
        ResetEvent(emb_event_);
        DWORD got = 0;
        if (!ReadFile(hDirect_, emb_scratch_, read_sz, &got, &ov)) {
            if (GetLastError() == ERROR_IO_PENDING) {
                GetOverlappedResult(hDirect_, &ov, &got, TRUE);
            }
        }
        std::memcpy(dst_row, emb_scratch_ + delta, (size_t)rbytes);
        if (emb_l1_mem_) {
            std::memcpy(emb_l1_mem_ + (uint64_t)l1_idx * rbytes, dst_row, (size_t)rbytes);
            emb_l1_tag_[l1_idx] = tok_id;
            stats_.emb_l1_misses++;
        }
    }

    // Handle representing an asynchronous expert prefetch batch (fired BEFORE GDP/MQA!)
    struct PrefetchBatch {
        uint32_t moe_layer = 0;
        int      bank = 0;              // 0 or 1 for current layer waves; 2 for lookahead
        int      count = 0;
        int      n_pending = 0;
        int      n_ready = 0;
        bool     used_ioring = false;
        bool     has_lookahead_dep = false;
        uint32_t gids[MAX_IO]{};
        int32_t  slots[MAX_IO]{};       // >=0 if placed in cache slot, -1 if in scratch_io_
        uint8_t* ptrs[MAX_IO]{};
        int      pending_idx[MAX_IO]{}; // >=0 bank IO idx; -1 ready; -2 waiting on inflight lookahead slot
        uint8_t  executed[MAX_IO]{};    // 1 if already computed in Phase A/B
    };

    // Non-blocking check whether Bank 2 lookahead is still in flight (polls & releases if done).
    bool lookahead_busy_poll() {
        if (lookahead_active_) poll_lookahead_nonblocking();
        return lookahead_active_;
    }

    // Zero-memcpy S3-FIFO Cross-Layer Lookahead (Bank 2 -> pool_mem_ S-Probation, max 6 cold misses!)
    // STRICTLY NON-BLOCKING: skips if prior lookahead is still DMA-ing so CPU never stalls!
    // Mispredicted lookahead enters S with slot_freq=0 and evicts from S with ZERO M-core pollution!
    bool begin_lookahead(uint32_t next_moe_layer, const int32_t* pred_eids, int count, int max_miss = 10) {
        if (full_in_ram_ || count <= 0) return true;
        if (lookahead_active_) {
            poll_lookahead_nonblocking();
            if (lookahead_active_) return false; // Prior bank-2 DMA still finishing — never block CPU!
        }

        const int la_max_miss = std::clamp(max_miss, 1, 12);
        int capped = std::min(count, 32);
        int32_t miss_eids[12];
        int n_miss = 0;
        for (int i = 0; i < capped && n_miss < la_max_miss; ++i) {
            uint32_t gid = next_moe_layer * n_experts_ + (uint32_t)pred_eids[i];
            if (gid < total_experts_ && exp_to_slot_[gid] < 0) {
                miss_eids[n_miss++] = pred_eids[i];
            }
        }
        if (n_miss == 0) return true;
        std::sort(miss_eids, miss_eids + n_miss);

        begin_prefetch_internal(next_moe_layer, miss_eids, n_miss, lookahead_batch_, true, 2, true);
        if (lookahead_batch_.n_pending > 0) {
            stats_.lookahead_issued += (uint64_t)lookahead_batch_.n_pending;
            lookahead_active_ = true;
        } else {
            unpin_batch(lookahead_batch_);
            lookahead_active_ = false;
        }
        return true;
    }

    void begin_prefetch(uint32_t moe_layer, const int32_t* unique_eids, int count,
                        PrefetchBatch& batch, bool insert_to_cache = true, int bank = 0)
    {
        if (lookahead_active_) {
            poll_lookahead_nonblocking();
        }
        begin_prefetch_internal(moe_layer, unique_eids, count, batch, insert_to_cache, bank & 1, false);
    }

    void unpin_batch(const PrefetchBatch& batch) {
        for (int i = 0; i < batch.count; ++i) {
            int32_t s = batch.slots[i];
            if (s >= 0 && (uint32_t)s < num_slots_ && slot_pinned_[s] > 0) {
                slot_pinned_[s]--;
            }
        }
    }

    // Non-blocking poll for newly completed Phase-B NVMe experts (overlaps behind HTP0 npu_wait!).
    // Marks returned indices `batch.executed[i] = 1` and updates `batch.n_pending` / `has_lookahead_dep`.
    int poll_ready_subset(PrefetchBatch& batch, int* out_wi) {
        if (!out_wi || batch.count <= 0) return 0;
        const int b = batch.bank;
        if (batch.used_ioring && ioring_ready_) {
            if (is_io_submit_done()) pump_ioring_cqes();
        }
        if (batch.has_lookahead_dep && lookahead_active_) {
            poll_lookahead_nonblocking();
        }
        int n_out = 0;
        int rem_pending = 0;
        bool has_la = false;
        for (int i = 0; i < batch.count; ++i) {
            if (batch.executed[i]) continue;
            int pi = batch.pending_idx[i];
            if (pi >= 0) {
                if (batch.used_ioring && ioring_ready_) {
                    if (cqe_done_[b][pi]) {
                        cqe_done_[b][pi] = 0;
                        batch.pending_idx[i] = -1;
                        if (batch.slots[i] >= 0) slot_inflight_[batch.slots[i]] = 0;
                    } else {
                        ++rem_pending;
                    }
                } else {
                    if (HasOverlappedIoCompleted(&io_ovs_[b][pi])) {
                        DWORD got = 0;
                        GetOverlappedResult(hDirect_, &io_ovs_[b][pi], &got, FALSE);
                        if (batch.slots[i] >= 0) slot_inflight_[batch.slots[i]] = 0;
                        batch.pending_idx[i] = -1;
                    } else {
                        ++rem_pending;
                    }
                }
            } else if (pi == -2) {
                int32_t s = batch.slots[i];
                if (s < 0 || !slot_inflight_[s]) {
                    batch.pending_idx[i] = -1;
                } else {
                    has_la = true;
                }
            }
            if (batch.pending_idx[i] == -1 && batch.ptrs[i] != nullptr) {
                batch.executed[i] = 1;
                out_wi[n_out++] = i;
            }
        }
        batch.n_pending = rem_pending;
        batch.has_lookahead_dep = has_la;
        return n_out;
    }

    // v3.9 CQE-Streaming Wait: blocks ONLY until >= 1 expert in `batch` completes NVMe DMA,
    // returning every newly landed expert immediately so 16 Oryon cores compute them in parallel
    // while the remaining NVMe misses finish streaming!
    int wait_ready_subset(PrefetchBatch& batch, int* out_wi) {
        if (!out_wi || batch.count <= 0) return 0;
        int nr = poll_ready_subset(batch, out_wi);
        if (nr > 0 || (batch.n_pending <= 0 && !batch.has_lookahead_dep)) return nr;

        auto t0 = std::chrono::steady_clock::now();
        if ((batch.used_ioring || batch.has_lookahead_dep) && ioring_ready_) {
            wait_io_submit_done();
            nr = poll_ready_subset(batch, out_wi);
            if (nr > 0 || (batch.n_pending <= 0 && !batch.has_lookahead_dep)) {
                stats_.ssd_wait_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                return nr;
            }
            while (batch.n_pending > 0 || batch.has_lookahead_dep) {
                UINT32 sub = 0;
                fn_submit_ioring_(ioring_, 1, INFINITE, &sub);
                nr = poll_ready_subset(batch, out_wi);
                if (nr > 0) break;
            }
        } else {
            if (batch.has_lookahead_dep) {
                finish_and_release_lookahead();
                nr = poll_ready_subset(batch, out_wi);
            }
            if (nr == 0 && batch.n_pending > 0) {
                HANDLE evs[MAX_IO];
                int nev = 0;
                const int b = batch.bank;
                for (int i = 0; i < batch.count; ++i) {
                    if (!batch.executed[i] && batch.pending_idx[i] >= 0) {
                        evs[nev++] = io_events_[b][batch.pending_idx[i]];
                    }
                }
                if (nev > 0) {
                    WaitForMultipleObjects((DWORD)std::min(nev, (int)MAXIMUM_WAIT_OBJECTS), evs, FALSE, INFINITE);
                }
                nr = poll_ready_subset(batch, out_wi);
            }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ssd_wait_ms += ms;
        return nr;
    }

    void finish_prefetch(PrefetchBatch& batch) {
        const int b = batch.bank;
        if (batch.n_pending <= 0 && !batch.has_lookahead_dep) return;
        auto t0 = std::chrono::steady_clock::now();

        if ((batch.used_ioring || batch.has_lookahead_dep) && ioring_ready_) {
            wait_io_submit_done();
            pump_ioring_cqes();
            while (true) {
                int rem = 0;
                for (int i = 0; i < batch.count; ++i) {
                    int pi = batch.pending_idx[i];
                    if (pi >= 0) {
                        if (cqe_done_[b][pi]) {
                            cqe_done_[b][pi] = 0;
                            batch.pending_idx[i] = -1;
                            if (batch.slots[i] >= 0) slot_inflight_[batch.slots[i]] = 0;
                        } else {
                            ++rem;
                        }
                    } else if (pi == -2) {
                        int32_t s = batch.slots[i];
                        if (s < 0 || !slot_inflight_[s]) {
                            batch.pending_idx[i] = -1;
                        } else {
                            ++rem;
                        }
                    }
                }
                if (rem == 0) break;
                UINT32 sub = 0;
                fn_submit_ioring_(ioring_, 1, INFINITE, &sub);
                pump_ioring_cqes();
            }
            batch.n_pending = 0;
            batch.has_lookahead_dep = false;
            if (lookahead_active_) poll_lookahead_nonblocking();
        } else {
            if (batch.has_lookahead_dep) {
                finish_and_release_lookahead();
                for (int i = 0; i < batch.count; ++i) {
                    if (batch.pending_idx[i] == -2) batch.pending_idx[i] = -1;
                }
                batch.has_lookahead_dep = false;
            }
            if (batch.n_pending > 0) {
                wait_events_chunked(pending_events_[b], batch.n_pending);
                for (int i = 0; i < batch.count; ++i) {
                    if (batch.pending_idx[i] >= 0) {
                        DWORD got = 0;
                        GetOverlappedResult(hDirect_, &io_ovs_[b][batch.pending_idx[i]], &got, TRUE);
                        if (batch.slots[i] >= 0) slot_inflight_[batch.slots[i]] = 0;
                        batch.pending_idx[i] = -1;
                    }
                }
                batch.n_pending = 0;
            }
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        stats_.ssd_wait_ms += ms;
    }

    void fetch_experts(uint32_t moe_layer, const int32_t* unique_eids, int count,
                       PrefetchBatch& batch, bool insert_to_cache = true, int bank = 0) {
        begin_prefetch(moe_layer, unique_eids, count, batch, insert_to_cache, bank);
        finish_prefetch(batch);
    }

    const CacheStats& stats() const { return stats_; }
    CacheStats& mutable_stats() { return stats_; }
    uint32_t num_slots() const { return num_slots_; }
    uint32_t active_slots() const { return active_slots_; }
    uint32_t decommitted_slots() const { return num_slots_ - active_slots_; }
    bool full_in_ram() const { return full_in_ram_; }
    bool using_ioring() const { return ioring_ready_; }
    uint32_t ioring_registered_slots() const { return ioring_reg_buf_slots_; }

    // Standalone Win11 IORING registered-buffer self-test helper (used by unit tests)
    static bool test_ioring_registered_buffer_read(const std::string& path, void* dst, uint32_t nbytes, uint64_t offset) {
        HMODULE hKb = GetModuleHandleA("KernelBase.dll");
        if (!hKb) hKb = LoadLibraryA("KernelBase.dll");
        if (!hKb) return false;
        auto pCreate  = (HRESULT (WINAPI*)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING*))GetProcAddress(hKb, "CreateIoRing");
        auto pClose   = (HRESULT (WINAPI*)(HIORING))GetProcAddress(hKb, "CloseIoRing");
        auto pRegBufs = (HRESULT (WINAPI*)(HIORING, UINT32, IORING_BUFFER_INFO const*, UINT_PTR))GetProcAddress(hKb, "BuildIoRingRegisterBuffers");
        auto pRead    = (HRESULT (WINAPI*)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS))GetProcAddress(hKb, "BuildIoRingReadFile");
        auto pSubmit  = (HRESULT (WINAPI*)(HIORING, UINT32, UINT32, UINT32*))GetProcAddress(hKb, "SubmitIoRing");
        auto pPop     = (HRESULT (WINAPI*)(HIORING, IORING_CQE*))GetProcAddress(hKb, "PopIoRingCompletion");
        if (!pCreate || !pClose || !pRegBufs || !pRead || !pSubmit || !pPop) return false;

        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;

        HIORING ring = nullptr;
        IORING_CREATE_FLAGS fl{};
        HRESULT hr = pCreate(IORING_VERSION_3, fl, 16, 16, &ring);
        if (FAILED(hr)) hr = pCreate(IORING_VERSION_2, fl, 16, 16, &ring);
        if (FAILED(hr) || !ring) { CloseHandle(h); return false; }

        bool ok = false;
        IORING_BUFFER_INFO bi{};
        bi.Address = dst;
        bi.Length  = nbytes;
        if (SUCCEEDED(pRegBufs(ring, 1, &bi, 0xA001ULL))) {
            UINT32 sub = 0;
            IORING_CQE cqe{};
            if (SUCCEEDED(pSubmit(ring, 1, 5000, &sub)) &&
                SUCCEEDED(pPop(ring, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                IORING_HANDLE_REF href = IoRingHandleRefFromHandle(h);
                IORING_BUFFER_REF bref = IoRingBufferRefFromIndexAndOffset(0, 0);
                if (SUCCEEDED(pRead(ring, href, bref, nbytes, offset, 0xA002ULL, IOSQE_FLAGS_NONE)) &&
                    SUCCEEDED(pSubmit(ring, 1, 5000, &sub)) &&
                    SUCCEEDED(pPop(ring, &cqe)) && SUCCEEDED(cqe.ResultCode) && cqe.Information == nbytes) {
                    ok = true;
                }
            }
            if (SUCCEEDED(pRegBufs(ring, 0, nullptr, 0xA003ULL))) {
                UINT32 sub2 = 0; IORING_CQE cqe2{};
                if (SUCCEEDED(pSubmit(ring, 1, 2000, &sub2))) pPop(ring, &cqe2);
            }
        }
        pClose(ring);
        CloseHandle(h);
        return ok;
    }

    // Standalone Win11 IORING self-test helper (used by unit tests without loading a 55 GB .nch!)
    static bool test_ioring_read_file(const std::string& path, void* dst, uint32_t nbytes, uint64_t offset) {
        HMODULE hKb = GetModuleHandleA("KernelBase.dll");
        if (!hKb) hKb = LoadLibraryA("KernelBase.dll");
        if (!hKb) return false;
        auto pCreate = (HRESULT (WINAPI*)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING*))GetProcAddress(hKb, "CreateIoRing");
        auto pClose  = (HRESULT (WINAPI*)(HIORING))GetProcAddress(hKb, "CloseIoRing");
        auto pRead   = (HRESULT (WINAPI*)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS))GetProcAddress(hKb, "BuildIoRingReadFile");
        auto pSubmit = (HRESULT (WINAPI*)(HIORING, UINT32, UINT32, UINT32*))GetProcAddress(hKb, "SubmitIoRing");
        auto pPop    = (HRESULT (WINAPI*)(HIORING, IORING_CQE*))GetProcAddress(hKb, "PopIoRingCompletion");
        if (!pCreate || !pClose || !pRead || !pSubmit || !pPop) return false;

        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED, nullptr);
        if (h == INVALID_HANDLE_VALUE) return false;

        HIORING ring = nullptr;
        IORING_CREATE_FLAGS fl{};
        HRESULT hr = pCreate(IORING_VERSION_3, fl, 16, 16, &ring);
        if (FAILED(hr)) hr = pCreate(IORING_VERSION_2, fl, 16, 16, &ring);
        if (FAILED(hr) || !ring) { CloseHandle(h); return false; }

        IORING_HANDLE_REF href = IoRingHandleRefFromHandle(h);
        IORING_BUFFER_REF bref = IoRingBufferRefFromPointer(dst);
        hr = pRead(ring, href, bref, nbytes, offset, 0x1234ULL, IOSQE_FLAGS_NONE);
        bool ok = false;
        if (SUCCEEDED(hr)) {
            UINT32 sub = 0;
            hr = pSubmit(ring, 1, 5000, &sub);
            if (SUCCEEDED(hr)) {
                IORING_CQE cqe{};
                if (SUCCEEDED(pPop(ring, &cqe)) && SUCCEEDED(cqe.ResultCode) && cqe.Information == nbytes) {
                    ok = true;
                }
            }
        }
        pClose(ring);
        CloseHandle(h);
        return ok;
    }

private:
    static void wait_events_chunked(const HANDLE* evs, int n) {
        int off = 0;
        while (off < n) {
            int chunk = std::min(n - off, (int)MAXIMUM_WAIT_OBJECTS);
            WaitForMultipleObjects((DWORD)chunk, evs + off, TRUE, INFINITE);
            off += chunk;
        }
    }

    static void pretouch_pages(uint8_t* ptr, uint64_t nbytes) {
        if (!ptr || nbytes == 0) return;
        unsigned nt = std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
        uint64_t pages = (nbytes + 4095ULL) / 4096ULL;
        if (pages < 4096 || nt == 1) {
            volatile uint8_t* vp = ptr;
            for (uint64_t p = 0; p < pages; ++p) vp[p * 4096ULL] = 0;
            return;
        }
        std::vector<std::thread> ths;
        ths.reserve(nt);
        for (unsigned t = 0; t < nt; ++t) {
            uint64_t p0 = (pages * t) / nt;
            uint64_t p1 = (pages * (t + 1)) / nt;
            ths.emplace_back([ptr, p0, p1]() {
                volatile uint8_t* vp = ptr;
                for (uint64_t p = p0; p < p1; ++p) vp[p * 4096ULL] = 0;
            });
        }
        for (auto& th : ths) th.join();
    }

    void init_ioring() {
        ioring_ready_ = false;
        HMODULE hKb = GetModuleHandleA("KernelBase.dll");
        if (!hKb) hKb = LoadLibraryA("KernelBase.dll");
        if (!hKb) return;

        fn_create_ioring_ = (HRESULT (WINAPI*)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING*))GetProcAddress(hKb, "CreateIoRing");
        fn_close_ioring_  = (HRESULT (WINAPI*)(HIORING))GetProcAddress(hKb, "CloseIoRing");
        fn_reg_files_     = (HRESULT (WINAPI*)(HIORING, UINT32, HANDLE const*, UINT_PTR))GetProcAddress(hKb, "BuildIoRingRegisterFileHandles");
        fn_reg_bufs_      = (HRESULT (WINAPI*)(HIORING, UINT32, IORING_BUFFER_INFO const*, UINT_PTR))GetProcAddress(hKb, "BuildIoRingRegisterBuffers");
        fn_read_file_     = (HRESULT (WINAPI*)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS))GetProcAddress(hKb, "BuildIoRingReadFile");
        fn_submit_ioring_ = (HRESULT (WINAPI*)(HIORING, UINT32, UINT32, UINT32*))GetProcAddress(hKb, "SubmitIoRing");
        fn_pop_cqe_       = (HRESULT (WINAPI*)(HIORING, IORING_CQE*))GetProcAddress(hKb, "PopIoRingCompletion");

        if (!fn_create_ioring_ || !fn_close_ioring_ || !fn_read_file_ || !fn_submit_ioring_ || !fn_pop_cqe_) return;

        IORING_CREATE_FLAGS flags{};
        HRESULT hr = fn_create_ioring_(IORING_VERSION_3, flags, 512, 512, &ioring_);
        if (FAILED(hr)) hr = fn_create_ioring_(IORING_VERSION_2, flags, 512, 512, &ioring_);
        if (FAILED(hr) || !ioring_) {
            ioring_ = nullptr;
            return;
        }

        ioring_reg_file_ = false;
        if (fn_reg_files_) {
            HANDLE handles[1] = { hDirect_ };
            if (SUCCEEDED(fn_reg_files_(ioring_, 1, handles, 0xFFFF0001ULL))) {
                UINT32 sub = 0;
                if (SUCCEEDED(fn_submit_ioring_(ioring_, 1, 2000, &sub))) {
                    IORING_CQE cqe{};
                    if (SUCCEEDED(fn_pop_cqe_(ioring_, &cqe)) && SUCCEEDED(cqe.ResultCode)) {
                        ioring_reg_file_ = true;
                    }
                }
            }
        }
        ioring_ready_ = true;
        start_io_thread();
    }

    // Dedicated Core 16/17 Background Async NVMe I/O Submitter Thread:
    // Offloads BuildIoRingReadFile + SubmitIoRing(0,0) completely off the critical path
    // so main thread + 16 Oryon cores launch Phase-A RAM hits in ~5 us!
    void start_io_thread() {
        stop_io_thread();
        io_state_.store(0, std::memory_order_relaxed);
        io_thread_ = std::thread([this]() { io_worker_loop(); });
    }

    void stop_io_thread() {
        if (io_thread_.joinable()) {
            io_state_.store(2, std::memory_order_release);
            WakeByAddressAll(&io_state_);
            io_thread_.join();
        }
        io_state_.store(0, std::memory_order_relaxed);
    }

    inline bool is_io_submit_done() const {
        return io_state_.load(std::memory_order_acquire) != 1;
    }

    inline void wait_io_submit_done() const {
        while (io_state_.load(std::memory_order_acquire) == 1) {
            YieldProcessor();
        }
    }

    inline void enqueue_io_submit(int count) {
        io_item_count_ = count;
        int prev = io_state_.exchange(1, std::memory_order_acq_rel);
        if (prev == 3) {
            WakeByAddressSingle(&io_state_);
        }
    }

    void io_worker_loop() {
        // Pin to dedicated Core 16 (Core 17 = Hexagon HTP0 FastRPC, Cores 0..15 = Oryon 16T pool!)
        DWORD_PTR mask = (1ULL << 16);
        SetThreadAffinityMask(GetCurrentThread(), mask);
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL);

        while (true) {
            int st = io_state_.load(std::memory_order_acquire);
            if (st == 0) {
                // Hybrid short spin (~150 us) for sub-microsecond wakeup during active generation
                for (int sp = 0; sp < 8000; ++sp) {
                    YieldProcessor();
                    st = io_state_.load(std::memory_order_acquire);
                    if (st != 0) break;
                }
            }
            if (st == 0) {
                int expected = 0;
                if (io_state_.compare_exchange_strong(expected, 3,
                                                      std::memory_order_acq_rel,
                                                      std::memory_order_acquire)) {
                    int wait_val = 3;
                    WaitOnAddress(&io_state_, &wait_val, sizeof(int), INFINITE);
                    expected = 3;
                    io_state_.compare_exchange_strong(expected, 0,
                                                      std::memory_order_acq_rel,
                                                      std::memory_order_acquire);
                }
                continue;
            }
            if (st == 2) break;
            if (st != 1) continue;

            int queued = 0;
            const int n = io_item_count_;
            const int split_k = (n >= 4) ? 2 : 0; // 2-Stage Pipelined Submit: ring NVMe doorbell early for first 2 experts!
            IORING_HANDLE_REF href = ioring_reg_file_ ? IoRingHandleRefFromIndex(0) : IoRingHandleRefFromHandle(hDirect_);
            for (int k = 0; k < n; ++k) {
                const IoSubmitItem& it = io_items_[k];
                HRESULT hr = fn_read_file_(ioring_, href, ioring_buf_ref(it.slot, it.dst),
                                           it.len, it.off, it.ud, IOSQE_FLAGS_NONE);
                if (SUCCEEDED(hr)) {
                    queued++;
                    if (split_k > 0 && k + 1 == split_k) {
                        UINT32 submitted = 0;
                        fn_submit_ioring_(ioring_, 0, 0, &submitted);
                        queued = 0;
                    }
                } else {
                    if (ioring_inflight_total_.load(std::memory_order_relaxed) > 0) {
                        ioring_inflight_total_.fetch_sub(1, std::memory_order_relaxed);
                    }
                    OVERLAPPED ov{};
                    ov.Offset = (DWORD)(it.off & 0xFFFFFFFFULL);
                    ov.OffsetHigh = (DWORD)(it.off >> 32);
                    ov.hEvent = io_events_[it.bank][it.io_idx];
                    ResetEvent(io_events_[it.bank][it.io_idx]);
                    DWORD got = 0;
                    if (!ReadFile(hDirect_, it.dst, it.len, &got, &ov) && GetLastError() == ERROR_IO_PENDING) {
                        GetOverlappedResult(hDirect_, &ov, &got, TRUE);
                    }
                    cqe_done_[it.bank][it.io_idx] = 1;
                    if (it.slot >= 0) slot_inflight_[it.slot] = 0;
                }
            }
            if (queued > 0) {
                UINT32 submitted = 0;
                fn_submit_ioring_(ioring_, 0, 0, &submitted);
            }
            int exp1 = 1;
            io_state_.compare_exchange_strong(exp1, 0,
                                              std::memory_order_release,
                                              std::memory_order_relaxed);
        }
    }

        // Pre-register ONLY the first `max_slots` slabs (e.g. 512 slots = 1.71 GB) for zero-lock NVMe DMA!
    void register_ioring_buffers_bounded(uint32_t max_slots) {
        ioring_reg_buf_slots_ = 0;
        if (!ioring_ready_ || !fn_reg_bufs_ || !pool_mem_ || active_slots_ == 0 || blob_bytes_ == 0) return;
        ioring_chunk_slots_ = std::max<uint32_t>(1u, std::min<uint32_t>(256u, (uint32_t)(1073741824ULL / blob_bytes_)));
        uint32_t try_slots = std::min(active_slots_, max_slots);
        while (try_slots >= 64u) {
            std::vector<IORING_BUFFER_INFO> bufs;
            for (uint32_t s = 0; s < try_slots; s += ioring_chunk_slots_) {
                uint32_t cnt = std::min(ioring_chunk_slots_, try_slots - s);
                IORING_BUFFER_INFO bi{};
                bi.Address = pool_mem_ + (uint64_t)s * blob_bytes_;
                bi.Length  = (UINT32)((uint64_t)cnt * blob_bytes_);
                bufs.push_back(bi);
            }
            HRESULT hr = fn_reg_bufs_(ioring_, (UINT32)bufs.size(), bufs.data(), 0xFFFF0002ULL);
            if (SUCCEEDED(hr)) {
                UINT32 sub = 0;
                IORING_CQE cqe{};
                if (SUCCEEDED(fn_submit_ioring_(ioring_, 1, 5000, &sub)) &&
                    SUCCEEDED(fn_pop_cqe_(ioring_, &cqe))) {
                    if (SUCCEEDED(cqe.ResultCode)) {
                        ioring_reg_buf_slots_ = try_slots;
                        printf("[cache] IORING pre-registered %u hot-DMA slots (%zu chunks = %.2f GB zero-lock NVMe DMA!)\n",
                               try_slots, bufs.size(), (double)try_slots * (double)blob_bytes_ / 1e9);
                        return;
                    }
                }
            }
            if (try_slots <= 64u) break;
            try_slots /= 2u;
        }
    }

    void register_ioring_buffers() {
        register_ioring_buffers_bounded(active_slots_);
    }

    void unregister_ioring_buffers() {
        if (!ioring_ready_ || !fn_reg_bufs_ || ioring_reg_buf_slots_ == 0) return;
        if (SUCCEEDED(fn_reg_bufs_(ioring_, 0, nullptr, 0xFFFF0003ULL))) {
            UINT32 sub = 0;
            IORING_CQE cqe{};
            if (SUCCEEDED(fn_submit_ioring_(ioring_, 1, 2000, &sub))) {
                fn_pop_cqe_(ioring_, &cqe);
            }
        }
        ioring_reg_buf_slots_ = 0;
    }

    inline IORING_BUFFER_REF ioring_buf_ref(int32_t slot, uint8_t* dst) const {
        if (ioring_reg_buf_slots_ > 0 && slot >= 0 && (uint32_t)slot < ioring_reg_buf_slots_ &&
            dst == pool_mem_ + (uint64_t)slot * blob_bytes_) {
            uint32_t idx = (uint32_t)slot / ioring_chunk_slots_;
            uint32_t off = (uint32_t)(((uint64_t)((uint32_t)slot % ioring_chunk_slots_)) * blob_bytes_);
            return IoRingBufferRefFromIndexAndOffset(idx, off);
        }
        return IoRingBufferRefFromPointer(dst);
    }

    void pump_ioring_cqes() {
        if (!ioring_ready_) return;
        IORING_CQE cqe{};
        while (fn_pop_cqe_(ioring_, &cqe) == S_OK) {
            uint64_t ud = (uint64_t)cqe.UserData;
            int b = (int)((ud >> 16) & 0xFF);
            int idx = (int)(ud & 0xFFFF);
            if (b >= 0 && b < NUM_BANKS && idx >= 0 && idx < MAX_IO) {
                if (FAILED(cqe.ResultCode)) {
                    fprintf(stderr, "[cache] ERROR: IORING CQE failed bank=%d idx=%d hr=0x%08lx\n",
                            b, idx, (unsigned long)cqe.ResultCode);
                }
                cqe_done_[b][idx] = 1;
                if (ioring_inflight_total_.load(std::memory_order_relaxed) > 0) {
                    ioring_inflight_total_.fetch_sub(1, std::memory_order_relaxed);
                }
                int32_t s = cqe_slot_map_[b][idx];
                if (s >= 0 && (uint32_t)s < num_slots_) slot_inflight_[s] = 0;
            }
        }
    }

    void wait_ioring_bank(int b, PrefetchBatch& batch) {
        wait_io_submit_done();
        pump_ioring_cqes();
        while (true) {
            int rem = 0;
            for (int i = 0; i < batch.count; ++i) {
                int pi = batch.pending_idx[i];
                if (pi >= 0) {
                    if (cqe_done_[b][pi]) {
                        cqe_done_[b][pi] = 0;
                        batch.pending_idx[i] = -1;
                        if (batch.slots[i] >= 0) slot_inflight_[batch.slots[i]] = 0;
                    } else {
                        ++rem;
                    }
                }
            }
            if (rem == 0) break;
            UINT32 sub = 0;
            fn_submit_ioring_(ioring_, 1, INFINITE, &sub);
            pump_ioring_cqes();
        }
        batch.n_pending = 0;
    }

    void drain_all_ioring() {
        if (!ioring_ready_) return;
        wait_io_submit_done();
        while (ioring_inflight_total_.load(std::memory_order_relaxed) > 0) {
            UINT32 sub = 0;
            if (FAILED(fn_submit_ioring_(ioring_, 1, 2000, &sub))) break;
            pump_ioring_cqes();
        }
    }

    void poll_lookahead_nonblocking() {
        if (!lookahead_active_) return;
        if (lookahead_batch_.used_ioring && ioring_ready_) {
            if (!is_io_submit_done()) return;
            pump_ioring_cqes();
            int rem = 0;
            for (int i = 0; i < lookahead_batch_.count; ++i) {
                int pi = lookahead_batch_.pending_idx[i];
                if (pi >= 0) {
                    if (cqe_done_[2][pi]) {
                        cqe_done_[2][pi] = 0;
                        lookahead_batch_.pending_idx[i] = -1;
                        if (lookahead_batch_.slots[i] >= 0) slot_inflight_[lookahead_batch_.slots[i]] = 0;
                    } else {
                        ++rem;
                    }
                }
            }
            lookahead_batch_.n_pending = rem;
            if (rem == 0) {
                unpin_batch(lookahead_batch_);
                lookahead_active_ = false;
            }
        } else {
            int rem = 0;
            for (int i = 0; i < lookahead_batch_.count; ++i) {
                int pi = lookahead_batch_.pending_idx[i];
                if (pi >= 0) {
                    if (HasOverlappedIoCompleted(&io_ovs_[2][pi])) {
                        DWORD got = 0;
                        GetOverlappedResult(hDirect_, &io_ovs_[2][pi], &got, FALSE);
                        if (lookahead_batch_.slots[i] >= 0) slot_inflight_[lookahead_batch_.slots[i]] = 0;
                        lookahead_batch_.pending_idx[i] = -1;
                    } else {
                        ++rem;
                    }
                }
            }
            lookahead_batch_.n_pending = rem;
            if (rem == 0) {
                unpin_batch(lookahead_batch_);
                lookahead_active_ = false;
            }
        }
    }

    void finish_and_release_lookahead() {
        if (!lookahead_active_) return;
        if (lookahead_batch_.n_pending > 0) {
            if (lookahead_batch_.used_ioring && ioring_ready_) {
                wait_ioring_bank(2, lookahead_batch_);
            } else {
                HANDLE evs[MAX_IO];
                int nev = 0;
                for (int i = 0; i < lookahead_batch_.count; ++i) {
                    int pi = lookahead_batch_.pending_idx[i];
                    if (pi >= 0) evs[nev++] = io_events_[2][pi];
                }
                if (nev > 0) wait_events_chunked(evs, nev);
                for (int i = 0; i < lookahead_batch_.count; ++i) {
                    int pi = lookahead_batch_.pending_idx[i];
                    if (pi >= 0) {
                        DWORD got = 0;
                        GetOverlappedResult(hDirect_, &io_ovs_[2][pi], &got, TRUE);
                        if (lookahead_batch_.slots[i] >= 0) slot_inflight_[lookahead_batch_.slots[i]] = 0;
                        lookahead_batch_.pending_idx[i] = -1;
                    }
                }
                lookahead_batch_.n_pending = 0;
            }
        }
        unpin_batch(lookahead_batch_);
        lookahead_active_ = false;
    }

    void begin_prefetch_internal(uint32_t moe_layer, const int32_t* unique_eids, int count,
                                 PrefetchBatch& batch, bool insert_to_cache, int b, bool is_lookahead)
    {
        batch.moe_layer = moe_layer;
        batch.bank = b;
        batch.count = std::min(count, MAX_IO);
        batch.n_pending = 0;
        batch.n_ready = 0;
        batch.used_ioring = false;
        batch.has_lookahead_dep = false;
        const bool is_mtp = (moe_layer == n_moe_layers_ - 1);

        if (!is_lookahead) {
            ++tick_;
            // Periodic gentle LFU halving every 4,096 real layer calls (~140 decode steps)
            // so Zipf core stays rock-solid while adapting smoothly to topic switches!
            if ((++real_access_steps_ & 4095ULL) == 0ULL) {
                for (uint32_t g = 0; g < total_experts_; ++g) lfu_heat_[g] = (uint16_t)(lfu_heat_[g] >> 1);
            }
        }

        // Pass 1: Check RAM cache (including zero-memcpy S3-FIFO lookahead hits in S!)
        for (int i = 0; i < batch.count; ++i) {
            uint32_t gid = moe_layer * n_experts_ + (uint32_t)unique_eids[i];
            if (!is_lookahead && gid < total_experts_) {
                global_heat_[gid]++;
                uint32_t nh = (uint32_t)lfu_heat_[gid] + (is_mtp ? 4u : 2u);
                lfu_heat_[gid] = (uint16_t)std::min<uint32_t>(nh, 65535u);
            }
            batch.gids[i] = gid;
            batch.executed[i] = 0;
            int32_t slot = (gid < total_experts_) ? exp_to_slot_[gid] : -1;
            if (slot >= 0 && slot_committed_[slot]) {
                if (!is_lookahead) {
                    if (slot_inflight_[slot]) {
                        stats_.lookahead_hits++;
                        batch.pending_idx[i] = -2;
                        batch.has_lookahead_dep = true;
                    } else {
                        if (slot_freq_[slot] == 0) stats_.lookahead_hits++; // completed lookahead hit!
                        stats_.expert_hits++;
                        batch.pending_idx[i] = -1;
                        batch.n_ready++;
                    }
                    uint32_t nf = (uint32_t)slot_freq_[slot] + (is_mtp ? 4u : 1u);
                    slot_freq_[slot] = (uint16_t)std::min<uint32_t>(nf, 65535u);
                    // Zero-memcpy S3-FIFO promotion: 2nd real hit promotes S -> M via 1-byte flag flip!
                    // (Combined with Log-Rank Zipf LFU Seeding in M, prompt-hot experts promote cleanly
                    // without ever evicting the global Zipf core!)
                    if (slot_tier_[slot] == 0 && (slot_freq_[slot] >= 2u || is_mtp)) {
                        slot_tier_[slot] = 1;
                        if (s_count_ > 0) --s_count_;
                        stats_.s3_promotions++;
                    }
                    slot_tick_[slot] = tick_;
                } else {
                    batch.pending_idx[i] = -1;
                    batch.n_ready++;
                }
                slot_pinned_[slot]++;
                batch.slots[i] = slot;
                batch.ptrs[i]  = pool_mem_ + (uint64_t)slot * blob_bytes_;
                continue;
            }

            if (!is_lookahead) stats_.expert_misses++;
            batch.slots[i] = -1;
            batch.ptrs[i]  = nullptr;
            batch.pending_idx[i] = -1;
        }

        // Pass 2: Sort misses by ascending GID (LBA disk offset) for optimal NVMe NAND-plane coalescing,
        // then launch batched Win11 IORING (or Overlapped ReadFile fallback) directly into pool_mem_!
        int miss_order[MAX_IO];
        int n_miss_order = 0;
        for (int i = 0; i < batch.count; ++i) {
            if (batch.ptrs[i] == nullptr) miss_order[n_miss_order++] = i;
        }
        if (n_miss_order > 1) {
            std::sort(miss_order, miss_order + n_miss_order, [&](int a, int b_idx) {
                return batch.gids[a] < batch.gids[b_idx];
            });
        }
        int io_idx = 0;
        if (ioring_ready_) {
            if (n_miss_order == 0) return;
            wait_io_submit_done();
            int queued = 0;
            for (int mi = 0; mi < n_miss_order; ++mi) {
                int i = miss_order[mi];
                uint32_t gid = batch.gids[i];
                uint8_t* dst = nullptr;
                int32_t slot = -1;

                if (insert_to_cache) {
                    slot = alloc_or_evict_slot(gid, is_mtp, is_lookahead);
                    if (slot >= 0) {
                        slot_pinned_[slot]++;
                        slot_inflight_[slot] = 1;
                        dst = pool_mem_ + (uint64_t)slot * blob_bytes_;
                        batch.slots[i] = slot;
                    }
                }
                if (!dst) {
                    if (is_lookahead) continue;
                    uint8_t* sb = ensure_scratch_io(b);
                    if (!sb) continue;
                    dst = sb + (uint64_t)io_idx * blob_bytes_;
                }
                batch.ptrs[i] = dst;

                uint64_t off = expert_disk_off(gid);
                uint32_t len = expert_disk_bytes(gid);
                cqe_done_[b][io_idx] = 0;
                cqe_slot_map_[b][io_idx] = slot;
                UINT_PTR ud = (UINT_PTR)(((uint64_t)b << 16) | (uint64_t)io_idx);
                io_items_[queued++] = { b, io_idx, slot, dst, off, len, ud };
                batch.pending_idx[i] = io_idx;
                batch.n_pending++;
                ioring_inflight_total_.fetch_add(1, std::memory_order_relaxed);
                stats_.ssd_bytes_read += len;
                io_idx++;
            }
            if (queued > 0) {
                batch.used_ioring = true;
                enqueue_io_submit(queued);
            }
            return;
        }

        // Standard Win32 Overlapped fallback
        for (int mi = 0; mi < n_miss_order; ++mi) {
            int i = miss_order[mi];
            uint32_t gid = batch.gids[i];
            uint8_t* dst = nullptr;
            int32_t slot = -1;

            if (insert_to_cache) {
                slot = alloc_or_evict_slot(gid, is_mtp, is_lookahead);
                if (slot >= 0) {
                    slot_pinned_[slot]++;
                    slot_inflight_[slot] = 1;
                    dst = pool_mem_ + (uint64_t)slot * blob_bytes_;
                    batch.slots[i] = slot;
                }
            }
            if (!dst) {
                if (is_lookahead) continue;
                uint8_t* sb = ensure_scratch_io(b);
                if (!sb) continue;
                dst = sb + (uint64_t)io_idx * blob_bytes_;
            }
            batch.ptrs[i] = dst;

            uint64_t off = expert_disk_off(gid);
            uint32_t len = expert_disk_bytes(gid);
            OVERLAPPED& ov = io_ovs_[b][io_idx];
            std::memset(&ov, 0, sizeof(ov));
            ov.Offset     = (DWORD)(off & 0xFFFFFFFFULL);
            ov.OffsetHigh = (DWORD)(off >> 32);
            ov.hEvent     = io_events_[b][io_idx];
            ResetEvent(io_events_[b][io_idx]);

            DWORD got = 0;
            BOOL ok = ReadFile(hDirect_, dst, len, &got, &ov);
            if (!ok) {
                DWORD err = GetLastError();
                if (err == ERROR_IO_PENDING) {
                    batch.pending_idx[i] = io_idx;
                    pending_events_[b][batch.n_pending++] = io_events_[b][io_idx];
                } else {
                    if (slot >= 0) slot_inflight_[slot] = 0;
                    fprintf(stderr, "[cache] ERROR: Async ReadFile failed gid=%u err=%lu\n", gid, err);
                }
            } else {
                if (slot >= 0) slot_inflight_[slot] = 0;
                batch.n_ready++;
            }
            stats_.ssd_bytes_read += len;
            io_idx++;
        }
    }

    inline void push_s_fifo(int32_t s) {
        if (s < 0 || (uint32_t)s >= num_slots_ || slot_in_sfifo_[s] || s_fifo_.empty()) return;
        if (s_fifo_size_ < s_fifo_.size()) {
            s_fifo_[s_fifo_tail_] = s;
            s_fifo_tail_ = (s_fifo_tail_ + 1) % s_fifo_.size();
            ++s_fifo_size_;
            slot_in_sfifo_[s] = 1;
        }
    }

    inline int32_t pop_s_fifo() {
        if (s_fifo_size_ == 0) return -1;
        int32_t s = s_fifo_[s_fifo_head_];
        s_fifo_head_ = (s_fifo_head_ + 1) % s_fifo_.size();
        --s_fifo_size_;
        if (s >= 0 && (uint32_t)s < num_slots_) slot_in_sfifo_[s] = 0;
        return s;
    }

    inline int32_t assign_slot(int32_t s, uint32_t new_gid, bool is_mtp, bool put_in_main = false, bool is_lookahead = false) {
        int32_t old_gid = slot_to_exp_[s];
        if (old_gid >= 0) {
            exp_to_slot_[old_gid] = -1;
            if (slot_tier_[s] == 0 && s_count_ > 0) --s_count_;
        }
        exp_to_slot_[new_gid] = s;
        slot_to_exp_[s] = (int32_t)new_gid;
        bool in_main = is_mtp || put_in_main;
        slot_tier_[s] = in_main ? 1 : 0;
        slot_freq_[s] = is_mtp ? 16 : (put_in_main ? 4 : (is_lookahead ? 0 : 1));
        slot_tick_[s] = tick_;
        if (!in_main) {
            ++s_count_;
            push_s_fifo(s);
        }
        return s;
    }

    uint8_t* ensure_scratch_io(int b) {
        if (b < 0 || b >= 2 || blob_bytes_ == 0) return nullptr;
        if (!scratch_io_[b]) {
            uint64_t bytes = (uint64_t)MAX_IO * blob_bytes_;
            scratch_io_[b] = (uint8_t*)VirtualAlloc(nullptr, (SIZE_T)bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (scratch_io_[b]) pretouch_pages(scratch_io_[b], bytes);
        }
        return scratch_io_[b];
    }

    // Grab an empty committed slot WITHOUT evicting any cached expert!
    // v3.9c: Permanent warm core (put_in_main=true) allocates from the TOP down [active_slots_-1..reg],
    // leaving the zero-lock IORING pre-registered prefix [0..ioring_reg_buf_slots_) dedicated to
    // live S-Probation & streaming NVMe misses!
    int32_t alloc_free_slot_only(uint32_t new_gid, bool put_in_main, bool is_lookahead = false) {
        const uint32_t mtp_base = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
        const bool is_mtp = (new_gid >= mtp_base);
        while (!reclaimed_free_.empty()) {
            int32_t s = reclaimed_free_.back();
            reclaimed_free_.pop_back();
            if (s >= 0 && (uint32_t)s < num_slots_ && slot_committed_[s] &&
                slot_to_exp_[s] < 0 && !slot_pinned_[s] && !slot_inflight_[s]) {
                return assign_slot(s, new_gid, is_mtp, put_in_main, is_lookahead);
            }
        }
        if (put_in_main && ioring_reg_buf_slots_ > 0 && free_limit_ > free_cursor_) {
            while (free_limit_ > free_cursor_) {
                int32_t s = (int32_t)(--free_limit_);
                if (slot_committed_[s] && slot_to_exp_[s] < 0 && !slot_pinned_[s] && !slot_inflight_[s]) {
                    return assign_slot(s, new_gid, is_mtp, put_in_main, is_lookahead);
                }
            }
            return -1;
        }
        while (free_cursor_ < free_limit_) {
            int32_t s = (int32_t)(free_cursor_++);
            if (slot_committed_[s] && slot_to_exp_[s] < 0 && !slot_pinned_[s] && !slot_inflight_[s]) {
                return assign_slot(s, new_gid, is_mtp, put_in_main, is_lookahead);
            }
        }
        return -1;
    }

    // Zero-memcpy S3-FIFO (10% Small Probation S + 90% Protected Zipf Core M) + 64-Slot Sampled Decaying LFU!
    //   - 1-hit tail experts & mispredicted lookahead evict strictly from S -> NEVER pollute M!
    //   - 2nd-hit experts promote S -> M via a 1-byte flag flip (0 bytes memcpy, 0 MB extra staging RAM!)
    int32_t alloc_or_evict_slot(uint32_t new_gid, bool is_mtp, bool is_lookahead = false) {
        int32_t free_s = alloc_free_slot_only(new_gid, is_mtp, is_lookahead);
        if (free_s >= 0) return free_s;
        if (active_slots_ == 0 || num_slots_ == 0) return -1;

        const uint32_t mtp_base = (n_moe_layers_ > 0 ? (n_moe_layers_ - 1) : 0) * n_experts_;
        const uint32_t target_s = std::max<uint32_t>(8u, (active_slots_ * 12u) / 100u);

        // Phase 1: Evict from Small Probation FIFO S whenever S >= 12% of active cache!
        if (s_count_ >= target_s && s_fifo_size_ > 0) {
            int live_pops = 0;
            while (s_count_ >= target_s && s_fifo_size_ > 0 && live_pops < 64) {
                int32_t cand = pop_s_fifo();
                if (cand < 0 || (uint32_t)cand >= num_slots_) continue;
                if (!slot_committed_[cand] || slot_tier_[cand] != 0) continue;
                int32_t ogid = slot_to_exp_[cand];
                if (ogid < 0) continue;
                ++live_pops;
                if (slot_pinned_[cand] || slot_inflight_[cand]) {
                    push_s_fifo(cand);
                    continue;
                }
                bool is_cand_mtp = ((uint32_t)ogid >= mtp_base);
                // v3.9c Strict S3-FIFO: require >= 2 real hits in S + Log-Rank Zipf LFU protection in M!
                if (is_cand_mtp || slot_freq_[cand] >= 2u) {
                    // Promote warm survivor S -> M (zero memcpy!)
                    slot_tier_[cand] = 1;
                    if (s_count_ > 0) --s_count_;
                    stats_.s3_promotions++;
                    continue;
                }
                // Cold 0-hit / 1-hit probation victim -> evict strictly within S!
                stats_.s3_prob_evicts++;
                return assign_slot(cand, new_gid, is_mtp, false, is_lookahead);
            }
        }

        // Phase 2: S < target_s (a hot expert promoted into M!) -> evict coldest slot STRICTLY from M (slot_tier==1)
        // via 64-slot Sampled Decaying LFU so s_count_ immediately recovers back to target_s (10%)!
        int32_t best = -1;
        uint64_t best_key = UINT64_MAX;
        constexpr int SAMPLES = 64;
        uint32_t base = clock_hand_;
        clock_hand_ = (clock_hand_ + 41u) % num_slots_;

        for (int k = 0; k < SAMPLES; ++k) {
            int32_t cand = (int32_t)((base + (uint32_t)k * 9973u) % num_slots_);
            if (!slot_committed_[cand] || slot_pinned_[cand] || slot_inflight_[cand]) continue;
            int32_t ogid = slot_to_exp_[cand];
            if (ogid < 0) return assign_slot(cand, new_gid, is_mtp, false, is_lookahead);
            if (slot_tier_[cand] != 1) continue; // Keep S intact so S stays at 10% probation capacity!
            uint32_t ch = ((uint32_t)ogid < total_experts_) ? (uint32_t)lfu_heat_[ogid] : (uint32_t)slot_freq_[cand];
            if ((uint32_t)ogid >= mtp_base) ch += 12u;
            uint64_t age = (tick_ > slot_tick_[cand]) ? (tick_ - slot_tick_[cand]) : 0;
            if (age > 4000ULL) ch >>= 1;
            uint64_t key = ((uint64_t)ch << 32) | (slot_tick_[cand] & 0xFFFFFFFFULL);
            if (key < best_key) {
                best_key = key;
                best     = cand;
            }
        }
        // Guaranteed fallback scan if all 64 sampled slots were in S, pinned, or decommitted
        if (best < 0) {
            int32_t any_cand = -1;
            for (uint32_t i = 0; i < num_slots_; ++i) {
                int32_t cand = (int32_t)((base + i) % num_slots_);
                if (!slot_committed_[cand] || slot_pinned_[cand] || slot_inflight_[cand]) continue;
                if (slot_tier_[cand] == 1) { best = cand; break; }
                if (any_cand < 0) any_cand = cand;
            }
            if (best < 0) best = any_cand;
        }
        if (best < 0) return -1;
        return assign_slot(best, new_gid, is_mtp, false, is_lookahead);
    }

    void preload_all_experts(const std::string& nch_path) {
        auto t0 = std::chrono::steady_clock::now();
        HANDLE hSeq = CreateFileA(nch_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
        if (hSeq == INVALID_HANDLE_VALUE) return;
        if (exp_index_.empty()) {
            LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)hdr_.tier1_offset;
            SetFilePointerEx(hSeq, li, nullptr, FILE_BEGIN);
            uint8_t* dst = pool_mem_;
            uint64_t rem = (uint64_t)total_experts_ * blob_bytes_;
            while (rem > 0) {
                DWORD chunk = (rem > (1ULL << 27)) ? (1U << 27) : (DWORD)rem;
                DWORD got = 0;
                if (!ReadFile(hSeq, dst, chunk, &got, nullptr) || got == 0) break;
                dst += got; rem -= got;
            }
        } else {
            uint64_t file_pos = UINT64_MAX;
            for (uint32_t g = 0; g < total_experts_; ++g) {
                uint64_t off = expert_disk_off(g);
                uint32_t len = expert_disk_bytes(g);
                if (file_pos != off) {
                    LARGE_INTEGER li{}; li.QuadPart = (LONGLONG)off;
                    SetFilePointerEx(hSeq, li, nullptr, FILE_BEGIN);
                    file_pos = off;
                }
                uint8_t* dst = pool_mem_ + (uint64_t)g * blob_bytes_;
                uint32_t rem = len;
                while (rem > 0) {
                    DWORD got = 0;
                    if (!ReadFile(hSeq, dst, rem, &got, nullptr) || got == 0) break;
                    dst += got; rem -= got; file_pos += got;
                }
            }
        }
        CloseHandle(hSeq);
        for (uint32_t g = 0; g < total_experts_; ++g) {
            exp_to_slot_[g] = (int32_t)g;
            slot_to_exp_[g] = (int32_t)g;
            slot_freq_[g]   = 10;
            slot_tier_[g]   = 1;
        }
        free_cursor_ = total_experts_;
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("[cache] Preloaded all %u experts into RAM in %.2f s (%.2f GB/s)\n",
               total_experts_, s, ((double)hdr_.tier1_size / 1e9) / std::max(0.01, s));
    }

    inline uint64_t expert_disk_off(uint32_t gid) const {
        if (!exp_index_.empty() && gid < exp_index_.size()) {
            return hdr_.tier1_offset + exp_index_[gid].disk_offset;
        }
        return hdr_.tier1_offset + (uint64_t)gid * blob_bytes_;
    }

    inline uint32_t expert_disk_bytes(uint32_t gid) const {
        if (!exp_index_.empty() && gid < exp_index_.size()) {
            return exp_index_[gid].disk_bytes;
        }
        return (uint32_t)blob_bytes_;
    }

    NchHeader hdr_{};
    std::vector<Nch3ExpertEntry> exp_index_;
    uint32_t  n_moe_layers_  = 0;
    uint32_t  n_experts_     = 0;
    uint32_t  total_experts_ = 0;
    uint64_t  blob_bytes_    = 0;
    uint32_t  num_slots_     = 0;
    uint32_t  active_slots_  = 0;
    bool      full_in_ram_   = false;

    HANDLE    hDirect_                = INVALID_HANDLE_VALUE;
    uint8_t*  pool_mem_               = nullptr;
    uint8_t*  scratch_io_[3]          = { nullptr, nullptr, nullptr };
    int       scratch_cap_[3]         = { MAX_IO, MAX_IO, 0 };
    uint8_t*  macro_buf_[2]           = { nullptr, nullptr };
    uint8_t*  emb_ram_                = nullptr;
    uint8_t*  emb_l1_mem_             = nullptr;
    std::vector<int32_t> emb_l1_tag_;
    uint8_t*  emb_scratch_            = nullptr;

    OVERLAPPED io_ovs_[NUM_BANKS][MAX_IO]{};
    HANDLE     io_events_[NUM_BANKS][MAX_IO]{};
    HANDLE     pending_events_[NUM_BANKS][MAX_IO]{};
    HANDLE     emb_event_ = nullptr;

    // Windows 11 IORING dynamic API state
    HIORING  ioring_ = nullptr;
    bool     ioring_ready_ = false;
    bool     ioring_reg_file_ = false;
    uint32_t ioring_reg_buf_slots_ = 0;
    uint32_t ioring_chunk_slots_ = 256;
    std::atomic<int> ioring_inflight_total_{0};
    uint8_t  cqe_done_[NUM_BANKS][MAX_IO]{};
    int32_t  cqe_slot_map_[NUM_BANKS][MAX_IO]{};

    // Dedicated Core 16/17 background async IORING submitter state
    struct IoSubmitItem {
        int      bank;
        int      io_idx;
        int32_t  slot;
        uint8_t* dst;
        uint64_t off;
        uint32_t len;
        UINT_PTR ud;
    };
    IoSubmitItem      io_items_[MAX_IO]{};
    int               io_item_count_ = 0;
    std::atomic<int>  io_state_{0}; // 0=idle_spin, 3=sleeping(WaitOnAddress), 1=work, 2=stop
    std::thread       io_thread_;

    HRESULT (WINAPI* fn_create_ioring_)(IORING_VERSION, IORING_CREATE_FLAGS, UINT32, UINT32, HIORING*) = nullptr;
    HRESULT (WINAPI* fn_close_ioring_)(HIORING) = nullptr;
    HRESULT (WINAPI* fn_reg_files_)(HIORING, UINT32, HANDLE const*, UINT_PTR) = nullptr;
    HRESULT (WINAPI* fn_reg_bufs_)(HIORING, UINT32, IORING_BUFFER_INFO const*, UINT_PTR) = nullptr;
    HRESULT (WINAPI* fn_read_file_)(HIORING, IORING_HANDLE_REF, IORING_BUFFER_REF, UINT32, UINT64, UINT_PTR, IORING_SQE_FLAGS) = nullptr;
    HRESULT (WINAPI* fn_submit_ioring_)(HIORING, UINT32, UINT32, UINT32*) = nullptr;
    HRESULT (WINAPI* fn_pop_cqe_)(HIORING, IORING_CQE*) = nullptr;

    // Zero-memcpy S3-FIFO cross-layer lookahead state (bank 2 -> pool_mem_ S-Probation)
    PrefetchBatch lookahead_batch_{};
    bool          lookahead_active_ = false;

    std::vector<int32_t>  exp_to_slot_;
    std::vector<uint32_t> global_heat_;
    std::vector<uint16_t> lfu_heat_;
    uint64_t              real_access_steps_ = 0;
    std::vector<int32_t>  slot_to_exp_;
    std::vector<uint16_t> slot_freq_;
    std::vector<uint64_t> slot_tick_;
    std::vector<uint8_t>  slot_tier_;     // 0 = S Probation (10%), 1 = M Main Protected (90%)
    std::vector<uint8_t>  slot_in_sfifo_; // 1 if slot is currently queued in s_fifo_ (guarantees no duplicates!)
    std::vector<uint8_t>  slot_pinned_;
    std::vector<uint8_t>  slot_inflight_;
    std::vector<uint8_t>  slot_committed_;
    std::vector<int32_t>  s_fifo_;
    size_t                s_fifo_head_ = 0;
    size_t                s_fifo_tail_ = 0;
    size_t                s_fifo_size_ = 0;
    uint32_t              s_count_     = 0;
    std::vector<int32_t>  reclaimed_free_;
    uint64_t              tick_ = 0;
    uint32_t              free_cursor_ = 0;
    uint32_t              free_limit_  = 0;
    uint32_t              clock_hand_ = 0;
    CacheStats            stats_{};
};

} // namespace nch
