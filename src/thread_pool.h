#pragma once
#define NOMINMAX
#include <windows.h>
#include <atomic>
#include <cstdint>
#include <thread>
#include <vector>
#include <algorithm>

// ============================================================================
// Ultra-low-latency Lock-Free Spin-Barrier Thread Pool for ARM64 Oryon
//
// - Properly seq_cst fenced against ARM64 Store-Load reordering (zero lost wakeups)
// - Dynamic work-stealing parallel_for so heterogeneous Prime (4.45 GHz) and
//   Performance (3.6 GHz) cores on Snapdragon X2 Elite stay 100% load-balanced
// ============================================================================

namespace nch {

class ThreadPool {
public:
    using TaskFn = void(*)(void* ctx, int tid, int nthreads);

    explicit ThreadPool(int num_threads = 16) {
        if (num_threads < 1) num_threads = 1;
        n_threads_ = num_threads;
        workers_.reserve(num_threads - 1);
        for (int t = 1; t < num_threads; ++t) {
            workers_.emplace_back([this, t]() { worker_loop(t); });
        }
    }

    ~ThreadPool() {
        stop_.store(true, std::memory_order_seq_cst);
        gen_.fetch_add(1, std::memory_order_seq_cst);
        WakeByAddressAll(&gen_);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    int num_threads() const { return n_threads_; }

    void run(TaskFn fn, void* ctx, int active_threads = 0) {
        int nt = (active_threads > 0 && active_threads < n_threads_) ? active_threads : n_threads_;
        if (nt <= 1) {
            fn(ctx, 0, 1);
            return;
        }
        task_fn_ = fn;
        task_ctx_ = ctx;
        active_nt_.store(nt, std::memory_order_relaxed);
        done_count_.store(0, std::memory_order_relaxed);

        uint32_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
        gen_.store(next_gen, std::memory_order_seq_cst);
        if (sleeping_.load(std::memory_order_seq_cst) > 0) {
            WakeByAddressAll(&gen_);
        }

        fn(ctx, 0, nt);

        const int target = n_threads_ - 1;
        while (done_count_.load(std::memory_order_acquire) < target) {
            __yield();
        }
    }

    template <typename F>
    void parallel_for(int total, const F& body, int min_grain = 1) {
        if (total <= 0) return;
        int nt = std::min(n_threads_, (total + min_grain - 1) / min_grain);
        if (nt <= 1) {
            body(0, total, 0);
            return;
        }
        int tile = std::max(min_grain, (total + nt * 4 - 1) / (nt * 4));
        if (min_grain >= 4) tile = (tile + 3) & ~3;

        struct Ctx {
            int total;
            int tile;
            std::atomic<int> cursor;
            const F* fn;
        } ctx{total, tile, {0}, &body};

        run([](void* raw, int tid, int) {
            auto* c = (Ctx*)raw;
            while (true) {
                int start = c->cursor.fetch_add(c->tile, std::memory_order_relaxed);
                if (start >= c->total) break;
                int end = start + c->tile;
                if (end > c->total) end = c->total;
                (*c->fn)(start, end, tid);
            }
        }, &ctx, nt);
    }

private:
    void worker_loop(int tid) {
        uint32_t my_gen = 0;
        while (true) {
            uint32_t cur = gen_.load(std::memory_order_acquire);
            if (cur == my_gen) {
                int spins = 0;
                while ((cur = gen_.load(std::memory_order_acquire)) == my_gen) {
                    if (++spins < 40000) {
                        __yield();
                    } else {
                        sleeping_.fetch_add(1, std::memory_order_seq_cst);
                        cur = gen_.load(std::memory_order_seq_cst);
                        if (cur == my_gen && !stop_.load(std::memory_order_seq_cst)) {
                            WaitOnAddress(&gen_, &my_gen, sizeof(my_gen), 2);
                        }
                        sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                        spins = 0;
                    }
                }
            }
            if (stop_.load(std::memory_order_acquire)) return;
            my_gen = cur;
            int nt = active_nt_.load(std::memory_order_relaxed);
            if (tid < nt) {
                task_fn_(task_ctx_, tid, nt);
            }
            done_count_.fetch_add(1, std::memory_order_release);
        }
    }

    int n_threads_ = 1;
    std::vector<std::thread> workers_;
    alignas(64) std::atomic<uint32_t> gen_{0};
    alignas(64) std::atomic<int> done_count_{0};
    alignas(64) std::atomic<int> active_nt_{0};
    alignas(64) std::atomic<int> sleeping_{0};
    alignas(64) std::atomic<bool> stop_{false};
    TaskFn task_fn_ = nullptr;
    void*  task_ctx_ = nullptr;
};

} // namespace nch
