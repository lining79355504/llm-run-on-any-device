#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

// One policy per model. Device-local copies never add to the host's available RAM.
struct llama_memory_budget {
    static constexpr size_t mib = 1024*1024;
    static constexpr size_t growth_margin = 128*mib;

    bool enabled = false;
    uint32_t ram_reserve_mib = 0;
    uint32_t vram_reserve_mib = 0;
    uint32_t ram_limit_mib = 0;
    uint32_t pinned_mib = 0;
    uint32_t moe_guard_mib = 0;
    uint32_t fit_kv_mib = 0;
    uint32_t moe_pin_max_mib = 18432;
    bool gpu_pin_explicit = false;
    bool gpu_pin_retry = false;
    uint32_t qwen4_cuda_trunk = 0;
    size_t pending_compute = 0;

    static size_t bytes(uint64_t size_mib) {
        return size_mib > SIZE_MAX/mib ? SIZE_MAX : size_t(size_mib)*mib;
    }

    static size_t remaining(size_t free, size_t cost) {
        return free > cost ? free - cost : 0;
    }

    static size_t add(size_t a, size_t b) {
        return a + std::min(b, SIZE_MAX - a);
    }

    // At fit time, only K/V above the disk tier's working set can leave RAM.
    size_t spillable(size_t paged_bytes) const {
        return fit_kv_mib ? remaining(paged_bytes, bytes(fit_kv_mib)) : 0;
    }

    size_t host_margin(bool paged) const {
        const uint64_t base = enabled || paged ? std::max(4096u, ram_reserve_mib) : 4096;
        return bytes(paged ? base + moe_guard_mib + pinned_mib + 128 : base);
    }

    size_t device_margin(size_t fit_target) const {
        return enabled ? std::max(fit_target, bytes(vram_reserve_mib)) : fit_target;
    }

    static constexpr int64_t device_guard = 64*mib;

    static int64_t device_room(int64_t free, int64_t used, int64_t margin, int64_t shared, int64_t draft) {
        return free - used - margin - device_guard - shared - draft;
    }

    // Each successful probe saves the whole measured placement. Keep ngl=0 for CPU-only fallback.
    template<class Probe>
    static bool fit_cuda(int max_ngl, int trunk, Probe probe) {
        if (max_ngl <= 0) {
            return probe(0, 0);
        }
        int priority = 0;
        if (trunk > 0) {
            if (probe(max_ngl, trunk)) {
                return true;
            }
            if (max_ngl > 1 && probe(1, trunk)) {
                priority = trunk;
            } else {
                // First keep all shared experts and routers, then add attention from the last block.
                int low = 0, high = trunk - 1;
                while (low <= high) {
                    const int mid = low + (high - low)/2;
                    const int candidate = mid == 0 ? -1 : mid;
                    if (probe(1, candidate)) {
                        priority = candidate;
                        low = mid + 1;
                    } else {
                        high = mid - 1;
                    }
                }
            }
        }

        // Fill the remaining space with ordinary layers, including the output layer in ngl.
        int low = priority ? 2 : 1;
        int high = priority == trunk && trunk > 0 ? max_ngl - 1 : max_ngl;
        bool found = priority != 0;
        while (low <= high) {
            const int mid = low + (high - low)/2;
            if (probe(mid, priority)) {
                found = true;
                low = mid + 1;
            } else {
                high = mid - 1;
            }
        }
        return found || probe(0, 0);
    }

    struct host_plan {
        size_t spillable;
        size_t reserve;
        size_t required;
    };

    host_plan plan_host(size_t weights, size_t context, size_t compute, size_t can_spill, size_t pin_reserve, bool full_history) const {
        const size_t spill = full_history ? 0 : std::min(can_spill, context);
        const size_t reserve = !full_history && pin_reserve ? pin_reserve : host_margin(false);
        return { spill, reserve, add(add(weights, context - spill), add(compute, reserve)) };
    }

    // Keep paged KV and pending compute outside the host weight pin budget.
    size_t pin_room(size_t used, size_t available, size_t pending) const {
        return std::min(remaining(bytes(moe_pin_max_mib), used), remaining(available, add(host_margin(ram_reserve_mib || fit_kv_mib), pending)));
    }

    bool allow_direct(size_t weights, size_t required, size_t available) const {
        return available && required <= available && (!enabled || (moe_pin_max_mib && (gpu_pin_explicit || weights <= bytes(moe_pin_max_mib))));
    }

    size_t pending_host(size_t paged_bytes) const {
        return add(pending_compute, paged_bytes - spillable(paged_bytes));
    }

    size_t registration(size_t total, size_t free, size_t registered, size_t devices, size_t paged_bytes) const {
        const size_t reserve = enabled ? host_margin(paged_bytes > 0) : bytes(moe_guard_mib ? std::max(4096u, ram_reserve_mib) : 4096);
        const size_t limit = enabled ? std::min(bytes(moe_pin_max_mib), remaining(total, reserve)) : remaining(total/2, reserve);
        const size_t room = remaining(limit/std::max<size_t>(1, devices), registered);
        return std::min(room, remaining(remaining(free, reserve), enabled ? pending_host(paged_bytes) : 0));
    }

    size_t host_reserve(size_t mapped) const {
        return add(bytes(ram_reserve_mib), std::min(mapped, bytes(moe_guard_mib)));
    }

    // The OS free counters already exclude live allocations. Credit only the buffer being resized.
    static size_t capacity(size_t free, size_t reserve, size_t current) {
        return free < reserve ? remaining(current, reserve - free) : add(current, free - reserve);
    }

    size_t pageable(size_t free, size_t reserve, size_t resident, size_t previous, size_t history, bool cold) const {
        const size_t limit = ram_limit_mib ? std::min(history, bytes(ram_limit_mib)) : history;
        if (!free) {
            // Without a reading, do not expand into the whole virtual history.
            const size_t fallback = enabled && fit_kv_mib ? std::min(limit, bytes(fit_kv_mib)) : limit;
            return previous ? std::min(previous, limit) : fallback;
        }
        const size_t target = capacity(free, reserve, resident);
        if (cold && free >= reserve && free - reserve <= growth_margin) {
            return std::min({ previous, limit, enabled ? target : SIZE_MAX });
        }
        return std::min(target, limit);
    }

    size_t pin_threshold(size_t reserve) const {
        return add(reserve, add(growth_margin, bytes(pinned_mib)));
    }

    uint32_t hot_rows(size_t free, size_t row, uint32_t current, uint32_t requested, bool initial, bool pack, size_t fit_target) const {
        const size_t margin = enabled ? device_margin(fit_target) : bytes(vram_reserve_mib);
        const size_t reserve = add(margin, !current && pack ? 4*mib : 0);
        if (!row || (current && row > SIZE_MAX/current)) {
            return 0;
        }
        const size_t rows = capacity(free, reserve, size_t(current)*row)/row;
        if (!initial && rows > current && capacity(free, add(reserve, growth_margin), size_t(current)*row)/row < requested) {
            return current;
        }
        return uint32_t(std::min<size_t>(requested, rows/256*256));
    }
};
