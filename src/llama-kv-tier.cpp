#include "llama-kv-tier.h"
#include "llama-ext.h"
#include "llama-hparams.h"
#include "llama-impl.h"
#include "llama-moe-cache.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/mman.h>
#    include <unistd.h>
#endif

namespace {
constexpr size_t mib = 1024*1024;

constexpr size_t max_depth = 16;

struct tier_read {
    char * dst;
    size_t bytes;
    uint64_t offset;
};

// One foreground owner. The prefetch thread uses a separate request and never remaps the file.
class tier_file {
    static constexpr size_t window = 64*mib;
    char * view = nullptr;
    uint64_t view_start = 0;
    size_t view_bytes = 0;
    bool mapping = false;
    size_t depth = 1;
#ifdef _WIN32
    HANDLE fd = INVALID_HANDLE_VALUE;
    struct request {
        OVERLAPPED ov = {};
        DWORD bytes = 0;
    };
    // The last event is reserved for prefetch.
    std::array<request, max_depth + 1> requests = {};

    void close_events() {
        for (auto & req : requests) {
            if (req.ov.hEvent) {
                CloseHandle(req.ov.hEvent);
                req.ov.hEvent = nullptr;
            }
        }
    }

    bool submit(size_t i, bool write, char * data, size_t bytes, uint64_t offset) {
        auto & req = requests[i];
        HANDLE event = req.ov.hEvent;
        req.ov = {};
        req.ov.hEvent = event;
        req.ov.Offset = (DWORD) offset;
        req.ov.OffsetHigh = (DWORD) (offset >> 32);
        req.bytes = (DWORD) bytes;
        DWORD n = 0;
        const BOOL ok = write ? WriteFile(fd, data, req.bytes, &n, &req.ov) :
                                ReadFile(fd, data, req.bytes, &n, &req.ov);
        if (!event) {
            return ok && n == req.bytes;
        }
        return ok || GetLastError() == ERROR_IO_PENDING;
    }

    bool complete(size_t i) {
        auto & req = requests[i];
        DWORD n = 0;
        return !req.ov.hEvent || (GetOverlappedResult(fd, &req.ov, &n, TRUE) && n == req.bytes);
    }
#else
    int fd = -1;
#endif

    void unmap() {
        if (view) {
#ifdef _WIN32
            UnmapViewOfFile(view);
#else
            munmap(view, view_bytes);
#endif
            view = nullptr;
        }
    }

    static bool copy_view(char * dst, const char * src, size_t bytes) {
#if defined(_WIN32) && defined(_MSC_VER)
        __try {
            memcpy(dst, src, bytes);
        } __except (GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH) {
            return false;
        }
#else
        memcpy(dst, src, bytes);
#endif
        return true;
    }

    bool mapped_read(const tier_read & r, uint64_t file_bytes) {
        if (r.offset > file_bytes || r.bytes > file_bytes - r.offset) {
            return false;
        }
        size_t done = 0;
        while (done < r.bytes) {
            const uint64_t offset = r.offset + done;
            if (!view || offset < view_start || offset - view_start >= view_bytes) {
                unmap();
                view_start = offset/window*window;
                view_bytes = (size_t) std::min<uint64_t>(window, file_bytes - view_start);
#ifdef _WIN32
                HANDLE map = CreateFileMappingW(fd, nullptr, PAGE_READONLY, 0, 0, nullptr);
                if (map) {
                    view = (char *) MapViewOfFile(map, FILE_MAP_READ, (DWORD) (view_start >> 32), (DWORD) view_start, view_bytes);
                    CloseHandle(map);
                }
#else
                void * addr = mmap(nullptr, view_bytes, PROT_READ, MAP_SHARED, fd, (off_t) view_start);
                view = addr == MAP_FAILED ? nullptr : static_cast<char *>(addr);
#endif
                if (!view) {
                    return false;
                }
                ++views;
            }
            const size_t at = (size_t) (offset - view_start);
            const size_t n = std::min(r.bytes - done, view_bytes - at);
            if (!copy_view(r.dst + done, view + at, n)) {
                return false;
            }
            done += n;
        }
        mapped_bytes += r.bytes;
        return true;
    }

public:
    uint64_t mapped_bytes = 0, views = 0, fallbacks = 0;
    size_t peak = 0;

    ~tier_file() { close_file(); }

    void close_file() {
        unmap();
#ifdef _WIN32
        close_events();
        if (fd != INVALID_HANDLE_VALUE) {
            CloseHandle(fd);
            fd = INVALID_HANDLE_VALUE;
        }
#else
        if (fd >= 0) {
            close(fd);
            fd = -1;
        }
#endif
    }

    void configure(bool use_mapping, size_t requested_depth) {
        mapping = use_mapping;
#ifdef _WIN32
        depth = std::max<size_t>(1, std::min(max_depth, requested_depth));
#else
        (void) requested_depth;
#endif
    }

    size_t queue_depth() const {
        return depth;
    }

    bool open_file() {
#ifdef _WIN32
        if (fd != INVALID_HANDLE_VALUE) {
            return true;
        }
        wchar_t path[32768];
        DWORD len = GetEnvironmentVariableW(L"LLAMA_KV_DISK_PATH", path, 32768);
        if (!len) {
            len = GetTempPathW(32768, path);
        }
        if (!len || len >= 32768) {
            return false;
        }
        if (depth > 1) {
            for (size_t i = 0; i <= depth; ++i) {
                requests[i].ov.hEvent = CreateEventW(nullptr, TRUE, FALSE, nullptr);
                if (!requests[i].ov.hEvent) {
                    close_events();
                    depth = 1;
                    LLAMA_LOG_WARN("QSA tier: overlapped events unavailable, using synchronous I/O\n");
                    break;
                }
            }
        }
        std::wstring prefix = std::wstring(path, len) + L"\\llama-kv-" + std::to_wstring(GetCurrentProcessId()) + L"-";
        for (unsigned i = 0; i < 256; ++i) {
            const auto name = prefix + std::to_wstring(i) + L".tmp";
            fd = CreateFileW(name.c_str(), GENERIC_READ | GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
                    FILE_FLAG_DELETE_ON_CLOSE | FILE_FLAG_RANDOM_ACCESS | (depth > 1 ? FILE_FLAG_OVERLAPPED : 0), nullptr);
            if (fd != INVALID_HANDLE_VALUE) {
                return true;
            }
            if (GetLastError() != ERROR_FILE_EXISTS) {
                break;
            }
        }
        return false;
#else
        if (fd >= 0) {
            return true;
        }
        const char * dir = std::getenv("LLAMA_KV_DISK_PATH");
        if (!dir || !*dir) {
            dir = std::getenv("TMPDIR");
        }
        std::string path = std::string(dir && *dir ? dir : "/tmp") + "/llama-kv-XXXXXX";
        fd = mkstemp(path.data());
        if (fd < 0 || unlink(path.c_str()) != 0) {
            close_file();
            return false;
        }
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        return true;
#endif
    }

    bool read(const tier_read * runs, size_t count, uint64_t file_bytes) {
        GGML_ASSERT(count <= depth);
        while (mapping && count) {
            if (!mapped_read(*runs, file_bytes)) {
                unmap();
                mapping = false;
                ++fallbacks;
                LLAMA_LOG_WARN("QSA tier: mapped read unavailable, retrying with ordinary file I/O\n");
                break;
            }
            ++runs;
            --count;
        }
        if (!count) {
            return true;
        }
        peak = std::max(peak, count);
#ifdef _WIN32
        size_t n = 0;
        for (; n < count; ++n) {
            if (!submit(n, false, runs[n].dst, runs[n].bytes, runs[n].offset)) {
                break;
            }
        }
        // Drain all requests even on error. Their destinations may be reused immediately.
        bool ok = n == count;
        for (size_t i = 0; i < n; ++i) {
            ok = complete(i) && ok;
        }
        return ok;
#else
        return transfer(false, runs->dst, runs->bytes, runs->offset);
#endif
    }

    bool transfer(bool write, char * data, size_t bytes, uint64_t offset, bool background = false) {
        if (write) {
            // A mapped Windows file cannot be resized. Never keep a view across a rewrite.
            unmap();
        }
#ifdef _WIN32
        const size_t i = background ? depth : 0;
        return submit(i, write, data, bytes, offset) && complete(i);
#else
        (void) background;
        while (bytes) {
            const ssize_t n = write ? pwrite(fd, data, bytes, offset) : pread(fd, data, bytes, offset);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                return false;
            }
            bytes -= n;
            data += n;
            offset += n;
        }
        return true;
#endif
    }
};
}

struct llama_kv_tier::impl {
    // A page belongs to either the resident LRU or a cold queue.
    struct page {
        page * prev = nullptr;
        page * next = nullptr;
        size_t slot = SIZE_MAX;
        bool dirty = false;
        bool present = false;
        bool prefetched = false;
        uint8_t heat = 0;
        uint64_t stamp = 0;
    };

    const llama_hparams & hp;
    tier_file file;
    char * base = nullptr;
    size_t bytes = 0, unit = 0, slots = 0;
    size_t resident = 0, cold = 0, budget = 0;
    size_t ram_free = 0, vram_free = 0;
    uint64_t steps = 0, reads = 0, writes = 0, evicted = 0;
    int64_t read_us = 0, write_us = 0;
    bool failed = false, blocked = false, exposed = false;
    std::vector<page> pages;
    size_t batch_pages = 1;
    std::vector<page *> plan;
    std::vector<char> staging;
    uint64_t read_runs = 0, write_calls = 0, appends = 0, appended = 0;
    int64_t load_us = 0;
    page * oldest = nullptr;
    page * newest = nullptr;
    std::vector<ggml_tensor *> tensors;
    std::vector<selection> selections;
    struct device {
        ggml_backend_dev_t dev;
        size_t row_bytes;
        size_t fit_target;
    };
    std::vector<device> devices;
    uint32_t last_row = 0;
    std::array<page *, 4> candidates = {};
    std::mutex mutex;
    std::condition_variable wake;
    std::thread worker;
    bool stop = false, resetting = false, cancelled = false, prefetch_error = false, computing = false;
    page * pending = nullptr;
    std::vector<char> scratch;
    size_t mapped_experts = 0;
    const char * pin_state = "";
    uint64_t promoted = 0, useful = 0, unused = 0, discarded = 0, throttled = 0;
    int64_t prefetch_us = 0, activity = 0;

    size_t reserve() const {
        return hp.budget.host_reserve(mapped_experts);
    }

    explicit impl(const llama_hparams & hp) : hp(hp) {
#ifdef _WIN32
        SYSTEM_INFO info;
        GetSystemInfo(&info);
        unit = info.dwPageSize;
#else
        unit = (size_t) sysconf(_SC_PAGESIZE);
#endif
        if (!unit || unit > mib || (unit & (unit - 1))) {
            throw std::runtime_error("unsupported OS page size for QSA tier");
        }
        unit = std::max<size_t>(unit, 8192);
        batch_pages = std::max<size_t>(1, size_t(hp.qsa_disk_batch_kib)*1024/unit);
        file.configure(hp.qsa_disk_mmap, batch_pages > 1 ? hp.qsa_disk_queue_depth : 1);
    }

    ~impl() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lock(mutex);
                stop = true;
            }
            wake.notify_all();
            worker.join();
        }
        if (base) {
#ifdef _WIN32
            VirtualFree(base, 0, MEM_RELEASE);
#else
            munmap(base, bytes);
#endif
        }
    }

    bool commit(char * ptr, size_t size) {
#ifdef _WIN32
        return VirtualAlloc(ptr, size, MEM_COMMIT, PAGE_READWRITE) != nullptr;
#elif defined(__linux__)
        (void) ptr;
        (void) size;
        return true;
#else
        return mprotect(ptr, size, PROT_READ | PROT_WRITE) == 0;
#endif
    }

    bool release(char * ptr, size_t size) {
#ifdef _WIN32
        return VirtualFree(ptr, size, MEM_DECOMMIT) != 0;
#elif defined(__linux__)
        return madvise(ptr, size, MADV_DONTNEED) == 0;
#else
        // Replace only our own pages. A new anonymous mapping is zero on next use.
        return mmap(ptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED, -1, 0) == ptr;
#endif
    }

    void unlink_page(page & pg) {
        (pg.prev ? pg.prev->next : oldest) = pg.next;
        (pg.next ? pg.next->prev : newest) = pg.prev;
    }

    void unlink_cold(page & pg) {
        (pg.prev ? pg.prev->next : candidates[pg.heat]) = pg.next;
        if (pg.next) {
            pg.next->prev = pg.prev;
        }
        cold -= unit;
    }

    char * address(const page * pg) const {
        return base + (pg - pages.data())*unit;
    }

    // Allocate only when the first page leaves RAM. Reads and writes share this space under mutex.
    void prepare_batch() {
        if (batch_pages > 1 && staging.empty()) {
            try {
                plan.reserve(std::max<size_t>(1024, batch_pages));
                staging.resize(batch_pages*unit);
            } catch (const std::bad_alloc &) {
                batch_pages = 1;
                LLAMA_LOG_WARN("QSA tier: no staging space, using single-page I/O\n");
            }
        }
    }

    // Restore in slot order without changing the attention list or the LRU touch order.
    bool flush_reads() {
        if (plan.empty()) {
            return true;
        }
        const int64_t start = ggml_time_us();
        std::sort(plan.begin(), plan.end(), [](const page * a, const page * b) { return a->slot < b->slot; });
#if !defined(__linux__)
        // Adjacent slots often restore adjacent host pages. Commit each such range once.
        for (size_t i = 0; i < plan.size();) {
            const size_t begin = i++;
            while (i < plan.size() && plan[i - 1] + 1 == plan[i]) {
                ++i;
            }
            if (!commit(address(plan[begin]), (i - begin)*unit)) {
                failed = true;
                LLAMA_LOG_ERROR("QSA tier: failed to commit a batch of KV pages\n");
                plan.clear();
                return false;
            }
        }
#endif
        size_t first = 0;
        while (first < plan.size()) {
            tier_read runs[max_depth];
            size_t nr = 0;
            size_t end = first;
            const size_t limit = std::min(first + batch_pages, plan.size());
            while (end < limit && nr < file.queue_depth()) {
                const size_t begin = end++;
                bool direct = true;
                while (end < limit && plan[end]->slot == plan[end - 1]->slot + 1) {
                    direct &= plan[end] == plan[end - 1] + 1;
                    ++end;
                }
                auto * dst = direct ? address(plan[begin]) : staging.data() + (begin - first)*unit;
                runs[nr++] = {dst, (end - begin)*unit, plan[begin]->slot*unit};
            }
            if (!file.read(runs, nr, slots*unit)) {
                failed = true;
                LLAMA_LOG_ERROR("QSA tier: batch read failed, refusing incomplete KV\n");
                plan.clear();
                return false;
            }
            for (size_t i = 0; i < nr; ++i) {
                const auto & r = runs[i];
                if (r.dst != address(plan[first])) {
                    for (size_t j = 0; j < r.bytes/unit; ++j) {
                        memcpy(address(plan[first + j]), r.dst + j*unit, unit);
                    }
                }
                first += r.bytes/unit;
            }
            read_runs += nr;
        }
        reads += plan.size();
        plan.clear();
        read_us += ggml_time_us() - start;
        return true;
    }

    // Count repeated demand once per microbatch. A long gap loses priority.
    bool touch(size_t id, bool write, bool demand = false) {
        page & pg = pages[id];
        if (pending == &pg) {
            cancelled = true;
        }
        if (!pg.present) {
            char * ptr = base + id*unit;
            const bool queued = demand && pg.slot != SIZE_MAX && batch_pages > 1;
            const int64_t start = !queued && pg.slot != SIZE_MAX ? ggml_time_us() : 0;
            if (!queued && !commit(ptr, unit)) {
                LLAMA_LOG_ERROR("QSA tier: failed to commit page %zu\n", id);
                failed = true;
                return false;
            }
            if (pg.slot != SIZE_MAX) {
                if (queued) {
                    // The caller holds mutex through flush_reads(). Marking present deduplicates later rows.
                    plan.push_back(&pg);
                    if (plan.size() == plan.capacity() && !flush_reads()) {
                        return false;
                    }
                } else {
                    const tier_read run = {ptr, unit, pg.slot*unit};
                    if (!file.read(&run, 1, slots*unit)) {
                        LLAMA_LOG_ERROR("QSA tier: read failed for page %zu, refusing incomplete KV\n", id);
                        failed = true;
                        return false;
                    }
                    ++reads;
                    ++read_runs;
                    read_us += ggml_time_us() - start;
                }
                unlink_cold(pg);
            }
            pg.present = true;
            resident += unit;
        } else if (&pg != newest) {
            unlink_page(pg);
        }
        if (&pg != newest) {
            pg.prev = newest;
            pg.next = nullptr;
            (newest ? newest->next : oldest) = &pg;
            newest = &pg;
        }
        if (pg.prefetched && (demand || write)) {
            useful += demand;
            unused += !demand;
            pg.prefetched = false;
        }
        if (demand && pg.stamp != steps + 1) {
            const uint64_t age = steps + 1 - pg.stamp;
            pg.heat = !pg.stamp || age > 64 ? 0 : (uint8_t) std::min<int>(3, pg.heat + (age <= 8));
            pg.stamp = steps + 1;
        }
        pg.dirty |= write;
        return true;
    }

    bool range(const ggml_tensor * t, size_t offset, size_t n, bool write, bool demand = false) {
        const size_t at = static_cast<const char *>(t->data) - base + offset;
        GGML_ASSERT(at <= bytes && n <= bytes - at);
        for (size_t i = at/unit; i*unit < at + n; ++i) {
            if (!touch(i, write, demand)) {
                return false;
            }
        }
        return true;
    }

    // Append new pages in one run. Rewrites keep their slots so repeated rollbacks cannot grow the file.
    bool spill(size_t victims, size_t remaining) {
        GGML_ASSERT(plan.empty());
        const bool append = oldest->slot == SIZE_MAX;
        const size_t slot = append ? slots : oldest->slot;
        const size_t limit = append ? std::min(batch_pages, remaining) : 1;
        page * pg = oldest;
        size_t count = 1;
        if (limit > 1) {
            plan.push_back(pg);
            while (--victims && plan.size() < limit) {
                pg = pg->next;
                GGML_ASSERT(pg);
                if (pg->slot == SIZE_MAX) {
                    plan.push_back(pg);
                } else if (pg->dirty) {
                    break;
                }
            }
            count = plan.size();
        }
        const int64_t start = ggml_time_us();
        auto * src = address(oldest);
        if (count > 1) {
            // Put neighboring K or V pages together even when the LRU interleaves layers.
            std::sort(plan.begin(), plan.end());
            src = address(plan[0]);
            for (size_t i = 1; i < count; ++i) {
                if (plan[i] != plan[0] + i) {
                    src = staging.data();
                    for (size_t j = 0; j < count; ++j) {
                        memcpy(src + j*unit, address(plan[j]), unit);
                    }
                    break;
                }
            }
        }
        if (!file.open_file() || !file.transfer(true, src, count*unit, slot*unit)) {
            plan.clear();
            LLAMA_LOG_WARN("QSA tier: cannot write temporary KV, keeping pages in RAM. Check LLAMA_KV_DISK_PATH and free space\n");
            return false;
        }
        // Publish slots only after the entire write has succeeded.
        for (size_t i = 0; i < count; ++i) {
            page * written = count == 1 ? oldest : plan[i];
            written->slot = slot + i;
            written->dirty = false;
        }
        plan.clear();
        writes += count;
        ++write_calls;
        if (append) {
            slots += count;
            appended += count;
            ++appends;
        }
        write_us += ggml_time_us() - start;
        return true;
    }

    bool evict() {
        page & pg = *oldest;
        char * ptr = address(&pg);
        GGML_ASSERT(!pg.dirty && pg.slot != SIZE_MAX);
        if (!release(ptr, unit)) {
            LLAMA_LOG_WARN("QSA tier: cannot release a host page\n");
            return false;
        }
        unlink_page(pg);
        pg.present = false;
        if (pg.prefetched) {
            ++unused;
            pg.prefetched = false;
            pg.heat = 0;
        }
        // A cold page uses the same links as a resident page, in a separate queue.
        page *& head = candidates[pg.heat];
        pg.prev = nullptr;
        pg.next = head;
        if (head) {
            head->prev = &pg;
        }
        head = &pg;
        resident -= unit;
        cold += unit;
        ++evicted;
        return true;
    }

    void sample(size_t available) {
        ram_free = available;
        const size_t target = hp.budget.pageable(ram_free, reserve(), resident, budget, bytes, cold != 0);
        // Keep a current write page per tensor, even in severe pressure.
        budget = std::max(tensors.size()*unit, target/unit*unit);
    }

    page * candidate(bool active) const {
        page * best = nullptr;
        uint64_t rank = 0;
        for (page * pg : candidates) {
            if (pg && (!active || pg->heat) && (!best || pg->stamp + 16*pg->heat > rank)) {
                best = pg;
                rank = pg->stamp + 16*pg->heat;
            }
        }
        return best;
    }

    void prefetch() {
        std::unique_lock<std::mutex> lock(mutex);
        while (!stop) {
            wake.wait(lock, [&] { return stop || (cold && !prefetch_error && !blocked && !failed && !exposed); });
            if (stop) {
                return;
            }
            wake.wait_for(lock, std::chrono::milliseconds(50), [&] { return stop; });
            if (stop || resetting || !cold || failed || exposed || blocked || prefetch_error) {
                continue;
            }
            if (hp.budget.ram_limit_mib && resident + unit > llama_memory_budget::bytes(hp.budget.ram_limit_mib)) {
                continue;
            }
            lock.unlock();
            const size_t available = llama_get_memory_available();
            lock.lock();
            if (stop || resetting || !cold || !available || available <= llama_memory_budget::add(reserve(), llama_memory_budget::growth_margin)) {
                continue;
            }
            sample(available);
            const bool active = computing || ggml_time_us() - activity < 250000;
            const size_t rate = llama_memory_budget::bytes(hp.qsa_prefetch_mib_s);
            // No accumulated credit. Leave bandwidth for inference and the expert reader.
            size_t credit = std::min({ available - reserve() - llama_memory_budget::growth_margin, rate/(active ? 80 : 20), 8*mib });
            while (!stop && !resetting && !failed && !exposed && !blocked && credit >= unit && resident + unit <= budget && cold) {
                if (!active && (computing || ggml_time_us() - activity < 250000)) {
                    break;
                }
                if (llama_moe_cache::reading_experts()) {
                    ++throttled;
                    break;
                }
                page * pg = candidate(active);
                if (!pg) {
                    break;
                }
                const size_t slot = pg->slot;
                pending = pg;
                cancelled = false;
                lock.unlock();
                const int64_t start = ggml_time_us();
                const bool ok = file.transfer(false, scratch.data(), unit, slot*unit, true);
                const int64_t elapsed = ggml_time_us() - start;
                lock.lock();
                pending = nullptr;
                wake.notify_all();
                credit -= unit;
                prefetch_us += elapsed;
                if (!ok) {
                    prefetch_error = true;
                    break;
                }
                // A foreground restore, write or clear wins even if the same slot is cold again.
                if (cancelled || stop || resetting || exposed || failed || blocked || resident + unit > budget) {
                    ++discarded;
                    break;
                }
                auto * ptr = base + (pg - pages.data())*unit;
                if (!commit(ptr, unit)) {
                    ++discarded;
                    prefetch_error = true;
                    break;
                }
                memcpy(ptr, scratch.data(), unit);
                unlink_cold(*pg);
                pg->present = pg->prefetched = true;
                // Evict unused predictions before pages that inference actually used.
                pg->prev = nullptr;
                pg->next = oldest;
                (oldest ? oldest->prev : newest) = pg;
                oldest = pg;
                resident += unit;
                ++promoted;
            }
        }
    }

    void start_worker() {
        if (hp.qsa_prefetch_mib_s && cold && !worker.joinable() && !prefetch_error && !blocked) {
            try {
                scratch.resize(unit);
                worker = std::thread(&impl::prefetch, this);
            } catch (const std::exception & err) {
                LLAMA_LOG_WARN("QSA tier: prefetch disabled: %s\n", err.what());
                prefetch_error = true;
            }
        }
    }

    void trim();
};

llama_kv_tier::llama_kv_tier(ggml_context * ctx, const llama_hparams & hp) : p(new impl(hp)) {
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!t->view_src) {
            p->tensors.push_back(t);
            p->bytes += GGML_PAD(ggml_nbytes(t), p->unit);
        }
    }
    p->pages.resize(p->bytes/p->unit);
    LLAMA_LOG_INFO("QSA I/O: batch_pages=%zu queue_depth=%zu mmap=%d\n",
            p->batch_pages, p->file.queue_depth(), (int) hp.qsa_disk_mmap);
    LLAMA_LOG_INFO("QSA tier: prefetch=%u MiB/s pinned_limit=%u MiB moe_guard_limit=%u MiB\n",
            hp.qsa_prefetch_mib_s, hp.budget.pinned_mib, hp.budget.moe_guard_mib);
#ifdef _WIN32
    p->base = (char *) VirtualAlloc(nullptr, p->bytes, MEM_RESERVE, PAGE_READWRITE);
#else
#ifdef __linux__
    // Keep one VMA even for millions of scattered pages.
    constexpr int protection = PROT_READ | PROT_WRITE;
#else
    constexpr int protection = PROT_NONE;
#endif
    void * addr = mmap(nullptr, p->bytes, protection, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    p->base = addr == MAP_FAILED ? nullptr : static_cast<char *>(addr);
#endif
    if (!p->base) {
        throw std::runtime_error("failed to reserve address space for QSA KV");
    }
    LLAMA_LOG_INFO("QSA tier: virtual=%.2f MiB page=%zu RAM_reserve=%u MiB VRAM_reserve=%u MiB RAM_cap=%u MiB (0=auto)\n",
            p->bytes/double(mib), p->unit, hp.budget.ram_reserve_mib, hp.budget.vram_reserve_mib, hp.budget.ram_limit_mib);
}

llama_kv_tier::~llama_kv_tier() = default;

ggml_backend_buffer_ptr llama_kv_tier::bind(ggml_context * ctx) {
    ggml_backend_buffer_ptr buf(ggml_backend_cpu_buffer_from_ptr(p->base, p->bytes));
    char * ptr = p->base;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (!buf || (t->view_src ? ggml_backend_view_init(t) : ggml_backend_tensor_alloc(buf.get(), t, ptr)) != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("failed to bind QSA KV tensor");
        }
        if (!t->view_src) {
            ptr += GGML_PAD(ggml_nbytes(t), p->unit);
        }
    }
    return buf;
}

void llama_kv_tier::clear() {
    std::unique_lock<std::mutex> lock(p->mutex);
    forget_selection();
    p->resetting = true;
    p->computing = false;
    p->wake.wait(lock, [&] { return !p->pending; });
    p->resetting = false;
    if (p->exposed) {
        std::memset(p->base, 0, p->bytes);
        return;
    }
    if (p->release(p->base, p->bytes)) {
        p->file.close_file();
        p->slots = p->cold = p->resident = p->steps = 0;
        p->oldest = p->newest = nullptr;
        p->candidates.fill(nullptr);
        p->plan.clear();
        p->budget = 0;
        p->prefetch_error = false;
        p->failed = p->blocked = false;
        std::fill(p->pages.begin(), p->pages.end(), impl::page{});
    } else {
        p->failed = true;
        LLAMA_LOG_ERROR("QSA tier: failed to reset KV pages\n");
    }
}

void llama_kv_tier::track(ggml_backend_dev_t dev, size_t bytes_per_row, size_t fit_target) {
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        p->devices.push_back({ dev, bytes_per_row, fit_target });
    }
}

uint32_t llama_kv_tier::hot_rows(uint32_t current, uint32_t requested, bool initial) {
    if (!initial && (p->devices.empty() || p->steps % 16 != 0)) {
        return current;
    }
    p->vram_free = 0;
    uint32_t capacity = requested;
    for (auto & device : p->devices) {
        size_t avail = 0, total = 0;
        ggml_backend_dev_memory(device.dev, &avail, &total);
        p->vram_free = llama_memory_budget::add(p->vram_free, avail);
        const auto & policy = p->hp.budget;
        const uint32_t rows = total ? policy.hot_rows(avail, device.row_bytes, current, requested, initial, p->hp.qsa_hot_pack, device.fit_target) :
                (initial && !policy.enabled ? requested : current);
        capacity = std::min(capacity, rows);
        if (policy.enabled && (initial || rows < current)) {
            LLAMA_LOG_INFO("Memory budget: pool=VRAM stage=kv device=%s free_mib=%.1f reserve_mib=%.1f row_bytes=%zu possible_rows=%u\n",
                    ggml_backend_dev_name(device.dev), avail/double(mib), policy.device_margin(device.fit_target)/double(mib), device.row_bytes, rows);
        }
    }
    if (initial || capacity != current) {
        LLAMA_LOG_INFO("QSA tier: VRAM free=%.1f MiB hot_rows=%u/%u previous=%u\n",
                p->vram_free/double(mib), capacity, requested, current);
    }
    return capacity;
}

void llama_kv_tier::set_moe(size_t mapped_bytes) {
    std::lock_guard<std::mutex> lock(p->mutex);
    p->mapped_experts = mapped_bytes;
    LLAMA_LOG_INFO("QSA tier: unpinned_experts=%.1f MiB extra_ram_guard=%.1f MiB\n",
            mapped_bytes/double(mib), (p->reserve() - llama_memory_budget::bytes(p->hp.budget.ram_reserve_mib))/double(mib));
}

void llama_kv_tier::estimate_pin_budget(const llama_hparams & hp, size_t paged_bytes, llama_memory_breakdown_data & host) {
    if (!hp.budget.fit_kv_mib || !paged_bytes) {
        return;
    }
    // Only the disk-backed K/V above the working set may leave RAM. The index stays resident.
    host.context_spillable = hp.budget.spillable(paged_bytes);
    host.pin_reserve = hp.budget.host_margin(true);
}

size_t llama_kv_tier::pinned_budget(size_t allocated, bool has_hot) {
    if (p->steps % 16 != 0) {
        return allocated;
    }
    const size_t requested = llama_memory_budget::bytes(p->hp.budget.pinned_mib);
    const size_t threshold = p->hp.budget.pin_threshold(p->reserve());
    const size_t available = requested && !p->devices.empty() ? llama_get_memory_available() : 0;
    auto decision = [&](const char * state, size_t budget) {
        if (std::strcmp(state, p->pin_state) != 0) {
            p->pin_state = state;
            if (available) {
                LLAMA_LOG_INFO("QSA pinned policy: state=%s limit_mib=%u available_mib=%.1f reserve_mib=%.1f start_mib=%.1f\n",
                        state, p->hp.budget.pinned_mib, available/double(mib), p->reserve()/double(mib), threshold/double(mib));
            } else {
                LLAMA_LOG_INFO("QSA pinned policy: state=%s limit_mib=%u\n", state, p->hp.budget.pinned_mib);
            }
        }
        return budget;
    };
    if (!requested || p->devices.empty()) {
        return decision(!requested ? "disabled" : "no_gpu", 0);
    }
    if (allocated) {
        if (available && available < p->reserve()) {
            return decision("release_low_ram", 0);
        }
        return decision("active", allocated);
    }
    if (!has_hot) {
        return decision("no_hot_rows", 0);
    }
    if (available < threshold) {
        return decision(available ? "low_ram" : "ram_unknown", 0);
    }
    return decision("eligible", requested);
}

bool llama_kv_tier::begin(const std::vector<uint32_t> & ids, bool computing) {
    std::lock_guard<std::mutex> lock(p->mutex);
    p->computing = computing;
    p->activity = ggml_time_us();
    if (p->failed) {
        return false;
    }
    if (!ids.empty()) {
        p->last_row = ids.back();
    }
    for (auto * t : p->tensors) {
        for (auto id : ids) {
            if (!p->range(t, id*t->nb[1], t->nb[1], true)) {
                return false;
            }
        }
    }
    return true;
}

void llama_kv_tier::remember_layer(uint32_t il, const ggml_tensor * k, const ggml_tensor * v) {
    if (p->hp.qsa_prefetch_mib_s || p->hp.budget.pinned_mib) {
        p->selections.push_back({il, k, v, {}});
        p->selections.back().ids.reserve(4096);
    }
}

// Only the inference thread changes the selection and evicts pages.
const llama_kv_tier::selection * llama_kv_tier::recent(uint32_t il) const {
    for (const auto & layer : p->selections) {
        if (layer.il == il) {
            return &layer;
        }
    }
    return nullptr;
}

void llama_kv_tier::forget_selection() {
    for (auto & layer : p->selections) {
        layer.ids.clear();
    }
}

bool llama_kv_tier::resident(const selection & layer, int32_t id) const {
    std::lock_guard<std::mutex> lock(p->mutex);
    if (p->failed) {
        return false;
    }
    for (const auto * t : { layer.k, layer.v }) {
        const size_t at = static_cast<const char *>(t->data) - p->base + id*t->nb[1];
        for (size_t i = at/p->unit; i*p->unit < at + t->nb[1]; ++i) {
            if (!p->pages[i].present) {
                return false;
            }
        }
    }
    return true;
}

bool llama_kv_tier::load(const ggml_tensor * k, const ggml_tensor * v, const int32_t * ids, size_t count,
        const int32_t * gpu_slots, const std::vector<int32_t> * warm_tags) {
    for (auto & layer : p->selections) {
        if (layer.k->data == k->data) {
            // A recent query is also useful while the GPU has no slots at all.
            layer.ids.assign(ids, ids + std::min<size_t>(count, 4096));
            break;
        }
    }
    std::lock_guard<std::mutex> lock(p->mutex);
    if (p->failed) {
        return false;
    }
    const int64_t start = p->hp.qsa_log_every ? ggml_time_us() : 0;
    for (size_t i = 0; i < count; ++i) {
        const int32_t id = ids[i];
        GGML_ASSERT(id == -1 || (id >= 0 && id < k->ne[1] && id < v->ne[1]));
        if (id < 0 || (gpu_slots && gpu_slots[id] >= 0) || (warm_tags && (*warm_tags)[id % warm_tags->size()] == id)) {
            continue;
        }
        if (!p->range(k, id*k->nb[1], k->nb[1], false, true) || !p->range(v, id*v->nb[1], v->nb[1], false, true)) {
            p->plan.clear();
            return false;
        }
    }
    const bool ok = p->flush_reads();
    if (start) {
        p->load_us += ggml_time_us() - start;
    }
    return ok;
}

void llama_kv_tier::access(const ggml_tensor * t, size_t offset, size_t bytes, bool write) {
    std::lock_guard<std::mutex> lock(p->mutex);
    if (p->failed || (bytes && !p->range(t, offset, bytes, write))) {
        throw std::runtime_error("QSA tier: failed to access KV state");
    }
}

bool llama_kv_tier::finish() {
    std::lock_guard<std::mutex> lock(p->mutex);
    p->computing = false;
    p->activity = ggml_time_us();
    if (p->failed) {
        return false;
    }
    if (p->steps++ % 16 == 0) {
        p->sample(llama_get_memory_available());
    }
    p->trim();
    return !p->failed;
}

void llama_kv_tier::expose() {
    std::lock_guard<std::mutex> lock(p->mutex);
    // Debug tools can retain raw buffer pointers across clear() and write anywhere.
    if (!p->exposed) {
        for (auto * t : p->tensors) {
            if (p->failed || !p->range(t, 0, ggml_nbytes(t), true)) {
                throw std::runtime_error("QSA tier: failed to expose KV state");
            }
        }
        p->exposed = true;
        LLAMA_LOG_INFO("QSA tier: keeping complete KV in RAM for raw buffer access\n");
    }
}

void llama_kv_tier::trim() {
    std::lock_guard<std::mutex> lock(p->mutex);
    p->trim();
}

void llama_kv_tier::impl::trim() {
    if (exposed || blocked || failed) {
        return;
    }
    if (!budget) {
        sample(llama_get_memory_available());
    }
    // Protect the current write frontier from repeated eviction during decode.
    size_t protected_bytes = 0;
    if (resident > budget) {
        for (auto * t : tensors) {
            const size_t at = static_cast<const char *>(t->data) - base + last_row*t->nb[1];
            for (size_t i = at/unit; i*unit < at + t->nb[1]; ++i) {
                if (pages[i].present) {
                    touch(i, false);
                    protected_bytes += unit;
                }
            }
        }
    }
    // Bound synchronous write bursts. Clean pages already have a valid disk copy.
    const bool was_empty = cold == 0;
    const uint64_t before = writes;
    const size_t target = std::max(budget, protected_bytes);
    while (!blocked && resident > target) {
        if (oldest->dirty || oldest->slot == SIZE_MAX) {
            const size_t remaining = 8*mib/unit - (writes - before);
            if (!remaining) {
                break;
            }
            prepare_batch();
            if (!spill((resident - target)/unit, remaining)) {
                blocked = true;
                break;
            }
        }
        if (!evict()) {
            blocked = true;
        }
    }
    start_worker();
    if (was_empty && cold) {
        wake.notify_all();
    }
}

void llama_kv_tier::log() const {
    std::lock_guard<std::mutex> lock(p->mutex);
    if (p->hp.qsa_prefetch_mib_s) {
        LLAMA_LOG_INFO("QSA prefetch: prefetch_bytes=%" PRIu64 " promoted_bytes=%" PRIu64 " useful_pages=%" PRIu64 " unused_pages=%" PRIu64
                " discarded_pages=%" PRIu64 " moe_pauses=%" PRIu64 " prefetch_ms=%.3f error=%d\n",
                (p->promoted + p->discarded)*p->unit, p->promoted*p->unit, p->useful, p->unused, p->discarded, p->throttled, p->prefetch_us/1000.0, (int) p->prefetch_error);
    }
    LLAMA_LOG_INFO("QSA disk I/O: read_pages=%" PRIu64 " read_runs=%" PRIu64 " write_pages=%" PRIu64 " write_calls=%" PRIu64
            " append_pages=%" PRIu64 " append_calls=%" PRIu64 " mmap_bytes=%" PRIu64 " mmap_views=%" PRIu64
            " mmap_fallbacks=%" PRIu64 " queue_peak=%zu load_ms=%.3f\n",
            p->reads, p->read_runs, p->writes, p->write_calls, p->appended, p->appends,
            p->file.mapped_bytes, p->file.views, p->file.fallbacks, p->file.peak, p->load_us/1000.0);
    LLAMA_LOG_INFO("QSA tier total: ram_free=%.1f vram_free=%.1f budget=%.3f resident=%.3f cold=%.3f file=%.3f MiB "
            "evictions=%" PRIu64 " read_bytes=%" PRIu64 " write_bytes=%" PRIu64 " read_ms=%.3f write_ms=%.3f blocked=%d\n",
            p->ram_free/double(mib), p->vram_free/double(mib), p->budget/double(mib), p->resident/double(mib),
            p->cold/double(mib), p->slots*p->unit/double(mib), p->evicted, p->reads*p->unit, p->writes*p->unit,
            p->read_us/1000.0, p->write_us/1000.0, (int) p->blocked);
}
