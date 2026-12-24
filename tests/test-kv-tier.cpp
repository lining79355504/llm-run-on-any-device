#include "../src/llama-ext.h"
#include "../src/llama-hparams.h"
#include "../src/llama-impl.h"
#include "../src/llama-host-pin.h"
#include "../src/llama-kv-tier.h"
#include "../src/llama-moe-cache.h"
#include "../ggml/src/ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <thread>

// Link the real pager with deterministic host pressure and expert I/O signals.
static constexpr size_t mib = 1024*1024;
static std::atomic<size_t> available{512*mib};
static std::atomic<bool> expert_io{false};
static std::string snapshot;

size_t llama_get_memory_available() {
    return available.load();
}

bool llama_moe_cache::reading_experts() {
    return expert_io.load();
}

void llama_log_internal(ggml_log_level, const char * fmt, ...) {
    char buf[1024];
    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);
    snapshot += buf;
}

static double metric(const char * key) {
    const size_t i = snapshot.find(key);
    GGML_ASSERT(i != std::string::npos);
    return std::strtod(snapshot.c_str() + i + std::strlen(key), nullptr);
}

static void test_cuda_placement() {
    // Synthetic costs include the output head, shared experts, router and the union of both layer ranges.
    auto check = [](int limit, int max_ngl, int trunk, int expected_ngl, int expected_priority) {
        int chosen_ngl = -1, chosen_priority = 0;
        const bool found = llama_memory_budget::fit_cuda(max_ngl, trunk, [&](int ngl, int priority) {
            GGML_ASSERT(ngl >= 0 && ngl <= max_ngl && priority <= trunk && (ngl || !priority));
            const int layers = std::max(ngl - 1, 0);
            const int cost = (ngl ? 50 : 0) + (priority ? 40 : layers) + 10*std::max(layers, priority) + layers;
            if (cost > limit) {
                return false;
            }
            chosen_ngl = ngl;
            chosen_priority = priority;
            return true;
        });
        GGML_ASSERT(found && chosen_ngl == expected_ngl && chosen_priority == expected_priority);
    };
    check(530, 41, 40, 41, 40);
    check(515, 41, 40, 26, 40);
    check(515,  5, 40,  5, 40);
    check(490,  1, 40,  1, 40);
    check(388, 41, 40,  9, 29);
    check( 90, 41, 40,  1, -1);
    check( 86, 41, 40,  4,  0);
    check( 49, 41, 40,  0,  0);
    check(515,  0, 40,  0,  0);
    check(515, 41,  0, 39,  0);
    GGML_ASSERT(!llama_memory_budget::fit_cuda(41, 40, [](int, int) { return false; }));
}

static void test_memory_budget() {
    llama_hparams hp = {};
    auto & b = hp.budget;
    b.enabled = true;
    b.ram_reserve_mib = 4096;
    b.vram_reserve_mib = 512;
    b.moe_guard_mib = 512;
    b.pinned_mib = 32;
    b.fit_kv_mib = 1024;
    GGML_ASSERT(b.add(SIZE_MAX, 1) == SIZE_MAX);
    GGML_ASSERT(b.capacity(SIZE_MAX, 0, 1) == SIZE_MAX);
    GGML_ASSERT(b.capacity(1, 9, 2) == 0);
    GGML_ASSERT(b.device_margin(128*mib) == 512*mib);
    GGML_ASSERT(b.device_margin(1024*mib) == 1024*mib);
#if SIZE_MAX > UINT32_MAX
    const size_t weights = 18432*mib, total = 32768*mib;
    const auto plan = b.plan_host(weights, 7255*mib, 160*mib, 4736*mib, 4768*mib, false);
    GGML_ASSERT(plan.required == 25879*mib && plan.spillable == 4736*mib);
    const auto draft = b.plan_host(weights, 7255*mib, 160*mib, 4736*mib, 4768*mib, true);
    GGML_ASSERT(draft.required == (18432 + 7255 + 160 + 4096)*mib && draft.spillable == 0);
    GGML_ASSERT(b.device_room(4096*mib, 2048*mib, 1024*mib, 0, 0) == 960*mib);
    GGML_ASSERT(b.device_room(4096*mib, 2048*mib, 1024*mib, 1024*mib, 0) == -64*int64_t(mib));
    b.pending_compute = 160*mib;
    GGML_ASSERT(b.allow_direct(weights, 25879*mib, 25879*mib));
    GGML_ASSERT(!b.allow_direct(weights, 25879*mib, 25878*mib));
    GGML_ASSERT(!b.allow_direct(weights + 1, 25879*mib, total));
    GGML_ASSERT(!b.allow_direct(weights, weights, 0));
    GGML_ASSERT(b.registration(total, 25000*mib, 0, 1, 5760*mib) == weights);
    GGML_ASSERT(b.registration(total, 25000*mib, 32*mib, 2, 5760*mib) == weights/2 - 32*mib);
    GGML_ASSERT(b.registration(total, 16000*mib, 0, 1, 5760*mib) == (16000 - 4768 - 160 - 1024)*mib);
    GGML_ASSERT(b.registration(total, 5000*mib, 0, 1, 5760*mib) == 0);
    GGML_ASSERT(b.registration(total, 0, 0, 1, 0) == 0);
    GGML_ASSERT(b.registration(0, total, 0, 1, 0) == 0);
    b.gpu_pin_explicit = true;
    GGML_ASSERT(b.pin_room(18000*mib, total, 0) == 432*mib);
    GGML_ASSERT(b.pin_room(0, 5000*mib, 160*mib) == 72*mib);
    GGML_ASSERT(b.pin_room(0, 0, 0) == 0 && b.pin_room(weights, total, 0) == 0);
    GGML_ASSERT(b.allow_direct(weights + 1, 25879*mib, total));
    b.moe_pin_max_mib = 0;
    GGML_ASSERT(b.pin_room(0, total, 0) == 0);
    b.gpu_pin_explicit = false;
    GGML_ASSERT(b.registration(total, total, 0, 1, 0) == 0 && !b.allow_direct(weights, weights, total));
    b.enabled = false;
    GGML_ASSERT(b.registration(total, total, 0, 1, 0) == 12288*mib);
    GGML_ASSERT(b.allow_direct(weights, weights, total));
    GGML_ASSERT(b.device_margin(128*mib) == 128*mib);
    b.enabled = true;
#endif
    // The free counter excludes live pages. Reclaim only the shortfall.
    GGML_ASSERT(b.pageable(400*mib, 512*mib, 256*mib, 1024*mib, 2048*mib, true) == 144*mib);
    GGML_ASSERT(b.pageable(512*mib, 512*mib, 256*mib, 1024*mib, 2048*mib, true) == 256*mib);
    GGML_ASSERT(b.pageable(1024*mib, 512*mib, 256*mib, 0, 2048*mib, true) == 768*mib);
    GGML_ASSERT(b.pageable(0, 512*mib, 0, 0, 2048*mib, false) == 1024*mib);
    b.ram_limit_mib = 96;
    GGML_ASSERT(b.pageable(1024*mib, 512*mib, 256*mib, 0, 2048*mib, true) == 96*mib);

    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 1024, 256);
    llama_kv_tier tier(ctx.get(), hp);
    size_t free_mib[] = { 2048, 1152 };
    ggml_backend_device devices[2] = {};
    for (int i = 0; i < 2; ++i) {
        auto & dev = devices[i];
        dev.context = &free_mib[i];
        dev.iface.get_name = [](ggml_backend_dev_t) { return "Mock"; };
        dev.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
        dev.iface.get_memory = [](ggml_backend_dev_t d, size_t * free, size_t * total) {
            *free = *static_cast<size_t *>(d->context)*mib;
            *total = 3072*mib;
        };
        tier.track(&dev, mib/4, i ? 1024*mib : 0);
    }
    available = 1;
    GGML_ASSERT(tier.hot_rows(0, 1024, true) == 512);
    available = 2048*mib;
    GGML_ASSERT(tier.hot_rows(0, 1024, true) == 512);
    free_mib[1] = 960;
    GGML_ASSERT(tier.hot_rows(512, 1024, false) == 256);
    free_mib[1] = 0;
    GGML_ASSERT(tier.hot_rows(256, 1024, false) == 0);
    free_mib[1] = 1407;
    GGML_ASSERT(tier.hot_rows(0, 1024, false) == 0);
    free_mib[1] = 1408;
    GGML_ASSERT(tier.hot_rows(0, 1024, false) == 1024);
}

static void test_pin_chunks(size_t limit, bool null_failure) {
    ggml_backend_buffer_type host = *ggml_backend_cpu_buffer_type();
    struct options { size_t limit; bool null_failure; } opts = {limit, null_failure};
    host.context = &opts;
    host.iface.alloc_buffer = [](ggml_backend_buffer_type_t type, size_t bytes) -> ggml_backend_buffer_t {
        const auto & opts = *static_cast<options *>(type->context);
        if (bytes > opts.limit && opts.null_failure) {
            return nullptr;
        }
        auto * buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), bytes);
        if (bytes <= opts.limit) {
            buf->buft = type;
        }
        return buf;
    };

    ggml_context_ptr ctx(ggml_init({ 8*ggml_tensor_overhead(), nullptr, true }));
    std::vector<ggml_tensor *> weights, pageable;
    std::vector<ggml_backend_buffer_ptr> bufs;
    for (int i = 0; i < 8; ++i) {
        weights.push_back(ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, 1024));
    }
    const auto stats = llama_alloc_pinned_chunks(&host, weights, bufs, pageable);
    if (limit == 0) {
        GGML_ASSERT(stats.pinned == 0 && stats.attempts == 6 && stats.failures == 6);
        GGML_ASSERT(pageable == weights && bufs.empty());
        for (auto * t : weights) {
            GGML_ASSERT(!t->data && !t->buffer);
        }
        return;
    }
    GGML_ASSERT(stats.pinned == 8192 && pageable.empty());
    GGML_ASSERT(stats.failures == (limit == 2048 ? 2 : 0));
    GGML_ASSERT(bufs.size() == 8192/limit && stats.attempts == bufs.size() + stats.failures);
    for (size_t i = 0; i < weights.size(); ++i) {
        GGML_ASSERT(ggml_backend_buffer_get_type(weights[i]->buffer) == &host);
        memset(weights[i]->data, (int) i, 1024);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        GGML_ASSERT(static_cast<uint8_t *>(weights[i]->data)[1023] == i);
    }
}

static void test_pin_budget() {
    llama_hparams hp = {};
    hp.budget.ram_reserve_mib = 1024;
    hp.budget.moe_guard_mib = 512;
    hp.budget.pinned_mib = 32;
#if SIZE_MAX > UINT32_MAX
    llama_memory_breakdown_data host;
    host.context = (5760 + 1440)*mib;
    llama_kv_tier::estimate_pin_budget(hp, 5760*mib, host);
    GGML_ASSERT(host.context_spillable == 0 && host.pin_reserve == 0);
    hp.budget.fit_kv_mib = 1024;
    llama_kv_tier::estimate_pin_budget(hp, 0, host);
    GGML_ASSERT(host.context_spillable == 0 && host.pin_reserve == 0);
    llama_kv_tier::estimate_pin_budget(hp, 5760*mib, host);
    GGML_ASSERT(host.context_spillable == 4736*mib && host.pin_reserve == 4768*mib);
    GGML_ASSERT(host.context == 7200*mib && host.total() == host.context);
    hp.budget.ram_reserve_mib = 6144;
    llama_kv_tier::estimate_pin_budget(hp, 512*mib, host);
    GGML_ASSERT(host.context_spillable == 0 && host.pin_reserve == 6816*mib);
    hp.budget.ram_reserve_mib = 1024;
#endif
    ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 1024, 256);
    llama_kv_tier tier(ctx.get(), hp);
    tier.set_moe(1024*mib);
    auto check = [&](size_t free_mib, bool hot, size_t allocated, size_t expected, const char * state) {
        available = free_mib*mib;
        snapshot.clear();
        GGML_ASSERT(tier.pinned_budget(allocated*mib, hot) == expected*mib);
        GGML_ASSERT(snapshot.find(std::string("state=") + state) != std::string::npos);
        snapshot.clear();
        GGML_ASSERT(tier.pinned_budget(allocated*mib, hot) == expected*mib);
        GGML_ASSERT(snapshot.empty());
    };
    check(2048, true, 0, 0, "no_gpu");
    ggml_backend_device dev = {};
    dev.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_GPU; };
    tier.track(&dev, 1024);
    check(2048, false, 0, 0, "no_hot_rows");
    check(0, true, 0, 0, "ram_unknown");
    check(1695, true, 0, 0, "low_ram");
    check(1696, true, 0, 32, "eligible");
    check(1536, true, 31, 31, "active");
    check(1535, true, 31, 0, "release_low_ram");
    hp.budget.pinned_mib = 0;
    check(2048, true, 0, 0, "disabled");
}

static void test_io(uint32_t batch_kib, bool mapped) {
    llama_hparams hp = {};
    hp.qsa_disk_batch_kib = batch_kib;
    hp.qsa_disk_mmap = mapped;
    hp.budget.ram_reserve_mib = 1024;
    available = 512*mib;
    constexpr size_t n = 2048;
    ggml_context_ptr ctx(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    auto * k = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 1024, n);
    auto * v = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 1024, n);
    llama_kv_tier tier(ctx.get(), hp);
    auto buf = tier.bind(ctx.get());
    std::vector<uint32_t> rows(n);
    std::iota(rows.begin(), rows.end(), 0);
    // The same logical rows can be next to unrelated pages in the file.
    for (size_t i = 0; i < n; ++i) {
        rows[i] = (i*257) % n;
    }
    auto row = [](ggml_tensor * t, size_t id) {
        return static_cast<uint8_t *>(t->data) + id*t->nb[1];
    };
    GGML_ASSERT(tier.begin(rows));
    for (size_t i = 0; i < n; ++i) {
        memset(row(k, i), i % 251, k->nb[1]);
        memset(row(v, i), 255 - i % 251, v->nb[1]);
    }
    GGML_ASSERT(tier.finish());
    auto sample = [&] {
        snapshot.clear();
        tier.log();
    };
    sample();
    const double pages = metric("write_pages=");
    GGML_ASSERT(pages > 1 && metric("append_pages=") == pages);
    GGML_ASSERT(batch_kib ? metric("write_calls=") < pages : metric("write_calls=") == pages);
    // A sparse query includes duplicates, padding, and rows already cached on the device or host.
    std::vector<int32_t> gpu(n, -1), tags(n, -1);
    gpu[256] = 0;
    tags[512] = 512;
    int32_t ids[] = { 0, 0, -1, 256, 512 };
    GGML_ASSERT(tier.load(k, v, ids, 5, gpu.data(), &tags));
    sample();
    GGML_ASSERT(metric("read_pages=") == 2);
    std::vector<int32_t> query(rows.rbegin(), rows.rend());
    GGML_ASSERT(tier.load(k, v, query.data(), query.size(), nullptr, nullptr));
    sample();
    GGML_ASSERT(metric("read_pages=") == pages);
    GGML_ASSERT(batch_kib ? metric("read_runs=") < pages : metric("read_runs=") == pages);
    GGML_ASSERT(mapped ? metric("mmap_bytes=") == metric("read_bytes=") : metric("mmap_bytes=") == 0);
    fprintf(stderr, "%s", snapshot.c_str());
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < k->nb[1]; ++j) {
            GGML_ASSERT(row(k, i)[j] == i % 251 && row(v, i)[j] == 255 - i % 251);
        }
    }
    // Overwrite an existing disk slot, then force a read through a new mapping.
    GGML_ASSERT(tier.begin({0, rows.back()}));
    memset(row(k, 0), 42, k->nb[1]);
    memset(row(v, 0), 43, v->nb[1]);
    GGML_ASSERT(tier.finish());
    GGML_ASSERT(tier.load(k, v, ids, 1, nullptr, nullptr));
    sample();
    GGML_ASSERT(metric("append_pages=") == pages && metric("write_pages=") == pages + 2);
    GGML_ASSERT(metric("read_pages=") == pages + 2);
    GGML_ASSERT(row(k, 0)[0] == 42 && row(v, 0)[0] == 43 && row(k, 1)[0] == 1);
    tier.clear();
}

int main() {
    test_cuda_placement();
    test_memory_budget();
    test_pin_budget();
    test_pin_chunks(8192, false);
    test_pin_chunks(2048, false);
    test_pin_chunks(2048, true);
    test_pin_chunks(0, false);
    test_io(0, false);
    test_io(256, false);
    test_io(256, true);
    llama_hparams hp = {};
    hp.budget.ram_reserve_mib = 1024;
    hp.budget.moe_guard_mib = 512;
    hp.budget.enabled = true;
    hp.qsa_prefetch_mib_s = 16;
    ggml_context_ptr ctx(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    auto * k = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 1024, 2048);
    auto * v = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I8, 1024, 2048);
    llama_kv_tier tier(ctx.get(), hp);
    auto buf = tier.bind(ctx.get());
    tier.remember_layer(1, k, v);
    const auto * layer = tier.recent(1);
    GGML_ASSERT(layer && layer->ids.empty() && !tier.recent(2));
    tier.set_moe(1024*mib);
    std::vector<uint32_t> rows(k->ne[1]);
    std::iota(rows.begin(), rows.end(), 0);
    auto write = [&](uint8_t value) {
        GGML_ASSERT(tier.begin(rows));
        memset(k->data, value, ggml_nbytes(k));
        memset(v->data, value + 1, ggml_nbytes(v));
        GGML_ASSERT(tier.finish());
    };
    auto sample = [&] {
        snapshot.clear();
        tier.log();
    };
    auto wait_for = [&](const char * key, double threshold) {
        for (int i = 0; i < 200; ++i) {
            sample();
            if (metric(key) >= threshold) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        fprintf(stderr, "%s", snapshot.c_str());
        GGML_ABORT("timeout waiting for %s", key);
    };

    write(17);
    sample();
    GGML_ASSERT(metric("cold=") > 1 && metric("read_bytes=") == 0);
    GGML_ASSERT(!tier.resident(*layer, 0) && tier.resident(*layer, 2047));
    // Free RAM covers the base reserve but not the expert allowance.
    available = 1408*mib;
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    sample();
    GGML_ASSERT(metric("promoted_bytes=") == 0);
    expert_io = true;
    available = 2048*mib;
    wait_for("moe_pauses=", 1);
    GGML_ASSERT(metric("promoted_bytes=") == 0);
    expert_io = false;
    // No foreground inference, polling only. All pages should return to RAM.
    wait_for("resident=", 4);
    GGML_ASSERT(metric("cold=") == 0 && metric("promoted_bytes=") > mib);
    int32_t ids[] = { 0, 2047, -1 };
    GGML_ASSERT(tier.load(k, v, ids, 3, nullptr, nullptr));
    GGML_ASSERT(layer->ids.size() == 3 && layer->ids[1] == 2047 && tier.resident(*layer, 0));
    sample();
    GGML_ASSERT(metric("useful_pages=") >= 2 && metric("read_bytes=") == 0);
    fprintf(stderr, "%s", snapshot.c_str());
    for (size_t i = 0; i < ggml_nbytes(k); ++i) {
        GGML_ASSERT(static_cast<uint8_t *>(k->data)[i] == 17);
        GGML_ASSERT(static_cast<uint8_t *>(v->data)[i] == 18);
    }

    tier.clear();
    GGML_ASSERT(layer->ids.empty() && !tier.resident(*layer, 0));
    available = 256*mib;
    write(33);
    // Only the first row has repeated demand. Keep the last row as the write frontier.
    for (int i = 0; i < 2; ++i) {
        GGML_ASSERT(tier.begin({2047}));
        GGML_ASSERT(tier.load(k, v, ids, 1, nullptr, nullptr));
        GGML_ASSERT(tier.finish());
        GGML_ASSERT(!tier.resident(*layer, 0));
    }
    GGML_ASSERT(tier.begin({2047}));
    available = 2048*mib;
    for (int i = 0; i < 200 && !tier.resident(*layer, 0); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    GGML_ASSERT(tier.resident(*layer, 0));
    // A slow prompt microbatch must not look like an idle server.
    std::this_thread::sleep_for(std::chrono::milliseconds(350));
    GGML_ASSERT(!tier.resident(*layer, 1024));
    GGML_ASSERT(tier.finish());
    wait_for("resident=", 0.5);
    tier.clear();
    write(71);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (size_t i = 0; i < ggml_nbytes(k); ++i) {
        GGML_ASSERT(static_cast<uint8_t *>(k->data)[i] == 71);
        GGML_ASSERT(static_cast<uint8_t *>(v->data)[i] == 72);
    }
    return 0;
}
