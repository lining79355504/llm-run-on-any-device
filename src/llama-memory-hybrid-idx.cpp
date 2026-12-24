#include "llama-memory-hybrid-idx.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

// Direct-mapped copies stay valid across device buffer changes. The host history is authoritative.
struct llama_memory_hybrid_idx::qsa_warm {
    ggml_backend_buffer_ptr buf;
    std::vector<int32_t> tags;
    uint64_t hits = 0, fills = 0;

    // Keep adjacent rows together. A few misses can otherwise fault in the entire host page.
    static constexpr size_t group = 256;
    struct frequency {
        uint32_t epoch = 0, count = 0;
    };
    std::vector<frequency> demand;
    uint32_t lookups = 0;

    uint32_t & score(int32_t id) {
        auto & f = demand[id/group];
        // Halve older counts every 65536 L1 misses.
        const uint32_t epoch = lookups >> 16;
        if (f.epoch != epoch) {
            f.count >>= std::min<uint32_t>(epoch - f.epoch, 31);
            f.epoch = epoch;
        }
        return f.count;
    }

    bool admit(int32_t id) {
        const int32_t old = tags[id % tags.size()];
        if (old < 0) {
            return true;
        }
        const uint32_t previous = score(old);
        return score(id) > previous + previous/4;
    }

    bool contains(int32_t id) const {
        return tags[id % tags.size()] == id;
    }

    char * ptr(size_t i, bool value, size_t kb, size_t vb) const {
        auto * base = static_cast<char *>(ggml_backend_buffer_get_base(buf.get()));
        return base + (value ? tags.size()*kb + i*vb : i*kb);
    }

    void insert(int32_t id, const ggml_tensor * k, const ggml_tensor * v) {
        const size_t i = id % tags.size();
        const size_t kb = k->nb[1], vb = v->nb[1];
        memcpy(ptr(i, false, kb, vb), static_cast<const char *>(k->data) + id*kb, kb);
        memcpy(ptr(i, true,  kb, vb), static_cast<const char *>(v->data) + id*vb, vb);
        tags[i] = id;
        ++fills;
    }
};

struct llama_memory_hybrid_idx::qsa_hot {
    ggml_tensor * k;
    ggml_tensor * v;
    ggml_backend_t backend = nullptr;
    char * staging = nullptr;
    bool staging_pinned = false;
    uint64_t pinned_upload_bytes = 0;
    ggml_backend_scatter_kv_rows_t scatter = nullptr;
    ggml_tensor * scratch = nullptr;
    llama_kv_tier * tier = nullptr;
    qsa_warm * warm = nullptr;
    std::vector<int32_t> insertions;

    const char * source(const ggml_tensor * t, int32_t id, bool value) const {
        if (warm && warm->contains(id)) {
            return warm->ptr(id % warm->tags.size(), value, k->nb[2], v->nb[2]);
        }
        return static_cast<const char *>(t->data) + id*t->nb[1];
    }

    std::vector<int32_t> slot;
    std::vector<int32_t> cell;
    std::vector<uint8_t> pinned;
    size_t next = 0;
    uint64_t hits = 0, misses = 0, evictions = 0, runs = 0, decode = 0;
    bool timing = false;
    uint64_t fills = 0, waits = 0;
    uint64_t packed_rows = 0, uploads = 0, scatters = 0, seeded = 0;
    int64_t prepare_us = 0, wait_us = 0;

    void invalidate(int32_t id) {
        if (slot[id] >= 0) {
            cell[slot[id]] = -1;
            slot[id] = -1;
        }
    }

    void reset() {
        for (int32_t id : cell) {
            if (id >= 0) {
                invalidate(id);
            }
        }
        next = 0;
    }

    size_t record_size() const {
        return sizeof(uint32_t) + k->nb[2] + v->nb[2];
    }

    void pack(const ggml_tensor * cold_k, const ggml_tensor * cold_v, size_t start, size_t count, size_t offset) {
        GGML_ASSERT(k->nb[2] == cold_k->nb[1] && v->nb[2] == cold_v->nb[1]);
        GGML_ASSERT(offset + count <= cell.size());
        char * dst = staging + offset*record_size();
        for (size_t i = start; i < start + count; ++i) {
            const uint32_t target = (uint32_t) i;
            memcpy(dst, &target, sizeof(target));
            dst += sizeof(target);
            for (const auto * cold : { cold_k, cold_v }) {
                const size_t bytes = cold->nb[1];
                memcpy(dst, source(cold, cell[i], cold == cold_v), bytes);
                dst += bytes;
            }
        }
    }

    void upload_packed(size_t count) {
        const size_t per_batch = ggml_nbytes(scratch)/record_size();
        GGML_ASSERT(per_batch > 0);
        for (size_t pos = 0; pos < count; pos += per_batch) {
            const size_t n = std::min(per_batch, count - pos);
            // The scatter runs on the upload stream before the next write to scratch.
            ggml_backend_tensor_set_async(backend, scratch, staging + pos*record_size(), 0, n*record_size());
            scatter(backend, k, v, scratch, n);
            ++uploads;
            ++scatters;
        }
        packed_rows += count;
        if (staging_pinned) {
            pinned_upload_bytes += count*(k->nb[2] + v->nb[2]);
        }
    }

    // CPU attention uses physical cell ids. Only a hot-cache miss needs the host page on GPU.
    static bool fetch(ggml_tensor * dst, llama_kv_tier * tier, const qsa_hot * cache) {
        const auto * ids = static_cast<const int32_t *>(dst->src[0]->data);
        if (!tier->load(dst->src[1], dst->src[2], ids, ggml_nelements(dst), cache ? cache->slot.data() : nullptr,
                cache && cache->warm ? &cache->warm->tags : nullptr)) {
            std::fill_n(static_cast<int32_t *>(dst->data), ggml_nelements(dst), -1);
            return false;
        }
        return true;
    }

    static void fetch_host(ggml_tensor * dst, int ith, int, void * data) {
        if (!ith && fetch(dst, static_cast<llama_kv_tier *>(data), nullptr)) {
            memcpy(dst->data, dst->src[0]->data, ggml_nbytes(dst));
        }
    }

    static void fill(ggml_tensor * dst, int ith, int, void * data) {
        if (ith != 0) {
            return;
        }
        auto & cache = *static_cast<qsa_hot *>(data);
        if (cache.tier && !fetch(dst, cache.tier, &cache)) {
            return;
        }
        const int64_t start_us = cache.timing ? ggml_time_us() : 0;
        const auto * ids = static_cast<const int32_t *>(dst->src[0]->data);
        auto * out = static_cast<int32_t *>(dst->data);
        const int64_t n = ggml_nelements(dst);
        auto & slot = cache.slot;
        auto & cell = cache.cell;
        auto & next = cache.next;
        const uint64_t before = cache.misses;
        ++cache.fills;
        cache.decode += dst->op_params[GGML_INTERNAL_OP_PARAMS] != 0;

        // Protect all hits before assigning any miss, including hits in later query groups.
        for (int64_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            GGML_ASSERT(id == -1 || (size_t) id < slot.size());
            if (id >= 0 && slot[id] >= 0) {
                cache.pinned[slot[id]] = 1;
            }
        }

        size_t start = 0, count = 0, packed = 0;
        bool contiguous = true;
        bool from_warm = false;
        cache.insertions.clear();
        auto flush = [&](bool last) {
            if (!count) {
                return;
            }
            ++cache.runs;
            // One destination range needs only two direct copies.
            if (cache.scatter && (!last || packed > 0)) {
                cache.pack(dst->src[1], dst->src[2], start, count, packed);
                packed += count;
                count = 0;
                return;
            }
            // With packing enabled, keep even a single pageable run on the pinned upload path.
            const bool stage_run = contiguous && !from_warm && cache.staging_pinned && cache.scatter;
            auto copy = [&](ggml_tensor * hot, const ggml_tensor * cold, char * staging) {
                const size_t bytes = hot->nb[2];
                GGML_ASSERT(bytes == cold->nb[1] && slot.size() == (size_t) cold->ne[1]);
                const char * src;
                if (contiguous) {
                    src = cache.source(cold, cell[start], hot == cache.v);
                    if (stage_run) {
                        memcpy(staging + start*bytes, src, count*bytes);
                        src = staging + start*bytes;
                    }
                } else {
                    for (size_t j = start; j < start + count; ++j) {
                        memcpy(staging + j*bytes, cache.source(cold, cell[j], hot == cache.v), bytes);
                    }
                    src = staging + start*bytes;
                }
                ggml_backend_tensor_set_async(cache.backend, hot, src, start*bytes, count*bytes);
            };
            copy(cache.k, dst->src[1], cache.staging);
            copy(cache.v, dst->src[2], cache.staging + ggml_nbytes(cache.k));
            if (contiguous ? (from_warm || stage_run) : cache.staging_pinned) {
                cache.pinned_upload_bytes += count*(cache.k->nb[2] + cache.v->nb[2]);
            }
            cache.uploads += 2;
            count = 0;
        };

        for (int64_t i = 0; i < n; ++i) {
            const int32_t id = ids[i];
            if (id < 0) {
                out[i] = -1;
                continue;
            }
            if (slot[id] < 0) {
                const size_t begin = next;
                while (cache.pinned[next]) {
                    next = (next + 1) % cell.size();
                    GGML_ASSERT(next != begin);
                }
                if (cell[next] >= 0) {
                    slot[cell[next]] = -1;
                    ++cache.evictions;
                }
                bool warm_hit = false;
                if (cache.warm) {
                    ++cache.warm->lookups;
                    ++cache.warm->score(id);
                    warm_hit = cache.warm->contains(id);
                    if (warm_hit) {
                        ++cache.warm->hits;
                    } else {
                        cache.insertions.push_back(id);
                    }
                }
                if (!count || start + count != next) {
                    flush(false);
                    start = next;
                    contiguous = true;
                    from_warm = warm_hit;
                } else if ((size_t) cell[start] + count != (size_t) id || from_warm != warm_hit ||
                           (warm_hit && id % cache.warm->tags.size() == 0)) {
                    contiguous = false;
                }
                ++count;
                ++cache.misses;
                slot[id] = (int32_t) next;
                cell[next] = id;
                cache.pinned[next] = 1;
                next = (next + 1) % cell.size();
            } else {
                ++cache.hits;
            }
            out[i] = slot[id];
        }
        flush(true);
        if (packed) {
            cache.upload_packed(packed);
        }
        const int64_t queued_us = cache.timing ? ggml_time_us() : 0;
        if (cache.misses != before) {
            // All layers share the staging buffer.
            ggml_backend_synchronize(cache.backend);
            ++cache.waits;
            if (cache.timing) {
                cache.wait_us += ggml_time_us() - queued_us;
            }
            // A colliding insertion may replace a source still in use by the upload stream.
            for (int32_t id : cache.insertions) {
                if (cache.warm->admit(id)) {
                    cache.warm->insert(id, dst->src[1], dst->src[2]);
                }
            }
        }
        cache.prepare_us += queued_us - start_us;
        for (int64_t i = 0; i < n; ++i) {
            if (out[i] >= 0) {
                cache.pinned[out[i]] = 0;
            }
        }
    }
};

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, rs_replay, offload, unified,
        filter_attn, filter_recr),
    hot_bufs(no_alloc),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        ggml_type type_idx = type_k;
        if (model.arch == LLM_ARCH_QWEN4EXP) {
            const char * value = std::getenv("LLAMA_QSA_INDEX_TYPE");
            if (value && std::strcmp(value, "same") != 0) {
                if (std::strcmp(value, "q4_0") == 0) {
                    type_idx = GGML_TYPE_Q4_0;
                } else if (std::strcmp(value, "q8_0") == 0) {
                    type_idx = GGML_TYPE_Q8_0;
                } else if (std::strcmp(value, "f16") == 0) {
                    type_idx = GGML_TYPE_F16;
                } else {
                    throw std::invalid_argument("LLAMA_QSA_INDEX_TYPE must be same, q4_0, q8_0 or f16");
                }
                if (model.hparams.indexer_head_size % ggml_blck_size(type_idx) != 0) {
                    throw std::invalid_argument("QSA indexer head size does not match the requested cache block size");
                }
            }
        }
        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells, type = %s\n", __func__, kv_size, ggml_type_name(type_idx));

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_idx, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_");
    }()) {
    const auto & hp = model.hparams;
    if (!hp.qsa_hot_rows) {
        return;
    }
    if (!mem_idx || !offload || v_trans || get_mem_attn()->get_n_stream() != 1) {
        LLAMA_LOG_WARN("%s: QSA hot rows need an index, KV offload, flash attention and one stream\n", __func__);
        return;
    }

    uint32_t capacity = std::min(kv_size, hp.qsa_hot_rows);
    auto * tier = get_mem_attn()->get_tier();
    if (tier) {
        std::map<ggml_backend_dev_t, size_t> row_bytes;
        for (uint32_t il : get_mem_attn()->get_layer_ids()) {
            if (hp.dsv4_compress_ratios[il]) {
                row_bytes[model.dev_layer(il)] += ggml_row_size(type_k, hp.n_embd_k_gqa(il)) + ggml_row_size(type_v, hp.n_embd_v_gqa(il));
            }
        }
        for (auto & [dev, bytes] : row_bytes) {
            const auto it = std::find_if(model.devices.begin(), model.devices.end(), [target = dev](const llama_device & d) { return d.dev == target; });
            tier->track(dev, bytes, it == model.devices.end() ? 0 : it->fit_target);
        }
        hot_model = &model;
        capacity = tier->hot_rows(0, capacity, true);
    }
    allocate_hot(model, capacity, type_k, type_v);
}

void llama_memory_hybrid_idx::use_host_rows() {
    hot_model = nullptr;
    warm.clear();
    pinned_stage.reset();
    pinned_bytes = 0;
    hot.clear();
    hot_bufs.bufs.clear();
    std::vector<char>().swap(hot_staging);
}

void llama_memory_hybrid_idx::defer_pinned(const char * reason) {
    pinned_retry = pinned_delay;
    pinned_delay = std::min(4096u, 2*pinned_delay);
    LLAMA_LOG_WARN("QSA pinned: reason=%s retry_after_ubatches=%u, using pageable host memory\n", reason, pinned_retry);
}

void llama_memory_hybrid_idx::update_pinned(size_t budget) {
    if (!budget) {
        if (pinned_bytes) {
            LLAMA_LOG_INFO("QSA pinned: releasing %.2f MiB under host memory pressure\n", pinned_bytes/1048576.0);
        }
        warm.clear();
        pinned_stage.reset();
        pinned_bytes = 0;
    } else if (!pinned_bytes && !hot.empty() && !pinned_unavailable) {
        // Use one host buffer type. Only that device's layers use it.
        auto * dev = hot_model->dev_layer(hot.begin()->first);
        auto * buft = ggml_backend_dev_host_buffer_type(dev);
        auto * reg = ggml_backend_dev_backend_reg(dev);
        const char * disabled = std::getenv("GGML_CUDA_NO_PINNED");
        if (reg && std::strcmp(ggml_backend_reg_name(reg), "CUDA") == 0 && disabled && std::atoi(disabled)) {
            pinned_unavailable = true;
            LLAMA_LOG_INFO("QSA pinned: reason=GGML_CUDA_NO_PINNED\n");
            return;
        }
        if (!buft || buft == ggml_backend_cpu_buffer_type()) {
            pinned_unavailable = true;
            LLAMA_LOG_INFO("QSA pinned: reason=unsupported device=%s\n", ggml_backend_dev_name(dev));
            return;
        }
        const char * failure = nullptr;
        auto allocate = [&](size_t n) {
            ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, n));
            if (!buf || ggml_backend_buffer_get_type(buf.get()) != buft) {
                failure = buf ? "pageable_fallback" : "allocation_failed";
                buf.reset();
            }
            return buf;
        };
        const size_t stage = hot_staging_size();
        if (stage <= budget/2) {
            pinned_stage = allocate(stage);
            if (pinned_stage) {
                pinned_bytes = stage;
            }
        }
        const size_t per_layer = (budget - pinned_bytes)/hot.size();
        for (auto & [il, layer] : hot) {
            if (hot_model->dev_layer(il) != dev) {
                continue;
            }
            const size_t row = layer->k->nb[2] + layer->v->nb[2];
            const size_t count = std::min(per_layer/row, layer->slot.size())/qsa_warm::group*qsa_warm::group;
            if (!count) {
                continue;
            }
            auto cache = std::make_unique<qsa_warm>();
            cache->buf = allocate(count*row);
            if (!cache->buf) {
                break;
            }
            cache->tags.resize(count, -1);
            cache->demand.resize((layer->slot.size() + qsa_warm::group - 1)/qsa_warm::group);
            pinned_bytes += count*row;
            warm[il] = std::move(cache);
        }
        if (!pinned_bytes) {
            defer_pinned(failure ? failure : "budget_too_small");
        } else {
            pinned_delay = 256;
            LLAMA_LOG_INFO("QSA pinned: allocated=%.2f MiB layers=%zu stage=%.2f MiB buffer=%s status=%s\n", pinned_bytes/1048576.0,
                    warm.size(), pinned_stage ? stage/1048576.0 : 0.0, ggml_backend_buft_name(buft), failure ? failure : "ok");
        }
    }
    const bool use_pinned_stage = pinned_stage && ggml_backend_buffer_get_size(pinned_stage.get()) >= hot_staging_size();
    for (auto & [il, cache] : hot) {
        const auto it = warm.find(il);
        cache->warm = it == warm.end() ? nullptr : it->second.get();
        if (cache->warm) {
            cache->insertions.reserve(cache->cell.size());
        }
        cache->staging = use_pinned_stage ? static_cast<char *>(ggml_backend_buffer_get_base(pinned_stage.get())) : hot_staging.data();
        cache->staging_pinned = use_pinned_stage;
    }
}

// After a resize all device slots are empty. Seed a bounded subset without any disk reads.
void llama_memory_hybrid_idx::seed_hot() {
    for (auto & [il, cache] : hot) {
        auto * l2 = cache->warm;
        const auto * recent = cache->tier->recent(il);
        if (!recent) {
            continue;
        }
        const size_t kb = cache->k->nb[2], vb = cache->v->nb[2];
        const size_t limit = std::min<size_t>(cache->cell.size()/4, 2048);
        auto * k = cache->staging;
        auto * v = k + ggml_nbytes(cache->k);
        size_t n = 0;
        for (int32_t id : recent->ids) {
            if (n == limit) {
                break;
            }
            if (id < 0 || cache->slot[id] >= 0) {
                continue;
            }
            if (!l2 || !l2->contains(id)) {
                if (!cache->tier->resident(*recent, id)) {
                    continue;
                }
                if (l2) {
                    l2->insert(id, recent->k, recent->v);
                }
            }
            memcpy(k + n*kb, cache->source(recent->k, id, false), kb);
            memcpy(v + n*vb, cache->source(recent->v, id, true), vb);
            cache->cell[n] = id;
            cache->slot[id] = (int32_t) n++;
        }
        if (n) {
            ggml_backend_tensor_set(cache->k, k, 0, n*kb);
            ggml_backend_tensor_set(cache->v, v, 0, n*vb);
            cache->next = n;
            cache->seeded += n;
        }
    }
}

bool llama_memory_hybrid_idx::rebalance_hot(ggml_backend_sched_t sched) {
    if (!hot_model) {
        return false;
    }
    auto * kv = get_mem_attn();
    const uint32_t current = hot.empty() ? 0 : (uint32_t) hot.begin()->second->k->ne[2];
    const uint32_t requested = std::min(kv->get_size(), hot_model->hparams.qsa_hot_rows);
    const uint32_t target = kv->get_tier()->hot_rows(current, requested, false);
    if (pinned_retry) {
        --pinned_retry;
    }
    const size_t budget = pinned_unavailable || pinned_retry ? 0 : kv->get_tier()->pinned_budget(pinned_bytes, target > 0);
    auto refresh_pinned = [&]() {
        try {
            update_pinned(budget);
        } catch (const std::bad_alloc &) {
            update_pinned(0);
            defer_pinned("host_allocation_failed");
        }
    };
    if (target == current) {
        if (budget != pinned_bytes && (!budget || current)) {
            refresh_pinned();
        }
        return false;
    }

    // No graph may still read the old slots. The caller invalidates graph reuse.
    ggml_backend_sched_synchronize(sched);
    ggml_backend_sched_reset(sched);
    log_hot_stats();
    hot.clear();
    hot_bufs.bufs.clear();
    std::vector<char>().swap(hot_staging);
    allocate_hot(*hot_model, target, kv->type_k(), kv->type_v());
    if (hot_model) {
        refresh_pinned();
        if (target > current) {
            seed_hot();
        }
    }
    return true;
}

void llama_memory_hybrid_idx::allocate_hot(const llama_model & model, uint32_t capacity, ggml_type type_k, ggml_type type_v) {
    if (!capacity) {
        LLAMA_LOG_WARN("QSA tier: insufficient VRAM for hot rows, using host row attention\n");
        return;
    }
    const auto & hp = model.hparams;
    const uint32_t kv_size = get_mem_attn()->get_size();
    const bool no_alloc = hot_bufs.no_alloc;
    auto * tier = get_mem_attn()->get_tier();
    try {
        std::map<ggml_backend_dev_t, ggml_tensor *> scratch;
        for (uint32_t il : get_mem_attn()->get_layer_ids()) {
            auto * dev = model.dev_layer(il);
            if (!hp.dsv4_compress_ratios[il] || (model.n_gpu_layers() && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU)) {
                continue;
            }
            ggml_context_ptr ctx(ggml_init({ 3*ggml_tensor_overhead(), nullptr, true }));
            if (!ctx) {
                throw std::runtime_error("failed to create QSA hot cache context");
            }
            auto & layer = hot[il];
            layer = std::make_unique<qsa_hot>();
            layer->tier = tier;
            layer->timing = hp.qsa_log_every != 0;
            layer->k = ggml_new_tensor_3d(ctx.get(), type_k, hp.n_embd_head_k(il), hp.n_head_kv(il), capacity);
            layer->v = ggml_new_tensor_3d(ctx.get(), type_v, hp.n_embd_head_v(il), hp.n_head_kv(il), capacity);
            ggml_format_name(layer->k, "cache_hot_k_l%u", il);
            ggml_format_name(layer->v, "cache_hot_v_l%u", il);
            constexpr size_t pack_limit = 4*1024*1024;
            if (hp.qsa_hot_pack && layer->k->nb[2] % 4 == 0 && layer->v->nb[2] % 4 == 0 && layer->record_size() <= pack_limit) {
                auto * reg = ggml_backend_dev_backend_reg(dev);
                if (reg) {
                    layer->scatter = (ggml_backend_scatter_kv_rows_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_scatter_kv_rows");
                }
                if (layer->scatter) {
                    auto *& buf = scratch[dev];
                    if (!buf) {
                        buf = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, pack_limit);
                        ggml_set_name(buf, "cache_hot_pack");
                    }
                    layer->scratch = buf;
                }
            }
            hot_bufs.emplace(std::move(ctx), ggml_backend_dev_buffer_type(dev), "QSA hot KV");
            if (!no_alloc) {
                layer->slot.resize(kv_size, -1);
                layer->cell.resize(capacity, -1);
                layer->pinned.resize(capacity);
            }
            LLAMA_LOG_INFO("%s: QSA hot layer %u on %s, %u rows, %.2f MiB, %u history rows on CPU, pack=%d\n", __func__, il,
                    ggml_backend_dev_name(dev), capacity, (ggml_nbytes(layer->k) + ggml_nbytes(layer->v))/1048576.0, kv_size, layer->scatter != nullptr);
        }
        if (hot.empty()) {
            LLAMA_LOG_WARN("%s: no QSA layers assigned to a GPU, using host KV\n", __func__);
        } else if (!no_alloc) {
            hot_staging.resize(hot_staging_size());
            for (auto & entry : hot) {
                entry.second->staging = hot_staging.data();
            }
        }
    } catch (const std::exception & e) {
        if (!tier) {
            throw;
        }
        use_host_rows();
        LLAMA_LOG_WARN("QSA tier: %s, using host row attention\n", e.what());
    }
}

size_t llama_memory_hybrid_idx::hot_staging_size() const {
    size_t size = 0;
    for (const auto & entry : hot) {
        const auto & layer = *entry.second;
        const size_t extra = layer.scatter ? layer.k->ne[2]*sizeof(uint32_t) : 0;
        size = std::max(size, ggml_nbytes(layer.k) + ggml_nbytes(layer.v) + extra);
    }
    return size;
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // the graph reserve is too small for this batch: the context runs a memory update, which reserves again, then retries
        if (kpool_shared_update(ubatches)) {
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (data) {
        for (auto & entry : hot_bufs) {
            ggml_backend_buffer_clear(entry.second.get(), 0);
        }
        std::fill(hot_staging.begin(), hot_staging.end(), 0);
        if (pinned_stage) {
            ggml_backend_buffer_clear(pinned_stage.get(), 0);
        }
        for (auto & entry : warm) {
            ggml_backend_buffer_clear(entry.second->buf.get(), 0);
        }
    }

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    for (auto & entry : hot) {
        entry.second->reset();
    }
    for (auto & entry : warm) {
        auto & cache = *entry.second;
        std::fill(cache.tags.begin(), cache.tags.end(), -1);
        std::fill(cache.demand.begin(), cache.demand.end(), qsa_warm::frequency{});
    }
    if (auto * tier = get_mem_attn()->get_tier()) {
        tier->forget_selection();
    }
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    for (auto & [buft, size] : hot_bufs.memory_breakdown()) {
        mb[buft] += size;
    }
    if (pinned_bytes) {
        mb[ggml_backend_cpu_buffer_type()] += pinned_bytes;
        for (const auto & entry : warm) {
            mb[ggml_backend_cpu_buffer_type()] += sizeof(int32_t)*entry.second->tags.capacity() +
                    sizeof(qsa_warm::frequency)*entry.second->demand.capacity();
        }
    }
    if (!hot.empty()) {
        mb[ggml_backend_cpu_buffer_type()] += hot_staging_size();
    }
    for (auto & entry : hot) {
        const size_t capacity = entry.second->k->ne[2];
        mb[ggml_backend_cpu_buffer_type()] += sizeof(int32_t)*(capacity + get_mem_attn()->get_size() + entry.second->insertions.capacity()) + capacity;
    }

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
};

namespace {

bool kpool_fast_path() {
    static const bool enabled = [] {
        const char * env = std::getenv("LLAMA_QSA_POOL_FAST");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

// The last padded pool is always unused.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

void llama_memory_hybrid_idx::log_hot_stats() const {
    if (auto * tier = get_mem_attn()->get_tier()) {
        tier->log();
        uint64_t hits = 0, fills = 0, seeded = 0, pinned_upload = 0;
        for (const auto & entry : warm) {
            hits += entry.second->hits;
            fills += entry.second->fills;
        }
        for (const auto & entry : hot) {
            seeded += entry.second->seeded;
            pinned_upload += entry.second->pinned_upload_bytes;
        }
        LLAMA_LOG_INFO("QSA pinned total: pinned_bytes=%zu l2_hits=%" PRIu64 " l2_fills=%" PRIu64 " seeded_rows=%" PRIu64 " pinned_upload_bytes=%" PRIu64 "\n",
                pinned_bytes, hits, fills, seeded, pinned_upload);
    }
    if (hot.empty()) {
        return;
    }
    uint64_t hits = 0, misses = 0, evictions = 0, copied = 0, reused = 0;
    uint64_t fills = 0, single = 0, uploads = 0, waits = 0, packed_rows = 0, scatters = 0;
    int64_t prepare_us = 0, wait_us = 0;
    for (const auto & entry : hot) {
        const auto & layer = *entry.second;
        const size_t bytes = layer.k->nb[2] + layer.v->nb[2];
        hits += layer.hits;
        misses += layer.misses;
        evictions += layer.evictions;
        copied += layer.misses*bytes;
        reused += layer.hits*bytes;
        fills += layer.fills;
        single += layer.decode;
        uploads += layer.uploads;
        packed_rows += layer.packed_rows;
        scatters += layer.scatters;
        waits += layer.waits;
        prepare_us += layer.prepare_us;
        wait_us += layer.wait_us;
    }
    if (hits + misses) {
        LLAMA_LOG_INFO("QSA hot total: hits=%" PRIu64 " misses=%" PRIu64 " hit=%.2f%% evictions=%" PRIu64 " copied_bytes=%" PRIu64 " reused_bytes=%" PRIu64 "\n",
                hits, misses, 100.0*hits/(hits + misses), evictions, copied, reused);
        LLAMA_LOG_INFO("QSA hot timing: multi_fills=%" PRIu64 " single_fills=%" PRIu64 " copies=%" PRIu64 " scatters=%" PRIu64
                " slot_bytes=%" PRIu64 " waits=%" PRIu64 " plan_submit_ms=%.3f wait_ms=%.3f\n",
                fills - single, single, uploads, scatters, packed_rows*uint64_t(sizeof(uint32_t)), waits, prepare_us/1000.0, wait_us/1000.0);
    } else {
        LLAMA_LOG_INFO("QSA hot total: no hot row lookups yet\n");
    }
}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() {
    for (auto & [il, layer] : hot) {
        if (!hot_bufs.no_alloc) {
            LLAMA_LOG_INFO("QSA hot layer %d: hits=%" PRIu64 " misses=%" PRIu64 " evictions=%" PRIu64 " runs=%" PRIu64 " copied_bytes=%" PRIu64 " decode=%" PRIu64 "\n",
                    il, layer->hits, layer->misses, layer->evictions, layer->runs, layer->misses*(layer->k->nb[2] + layer->v->nb[2]), layer->decode);
        }
    }
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update() {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp.empty() && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end(); ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp.size();
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp.end());
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp.empty() ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells in sequence order, whatever their positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    return lay;
}

uint32_t llama_memory_hybrid_idx::kpool_n_max() const {
    const uint64_t n_pool_stream = mem_idx->get_size() / get_kpool();
    GGML_ASSERT(n_pool_stream * mem_idx->get_n_seq_max() <= UINT32_MAX - 64);

    return (uint32_t) (n_pool_stream * (kpool_shared ? mem_idx->get_n_seq_max() : mem_idx->get_n_stream()));
}

bool llama_memory_hybrid_idx::kpool_shared_update(const std::vector<llama_ubatch> & ubatches) {
    // only a unified cache shares cells between sequences
    if (!mem_idx || get_kpool() == 0 || kpool_shared || mem_idx->get_n_stream() != 1) {
        return false;
    }

    const auto & cells = mem_idx->get_cells(0);

    std::array<uint32_t, LLAMA_MAX_SEQ> n_cells;
    uint64_t n_cells_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        n_cells[s] = (uint32_t) cells.seq_pos_get(s).size();
        n_cells_all += n_cells[s];
    }

    bool shared = n_cells_all > cells.get_used();
    for (const auto & ubatch : ubatches) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                n_cells[ubatch.seq_id[i][k]]++;
            }
            shared = shared || ubatch.n_seq_id[i] > 1;
        }
    }

    // without shared cells the pools cannot pass the bound, a batch that does not fit fails in prepare
    if (!shared) {
        return false;
    }

    uint64_t n_pool = 0;
    for (const uint32_t n : n_cells) {
        n_pool += n / get_kpool();
    }

    if (n_pool <= kpool_n_max()) {
        return false;
    }

    const uint32_t n_pool_max = kpool_n_max();

    kpool_shared = true;
    kpool_stale  = true;

    LLAMA_LOG_INFO("%s: sequences share cells, the graph reserve grows from %u to %u pools\n", __func__, n_pool_max, kpool_n_max());

    return true;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        st.n_pool_real = std::max(st.n_pool_real, mem->kpool_n_max());
        st.n_pool_ub   = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)),
    reserve_stale(mem->kpool_reserve_stale()) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    if (reserve_stale) {
        mem->kpool_reserve_done();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        // This batch can overwrite a cached cell even if attention falls back to the CPU.
        for (auto & entry : mem->hot) {
            for (uint32_t id : sinfos_kpool[i_cur].idxs[0]) {
                entry.second->invalidate(id);
            }
        }
        for (auto & entry : mem->warm) {
            auto & tags = entry.second->tags;
            for (uint32_t id : sinfos_kpool[i_cur].idxs[0]) {
                auto & tag = tags[id % tags.size()];
                if (tag == (int32_t) id) {
                    tag = -1;
                }
            }
        }
        mem->kpool_layout_update();
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

llama_memory_status llama_memory_hybrid_idx_context::get_status() const {
    const llama_memory_status res = llama_memory_hybrid_context::get_status();

    // a new pool bound is an update: the context reserves its worst-case graph again after it
    if (res == LLAMA_MEMORY_STATUS_NO_UPDATE && reserve_stale) {
        return LLAMA_MEMORY_STATUS_SUCCESS;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

void llama_memory_hybrid_idx_context::log_qsa(const llama_ubatch & ubatch, ggml_backend_sched_t sched, ggml_cgraph * gf) const {
    if (!kpool_track() || !mem->get_kpool_by_order()) {
        return;
    }
    const uint32_t i = ubatch.n_tokens - 1;
    const auto & sinfo = sinfos_kpool[i_cur];
    const auto & sq = mem->kpool_layout_get().seqs[ubatch.seq_id[i][0]];
    const int64_t rank = kpool_rank(sq.cells, ubatch.pos[i], sinfo.idxs[i / sinfo.size()][i % sinfo.size()]);
    if (rank < 0) {
        return;
    }
    const uint32_t visible = (uint32_t) (rank + 1);
    const uint32_t block = mem->get_kpool();
    const uint32_t pools = std::min(visible/block, mem->hparams_idx.indexer_top_k/block);
    const uint32_t selected = pools*block + visible%block;

    struct placement {
        int gpu = 0, total = 0;
    } fa, rows, index, moe;
    struct row_stats {
        int64_t slots = 0, queries = 0;
    } device, host;
    for (int j = 0; j < ggml_graph_n_nodes(gf); ++j) {
        auto * node = ggml_graph_node(gf, j);
        if (node->op != GGML_OP_FLASH_ATTN_EXT && node->op != GGML_OP_LIGHTNING_INDEXER && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        auto * backend = ggml_backend_sched_get_tensor_backend(sched, node);
        const bool gpu = backend && ggml_backend_dev_type(ggml_backend_get_device(backend)) == GGML_BACKEND_DEVICE_TYPE_GPU;
        auto count = [gpu](placement & p) { p.gpu += gpu; ++p.total; };
        if (node->op == GGML_OP_FLASH_ATTN_EXT) {
            count(fa);
            if (node->src[5]) {
                count(rows);
                auto & stats = gpu ? device : host;
                stats.slots = std::max(stats.slots, ggml_nelements(node->src[5]));
                stats.queries = std::max(stats.queries, node->src[0]->ne[1]*node->src[0]->ne[3]);
            }
        } else if (node->op == GGML_OP_LIGHTNING_INDEXER) {
            count(index);
        } else {
            count(moe);
        }
    }
    if (index.total == 0) {
        return;
    }
    const int64_t capacity = mem->hot.empty() ? 0 : mem->hot.begin()->second->k->ne[2];
    // CPU-only layers retain their unsplit lists even when GPU layers fit in chunks.
    const auto & stats = rows.gpu ? device : host;
    const int64_t bound = std::min<int64_t>(stats.slots, qsa_cell_bound());
    const char * hot = !mem->hparams_idx.qsa_hot_rows ? "off" : !capacity ? "unavailable" :
            !rows.total ? "no_row_list" : bound > capacity ? "cpu_over_capacity" : "fits";
    LLAMA_LOG_INFO("QSA sample: ubatch=%u seq=%d last_visible=%u blocks=%u/%u tail=%u logical_selected=%u skipped=%.2f%% "
            "gpu_nodes/total: FA=%d/%d rows=%d/%d index=%d/%d MM_ID=%d/%d list_slots=%" PRId64 " hot=%s bound=%" PRId64 " capacity=%" PRId64 " max_chunk_queries=%" PRId64 " cell_bound=%u host_list_slots=%" PRId64 "\n",
            ubatch.n_tokens, ubatch.seq_id[i][0], visible, pools, visible/block, visible%block, selected, 100.0*(visible - selected)/visible,
            fa.gpu, fa.total, rows.gpu, rows.total, index.gpu, index.total, moe.gpu, moe.total, stats.slots, hot, bound, capacity, stats.queries, qsa_cell_bound(), host.slots);
}

bool llama_memory_hybrid_idx_context::finish_tier() const {
    auto * tier = mem->get_mem_attn()->get_tier();
    return !tier || tier->finish();
}

uint32_t llama_memory_hybrid_idx_context::qsa_cell_bound() const {
    // Groups can repeat the same cell. The padded physical range bounds all distinct ids
    // and is already part of the graph reuse check. Reserve still sees the full cache.
    const auto & hp = mem->hparams_idx;
    return hp.qsa_hot_split && hp.qsa_active_bound ? get_idx()->get_n_kv() : mem->get_mem_attn()->get_size();
}

uint32_t llama_memory_hybrid_idx_context::qsa_prompt_group() const {
    const auto & hp = mem->hparams_idx;
    const int64_t capacity = mem->hot.empty() ? 0 : mem->hot.begin()->second->k->ne[2];
    if (!hp.qsa_hot_split || !capacity || capacity >= qsa_cell_bound()) {
        return 8;
    }
    const int64_t block = hp.indexer_kpool;
    const int64_t pools = get_n_kpool();
    const int64_t picks = std::min(pools, hp.indexer_top_k/block);
    for (uint32_t n = 8; n > 0; --n) {
        const int64_t slots = hp.qsa_compact_rows ?
                GGML_PAD(std::min(pools, n*picks)*block + n*(block - 1), 256) :
                n*GGML_PAD(picks*block + block - 1, 256);
        if (slots <= capacity) {
            return n;
        }
    }
    return 8; // no group fits, keep the normal CPU layout
}

int64_t llama_memory_hybrid_idx_context::qsa_chunk_groups(int32_t il, const ggml_tensor * rows) const {
    const int64_t groups = rows->ne[1];
    const auto it = mem->hot.find(il);
    if (!mem->hparams_idx.qsa_hot_split || it == mem->hot.end()) {
        return groups;
    }
    const int64_t capacity = it->second->k->ne[2];
    if (capacity >= qsa_cell_bound() || ggml_nelements(rows) <= capacity) {
        return groups;
    }
    const int64_t step = capacity/rows->ne[0];
    // Bound graph size. An oversized uncut list uses host K/V in prepare_qsa.
    return step*mem->hparams_idx.qsa_max_chunks >= groups ? step : groups;
}

ggml_backend_t llama_memory_hybrid_idx_context::prepare_qsa(const llm_graph_context & g, int32_t il,
        ggml_tensor * k_write, ggml_tensor * v_write, ggml_tensor *& k, ggml_tensor *& v, ggml_tensor *& rows) const {
    auto host_attention = [&]() {
        auto * tier = mem->get_mem_attn()->get_tier();
        if (tier && rows) {
            ggml_tensor * args[] = { rows, k_write, v_write };
            rows = ggml_custom_4d(g.ctx0, GGML_TYPE_I32, rows->ne[0], rows->ne[1], 1, 1, args, 3,
                    llama_memory_hybrid_idx::qsa_hot::fetch_host, 1, tier);
            ggml_backend_sched_set_tensor_backend(g.sched, rows, g.backend_cpu);
            g.cb(rows, "qsa_host_rows", il);
        }
        return g.backend_cpu;
    };
    const auto it = mem->hot.find(il);
    if (!rows || it == mem->hot.end()) {
        return host_attention();
    }

    auto & cache = *it->second;
    if (std::min<int64_t>(ggml_nelements(rows), qsa_cell_bound()) > cache.k->ne[2]) {
        return host_attention();
    }

    cache.backend = nullptr;
    for (int i = 0; i < ggml_backend_sched_get_n_backends(g.sched); ++i) {
        auto * backend = ggml_backend_sched_get_backend(g.sched, i);
        if (ggml_backend_get_device(backend) == g.model.dev_layer(il)) {
            cache.backend = backend;
            break;
        }
    }
    if (!cache.backend) {
        return host_attention();
    }

    // The writes are dependencies. The attention consumes the new list on the same backend stream as the fills.
    ggml_tensor * args[] = { rows, k_write, v_write };
    rows = ggml_custom_4d(g.ctx0, GGML_TYPE_I32, rows->ne[0], rows->ne[1], 1, 1, args, 3,
            llama_memory_hybrid_idx::qsa_hot::fill, 1, &cache);
    rows->op_params[GGML_INTERNAL_OP_PARAMS] = g.ubatch.n_tokens == 1;
    ggml_backend_sched_set_tensor_backend(g.sched, rows, g.backend_cpu);
    g.cb(rows, "qsa_hot_rows", il);
    k = cache.k;
    v = cache.v;
    return cache.backend;
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    // Only different sequences in the same stream can share a representative.
    const bool may_share = idx->get_n_stream() == 1 && lay.seqs[ubatch.seq_id[0][0]].pools.size() != lay.n_pool_real;
    const bool track_reps = may_share || !kpool_fast_path();
    st.rep_gen.resize(track_reps ? (size_t) kv_size*idx->get_n_stream() : 0, 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq = lay.seqs[s];
        auto & flag = st.is_new[pool_start[s] + k];
        auto & stamp = track_reps ? st.rep_gen[(size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second] : flag;
        if (stamp != st.generation) {
            stamp = st.generation;
            flag  = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max = mem->kpool_n_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_ub);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t> seq_pool_start(LLAMA_MAX_SEQ, 0);
    uint32_t n_pool_real = 0;

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // With one sequence, the first member of a complete pool is never a representative.
    const auto & first = lay.seqs[ubatch->seq_id[0][0]];
    const bool pad_members = kpool_fast_path() && first.pools.size() == st.n_pool_real && n_new_g - n_new <= first.pools.size() && kpool > 1;
    const int64_t n_cells = (int64_t) kv_size*n_stream_kv;
    std::vector<uint8_t> is_rep(n_new_g > n_new && !pad_members ? n_cells : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = n_pool_real;

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // The pooled key lives in the last member's row.
            const uint32_t rep = sq.cells[j + kpool - 1].second;
            if (!is_rep.empty()) {
                is_rep[gcell(sq, rep)] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = gcell(sq, rep);
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = n_pool_real++;
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) gcell(sq, rep);
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }
        }
    }
    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && n_pool_real == st.n_pool_ub);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            if (pad_members) {
                pad_cell = gcell(first, first.cells[first.pools[i - n_new]].second);
            } else {
                while (pad_cell < n_cells && is_rep[pad_cell]) {
                    ++pad_cell;
                }
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            const auto & sq = lay.seqs[s];
            const uint32_t p0 = seq_pool_start[s];
            const uint32_t nv = by_order ? std::min((uint32_t) sq.pools.size(), (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j + kpool - 1].first; }) - sq.pools.begin());
            std::fill(row, row + p0, drop);
            std::fill(row + p0, row + p0 + nv, keep);
            std::fill(row + p0 + nv, row + n_pool, drop);

            // Only boost complete, visible blocks. The attention mask itself stays binary.
            if (mem->get_kpool_pin_edges() && nv > 0) {
                row[p0] = row[p0 + nv - 1] = llama_cast<T>(INFINITY);
            }

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
}
