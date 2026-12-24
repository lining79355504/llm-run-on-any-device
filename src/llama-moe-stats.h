#pragma once

#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-impl.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <numeric>
#include <string>
#include <vector>

class llama_moe_stats {
    struct layer {
        uint64_t rows = 0;
        uint64_t invalid = 0;
        std::vector<uint64_t> counts;
    };

    struct phase {
        uint64_t tokens = 0;
        uint64_t reported = 0;
        std::vector<layer> layers;
    };

    struct selection {
        uint32_t il;
        size_t rows;
        size_t k;
    };

    phase prefill, decode;
    const uint32_t experts, every, top;
    const bool full;
    inline static std::atomic<uint64_t> next_id{0};
    const uint64_t ctx = ++next_id;
    uint64_t snapshot = 0;

    // These buffers outlive the graph and are reused after synchronization.
    std::vector<int32_t> ids;
    std::vector<selection> selections;
    std::vector<llama_moe_phase> phases, outputs;

    void report(phase & p, const char * name) {
        if (p.tokens == p.reported) {
            return;
        }
        p.reported = p.tokens;
        ++snapshot;
        const auto active_layers = std::count_if(p.layers.begin(), p.layers.end(), [](const layer & l) { return l.rows > 0; });
        LLAMA_LOG_INFO("MoE routes: ctx=%" PRIu64 " snap=%" PRIu64 " phase=%s tokens=%" PRIu64 " layers=%u experts=%u full=%d\n",
                ctx, snapshot, name, p.tokens, (unsigned) active_layers, experts, (int) full);
        for (uint32_t il = 0; il < p.layers.size(); ++il) {
            const auto & l = p.layers[il];
            if (!l.rows) {
                continue;
            }
            const auto & counts = l.counts;
            std::vector<uint32_t> rank(experts);
            std::iota(rank.begin(), rank.end(), 0);
            std::sort(rank.begin(), rank.end(), [&](uint32_t a, uint32_t b) {
                return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
            });
            std::vector<uint64_t> cumulative;
            std::string hot;
            uint64_t picks = 0;
            for (uint32_t id : rank) {
                if (!counts[id]) {
                    break;
                }
                picks += counts[id];
                cumulative.push_back(picks);
                if (cumulative.size() <= top) {
                    if (!hot.empty()) {
                        hot += ',';
                    }
                    hot += std::to_string(id) + ":" + std::to_string(counts[id]);
                }
            }
            auto coverage = [&](size_t n) {
                return picks ? 100.0*cumulative[std::min(n, cumulative.size()) - 1]/picks : 0.0;
            };
            auto needed = [&](uint32_t percent) -> unsigned {
                const uint64_t target = (picks/100)*percent + ((picks%100)*percent + 99)/100;
                return picks ? 1 + (unsigned) (std::lower_bound(cumulative.begin(), cumulative.end(), target) - cumulative.begin()) : 0;
            };
            LLAMA_LOG_INFO("MoE hot: ctx=%" PRIu64 " snap=%" PRIu64 " phase=%s layer=%u rows=%" PRIu64 " picks=%" PRIu64
                           " invalid=%" PRIu64 " active=%zu top8=%.2f%% top16=%.2f%% top32=%.2f%% n50=%u n80=%u n90=%u top=%s\n",
                    ctx, snapshot, name, il, l.rows, picks, l.invalid, cumulative.size(), coverage(8), coverage(16),
                    coverage(32), needed(50), needed(80), needed(90), hot.c_str());
            if (full) {
                std::string histogram;
                for (uint64_t count : counts) {
                    if (!histogram.empty()) {
                        histogram += ',';
                    }
                    histogram += std::to_string(count);
                }
                LLAMA_LOG_INFO("MoE counts: ctx=%" PRIu64 " snap=%" PRIu64 " layer=%u counts=%s\n",
                        ctx, snapshot, il, histogram.c_str());
            }
        }
    }

public:
    llama_moe_stats(uint32_t layers, uint32_t experts, uint32_t every, uint32_t top, bool full) :
            experts(experts), every(every), top(top), full(full) {
        prefill.layers.resize(layers);
        decode.layers.resize(layers);
        LLAMA_LOG_INFO("MoE routes: enabled ctx=%" PRIu64 " every=%u top=%u full=%d experts=%u\n",
                ctx, every, top, (int) full, experts);
    }

    bool pending() const { return !selections.empty(); }

    void queue(ggml_backend_sched_t sched, const std::vector<ggml_tensor *> & routes,
               const llama_batch_ext & batch, const llama_ubatch & ubatch) {
        GGML_ASSERT(!pending());
        GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens && ubatch.output);
        GGML_ASSERT(routes.size() == prefill.layers.size());
        phases.clear();
        outputs.clear();
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const auto idx = ubatch.data->batch_idxs[i];
            GGML_ASSERT(idx >= 0 && (size_t) idx < batch.tokens.size());
            auto tag = batch.tokens[idx].moe_phase;
            if (tag == LLAMA_MOE_PHASE_AUTO) {
                tag = batch.tokens.size() == 1 ? LLAMA_MOE_PHASE_DECODE : LLAMA_MOE_PHASE_PREFILL;
            }
            phases.push_back(tag);
            if (ubatch.output[i]) {
                outputs.push_back(tag);
            }
        }
        if (std::all_of(phases.begin(), phases.end(), [](llama_moe_phase tag) { return tag == LLAMA_MOE_PHASE_SKIP; })) {
            return;
        }
        size_t size = 0;
        for (uint32_t il = 0; il < routes.size(); ++il) {
            auto * t = routes[il];
            if (!t) {
                continue;
            }
            GGML_ASSERT(t->type == GGML_TYPE_I32 && ggml_is_contiguous(t) && ggml_is_matrix(t));
            GGML_ASSERT(t->ne[0] > 0 && t->ne[0] <= experts && t->ne[1] > 0 && t->ne[1] <= ubatch.n_tokens);
            GGML_ASSERT((uint64_t) ggml_nelements(t) <= ids.max_size() - size);
            selections.push_back({il, (size_t) t->ne[1], (size_t) t->ne[0]});
            size += (size_t) ggml_nelements(t);
        }
        ids.resize(size);
        size_t offset = 0;
        for (const auto & s : selections) {
            auto * t = routes[s.il];
            auto * backend = ggml_backend_sched_get_tensor_backend(sched, t);
            GGML_ASSERT(backend != nullptr);
            ggml_backend_tensor_get_async(backend, t, ids.data() + offset, 0, ggml_nbytes(t));
            offset += s.rows*s.k;
        }
    }

    // Call only after the scheduler has finished the asynchronous reads.
    void collect() {
        if (!pending()) {
            return;
        }
        const auto n_pp = std::count(phases.begin(), phases.end(), LLAMA_MOE_PHASE_PREFILL);
        const auto n_tg = std::count(phases.begin(), phases.end(), LLAMA_MOE_PHASE_DECODE);
        prefill.tokens += n_pp;
        decode.tokens += n_tg;
        size_t offset = 0;
        for (const auto & s : selections) {
            // The final FFN can be cropped to the output rows, in ubatch order.
            const auto & tags = s.rows == phases.size() ? phases : outputs;
            GGML_ASSERT(s.rows == tags.size());
            for (auto tag : tags) {
                if (tag != LLAMA_MOE_PHASE_SKIP) {
                    auto & l = (tag == LLAMA_MOE_PHASE_PREFILL ? prefill : decode).layers[s.il];
                    if (l.counts.empty()) {
                        l.counts.resize(experts);
                    }
                    ++l.rows;
                    for (size_t j = 0; j < s.k; ++j) {
                        const uint32_t id = ids[offset + j];
                        if (id < experts) {
                            ++l.counts[id];
                        } else {
                            ++l.invalid;
                        }
                    }
                }
                offset += s.k;
            }
        }
        selections.clear();
        if (!n_pp || prefill.tokens - prefill.reported >= every) {
            report(prefill, "prefill");
        }
        if (!n_tg || decode.tokens - decode.reported >= every) {
            report(decode, "decode");
        }
    }

    void flush() {
        report(prefill, "prefill");
        report(decode, "decode");
    }
};
