#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <memory>
#include <vector>

struct llama_hparams;
struct llama_memory_breakdown_data;

// The graph keeps stable host tensor addresses. Only QSA K/V pages can leave RAM.
class llama_kv_tier {
public:
    llama_kv_tier(ggml_context * ctx, const llama_hparams & hp);
    ~llama_kv_tier();

    ggml_backend_buffer_ptr bind(ggml_context * ctx);
    void clear();
    void expose();
    void trim();
    void log() const;

    void track(ggml_backend_dev_t dev, size_t bytes_per_row, size_t fit_target = 0);
    uint32_t hot_rows(uint32_t current, uint32_t requested, bool initial);
    bool begin(const std::vector<uint32_t> & ids, bool computing = true);
    bool finish();
    void set_moe(size_t mapped_bytes);
    static void estimate_pin_budget(const llama_hparams & hp, size_t paged_bytes, llama_memory_breakdown_data & host);

    struct selection {
        uint32_t il;
        const ggml_tensor * k;
        const ggml_tensor * v;
        std::vector<int32_t> ids;
    };

    void remember_layer(uint32_t il, const ggml_tensor * k, const ggml_tensor * v);
    const selection * recent(uint32_t il) const;
    bool resident(const selection & layer, int32_t id) const;
    void forget_selection();
    size_t pinned_budget(size_t allocated, bool has_hot);
    bool load(const ggml_tensor * k, const ggml_tensor * v, const int32_t * ids, size_t count,
              const int32_t * gpu_slots, const std::vector<int32_t> * warm_tags);
    void access(const ggml_tensor * t, size_t offset, size_t bytes, bool write);

private:
    struct impl;
    std::unique_ptr<impl> p;
};
