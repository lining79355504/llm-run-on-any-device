#pragma once

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <stdexcept>
#include <utility>
#include <vector>

struct llama_host_pin_stats {
    size_t attempts = 0;
    size_t failures = 0;
    size_t pinned = 0;
};

// CUDA_Host may return a CPU buffer on failure. Check it before binding any tensors.
inline llama_host_pin_stats llama_alloc_pinned_chunks(
        ggml_backend_buffer_type_t host, const std::vector<ggml_tensor *> & weights,
        std::vector<ggml_backend_buffer_ptr> & bufs, std::vector<ggml_tensor *> & pageable) {
    llama_host_pin_stats stats;
    const size_t alignment = ggml_backend_buft_get_alignment(host);
    size_t limit = ggml_backend_buft_get_max_size(host);
    unsigned consecutive = 0;
    for (size_t first = 0; first < weights.size();) {
        size_t end = first, bytes = 0;
        while (end < weights.size()) {
            const size_t n = GGML_PAD(ggml_backend_buft_get_alloc_size(host, weights[end]), alignment);
            if (end != first && (bytes >= limit || n > limit - bytes)) {
                break;
            }
            bytes += n;
            ++end;
        }

        ++stats.attempts;
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(host, bytes));
        if (!buf || ggml_backend_buffer_get_type(buf.get()) != host) {
            ++stats.failures;
            if (end - first > 1) {
                limit = bytes/2;
                continue;
            }
            // Stop probing when even single tensors repeatedly fail.
            if (++consecutive == 3) {
                pageable.insert(pageable.end(), weights.begin() + first, weights.end());
                break;
            }
            pageable.push_back(weights[first++]);
            continue;
        }
        consecutive = 0;
        auto alloc = ggml_tallocr_new(buf.get());
        for (; first < end; ++first) {
            if (ggml_tallocr_alloc(&alloc, weights[first]) != GGML_STATUS_SUCCESS) {
                throw std::runtime_error("failed to bind pinned host weights");
            }
        }
        stats.pinned += bytes;
        bufs.emplace_back(std::move(buf));
    }
    return stats;
}
