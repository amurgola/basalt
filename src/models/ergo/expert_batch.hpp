// src/models/ergo/expert_batch.hpp - one batch of routed experts on the current card: the up products of its pairs, the
// squared ReLU with the experts' scales, the down products. The main card and a second card run the same steps.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"
#include "models/ergo/pair_plan.hpp"

#include <cstdint>

namespace basalt::models::ergo {

inline constexpr int kTypeNvfp4 = 40;   ///< the routed experts' weight type

/// The card's side of a layer's pairs. Every pointer but `host_bounds` is device memory of the current card.
struct ExpertBatchBuffers {
    prefill::mmq::Context* mmq = nullptr;
    void* stream = nullptr;
    int n_embd = 0, n_ff = 0;
    const float* x = nullptr;                ///< [row][n_embd] the layer's input rows
    const int32_t* pair_row = nullptr;       ///< the plan's tables
    const int32_t* pair_expert = nullptr;
    const int32_t* bounds = nullptr;
    const int32_t* host_bounds = nullptr;    ///< the bounds table on the host
    const int32_t* ident = nullptr;          ///< entry i is i, for as many pairs as a batch has
    const float* scales = nullptr;           ///< [expert] the layer's {up, down} scales
    void* xq = nullptr;                      ///< the quantized rows of one batch
    float* u = nullptr;                      ///< [pair][n_ff]
    float* d = nullptr;                      ///< [pair][n_embd] the pairs' outputs
};

/// Queues the batch: `blobs[q]` is expert q's up rows then its down rows. The products' tiles are loaded on the card
/// (mmq::load) for both of an expert's matrices.
void run_expert_batch(const ExpertBatchBuffers& on, const ExpertBatch& batch, const uint8_t* const* blobs);

}  // namespace basalt::models::ergo
