// src/models/ergo/expert_batch.cpp - one batch of routed experts on the current card.
#include "models/ergo/expert_batch.hpp"

#include "basalt/models/ergo/kernels.hpp"

namespace basalt::models::ergo {
namespace {

namespace mmq = basalt::prefill::mmq;

// Expert q of the batch: its [w_rows][w_cols] matrix at `w` times its pairs' rows of xq, into the same rows of dst.
void expert_product(const ExpertBatchBuffers& on, const ExpertBatch& batch, int q, const uint8_t* w, int w_rows, int w_cols, float* dst) {
    mmq::Product p;
    p.w = w;
    p.type = kTypeNvfp4;
    p.w_rows = w_rows;
    p.w_cols = w_cols;
    p.expert_bytes = mmq::matrix_bytes(kTypeNvfp4, w_rows, w_cols);
    p.n = 1;
    p.xq = on.xq;
    p.bounds = on.bounds + batch.bounds + q;
    p.ids = on.ident;
    p.total_rows = batch.pairs;
    p.max_rows = on.host_bounds[batch.bounds + q + 1] - on.host_bounds[batch.bounds + q];
    p.dst = dst;
    p.ld_dst = w_rows;
    on.mmq->run(p, on.stream);
}

}  // namespace

void run_expert_batch(const ExpertBatchBuffers& on, const ExpertBatch& batch, const uint8_t* const* blobs) {
    const int E = on.n_embd, Fx = on.n_ff;
    const size_t up_bytes = mmq::matrix_bytes(kTypeNvfp4, Fx, E);
    float* u = on.u + (size_t) batch.pair0 * Fx;
    float* d = on.d + (size_t) batch.pair0 * E;
    mmq::quantize(on.x, on.pair_row + batch.pair0, on.xq, kTypeNvfp4, E, E, batch.pairs, on.stream);
    for (int q = 0; q < batch.count; ++q) expert_product(on, batch, q, blobs[q], Fx, E, u);
    routed_relu_squared(u, on.pair_expert + batch.pair0, on.scales, batch.pairs, Fx, u, on.stream);
    mmq::quantize(u, nullptr, on.xq, kTypeNvfp4, Fx, Fx, batch.pairs, on.stream);
    for (int q = 0; q < batch.count; ++q) expert_product(on, batch, q, blobs[q] + up_bytes, E, Fx, d);
}

}  // namespace basalt::models::ergo
