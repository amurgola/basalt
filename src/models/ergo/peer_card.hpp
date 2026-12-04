// src/models/ergo/peer_card.hpp - a second card that keeps routed experts in slots and computes their pairs: the main card
// sends a layer's input rows and reads the pairs' outputs back, so an expert kept here never crosses a bus.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"
#include "models/ergo/pair_plan.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ergo {

struct PeerCardSpec {
    int device = 1;                ///< the CUDA ordinal
    int n_embd = 0, n_ff = 0;      ///< an expert's input and inner widths
    int n_expert = 0;              ///< experts per layer
    uint64_t blob_bytes = 0;       ///< one expert: its up rows, then its down rows
    int max_rows = 0;              ///< the most input rows of one layer
    int max_pairs = 0;             ///< the most (row, expert) pairs of one layer
    int bounds_entries = 0;        ///< the most entries of a plan's bounds table
    uint64_t reserve_bytes = 0;    ///< the VRAM the card leaves free
    int layers = 0;                ///< MoE layers
};

/// One layer's share: pairs [0, n_pairs) of the plan, whose experts `batches` name in the plan's order.
struct PeerShare {
    int layer = 0;                           ///< the MoE layer
    const float* x = nullptr;                ///< [rows][n_embd] page-locked for every card
    int rows = 0;
    const int32_t* pair_row = nullptr;       ///< the plan's host tables
    const int32_t* pair_expert = nullptr;
    const int32_t* bounds = nullptr;
    int n_pairs = 0, bounds_entries = 0;
    const ExpertBatch* batches = nullptr;
    int n_batches = 0;
    const int* slots = nullptr;              ///< [expert of the batches, in order] its slot
    float* out = nullptr;                    ///< [n_pairs][n_embd] page-locked for every card
};

class PeerCard {
public:
    PeerCard() = default;
    ~PeerCard();
    PeerCard(const PeerCard&) = delete;
    PeerCard& operator=(const PeerCard&) = delete;

    /// Takes the card's buffers and as many slots as its free memory holds beside them.
    bool open(PeerCardSpec spec, std::string& err);
    /// Waits for the copies `fill` has queued.
    void wait_fills();
    int slots() const { return slots_; }
    int device() const { return spec_.device; }
    /// Every MoE layer's {up, down} scales per expert ([layer][expert][2], routed_relu_squared), before the first share.
    bool set_scales(const std::vector<float>& scales);

    /// Whether another copy may be queued: only so many are in flight at a time.
    bool can_fill() const { return fills_ < fill_events_.size(); }
    /// Queues the copy of an expert's bytes (page-locked for every card, unchanged until the copy has landed) into
    /// `slot`, behind every share launched so far. False when `can_fill` is.
    bool fill(int slot, const uint8_t* bytes);
    /// How many of the queued copies, oldest first, have landed since the last call.
    int fills_landed();

    /// Queues a layer's share and the copy of its outputs to `share.out`; `finish` waits for it.
    bool launch(const PeerShare& share, std::string& err);
    bool finish(std::string& err);

private:
    PeerCardSpec spec_;
    int slots_ = 0;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t done_ = nullptr;
    std::vector<cudaEvent_t> fill_events_;   ///< a ring: fill_first_ is the oldest copy in flight
    size_t fill_first_ = 0, fills_ = 0;
    std::unique_ptr<prefill::mmq::Context> mmq_;
    uint8_t* arena_ = nullptr;
    float* scales_ = nullptr;
    float* x_ = nullptr;
    float* u_ = nullptr;
    float* d_ = nullptr;
    void* xq_ = nullptr;
    int32_t* pair_row_ = nullptr;
    int32_t* pair_expert_ = nullptr;
    int32_t* bounds_ = nullptr;
    int32_t* ident_ = nullptr;
    std::vector<void*> bufs_;
    bool launched_ = false;
};

}  // namespace basalt::models::ergo
