// src/models/ergo/peer_tier.hpp - the experts a second card keeps and computes: the ones used most. It takes an expert in
// as the main card's store brings it through RAM, and runs its share of each layer.
#pragma once

#include "models/ergo/expert_store.hpp"
#include "models/ergo/expert_usage.hpp"
#include "models/ergo/hot_set.hpp"
#include "models/ergo/pair_plan.hpp"
#include "models/ergo/peer_card.hpp"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace basalt::models::ergo {

class PeerTier {
public:
    /// The experts the tier has computed, and the ones it has taken in.
    struct Counts {
        int64_t served = 0, entered = 0;
    };

    PeerTier() = default;
    ~PeerTier();
    PeerTier(const PeerTier&) = delete;
    PeerTier& operator=(const PeerTier&) = delete;

    /// Opens the card (`spec.max_rows` rows a layer at most); `usage` ranks the experts and `store` is where they come
    /// from.
    bool open(PeerCardSpec spec, const ExpertUsage& usage, ExpertStore& store, std::string& err);
    /// The experts' scales, once the model's weights are on the main card and before the first launch.
    bool set_scales(const std::vector<float>& scales) { return card_.set_scales(scales); }
    int slots() const { return card_.slots(); }
    /// The experts the tier has now.
    int kept() const { return hot_.residents(); }
    uint64_t slot_bytes() const { return (uint64_t) card_.slots() * blob_bytes_; }
    const Counts& counts() const { return counts_; }

    /// Where the main card copies a layer's input rows before `launch` ([max_rows][n_embd]).
    float* input_rows() { return h_x_; }
    /// Whether the tier computes (layer, expert) now.
    bool has(int layer, int expert) const { return hot_.slot_of(key_of(layer, expert)) != HotSet::kNone; }
    /// Whether the tier has (layer, expert), is taking it in, or would take it in now.
    bool claims(int layer, int expert) const {
        const int key = key_of(layer, expert);
        return hot_.slot_of(key) != HotSet::kNone || hot_.entering(key) || hot_.wants(key);
    }

    /// A pass over the layers begins: a prompt chunk of many rows, or a window of written tokens.
    void begin_pass(bool chunk);
    /// The layer's plan is built with the tier's experts first (rank 0) and its uses are counted: picks the experts to
    /// take in and queues the tier's share. `tables` are the plan's host tables.
    bool launch(int layer, const PairPlan& plan, const PairPlan::Tables& tables, int rows, std::string& err);
    /// The store has brought these experts of the layer to RAM for the main card: the picked ones start entering.
    void admit(int layer, const int32_t* experts, int n);
    /// A start's warm-up: these experts of the layer, which the store has in RAM, enter while slots are free.
    void place(int layer, const int32_t* experts, int n);
    /// Waits for the copies in flight: their experts are the tier's.
    void settle();
    /// Waits for the share: `rows` are the outputs of the plan's first `n_pairs` pairs ([n_pairs][n_embd]).
    bool finish(const float*& rows, int& n_pairs, std::string& err);

private:
    struct Entering {
        int key = 0, place = 0;
    };

    int key_of(int layer, int expert) const { return layer * n_expert_ + expert; }
    void land_fills();
    void pick_entrants(int layer, const PairPlan& plan);
    bool enter(int layer, int expert);

    PeerCard card_;
    HotSet hot_;
    const ExpertUsage* usage_ = nullptr;
    ExpertStore* store_ = nullptr;
    int n_expert_ = 0;
    uint64_t blob_bytes_ = 0;
    float* h_x_ = nullptr;                   ///< page-locked for every card
    float* h_out_ = nullptr;
    std::deque<Entering> entering_;          ///< the copies in flight, oldest first
    std::vector<int32_t> picked_;            ///< the layer's experts that may enter
    std::vector<int> share_slots_;
    int share_pairs_ = 0;
    bool chunk_ = false;
    int window_budget_ = 0;                  ///< the experts a window of tokens may still take in
    Counts counts_;
};

}  // namespace basalt::models::ergo
