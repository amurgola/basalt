// src/models/ergo/card_tier.hpp - the experts the main card keeps in its slots from token to token: the most used ones
// that a second card does not take. Keeping costs no copy: an expert the store has just brought to the card stays in
// the slot it is in, and the slots left over serve the batches that pass through.
#pragma once

#include "models/ergo/expert_store.hpp"
#include "models/ergo/expert_usage.hpp"
#include "models/ergo/hot_set.hpp"
#include "models/ergo/peer_tier.hpp"

#include <cstdint>

namespace basalt::models::ergo {

class CardTier {
public:
    /// Keeps at most the store's card slots less one batch, ranked by `usage`.
    void open(const ExpertUsage& usage, ExpertStore& store, int n_expert);
    int slots() const { return hot_.slots(); }
    int kept() const { return hot_.residents(); }
    bool has(int layer, int expert) const { return hot_.slot_of(key_of(layer, expert)) != HotSet::kNone; }

    /// The store has just brought these experts of the layer to the card. One the second card has or wants (`peer`,
    /// null without one) is not kept, or no longer; of the others, the ones used more than the least used kept expert
    /// stay.
    void admit(int layer, const int32_t* experts, int n, const PeerTier* peer);
    /// Keeps (layer, expert), which the store has just brought to the card, while a slot is free.
    bool place(int layer, int expert);

private:
    int key_of(int layer, int expert) const { return layer * n_expert_ + expert; }
    bool take(int layer, int expert);

    HotSet hot_;
    ExpertStore* store_ = nullptr;
    int n_expert_ = 0;
};

}  // namespace basalt::models::ergo
