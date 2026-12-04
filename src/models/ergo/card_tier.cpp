// src/models/ergo/card_tier.cpp - the experts the main card keeps from token to token.
#include "models/ergo/card_tier.hpp"

#include <algorithm>

namespace basalt::models::ergo {

void CardTier::open(const ExpertUsage& usage, ExpertStore& store, int n_expert) {
    store_ = &store;
    n_expert_ = n_expert;
    hot_.open(usage.ranks(), usage.keys(), std::max(0, store.device_slots() - ExpertStore::kBatch));
}

void CardTier::admit(int layer, const int32_t* experts, int n, const PeerTier* peer) {
    for (int i = 0; i < n; ++i) {
        const int key = key_of(layer, experts[i]);
        if (peer && peer->claims(layer, experts[i])) {
            if (has(layer, experts[i])) {
                store_->drop(layer, experts[i]);
                hot_.leave(key);
            }
            continue;
        }
        if (hot_.wants(key)) take(layer, experts[i]);
    }
}

bool CardTier::place(int layer, int expert) {
    const int key = key_of(layer, expert);
    return hot_.wants(key) && hot_.leaving() == HotSet::kNone && take(layer, expert);
}

// The expert stays in its card slot; the kept expert that gives way is the store's to move again.
bool CardTier::take(int layer, int expert) {
    const int leaving = hot_.leaving();
    if (!store_->keep(layer, expert)) return false;
    if (leaving != HotSet::kNone) store_->drop(leaving / n_expert_, leaving % n_expert_);
    hot_.enter(key_of(layer, expert));
    hot_.land(key_of(layer, expert));
    return true;
}

}  // namespace basalt::models::ergo
