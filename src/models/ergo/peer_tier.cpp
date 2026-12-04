// src/models/ergo/peer_tier.cpp - the experts a second card keeps and computes.
#include "models/ergo/peer_tier.hpp"

#include <algorithm>

namespace basalt::models::ergo {
namespace {

// The experts a pass takes in at most: a window of written tokens may delay its token by this many copies over the
// second card's link; a prompt chunk passes nearly every expert and may take a batch a layer.
constexpr int kWindowEntrants = 8;
constexpr int kChunkEntrantsPerLayer = ExpertStore::kBatch;

float* portable_floats(uint64_t count) {
    void* p = nullptr;
    if (cudaHostAlloc(&p, count * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    return (float*) p;
}

}  // namespace

PeerTier::~PeerTier() {
    if (h_x_) cudaFreeHost(h_x_);
    if (h_out_) cudaFreeHost(h_out_);
}

bool PeerTier::open(PeerCardSpec spec, const ExpertUsage& usage, ExpertStore& store, std::string& err) {
    usage_ = &usage;
    store_ = &store;
    n_expert_ = spec.n_expert;
    blob_bytes_ = spec.blob_bytes;
    h_x_ = portable_floats((uint64_t) spec.max_rows * (uint64_t) spec.n_embd);
    h_out_ = portable_floats((uint64_t) spec.max_pairs * (uint64_t) spec.n_embd);
    if (!h_x_ || !h_out_) {
        err = "out of page-locked memory for the second card's rows";
        return false;
    }
    if (!card_.open(std::move(spec), err)) return false;
    hot_.open(usage.ranks(), usage.keys(), card_.slots());
    return true;
}

void PeerTier::begin_pass(bool chunk) {
    chunk_ = chunk;
    window_budget_ = kWindowEntrants;
}

bool PeerTier::launch(int layer, const PairPlan& plan, const PairPlan::Tables& tables, int rows, std::string& err) {
    land_fills();
    pick_entrants(layer, plan);
    const std::vector<ExpertBatch>& batches = plan.batches();
    int n_batches = 0;
    share_pairs_ = 0;
    share_slots_.clear();
    while (n_batches < (int) batches.size() && batches[(size_t) n_batches].rank == 0) {
        const ExpertBatch& batch = batches[(size_t) n_batches++];
        for (int q = 0; q < batch.count; ++q) share_slots_.push_back(hot_.slot_of(key_of(layer, plan.order()[(size_t) (batch.first + q)])));
        share_pairs_ += batch.pairs;
    }
    if (n_batches == 0) return true;
    counts_.served += (int64_t) share_slots_.size();
    const ExpertBatch& last = batches[(size_t) n_batches - 1];
    PeerShare share;
    share.layer = layer;
    share.x = h_x_;
    share.rows = rows;
    share.pair_row = tables.pair_row;
    share.pair_expert = tables.pair_expert;
    share.bounds = tables.bounds;
    share.n_pairs = share_pairs_;
    share.bounds_entries = last.bounds + last.count + 1;
    share.batches = batches.data();
    share.n_batches = n_batches;
    share.slots = share_slots_.data();
    share.out = h_out_;
    return card_.launch(share, err);
}

void PeerTier::admit(int layer, const int32_t* experts, int n) {
    for (int i = 0; i < n; ++i) {
        const int key = key_of(layer, experts[i]);
        if (std::find(picked_.begin(), picked_.end(), experts[i]) == picked_.end() || !hot_.wants(key)) continue;
        if (!chunk_ && window_budget_ == 0) return;
        if (!card_.can_fill()) return;
        if (!enter(layer, experts[i])) continue;
        --window_budget_;
        ++counts_.entered;
    }
}

void PeerTier::place(int layer, const int32_t* experts, int n) {
    for (int i = 0; i < n; ++i) {
        const int key = key_of(layer, experts[i]);
        if (hot_.wants(key) && hot_.leaving() == HotSet::kNone && card_.can_fill()) enter(layer, experts[i]);
    }
}

void PeerTier::settle() {
    card_.wait_fills();
    land_fills();
}

// The expert's copy from its RAM place to a slot is queued; false when RAM cannot lend the place.
bool PeerTier::enter(int layer, int expert) {
    int place = 0;
    const uint8_t* bytes = store_->hold_place(layer, expert, place);
    if (!bytes) return false;
    const int key = key_of(layer, expert);
    card_.fill(hot_.enter(key), bytes);
    entering_.push_back({key, place});
    return true;
}

bool PeerTier::finish(const float*& rows, int& n_pairs, std::string& err) {
    rows = h_out_;
    n_pairs = share_pairs_;
    return card_.finish(err);
}

// The copies that have landed: their experts are the tier's now, and RAM may give their places away again.
void PeerTier::land_fills() {
    for (int landed = card_.fills_landed(); landed > 0; --landed) {
        const Entering e = entering_.front();
        entering_.pop_front();
        hot_.land(e.key);
        store_->release_place(e.place);
    }
}

// The layer's most used experts outside the tier that would enter it now, as many as the pass may take. The ranks are
// the ones the pass began with; among the layer's own experts the pass's uses count too.
void PeerTier::pick_entrants(int layer, const PairPlan& plan) {
    picked_.clear();
    for (int32_t expert : plan.order())
        if (hot_.wants(key_of(layer, expert))) picked_.push_back(expert);
    auto uses = [&](int32_t expert) { return hot_.uses(key_of(layer, expert)) + usage_->in_pass(key_of(layer, expert)); };
    std::stable_sort(picked_.begin(), picked_.end(), [&](int32_t a, int32_t b) { return uses(a) > uses(b); });
    const size_t most = (size_t) (chunk_ ? kChunkEntrantsPerLayer : window_budget_);
    if (picked_.size() > most) picked_.resize(most);
}

}  // namespace basalt::models::ergo
