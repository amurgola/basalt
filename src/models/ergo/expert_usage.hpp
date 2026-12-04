// src/models/ergo/expert_usage.hpp - how often each expert has been used, the number the ranked tiers compare. A pass over
// the layers counts its uses apart and they join the ranks when the pass ends, so an expert of an early layer is never
// compared with later layers that the pass has not counted yet. A profile's ranking seeds the ranks.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::models::ergo {

class ExpertUsage {
public:
    /// What the first expert of a profile counts like, in uses, and the rank at which that has halved. A recorded
    /// conversation's use counts fall with the rank in this shape, and at this size a conversation's own routing
    /// outweighs the profile within some tens of tokens.
    static constexpr int64_t kSeedUses = 48, kSeedHalfRank = 128;

    void open(int keys) {
        ranks_.assign((size_t) keys, 0);
        uses_.assign((size_t) keys, 0);
        pass_.assign((size_t) keys, 0);
        touched_.clear();
    }
    int keys() const { return (int) ranks_.size(); }

    /// A profile placed `key` at `rank` (0: the most used).
    void seed(int key, int64_t rank) { ranks_[(size_t) key] += kSeedUses * kSeedHalfRank / (rank + kSeedHalfRank); }

    /// Counts `times` uses of `key` in the running pass.
    void use(int key, int64_t times) {
        if (pass_[(size_t) key] == 0) touched_.push_back(key);
        pass_[(size_t) key] += times;
    }
    /// The pass has ended: its uses join the ranks.
    void fold() {
        for (int key : touched_) {
            ranks_[(size_t) key] += pass_[(size_t) key];
            uses_[(size_t) key] += pass_[(size_t) key];
            pass_[(size_t) key] = 0;
        }
        touched_.clear();
    }

    /// [key] the seed and the uses of the passes that have ended.
    const int64_t* ranks() const { return ranks_.data(); }
    /// The uses of `key` in the running pass.
    int64_t in_pass(int key) const { return pass_[(size_t) key]; }
    /// The uses of `key` since `open`, the running pass included, without the seed.
    int64_t uses(int key) const { return uses_[(size_t) key] + pass_[(size_t) key]; }

private:
    std::vector<int64_t> ranks_, uses_, pass_;
    std::vector<int> touched_;   // the keys the running pass has used
};

}  // namespace basalt::models::ergo
