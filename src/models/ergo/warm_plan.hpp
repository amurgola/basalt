// src/models/ergo/warm_plan.hpp - the order a start brings a profile's experts in: the most used to the second card, the
// next ones to the main card's kept slots, the ones after them to RAM, in batches of one layer. The cards' experts pass
// through RAM first and RAM's come from its least used band to its most used, so what RAM gives way to first is the
// cards' experts, then the least used.
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::models::ergo {

class WarmPlan {
public:
    enum class Target { Peer, Card, Ram };
    /// The experts each place takes.
    struct Room {
        int peer = 0, card = 0, ram = 0;
    };
    /// `count` experts of `layer`, experts()[first ...], bound for `target`.
    struct Step {
        Target target = Target::Ram;
        int layer = 0, first = 0, count = 0;
    };
    /// RAM's experts come in bands of this many ranks, each band grouped by layer.
    static constexpr int kBand = 1024;

    /// `ranked`: keys (layer * n_expert + expert), the most used first; batches of at most `batch` experts.
    void build(const std::vector<int>& ranked, Room room, int n_expert, int batch) {
        steps_.clear();
        experts_.clear();
        const int all = (int) ranked.size();
        const int peer_end = std::min(all, room.peer), card_end = std::min(all, peer_end + room.card), ram_end = std::min(all, card_end + room.ram);
        add(ranked, 0, peer_end, Target::Peer, n_expert, batch);
        add(ranked, peer_end, card_end, Target::Card, n_expert, batch);
        for (int end = ram_end; end > card_end; end -= std::min(kBand, end - card_end)) add(ranked, std::max(card_end, end - kBand), end, Target::Ram, n_expert, batch);
    }

    const std::vector<Step>& steps() const { return steps_; }
    const std::vector<int32_t>& experts() const { return experts_; }
    /// The experts of the steps bound for `target`.
    int count(Target target) const {
        int n = 0;
        for (const Step& step : steps_) n += step.target == target ? step.count : 0;
        return n;
    }

private:
    // ranked[first, end) as steps: the keys by layer, each layer's in batches.
    void add(const std::vector<int>& ranked, int first, int end, Target target, int n_expert, int batch) {
        std::vector<int> keys(ranked.begin() + first, ranked.begin() + end);
        std::sort(keys.begin(), keys.end());
        for (int key : keys) {
            const int layer = key / n_expert;
            if (steps_.empty() || steps_.back().target != target || steps_.back().layer != layer || steps_.back().count == batch || fresh_)
                steps_.push_back({target, layer, (int) experts_.size(), 0});
            fresh_ = false;
            ++steps_.back().count;
            experts_.push_back(key % n_expert);
        }
        fresh_ = true;
    }

    std::vector<Step> steps_;
    std::vector<int32_t> experts_;
    bool fresh_ = true;   // the next key starts a step: a band never joins the one before it
};

}  // namespace basalt::models::ergo
