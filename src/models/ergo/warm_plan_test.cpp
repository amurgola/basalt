// src/models/ergo/warm_plan_test.cpp - a start's warm-up order: the most used experts to the second card, the next to the
// main card, the rest to RAM from its least used band to its most used, every step a batch of one layer.
#include "models/ergo/warm_plan.hpp"

#include <cstdio>
#include <numeric>
#include <set>

using basalt::models::ergo::WarmPlan;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-76s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    using Target = WarmPlan::Target;
    constexpr int kExpert = 16, kBatch = 4;

    // 6 layers of 16 experts, ranked so that neighbours in rank are in different layers
    std::vector<int> ranked(96);
    for (int r = 0; r < 96; ++r) ranked[(size_t) r] = (r % 6) * kExpert + r / 6;

    WarmPlan plan;
    plan.build(ranked, {10, 5, 40}, kExpert, kBatch);
    check(plan.count(Target::Peer) == 10 && plan.count(Target::Card) == 5 && plan.count(Target::Ram) == 40, "each place gets as many experts as it has room for");

    bool batches = true, order = true;
    std::set<int> peer, card, ram, seen;
    int last = 0;
    for (const WarmPlan::Step& step : plan.steps()) {
        batches = batches && step.count >= 1 && step.count <= kBatch;
        order = order && (int) step.target >= last;
        last = (int) step.target;
        for (int i = 0; i < step.count; ++i) {
            const int key = step.layer * kExpert + plan.experts()[(size_t) (step.first + i)];
            (step.target == Target::Peer ? peer : step.target == Target::Card ? card : ram).insert(key);
            batches = batches && seen.insert(key).second;
        }
    }
    check(batches, "a step is one layer's batch of at most the batch size, and no expert comes twice");
    check(order, "the second card's steps come first, then the main card's, then RAM's");
    check(peer == std::set<int>(ranked.begin(), ranked.begin() + 10), "the second card gets the most used experts");
    check(card == std::set<int>(ranked.begin() + 10, ranked.begin() + 15), "the main card gets the next ones");
    check(ram == std::set<int>(ranked.begin() + 15, ranked.begin() + 55), "RAM gets the ones after them");

    // RAM's bands: 2,500 ranks after the cards' are three bands, the least used first
    std::vector<int> many(4000);
    std::iota(many.begin(), many.end(), 0);
    WarmPlan bands;
    bands.build(many, {100, 0, 2500}, 256, 8);
    std::vector<int> firsts;
    int band_low = 1 << 30;
    bool rising = true;
    for (const WarmPlan::Step& step : bands.steps()) {
        if (step.target != Target::Ram) continue;
        const int key = step.layer * 256 + bands.experts()[(size_t) step.first];
        if (firsts.empty() || key < band_low) firsts.push_back(key);   // keys rise inside a band, so a drop starts the next one
        else rising = rising && key > band_low;
        band_low = key;
    }
    check(firsts == std::vector<int>({100 + 2500 - WarmPlan::kBand, 100 + 2500 - 2 * WarmPlan::kBand, 100}), "RAM's bands run from the least used ranks to the most used");
    check(rising && bands.count(Target::Ram) == 2500, "inside a band the experts come by layer");

    WarmPlan small;
    small.build(ranked, {200, 50, 4000}, kExpert, kBatch);
    check(small.count(Target::Peer) == 96 && small.count(Target::Card) == 0 && small.count(Target::Ram) == 0, "with more room than experts the ranking runs out and nothing comes twice");
    WarmPlan none;
    none.build({}, {8, 8, 8}, kExpert, kBatch);
    check(none.steps().empty(), "no ranking, no steps");

    std::printf(failures ? "FAILED\n" : "ok\n");
    return failures ? 1 : 0;
}
