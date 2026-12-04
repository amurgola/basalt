// src/models/ergo/expert_usage_test.cpp - the use counts the ranked tiers compare: a pass's uses join the ranks when it
// ends, a profile's ranking seeds them and falls with the rank.
#include "models/ergo/expert_usage.hpp"

#include <cstdio>

using basalt::models::ergo::ExpertUsage;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-72s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    ExpertUsage usage;
    usage.open(6);
    check(usage.keys() == 6 && usage.ranks()[2] == 0 && usage.uses(2) == 0, "nothing is counted at the start");
    usage.use(2, 3);
    usage.use(2, 1);
    usage.use(4, 7);
    check(usage.ranks()[2] == 0 && usage.ranks()[4] == 0, "a running pass's uses are not in the ranks");
    check(usage.in_pass(2) == 4 && usage.in_pass(4) == 7 && usage.in_pass(1) == 0, "they are counted as the pass's");
    check(usage.uses(2) == 4, "the uses since the start include the running pass");
    usage.fold();
    check(usage.ranks()[2] == 4 && usage.ranks()[4] == 7 && usage.in_pass(2) == 0, "the pass's end adds them to the ranks");
    usage.use(2, 2);
    usage.fold();
    usage.fold();
    check(usage.ranks()[2] == 6 && usage.uses(2) == 6, "a second pass adds to the first; an empty one changes nothing");

    ExpertUsage seeded;
    seeded.open(4);
    seeded.seed(0, 0);
    seeded.seed(1, ExpertUsage::kSeedHalfRank);
    seeded.seed(2, 1000000);
    check(seeded.ranks()[0] == ExpertUsage::kSeedUses, "a profile's first expert counts like the seed's uses");
    check(seeded.ranks()[1] == ExpertUsage::kSeedUses / 2, "the seed has halved at the half rank");
    check(seeded.ranks()[2] == 0 && seeded.ranks()[3] == 0, "a far rank and an unranked expert are seeded with nothing");
    check(seeded.uses(0) == 0, "a seed is not a use");
    seeded.use(3, ExpertUsage::kSeedUses + 1);
    seeded.fold();
    check(seeded.ranks()[3] > seeded.ranks()[0], "a conversation's own uses outweigh the seed");

    std::printf(failures ? "FAILED\n" : "ok\n");
    return failures ? 1 : 0;
}
