// src/models/ergo/pair_plan_test.cpp - the pair tables: every (row, expert) once, an expert's pairs together inside its
// bounds, the experts by rank, the batches a whole cut of the order.
#include "models/ergo/pair_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <random>
#include <set>

using basalt::models::ergo::ExpertBatch;
using basalt::models::ergo::PairPlan;

namespace {

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%-72s %s\n", what, ok ? "ok" : "FAIL");
    failures += !ok;
}

// k different experts of n_expert for each row
std::vector<int32_t> random_ids(int rows, int k, int n_expert, std::mt19937& rng) {
    std::vector<int32_t> ids;
    std::vector<int32_t> all((size_t) n_expert);
    for (int e = 0; e < n_expert; ++e) all[(size_t) e] = e;
    for (int r = 0; r < rows; ++r) {
        std::shuffle(all.begin(), all.end(), rng);
        ids.insert(ids.end(), all.begin(), all.begin() + k);
    }
    return ids;
}

void run_case(int rows, int k, int n_expert, int batch, uint32_t seed, const char* name) {
    std::mt19937 rng(seed);
    const std::vector<int32_t> ids = random_ids(rows, k, n_expert, rng);
    const int pairs = rows * k;
    std::vector<int32_t> pair_row((size_t) pairs, -1), pair_expert((size_t) pairs, -1), pair_of((size_t) pairs, -1);
    std::vector<int32_t> bounds((size_t) PairPlan::bounds_capacity(n_expert, batch, 2) + 1, -7);
    auto rank = [](int expert) { return expert % 4; };   // four "homes" in three groups: 0 | 1, 2 | 3
    auto group = [](int r) { return r < 1 ? 0 : r < 3 ? 1 : 2; };
    PairPlan plan;
    plan.build(ids.data(), rows, k, n_expert, batch, {1, 3}, rank, {pair_row.data(), pair_expert.data(), pair_of.data(), bounds.data()});

    bool maps = true;
    std::set<int32_t> seen;
    for (int i = 0; i < pairs; ++i) {
        const int32_t p = pair_of[(size_t) i];
        maps = maps && p >= 0 && p < pairs && seen.insert(p).second && pair_row[(size_t) p] == i / k && pair_expert[(size_t) p] == ids[(size_t) i];
    }
    std::printf("%s\n", name);
    check(maps, "  every (row, expert) has its own pair, with its row and expert");

    std::set<int32_t> routed(ids.begin(), ids.end());
    bool ordered = plan.order().size() == routed.size();
    for (size_t q = 1; q < plan.order().size(); ++q) {
        const int a = plan.order()[q - 1], b = plan.order()[q];
        ordered = ordered && (rank(a) < rank(b) || (rank(a) == rank(b) && a < b));
    }
    check(ordered, "  the order holds each routed expert once, by rank then number");

    bool cut = true, grouped = true, rows_kept = true, apart = true;
    int next_expert = 0, next_pair = 0, next_bound = 0, short_batches = 0;
    for (const ExpertBatch& b : plan.batches()) {
        short_batches += b.count < batch;
        apart = apart && b.rank == rank(plan.order()[(size_t) b.first]);
        for (int q = 1; q < b.count; ++q)
            apart = apart && group(rank(plan.order()[(size_t) (b.first + q - 1)])) == group(rank(plan.order()[(size_t) (b.first + q)]));
        cut = cut && b.first == next_expert && b.pair0 == next_pair && b.bounds == next_bound && b.count >= 1 && b.count <= batch;
        cut = cut && bounds[(size_t) b.bounds] == 0 && bounds[(size_t) (b.bounds + b.count)] == b.pairs;
        for (int q = 0; q < b.count; ++q) {
            const int lo = b.pair0 + bounds[(size_t) (b.bounds + q)], hi = b.pair0 + bounds[(size_t) (b.bounds + q + 1)];
            grouped = grouped && lo < hi;
            for (int p = lo; p < hi; ++p) {
                grouped = grouped && pair_expert[(size_t) p] == plan.order()[(size_t) (b.first + q)];
                rows_kept = rows_kept && (p == lo || pair_row[(size_t) p - 1] < pair_row[(size_t) p]);
            }
        }
        next_expert += b.count;
        next_pair += b.pairs;
        next_bound += b.count + 1;
    }
    cut = cut && next_expert == (int) plan.order().size() && next_pair == pairs && next_bound == plan.bounds_entries();
    cut = cut && plan.bounds_entries() <= PairPlan::bounds_capacity(n_expert, batch, 2) && bounds.back() == -7;
    check(cut, "  the batches cut the whole order, bounds inside the table");
    bool counted = true;
    for (int e = 0; e < n_expert; ++e) counted = counted && plan.pairs_of(e) == (int) std::count(ids.begin(), ids.end(), e);
    check(counted, "  each expert's pair count is its rows");
    check(short_batches <= 3, "  every batch is full but the last of each of the three groups");
    check(apart, "  no batch mixes the groups the split ranks part, and each names its first expert's rank");
    check(grouped, "  an expert's pairs lie together inside its bounds");
    check(rows_kept, "  an expert's pairs keep the rows' order");
}

}  // namespace

int main() {
    run_case(1, 8, 256, 8, 1, "one decode row of the model: 8 of 256");
    run_case(8, 8, 256, 8, 2, "a decode window of 8 rows");
    run_case(2048, 8, 256, 8, 3, "a prompt chunk: every expert routed");
    run_case(66, 8, 32, 8, 4, "the test model: 66 rows, 8 of 32");
    run_case(5, 3, 7, 4, 5, "a last batch that is not full");
    return failures ? 1 : 0;
}
