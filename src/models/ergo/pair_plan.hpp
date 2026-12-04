// src/models/ergo/pair_plan.hpp - a layer's routed (row, expert) pairs grouped by expert, the experts in the order they
// are computed and cut into batches, with the tables the kernels read.
#pragma once

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace basalt::models::ergo {

/// Experts [first, first + count) of the plan's order: their pairs are [pair0, pair0 + pairs), and entries
/// [bounds, bounds + count] of the bounds table are each expert's first pair, counted from pair0, then `pairs`.
/// `rank` is the rank of its first expert.
struct ExpertBatch {
    int first = 0, count = 0;
    int pair0 = 0, pairs = 0;
    int bounds = 0;
    int rank = 0;
};

class PairPlan {
public:
    /// Where `build` writes: `pair_row`, `pair_expert` and `pair_of` hold rows * k entries, `bounds` up to
    /// bounds_capacity(n_expert, batch).
    struct Tables {
        int32_t* pair_row = nullptr;      ///< [pair] the row the pair's input comes from
        int32_t* pair_expert = nullptr;   ///< [pair] its expert
        int32_t* pair_of = nullptr;       ///< [row * k + j] the pair of the row's j-th expert
        int32_t* bounds = nullptr;
    };

    /// The bounds entries a plan over `n_expert` experts may write when its batches are cut at `splits` ranks.
    static int bounds_capacity(int n_expert, int batch, int splits) { return n_expert + (n_expert + batch - 1) / batch + splits; }

    /// `ids` holds each row's k experts ([rows][k], no expert twice in a row). Experts are ordered by rank(expert), lowest
    /// first, and by number within a rank; a row's pairs keep the order of its ids within an expert. A batch holds up to
    /// `batch` experts, and at each rank of `splits` the experts of that rank and above start a batch of their own, so
    /// the work on the ones before them does not wait for what they wait for, or runs somewhere else.
    template <class Rank>
    void build(const int32_t* ids, int rows, int k, int n_expert, int batch, std::initializer_list<int> splits, Rank&& rank,
               const Tables& tables) {
        const int pairs = rows * k;
        count_.assign((size_t) n_expert, 0);
        for (int i = 0; i < pairs; ++i) ++count_[(size_t) ids[i]];
        order_experts(n_expert, rank);
        cut_batches(batch, splits, tables.bounds);
        fill_.assign((size_t) n_expert, 0);
        for (int i = 0; i < pairs; ++i) {
            const int expert = ids[i], pair = start_[(size_t) expert] + fill_[(size_t) expert]++;
            tables.pair_row[pair] = i / k;
            tables.pair_expert[pair] = expert;
            tables.pair_of[i] = pair;
        }
    }

    const std::vector<int32_t>& order() const { return order_; }
    const std::vector<ExpertBatch>& batches() const { return batches_; }
    /// The pairs of `expert` in the plan.
    int pairs_of(int expert) const { return count_[(size_t) expert]; }
    int bounds_entries() const { return bounds_entries_; }

private:
    template <class Rank>
    void order_experts(int n_expert, Rank&& rank) {
        order_.clear();
        rank_.assign((size_t) n_expert, 0);
        for (int e = 0; e < n_expert; ++e) {
            if (count_[(size_t) e] == 0) continue;
            order_.push_back(e);
            rank_[(size_t) e] = rank(e);
        }
        std::stable_sort(order_.begin(), order_.end(), [&](int32_t a, int32_t b) { return rank_[(size_t) a] < rank_[(size_t) b]; });
    }

    void cut_batches(int batch, std::initializer_list<int> splits, int32_t* bounds) {
        batches_.clear();
        start_.assign(count_.size(), 0);
        int pair = 0;
        bounds_entries_ = 0;
        for (size_t q = 0; q < order_.size(); ++q) {
            const int expert = order_[q];
            const int here = rank_[(size_t) expert], before = q > 0 ? rank_[(size_t) order_[q - 1]] : here;
            const bool crosses = std::any_of(splits.begin(), splits.end(), [&](int split) { return before < split && here >= split; });
            if (batches_.empty() || batches_.back().count == batch || crosses) {
                if (!batches_.empty()) bounds[bounds_entries_++] = batches_.back().pairs;
                batches_.push_back({(int) q, 0, pair, 0, bounds_entries_, here});
            }
            ExpertBatch& b = batches_.back();
            start_[(size_t) expert] = pair;
            bounds[bounds_entries_++] = pair - b.pair0;
            pair += count_[(size_t) expert];
            ++b.count;
            b.pairs = pair - b.pair0;
        }
        if (!batches_.empty()) bounds[bounds_entries_++] = batches_.back().pairs;
    }

    std::vector<int32_t> order_;
    std::vector<ExpertBatch> batches_;
    std::vector<int> count_, start_, fill_, rank_;
    int bounds_entries_ = 0;
};

}  // namespace basalt::models::ergo
