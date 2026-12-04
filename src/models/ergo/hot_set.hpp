// src/models/ergo/hot_set.hpp - which keys hold the slots of a tier ranked by use: a key enters when it has been used more
// often than the least used key there. Bookkeeping only; the caller owns the use counts and the memory behind the slots,
// and says when an entering key's bytes have landed.
#pragma once

#include <cstdint>
#include <vector>

namespace basalt::models::ergo {

class HotSet {
public:
    static constexpr int kNone = -1;

    /// `keys` keys, none resident, over `slots` free slots; `uses` is the caller's count per key, read at every call. A
    /// key enters a full tier when it has been used more than `margin` times more often than the least used resident.
    void open(const int64_t* uses, int keys, int slots, int margin = 1) {
        uses_ = uses;
        slot_.assign((size_t) keys, kNone);
        entering_.assign((size_t) keys, kNone);
        key_.assign((size_t) slots, kNone);
        free_.clear();
        for (int slot = slots - 1; slot >= 0; --slot) free_.push_back(slot);
        margin_ = margin;
        residents_ = 0;
    }
    int slots() const { return (int) key_.size(); }
    int residents() const { return residents_; }

    int64_t uses(int key) const { return uses_[(size_t) key]; }

    /// The slot `key` is resident in, or kNone.
    int slot_of(int key) const { return slot_[(size_t) key]; }
    bool entering(int key) const { return entering_[(size_t) key] != kNone; }

    /// Whether `key` would enter now: it is neither resident nor entering, and a slot is free or the least used
    /// resident has been used more than `margin` times less.
    bool wants(int key) const {
        if (key_.empty() || slot_of(key) != kNone || entering(key)) return false;
        if (!free_.empty()) return true;
        const int coldest = coldest_slot();
        return coldest != kNone && uses(key) > uses(key_[(size_t) coldest]) + margin_;
    }

    /// The resident that gives its slot to the next key to enter; kNone while a slot is free or nobody is resident.
    int leaving() const {
        if (!free_.empty()) return kNone;
        const int coldest = coldest_slot();
        return coldest == kNone ? kNone : key_[(size_t) coldest];
    }

    /// Starts `key` entering and returns its slot: a free one, else the least used resident's, whose key stops being
    /// resident now. kNone when `wants(key)` is false.
    int enter(int key) {
        if (!wants(key)) return kNone;
        int slot = kNone;
        if (!free_.empty()) {
            slot = free_.back();
            free_.pop_back();
        } else {
            slot = coldest_slot();
            slot_[(size_t) key_[(size_t) slot]] = kNone;
            --residents_;
        }
        key_[(size_t) slot] = kNone;
        entering_[(size_t) key] = slot;
        return slot;
    }

    /// `key` stops being resident and its slot is free again; nothing happens when it is not resident.
    void leave(int key) {
        const int slot = slot_of(key);
        if (slot == kNone) return;
        slot_[(size_t) key] = kNone;
        key_[(size_t) slot] = kNone;
        free_.push_back(slot);
        --residents_;
    }

    /// `key`'s bytes have landed in the slot `enter` gave it: it is resident.
    void land(int key) {
        const int slot = entering_[(size_t) key];
        entering_[(size_t) key] = kNone;
        slot_[(size_t) key] = slot;
        key_[(size_t) slot] = key;
        ++residents_;
    }

private:
    // The resident used least, the lowest slot among equals; kNone without residents.
    int coldest_slot() const {
        int coldest = kNone;
        for (int slot = 0; slot < (int) key_.size(); ++slot) {
            const int key = key_[(size_t) slot];
            if (key == kNone) continue;
            if (coldest == kNone || uses(key) < uses(key_[(size_t) coldest])) coldest = slot;
        }
        return coldest;
    }

    const int64_t* uses_ = nullptr; // [key] the caller's counts
    std::vector<int> slot_;         // [key] the slot it is resident in
    std::vector<int> entering_;     // [key] the slot its bytes are on their way to
    std::vector<int> key_;          // [slot] its resident
    std::vector<int> free_;
    int margin_ = 1;
    int residents_ = 0;
};

}  // namespace basalt::models::ergo
