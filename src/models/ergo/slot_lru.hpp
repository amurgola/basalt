// src/models/ergo/slot_lru.hpp - which keys hold the slots of a cache, and which slot gives way next: a free one, else the
// least recently used one that nobody holds. Bookkeeping only; the caller owns the memory behind the slots.
#pragma once

#include <cstdint>
#include <unordered_map>
#include <vector>

namespace basalt::models::ergo {

class SlotLru {
public:
    static constexpr int kNone = -1;

    /// Adds `count` free slots after the ones there are.
    void add_slots(int count) {
        const int first = (int) nodes_.size();
        nodes_.resize((size_t) first + count);
        for (int slot = first + count - 1; slot >= first; --slot) free_.push_back(slot);
    }
    int slots() const { return (int) nodes_.size(); }
    int free_slots() const { return (int) free_.size(); }

    /// The slot holding `key`, or kNone.
    int find(uint64_t key) const {
        const auto it = slot_of_.find(key);
        return it == slot_of_.end() ? kNone : it->second;
    }

    /// Marks `slot` as the most recently used.
    void touch(int slot) {
        unlink(slot);
        link_newest(slot);
    }

    /// Gives `key` a slot as its most recently used one: a free slot, else the least recently used slot without a hold,
    /// whose key is forgotten. kNone when every slot is held.
    int claim(uint64_t key) {
        int slot = kNone;
        if (!free_.empty()) {
            slot = free_.back();
            free_.pop_back();
        } else {
            for (slot = oldest_; slot != kNone && nodes_[(size_t) slot].holds > 0;) slot = nodes_[(size_t) slot].newer;
            if (slot == kNone) return kNone;
            slot_of_.erase(nodes_[(size_t) slot].key);
            unlink(slot);
        }
        nodes_[(size_t) slot].key = key;
        slot_of_[key] = slot;
        link_newest(slot);
        return slot;
    }

    /// A held slot is never given away; holds count, so a slot may be held more than once.
    void hold(int slot) { ++nodes_[(size_t) slot].holds; }
    void release(int slot) { --nodes_[(size_t) slot].holds; }

private:
    struct Node {
        uint64_t key = 0;
        int older = kNone, newer = kNone;
        int holds = 0;
        bool linked = false;
    };

    void unlink(int slot) {
        Node& n = nodes_[(size_t) slot];
        if (!n.linked) return;
        if (n.older != kNone) nodes_[(size_t) n.older].newer = n.newer;
        else oldest_ = n.newer;
        if (n.newer != kNone) nodes_[(size_t) n.newer].older = n.older;
        else newest_ = n.older;
        n.older = n.newer = kNone;
        n.linked = false;
    }

    void link_newest(int slot) {
        Node& n = nodes_[(size_t) slot];
        n.older = newest_;
        n.newer = kNone;
        if (newest_ != kNone) nodes_[(size_t) newest_].newer = slot;
        else oldest_ = slot;
        newest_ = slot;
        n.linked = true;
    }

    std::vector<Node> nodes_;
    std::vector<int> free_;
    std::unordered_map<uint64_t, int> slot_of_;
    int oldest_ = kNone, newest_ = kNone;
};

}  // namespace basalt::models::ergo
