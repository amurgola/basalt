// src/models/ergo/slot_lru_test.cpp - the cache bookkeeping: free slots first, then the least recently used, never a held one.
#include "models/ergo/slot_lru.hpp"

#include <cstdio>

using basalt::models::ergo::SlotLru;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-64s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    SlotLru lru;
    lru.add_slots(3);
    check(lru.slots() == 3 && lru.free_slots() == 3 && lru.find(7) == SlotLru::kNone, "three free slots, nothing found");
    const int a = lru.claim(10), b = lru.claim(11), c = lru.claim(12);
    check(a != b && b != c && a != c && lru.free_slots() == 0, "claims take the free slots, one each");
    check(lru.find(10) == a && lru.find(11) == b && lru.find(12) == c, "each key is found in its slot");

    check(lru.claim(13) == a && lru.find(10) == SlotLru::kNone && lru.find(13) == a, "a full cache gives up its oldest key");
    lru.touch(b);
    check(lru.claim(14) == c && lru.find(11) == b, "a touched slot outlives an older untouched one");

    // order now, oldest first: a (13), b (11), c (14)
    lru.hold(a);
    check(lru.claim(15) == b && lru.find(13) == a, "a held slot is passed over");
    lru.hold(b);
    lru.hold(c);
    check(lru.claim(16) == SlotLru::kNone && lru.find(16) == SlotLru::kNone, "nothing is given away when every slot is held");
    lru.hold(a);
    lru.release(a);
    check(lru.claim(16) == SlotLru::kNone, "a slot held twice stays held after one release");
    lru.release(a);
    check(lru.claim(16) == a && lru.find(13) == SlotLru::kNone, "a released slot gives way again");

    lru.add_slots(2);
    const int d = lru.claim(17);
    check(d >= 3 && lru.find(16) == a && lru.free_slots() == 1, "added slots are used before anything is evicted");
    return failures ? 1 : 0;
}
