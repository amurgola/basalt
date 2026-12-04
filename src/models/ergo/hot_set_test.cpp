// src/models/ergo/hot_set_test.cpp - the ranked tier's bookkeeping over the caller's use counts: free slots first, then
// only a key used more than the least used resident, which leaves at once; an entering key is resident when its bytes
// have landed.
#include "models/ergo/hot_set.hpp"

#include <cstdio>

using basalt::models::ergo::HotSet;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%-72s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };

    int64_t uses[10] = {};
    HotSet hot;
    hot.open(uses, 10, 2);
    check(hot.slots() == 2 && hot.residents() == 0 && hot.slot_of(3) == HotSet::kNone, "two free slots, nobody resident");
    check(hot.wants(3) && hot.wants(4), "a free slot takes any key, used or not");
    const int a = hot.enter(3);
    check(a != HotSet::kNone && hot.entering(3) && hot.slot_of(3) == HotSet::kNone && !hot.wants(3), "an entering key has a slot, is not resident, is not wanted again");
    const int b = hot.enter(4);
    check(b != HotSet::kNone && b != a, "the second key takes the other slot");
    check(!hot.wants(5) && hot.enter(5) == HotSet::kNone, "nothing enters while every slot is entering");
    check(hot.leaving() == HotSet::kNone, "nobody is leaving while nobody is resident");
    hot.land(3);
    hot.land(4);
    check(hot.slot_of(3) == a && hot.slot_of(4) == b && hot.residents() == 2 && !hot.entering(3), "landed keys are resident in their slots");

    uses[3] = 5;
    uses[4] = 2;
    uses[5] = 3;
    check(hot.leaving() == 4, "the least used resident is the one to leave");
    check(!hot.wants(5), "a key one use ahead of the least used resident stays out (margin 1)");
    uses[5] += 1;
    check(hot.wants(5) && !hot.wants(6), "a key more than the margin ahead is wanted; an unused one is not");
    check(hot.enter(5) == b && hot.slot_of(4) == HotSet::kNone && hot.residents() == 1, "it takes the least used resident's slot, which leaves at once");
    check(hot.slot_of(3) == a, "the more used resident keeps its slot");
    uses[6] = 100;
    check(hot.wants(6) && hot.enter(6) == a && !hot.wants(4), "the slot of an entering key is never the one given away");
    hot.land(5);
    hot.land(6);
    check(hot.slot_of(5) == b && hot.slot_of(6) == a && hot.residents() == 2, "both entered keys are resident");
    check(hot.uses(6) == 100 && hot.uses(3) == 5, "uses are kept for keys that left");

    HotSet roomy;
    roomy.open(uses, 10, 2);
    roomy.enter(3);
    roomy.land(3);
    check(roomy.residents() == 1 && roomy.leaving() == HotSet::kNone, "nobody is leaving while a slot is free");
    roomy.enter(4);
    roomy.land(4);
    const int freed = roomy.slot_of(4);
    roomy.leave(4);
    roomy.leave(7);
    check(roomy.residents() == 1 && roomy.slot_of(4) == HotSet::kNone && roomy.wants(7), "a key that leaves frees its slot; one that is not resident changes nothing");
    check(roomy.enter(7) == freed, "the freed slot is the next one given");

    int64_t one[4] = {0, 9, 0, 0};
    HotSet none;
    none.open(one, 4, 0);
    check(!none.wants(1) && none.enter(1) == HotSet::kNone, "a tier without slots takes nothing");

    std::printf(failures ? "FAILED: %d\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
