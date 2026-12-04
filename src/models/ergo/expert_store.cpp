// src/models/ergo/expert_store.cpp - the card and RAM caches of Ergo's routed experts over the pack file.
#include "models/ergo/expert_store.hpp"

#include "basalt/platform/memory.hpp"

#include <algorithm>

namespace basalt::models::ergo {

ExpertStore::~ExpertStore() {
    std::string ignored;
    if (reads_.busy()) reads_.wait(ignored);
    if (uploaded_) {
        cudaEventSynchronize(uploaded_);
        cudaEventDestroy(uploaded_);
    }
    for (uint8_t* segment : segments_) cudaFreeHost(segment);
    if (arena_) cudaFree(arena_);
}

bool ExpertStore::open(ExpertStoreSpec spec, std::string& err) {
    spec_ = std::move(spec);
    if (spec_.device_slots < kBatch || spec_.ram_places < 2 * kBatch) {
        err = "the expert caches need at least " + std::to_string(kBatch) + " experts on the card and " +
              std::to_string(2 * kBatch) + " in RAM (" + std::to_string(spec_.device_slots) + " and " +
              std::to_string(spec_.ram_places) + " fit)";
        return false;
    }
    if (cudaMalloc((void**) &arena_, (size_t) spec_.device_slots * spec_.blob_bytes) != cudaSuccess) {
        cudaGetLastError();
        err = "out of device memory for " + std::to_string(spec_.device_slots) + " expert slots";
        return false;
    }
    card_.add_slots(spec_.device_slots);
    if (cudaEventCreateWithFlags(&uploaded_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create the expert copies' event";
        return false;
    }
    return reads_.open(spec_.path, spec_.fd, err);
}

ExpertStore::Home ExpertStore::home(int layer, int expert) const {
    const uint64_t key = key_of(layer, expert);
    if (card_.find(key) != SlotLru::kNone) return Home::Card;
    return ram_.find(key) != SlotLru::kNone ? Home::Ram : Home::File;
}

bool ExpertStore::read_ahead(int layer, const int32_t* experts, int n, std::string& err) {
    if (n > kBatch) {
        err = "an expert batch of " + std::to_string(n) + " is larger than " + std::to_string(kBatch);
        return false;
    }
    if (!wait_reads(err)) return false;
    hold_ram_residents(layer, experts, n);
    if (!start_file_reads(layer, experts, n, err)) return false;
    staged_layer_ = layer;
    staged_experts_.assign(experts, experts + n);
    return true;
}

bool ExpertStore::acquire(int layer, const int32_t* experts, int n, cudaStream_t stream, const uint8_t** blobs, std::string& err) {
    if (!staged(layer, experts, n) && !read_ahead(layer, experts, n, err)) return false;
    staged_layer_ = -1;
    if (!wait_reads(err)) return false;
    release_card_holds();
    hold_card_residents(layer, experts, n, blobs);
    return upload_missing(layer, experts, n, stream, blobs, err);
}

bool ExpertStore::fetch(int layer, const int32_t* experts, int n, std::string& err) {
    if (!read_ahead(layer, experts, n, err) || !wait_reads(err)) return false;
    staged_layer_ = -1;
    for (int place : incoming_) ram_.release(place);
    incoming_.clear();
    return true;
}

bool ExpertStore::keep(int layer, int expert) {
    const int slot = card_.find(key_of(layer, expert));
    if (slot == SlotLru::kNone) return false;
    card_.hold(slot);
    return true;
}

void ExpertStore::drop(int layer, int expert) {
    const int slot = card_.find(key_of(layer, expert));
    if (slot != SlotLru::kNone) card_.release(slot);
}

const uint8_t* ExpertStore::hold_place(int layer, int expert, int& place) {
    place = ram_.find(key_of(layer, expert));
    if (place == SlotLru::kNone || lent_ + 2 * kBatch >= spec_.ram_places) return nullptr;
    ram_.hold(place);
    ++lent_;
    return place_ptr(place);
}

// The reads in flight have landed; the wait is counted.
bool ExpertStore::wait_reads(std::string& err) {
    if (!reads_.busy()) return true;
    const auto started = std::chrono::steady_clock::now();
    const bool ok = reads_.wait(err);
    counts_.file_wait_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    return ok;
}

uint8_t* ExpertStore::place_ptr(int place) const {
    return segments_[(size_t) place / kSegmentPlaces] + (size_t) (place % kSegmentPlaces) * spec_.blob_bytes;
}

bool ExpertStore::staged(int layer, const int32_t* experts, int n) const {
    return layer == staged_layer_ && (int) staged_experts_.size() == n && std::equal(experts, experts + n, staged_experts_.begin());
}

// The batch's experts that RAM has and the card does not keep their places through the reads the batch starts.
void ExpertStore::hold_ram_residents(int layer, const int32_t* experts, int n) {
    for (int i = 0; i < n; ++i) {
        const uint64_t key = key_of(layer, experts[i]);
        const int place = ram_.find(key);
        if (card_.find(key) != SlotLru::kNone || place == SlotLru::kNone) continue;
        ram_.touch(place);
        ram_.hold(place);
        incoming_.push_back(place);
        ++counts_.ram;
    }
}

bool ExpertStore::start_file_reads(int layer, const int32_t* experts, int n, std::string& err) {
    std::vector<core::FileReads::Blob> blobs;
    for (int i = 0; i < n; ++i) {
        const uint64_t key = key_of(layer, experts[i]);
        if (card_.find(key) != SlotLru::kNone || ram_.find(key) != SlotLru::kNone) continue;
        const int place = claim_place(key, err);
        if (place == SlotLru::kNone) return false;
        ram_.hold(place);
        incoming_.push_back(place);
        blobs.push_back({spec_.layer_offsets[(size_t) layer] + (uint64_t) experts[i] * spec_.blob_bytes, spec_.blob_bytes, place_ptr(place)});
        ++counts_.file;
    }
    if (!blobs.empty()) reads_.start(blobs);
    return true;
}

// A RAM place for `key`: a free one (the tier grows while it may), else the least recently used one no batch needs.
int ExpertStore::claim_place(uint64_t key, std::string& err) {
    release_uploaded(false);
    if (ram_.free_slots() == 0 && ram_.slots() < spec_.ram_places) grow_ram();
    int place = ram_.claim(key);
    if (place == SlotLru::kNone) {
        release_uploaded(true);
        place = ram_.claim(key);
    }
    if (place == SlotLru::kNone) err = "the RAM expert cache of " + std::to_string(ram_.slots()) + " places is too small for one batch";
    return place;
}

// Another segment of page-locked places, unless the RAM left for the system would go below its reserve: the tier then
// stays the size it is.
bool ExpertStore::grow_ram() {
    const int places = std::min(kSegmentPlaces, spec_.ram_places - ram_.slots());
    const uint64_t bytes = (uint64_t) places * spec_.blob_bytes;
    bool known = false;
    const uint64_t budget = platform::ram_budget(&known);
    void* segment = nullptr;
    if ((known && budget < bytes) || cudaHostAlloc(&segment, bytes, spec_.portable ? cudaHostAllocPortable : cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        spec_.ram_places = ram_.slots();
        return false;
    }
    segments_.push_back((uint8_t*) segment);
    ram_.add_slots(places);
    return true;
}

// The places whose copies to the card have been read are free to give way again.
void ExpertStore::release_uploaded(bool wait) {
    if (uploading_.empty()) return;
    if (wait) cudaEventSynchronize(uploaded_);
    else if (cudaEventQuery(uploaded_) != cudaSuccess) return;
    for (int place : uploading_) ram_.release(place);
    uploading_.clear();
}

void ExpertStore::release_card_holds() {
    for (int slot : card_held_) card_.release(slot);
    card_held_.clear();
}

void ExpertStore::hold_card_residents(int layer, const int32_t* experts, int n, const uint8_t** blobs) {
    for (int i = 0; i < n; ++i) {
        const int slot = card_.find(key_of(layer, experts[i]));
        blobs[i] = nullptr;
        if (slot == SlotLru::kNone) continue;
        card_.touch(slot);
        card_.hold(slot);
        card_held_.push_back(slot);
        blobs[i] = arena_ + (size_t) slot * spec_.blob_bytes;
        ++counts_.card;
    }
}

// The batch's experts the card lacks are in RAM by now: each takes a slot and its copy is queued.
bool ExpertStore::upload_missing(int layer, const int32_t* experts, int n, cudaStream_t stream, const uint8_t** blobs, std::string& err) {
    bool copied = false;
    for (int i = 0; i < n; ++i) {
        if (blobs[i]) continue;
        const uint64_t key = key_of(layer, experts[i]);
        const int place = ram_.find(key);
        const int slot = place == SlotLru::kNone ? SlotLru::kNone : card_.claim(key);
        if (slot == SlotLru::kNone) {
            err = "expert " + std::to_string(experts[i]) + " of layer " + std::to_string(layer) + " has no place to be copied from or to";
            return false;
        }
        card_.hold(slot);
        card_held_.push_back(slot);
        uint8_t* blob = arena_ + (size_t) slot * spec_.blob_bytes;
        if (cudaMemcpyAsync(blob, place_ptr(place), spec_.blob_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "an expert's copy to the card failed";
            return false;
        }
        blobs[i] = blob;
        copied = true;
    }
    if (copied) cudaEventRecord(uploaded_, stream);
    uploading_.insert(uploading_.end(), incoming_.begin(), incoming_.end());
    incoming_.clear();
    if (!copied) release_uploaded(false);
    return true;
}

}  // namespace basalt::models::ergo
