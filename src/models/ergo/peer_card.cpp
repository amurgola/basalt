// src/models/ergo/peer_card.cpp - a second card's expert slots and the pairs it computes.
#include "models/ergo/peer_card.hpp"

#include "models/ergo/expert_batch.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::models::ergo {
namespace {

namespace mmq = basalt::prefill::mmq;

constexpr int kFillsInFlight = 64;

// The card's work is queued with the card current; the main card is current again when the scope ends.
class OnDevice {
public:
    explicit OnDevice(int device) { cudaSetDevice(device); }
    ~OnDevice() { cudaSetDevice(0); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace

PeerCard::~PeerCard() {
    if (!stream_) return;
    OnDevice on(spec_.device);
    cudaStreamSynchronize(stream_);
    mmq_.reset();
    for (cudaEvent_t e : fill_events_) cudaEventDestroy(e);
    if (done_) cudaEventDestroy(done_);
    for (void* p : bufs_) cudaFree(p);
    if (arena_) cudaFree(arena_);
    cudaStreamDestroy(stream_);
}

bool PeerCard::open(PeerCardSpec spec, std::string& err) {
    spec_ = std::move(spec);
    OnDevice on(spec_.device);
    const std::string card = "the second card (CUDA device " + std::to_string(spec_.device) + ")";
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess || cudaEventCreateWithFlags(&done_, cudaEventDisableTiming) != cudaSuccess) {
        err = card + " cannot be opened";
        return false;
    }
    fill_events_.resize(kFillsInFlight);
    for (cudaEvent_t& e : fill_events_) cudaEventCreateWithFlags(&e, cudaEventDisableTiming);
    const uint64_t E = (uint64_t) spec_.n_embd, Fx = (uint64_t) spec_.n_ff, pairs = (uint64_t) spec_.max_pairs, f = sizeof(float);
    bool ok = true;
    auto take = [&](uint64_t bytes) -> void* {
        void* p = nullptr;
        if (!ok || cudaMalloc(&p, std::max<uint64_t>(bytes, 16)) != cudaSuccess) {
            cudaGetLastError();
            ok = false;
            return nullptr;
        }
        bufs_.push_back(p);
        return p;
    };
    scales_ = (float*) take((uint64_t) spec_.layers * (uint64_t) spec_.n_expert * 2 * f);
    x_ = (float*) take((uint64_t) spec_.max_rows * E * f);
    u_ = (float*) take(pairs * Fx * f);
    d_ = (float*) take(pairs * E * f);
    xq_ = take(mmq::q8_bytes((int64_t) pairs, (int64_t) std::max(E, Fx)));
    pair_row_ = (int32_t*) take(pairs * sizeof(int32_t));
    pair_expert_ = (int32_t*) take(pairs * sizeof(int32_t));
    bounds_ = (int32_t*) take((uint64_t) spec_.bounds_entries * sizeof(int32_t));
    ident_ = (int32_t*) take(pairs * sizeof(int32_t));
    if (!ok) {
        err = card + " has no room for its buffers";
        return false;
    }
    std::vector<int32_t> ident((size_t) pairs);
    std::iota(ident.begin(), ident.end(), 0);
    // in the stream's order: a plain copy of a small table may still be on its way when it returns
    cudaMemcpyAsync(ident_, ident.data(), ident.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream_);
    cudaStreamSynchronize(stream_);
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    slots_ = free_bytes > spec_.reserve_bytes ? (int) ((free_bytes - spec_.reserve_bytes) / spec_.blob_bytes) : 0;
    if (slots_ < 1 || cudaMalloc((void**) &arena_, (size_t) slots_ * spec_.blob_bytes) != cudaSuccess) {
        cudaGetLastError();
        err = card + " has no room for an expert beside its buffers";
        return false;
    }
    mmq_ = std::make_unique<mmq::Context>();
    mmq::load(kTypeNvfp4, spec_.n_ff);
    mmq::load(kTypeNvfp4, spec_.n_embd);
    return true;
}

bool PeerCard::set_scales(const std::vector<float>& scales) {
    if (scales.size() != (size_t) spec_.layers * (size_t) spec_.n_expert * 2) return false;
    OnDevice on(spec_.device);
    return cudaMemcpyAsync(scales_, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice, stream_) == cudaSuccess &&
           cudaStreamSynchronize(stream_) == cudaSuccess;
}

bool PeerCard::fill(int slot, const uint8_t* bytes) {
    if (fills_ == fill_events_.size()) return false;
    OnDevice on(spec_.device);
    if (cudaMemcpyAsync(arena_ + (size_t) slot * spec_.blob_bytes, bytes, spec_.blob_bytes, cudaMemcpyHostToDevice, stream_) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cudaEventRecord(fill_events_[(fill_first_ + fills_) % fill_events_.size()], stream_);
    ++fills_;
    return true;
}

void PeerCard::wait_fills() {
    if (fills_ == 0) return;
    OnDevice on(spec_.device);
    cudaStreamSynchronize(stream_);
}

int PeerCard::fills_landed() {
    if (fills_ == 0) return 0;
    OnDevice on(spec_.device);
    int landed = 0;
    while (fills_ > 0 && cudaEventQuery(fill_events_[fill_first_]) == cudaSuccess) {
        fill_first_ = (fill_first_ + 1) % fill_events_.size();
        --fills_;
        ++landed;
    }
    cudaGetLastError();   // a copy still in flight answers "not ready", which is not an error
    return landed;
}

bool PeerCard::launch(const PeerShare& share, std::string& err) {
    if (share.rows > spec_.max_rows || share.n_pairs > spec_.max_pairs || share.bounds_entries > spec_.bounds_entries) {
        err = "a layer's share is larger than the second card's buffers";
        return false;
    }
    OnDevice on(spec_.device);
    const size_t E = (size_t) spec_.n_embd, ints = sizeof(int32_t);
    cudaMemcpyAsync(x_, share.x, (size_t) share.rows * E * sizeof(float), cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(pair_row_, share.pair_row, (size_t) share.n_pairs * ints, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(pair_expert_, share.pair_expert, (size_t) share.n_pairs * ints, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(bounds_, share.bounds, (size_t) share.bounds_entries * ints, cudaMemcpyHostToDevice, stream_);
    ExpertBatchBuffers buffers;
    buffers.mmq = mmq_.get();
    buffers.stream = stream_;
    buffers.n_embd = spec_.n_embd;
    buffers.n_ff = spec_.n_ff;
    buffers.x = x_;
    buffers.pair_row = pair_row_;
    buffers.pair_expert = pair_expert_;
    buffers.bounds = bounds_;
    buffers.host_bounds = share.bounds;
    buffers.ident = ident_;
    buffers.scales = scales_ + (size_t) share.layer * (size_t) spec_.n_expert * 2;
    buffers.xq = xq_;
    buffers.u = u_;
    buffers.d = d_;
    const int* slot = share.slots;
    for (int b = 0; b < share.n_batches; ++b) {
        const ExpertBatch& batch = share.batches[b];
        std::vector<const uint8_t*> blobs((size_t) batch.count);
        for (int q = 0; q < batch.count; ++q) blobs[q] = arena_ + (size_t) *slot++ * spec_.blob_bytes;
        run_expert_batch(buffers, batch, blobs.data());
    }
    cudaMemcpyAsync(share.out, d_, (size_t) share.n_pairs * E * sizeof(float), cudaMemcpyDeviceToHost, stream_);
    if (cudaEventRecord(done_, stream_) != cudaSuccess) {
        err = "the second card refused a layer's share";
        return false;
    }
    launched_ = true;
    return true;
}

bool PeerCard::finish(std::string& err) {
    if (!launched_) return true;
    launched_ = false;
    OnDevice on(spec_.device);
    if (cudaEventSynchronize(done_) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        err = "the second card failed a layer's share";
        return false;
    }
    return true;
}

}  // namespace basalt::models::ergo
