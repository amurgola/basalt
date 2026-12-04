// src/models/ergo/expert_batch_parity.cpp - a batch of routed experts (run_expert_batch) against a plain CPU reference
// (double accumulation, no rounding of the activations) at a small size and at the model's (8192 wide, 4096 inner), on the
// first card and, when there is one, on a second card: the same card gives the same bits twice, and two cards agree within
// the rounding of the activations (their products sum in an order that follows the card's size). Exit 77 without a GPU.
#include "models/ergo/expert_batch.hpp"

#include "basalt/models/ergo/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::models::ergo;

namespace {

namespace mmq = basalt::prefill::mmq;

// The pack's 4 bit block: 64 values in four sub-blocks of 16, each with a UE4M3 scale; sub-block s keeps its codes in
// qs[8 s .. 8 s + 7], value j in the low half of byte j and value j + 8 in the high half.
constexpr int kBlockValues = 64, kSubValues = 16;
struct Block {
    uint8_t d[kBlockValues / kSubValues];
    uint8_t qs[kBlockValues / 2];
};
constexpr int kCodeValues[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};   // doubled

constexpr int kExperts = 2;
constexpr double kReferenceLimit = 0.05;   // 8 bit activations against none
constexpr double kCardsLimit = 0.01;       // the same rounding, summed in another order

struct Case {
    const char* name;
    int n_embd, n_ff;
    std::vector<int32_t> pair_row, pair_expert, bounds;   // the batch's pairs, grouped by expert
    std::vector<float> x;                                 // [rows][n_embd]
    std::vector<float> scales;                            // [expert]{up, down}
    std::vector<std::vector<uint8_t>> blobs;              // [expert] the up matrix, then the down matrix
    int pairs() const { return (int) pair_row.size(); }
};

std::mt19937 rng(11);
int failures = 0;

// Sub-block scales between a half and two, any code.
std::vector<uint8_t> random_blob(size_t bytes) {
    std::vector<uint8_t> blob(bytes);
    std::uniform_int_distribution<int> code(0, 255), scale(0x38, 0x47);
    for (size_t b = 0; b + sizeof(Block) <= bytes; b += sizeof(Block)) {
        Block* block = (Block*) (blob.data() + b);
        for (uint8_t& d : block->d) d = (uint8_t) scale(rng);
        for (uint8_t& q : block->qs) q = (uint8_t) code(rng);
    }
    return blob;
}

Case make_case(const char* name, int n_embd, int n_ff) {
    Case c;
    c.name = name;
    c.n_embd = n_embd;
    c.n_ff = n_ff;
    c.pair_row = {0, 2, 1};
    c.pair_expert = {0, 0, 1};
    c.bounds = {0, 2, 3};
    std::normal_distribution<float> normal(0.f, 1.f);
    c.x.resize((size_t) 3 * n_embd);
    for (float& v : c.x) v = normal(rng);
    const float up = 1.f / (4.f * std::sqrt((float) n_embd));
    c.scales = {up, 1.f, up * 1.5f, 0.5f};
    const size_t bytes = mmq::matrix_bytes(kTypeNvfp4, n_ff, n_embd) + mmq::matrix_bytes(kTypeNvfp4, n_embd, n_ff);
    for (int e = 0; e < kExperts; ++e) c.blobs.push_back(random_blob(bytes));
    return c;
}

// Value [row][col] of an NVFP4 matrix of `cols` columns.
double weight(const uint8_t* matrix, int cols, int row, int col) {
    const Block* block = (const Block*) matrix + (size_t) row * (cols / kBlockValues) + col / kBlockValues;
    const int sub = col % kBlockValues / kSubValues, j = col % kSubValues;
    const uint8_t byte = block->qs[8 * sub + j % 8];
    const int code = j < 8 ? byte & 15 : byte >> 4;
    const int v = block->d[sub] & 0x7F, e = v >> 3, m = v & 7;
    const double scale = v == 0 || v == 0x7F ? 0. : e == 0 ? m / 1024. : std::ldexp(1. + m / 8., e - 8);
    return kCodeValues[code] * scale;
}

// [pair][n_embd]: down(max(s_up up(x), 0)^2 s_down).
std::vector<float> reference(const Case& c) {
    const int E = c.n_embd, F = c.n_ff;
    std::vector<float> out((size_t) c.pairs() * E);
    std::vector<double> h((size_t) F);
    for (int p = 0; p < c.pairs(); ++p) {
        const int expert = c.pair_expert[(size_t) p];
        const uint8_t* up = c.blobs[(size_t) expert].data();
        const uint8_t* down = up + mmq::matrix_bytes(kTypeNvfp4, F, E);
        const float* x = c.x.data() + (size_t) c.pair_row[(size_t) p] * E;
        for (int j = 0; j < F; ++j) {
            double u = 0;
            for (int k = 0; k < E; ++k) u += weight(up, E, j, k) * x[k];
            const double a = std::max(u * c.scales[(size_t) expert * 2], 0.);
            h[(size_t) j] = a * a * c.scales[(size_t) expert * 2 + 1];
        }
        for (int i = 0; i < E; ++i) {
            double d = 0;
            for (int j = 0; j < F; ++j) d += weight(down, F, i, j) * h[(size_t) j];
            out[(size_t) p * E + i] = (float) d;
        }
    }
    return out;
}

// `count` values on the current card, `host`'s when given: copied in `stream`'s order, so a kernel launched on it later
// reads them whole (a plain copy of a small table may still be on its way when it returns).
template <class T> T* on_card(const T* host, size_t count, cudaStream_t stream) {
    T* p = nullptr;
    cudaMalloc(&p, count * sizeof(T) + 16);
    if (host) cudaMemcpyAsync(p, host, count * sizeof(T), cudaMemcpyHostToDevice, stream);
    return p;
}

// [pair][n_embd] from run_expert_batch on CUDA device `device`.
std::vector<float> run_on(int device, const Case& c) {
    cudaSetDevice(device);
    const size_t E = (size_t) c.n_embd, F = (size_t) c.n_ff, pairs = (size_t) c.pairs();
    cudaStream_t stream = nullptr;
    cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    std::vector<int32_t> ident(pairs);
    for (size_t p = 0; p < pairs; ++p) ident[p] = (int32_t) p;
    std::vector<void*> owned;
    auto keep = [&](auto* p) { owned.push_back((void*) p); return p; };
    ExpertBatchBuffers on;
    {
        mmq::Context context;
        mmq::load(kTypeNvfp4, c.n_ff);
        mmq::load(kTypeNvfp4, c.n_embd);
        on.mmq = &context;
        on.stream = stream;
        on.n_embd = c.n_embd;
        on.n_ff = c.n_ff;
        on.x = keep(on_card(c.x.data(), c.x.size(), stream));
        on.pair_row = keep(on_card(c.pair_row.data(), pairs, stream));
        on.pair_expert = keep(on_card(c.pair_expert.data(), pairs, stream));
        on.bounds = keep(on_card(c.bounds.data(), c.bounds.size(), stream));
        on.host_bounds = c.bounds.data();
        on.ident = keep(on_card(ident.data(), pairs, stream));
        on.scales = keep(on_card(c.scales.data(), c.scales.size(), stream));
        on.xq = keep(on_card<uint8_t>(nullptr, mmq::q8_bytes((int64_t) pairs, (int64_t) std::max(E, F)), stream));
        on.u = keep(on_card<float>(nullptr, pairs * F, stream));
        on.d = keep(on_card<float>(nullptr, pairs * E, stream));
        std::vector<const uint8_t*> blobs;
        for (const std::vector<uint8_t>& blob : c.blobs) blobs.push_back(keep(on_card(blob.data(), blob.size(), stream)));
        ExpertBatch batch;
        batch.count = kExperts;
        batch.pairs = (int) pairs;
        run_expert_batch(on, batch, blobs.data());
        cudaStreamSynchronize(stream);
    }
    std::vector<float> out(pairs * E);
    cudaMemcpy(out.data(), on.d, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    for (void* p : owned) cudaFree(p);
    cudaStreamDestroy(stream);
    cudaSetDevice(0);
    return out;
}

// The largest distance of a pair's row from the reference's, as a share of the reference row's norm.
double worst_row(const Case& c, const std::vector<float>& got, const std::vector<float>& want) {
    double worst = 0;
    for (int p = 0; p < c.pairs(); ++p) {
        double diff = 0, norm = 0;
        for (int i = 0; i < c.n_embd; ++i) {
            const double g = got[(size_t) p * c.n_embd + i], w = want[(size_t) p * c.n_embd + i];
            diff += (g - w) * (g - w);
            norm += w * w;
        }
        worst = std::max(worst, std::sqrt(diff / norm));
    }
    return worst;
}

void expect(bool ok, const char* what, const Case& c, double value, double limit) {
    std::printf("%s %s, %s: %.3g (limit %.3g)\n", ok ? "ok  " : "FAIL", c.name, what, value, limit);
    if (!ok) ++failures;
}

void check(const Case& c, int cards) {
    const std::vector<float> want = reference(c);
    const std::vector<float> first = run_on(0, c);
    const double off = worst_row(c, first, want);
    expect(off <= kReferenceLimit, "first card against the reference", c, off, kReferenceLimit);
    const std::vector<float> again = run_on(0, c);
    const bool same = std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0;
    expect(same, "first card twice, the second run against the first", c, same ? 0 : std::max(worst_row(c, again, first), 1e-30), 0);
    if (cards < 2) return;
    const std::vector<float> second = run_on(1, c);
    const double second_off = worst_row(c, second, want), apart = worst_row(c, second, first);
    expect(second_off <= kReferenceLimit, "second card against the reference", c, second_off, kReferenceLimit);
    expect(apart <= kCardsLimit, "second card against the first", c, apart, kCardsLimit);
}

}  // namespace

int main() {
    int cards = 0;
    if (cudaGetDeviceCount(&cards) != cudaSuccess || cards < 1) {
        std::printf("no GPU\n");
        return 77;
    }
    if (cards < 2) std::printf("one card: the second card's checks are skipped\n");
    check(make_case("small (2048 wide, 1024 inner)", 2048, 1024), cards);
    check(make_case("model (8192 wide, 4096 inner)", 8192, 4096), cards);
    std::printf(failures ? "FAILED\n" : "ok\n");
    return failures ? 1 : 0;
}
