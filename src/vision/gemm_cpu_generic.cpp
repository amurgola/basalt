// src/vision/gemm_cpu_generic.cpp - see gemm_cpu.hpp.  The products of gemm_cpu.cpp for a host that is not x86-64
// (aarch64), in plain C++: the same 4 x 4 tile and the same sums in the same order (eight lanes per output, each a
// fused multiply-add chain, then the lanes added the way the AVX2 file's horizontal sum adds them), which the compiler
// turns into the host's vector instructions.
#include "gemm_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>

namespace basalt::vision {

namespace {

constexpr int kLanes = 8;

inline float bf16_round(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&f, &u, 4);
    return f;
}

// lanes (0+4, 1+5, 2+6, 3+7), then (0+2, 1+3), then the two
inline float hsum(const float* v) {
    const float a0 = v[0] + v[4], a1 = v[1] + v[5], a2 = v[2] + v[6], a3 = v[3] + v[7];
    return (a0 + a2) + (a1 + a3);
}

// Y rows [m0,m0+rows) x columns [n0, n0+4): W rows as fp32 in wf (4 x K)
void tile(const float* X, const float* wf, float* Y, int m0, int rows, int n0, int ncols, int N, int K) {
    float acc[4][4][kLanes] = {};
    int k = 0;
    for (; k + kLanes <= K; k += kLanes) {
        for (int i = 0; i < rows; ++i) {
            const float* xv = X + (size_t) (m0 + i) * K + k;
            for (int j = 0; j < 4; ++j) {
                const float* w = wf + (size_t) j * K + k;
                float* a = acc[i][j];
                for (int l = 0; l < kLanes; ++l) a[l] = std::fma(xv[l], w[l], a[l]);
            }
        }
    }
    for (int i = 0; i < rows; ++i)
        for (int j = 0; j < ncols; ++j) {
            float s = hsum(acc[i][j]);
            for (int kk = k; kk < K; ++kk) s += X[(size_t) (m0 + i) * K + kk] * wf[(size_t) j * K + kk];
            Y[(size_t) (m0 + i) * N + n0 + j] = s;
        }
}

template <class LoadRow>
void run(const float* X, float* Y, int M, int N, int K, int threads, LoadRow load) {
    threads = std::max(1, std::min(threads, (N + 3) / 4));
    auto work = [&](int a, int b) {   // column tiles [a, b)
        std::vector<float> wf((size_t) 4 * K);
        for (int t = a; t < b; ++t) {
            const int n0 = t * 4, nc = std::min(4, N - n0);
            for (int j = 0; j < 4; ++j) {
                if (j < nc) load(n0 + j, wf.data() + (size_t) j * K);
                else std::fill_n(wf.data() + (size_t) j * K, K, 0.0f);
            }
            for (int m0 = 0; m0 < M; m0 += 4) tile(X, wf.data(), Y, m0, std::min(4, M - m0), n0, nc, N, K);
        }
    };
    const int tiles = (N + 3) / 4;
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; ++t) {
        const int a = (int) ((int64_t) tiles * t / threads), b = (int) ((int64_t) tiles * (t + 1) / threads);
        if (threads == 1) work(a, b);
        else ts.emplace_back(work, a, b);
    }
    for (auto& t : ts) t.join();
}

}  // namespace

bool cpu_has_bf16() { return false; }   // AVX-512 BF16 is x86's; gemm_bf16_avx512 is not in this build

void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, int threads, bool round_x) {
    std::vector<float> xr;
    if (round_x) {
        xr.resize((size_t) M * K);
        for (size_t i = 0; i < xr.size(); ++i) xr[i] = bf16_round(X[i]);
        X = xr.data();
    }
    run(X, Y, M, N, K, threads, [&](int n, float* dst) {
        const uint16_t* w = W + (size_t) n * K;
        for (int k = 0; k < K; ++k) {
            const uint32_t u = (uint32_t) w[k] << 16;
            std::memcpy(dst + k, &u, 4);
        }
    });
}

void gemm_f32w(const float* X, const float* W, float* Y, int M, int N, int K, int threads) {
    run(X, Y, M, N, K, threads, [&](int n, float* dst) { std::memcpy(dst, W + (size_t) n * K, sizeof(float) * K); });
}

}  // namespace basalt::vision
