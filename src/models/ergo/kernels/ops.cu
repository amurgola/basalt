// src/models/ergo/kernels/ops.cu - Ergo's small row kernels: the gated residual, the squared ReLU of its feed-forward
// blocks, and the routed experts' output norm and weighted sum.
#include "basalt/models/ergo/kernels.hpp"

#include <cuda_runtime.h>

namespace basalt::models::ergo {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

// The block's sum in a fixed order (the warps in turn); every thread gets it.
__device__ __forceinline__ float block_sum(float v, float* red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < kWarps; ++i) r += red[i];
    __syncthreads();
    return r;
}

__global__ void gate_add_kernel(const float* __restrict__ branch, const float* __restrict__ x,
                                const float* __restrict__ resid_scale, int n, float* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t at = (size_t) blockIdx.y * n + i;
    out[at] = fmaf(resid_scale[i], x[at], branch[at]);
}

__global__ void add_kernel(const float* __restrict__ a, const float* __restrict__ b, int64_t count, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) out[i] = a[i] + b[i];
}

__global__ void relu_squared_kernel(const float* __restrict__ v, int64_t count, float* __restrict__ h) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const float r = fmaxf(v[i], 0.f);
    h[i] = r * r;
}

__global__ void routed_relu_squared_kernel(const float* __restrict__ u, const int32_t* __restrict__ pair_expert,
                                           const float* __restrict__ scales, int n_ff, float* __restrict__ h) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x, p = blockIdx.y;
    if (j >= n_ff) return;
    const float* s = scales + 2 * (size_t) pair_expert[p];
    const float r = fmaxf(s[0] * u[(size_t) p * n_ff + j], 0.f);
    h[(size_t) p * n_ff + j] = r * r * s[1];
}

// A block per row: each of its K experts' output rows is normed, scaled and added in turn.
__global__ void routed_combine_kernel(const float* __restrict__ d, const int32_t* __restrict__ pair_of,
                                      const int32_t* __restrict__ ids, const float* __restrict__ weights,
                                      const float* __restrict__ norm_scales, int K, int n, float eps, float* __restrict__ out) {
    __shared__ float red[kWarps];
    const int t = blockIdx.x;
    float* sum = out + (size_t) t * n;
    for (int i = threadIdx.x; i < n; i += kThreads) sum[i] = 0.f;
    for (int k = 0; k < K; ++k) {
        const float* row = d + (size_t) pair_of[t * K + k] * n;
        const float* scale = norm_scales + (size_t) ids[t * K + k] * n;
        float squares = 0.f;
        for (int i = threadIdx.x; i < n; i += kThreads) squares = fmaf(row[i], row[i], squares);
        const float mean = block_sum(squares, red) / (float) n;
        const float gain = weights[t * K + k] * (1.0f / sqrtf(mean + eps));
        for (int i = threadIdx.x; i < n; i += kThreads) sum[i] = fmaf(row[i] * gain, scale[i], sum[i]);
    }
}

unsigned blocks_for(int64_t count) { return (unsigned) ((count + kThreads - 1) / kThreads); }

void finish(void* stream) {
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace

void gate_add(const float* branch, const float* x, const float* resid_scale, int n_tok, int n, float* out, void* stream) {
    gate_add_kernel<<<dim3(blocks_for(n), n_tok), kThreads, 0, (cudaStream_t) stream>>>(branch, x, resid_scale, n, out);
    finish(stream);
}

void add_rows(const float* a, const float* b, int64_t count, float* out, void* stream) {
    add_kernel<<<blocks_for(count), kThreads, 0, (cudaStream_t) stream>>>(a, b, count, out);
    finish(stream);
}

void relu_squared(const float* v, int64_t count, float* h, void* stream) {
    relu_squared_kernel<<<blocks_for(count), kThreads, 0, (cudaStream_t) stream>>>(v, count, h);
    finish(stream);
}

void routed_relu_squared(const float* u, const int32_t* pair_expert, const float* scales, int n_pairs, int n_ff, float* h,
                         void* stream) {
    if (n_pairs <= 0) return;
    routed_relu_squared_kernel<<<dim3(blocks_for(n_ff), n_pairs), kThreads, 0, (cudaStream_t) stream>>>(u, pair_expert, scales, n_ff, h);
    finish(stream);
}

void routed_combine(const float* d, const int32_t* pair_of, const int32_t* ids, const float* weights, const float* norm_scales,
                    int n_tok, int K, int n, float eps, float* out, void* stream) {
    routed_combine_kernel<<<n_tok, kThreads, 0, (cudaStream_t) stream>>>(d, pair_of, ids, weights, norm_scales, K, n, eps, out);
    finish(stream);
}

}  // namespace basalt::models::ergo
