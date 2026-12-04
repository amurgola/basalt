// src/models/ergo/kernels/attn.cu - Ergo's grouped-query attention: the query and key heads normed (and rotated on the
// window layers), the keys and values kept as fp16 cells by position, and a softmax over each row's span of cells.
#include "basalt/models/ergo/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>

namespace basalt::models::ergo {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, m));
    return v;
}

// The block's sum in a fixed order (the warps in turn); every thread gets it. `warps` is the block's warp count.
__device__ __forceinline__ float block_sum(float v, float* red, int warps) {
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < warps; ++i) r += red[i];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float block_max(float v, float* red, int warps) {
    v = warp_max(v);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
    for (int i = 1; i < warps; ++i) r = fmaxf(r, red[i]);
    __syncthreads();
    return r;
}

// The first cell and the number of cells row `pos` attends.
__device__ __forceinline__ int64_t span_lo(const AttnArgs& a, int64_t pos) {
    return a.window > 0 && pos >= a.window ? pos - a.window + 1 : 0;
}

// A block per (row, head slot) of head_dim threads: slots [0, heads) are query heads, the next kv_heads key heads, the
// last kv_heads value heads, in the order the fused projection lays them out.
__global__ void prepare_kernel(const float* __restrict__ qkv, const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                               const AttnArgs a, const int64_t pos0, float* __restrict__ q, __half* __restrict__ k_cache,
                               __half* __restrict__ v_cache) {
    __shared__ float normed[256];
    __shared__ float red[8];
    const int slot = blockIdx.x, t = blockIdx.y, d = threadIdx.x, hd = a.head_dim;
    const int64_t pos = pos0 + t;
    const float value = qkv[(size_t) t * (size_t) ((a.heads + 2 * a.kv_heads) * hd) + (size_t) slot * hd + d];
    if (slot >= a.heads + a.kv_heads) {
        v_cache[((size_t) pos * a.kv_heads + (slot - a.heads - a.kv_heads)) * hd + d] = __float2half(value);
        return;
    }
    const float mean = block_sum(value * value, red, hd / 32) / (float) hd;
    const bool query = slot < a.heads;
    normed[d] = value * (1.0f / sqrtf(mean + a.eps)) * (query ? q_norm[d] : k_norm[d]);
    __syncthreads();
    float out = normed[d];
    if (a.rope) {
        // pair i = (2i, 2i + 1) turns by pos * base^(-2i / head_dim); the angle in double, as the reference computes it
        const int pair = d >> 1;
        const double angle = (double) pos * pow((double) a.rope_base, -(double) (2 * pair) / (double) hd);
        const float c = (float) cos(angle), s = (float) sin(angle);
        out = (d & 1) ? normed[d] * c + normed[d - 1] * s : normed[d] * c - normed[d + 1] * s;
    }
    if (query) q[((size_t) t * a.heads + slot) * hd + d] = out;
    else k_cache[((size_t) pos * a.kv_heads + (slot - a.heads)) * hd + d] = __float2half(out);
}

// A block per (row, query head): the scores of the row's span, then their softmax in place.
__global__ void scores_kernel(const float* __restrict__ q, const __half* __restrict__ k_cache, const AttnArgs a,
                              const int64_t pos0, const int64_t span_cap, float* __restrict__ scores) {
    __shared__ float query[256];
    __shared__ float red[kWarps];
    const int h = blockIdx.x, t = blockIdx.y, hd = a.head_dim;
    const int64_t pos = pos0 + t, lo = span_lo(a, pos), span = pos - lo + 1;
    for (int d = threadIdx.x; d < hd; d += kThreads) query[d] = q[((size_t) t * a.heads + h) * hd + d];
    __syncthreads();
    const int key_head = h / (a.heads / a.kv_heads);
    float* row = scores + ((size_t) t * a.heads + h) * span_cap;
    float top = -INFINITY;
    for (int64_t j = threadIdx.x; j < span; j += kThreads) {
        const __half2* key = reinterpret_cast<const __half2*>(k_cache + ((size_t) (lo + j) * a.kv_heads + key_head) * hd);
        float acc = 0.f;
        for (int d = 0; d < hd / 2; ++d) {
            const float2 pair = __half22float2(key[d]);
            acc = fmaf(query[2 * d], pair.x, acc);
            acc = fmaf(query[2 * d + 1], pair.y, acc);
        }
        acc *= a.scale;
        row[j] = acc;
        top = fmaxf(top, acc);
    }
    top = block_max(top, red, kWarps);
    float sum = 0.f;
    for (int64_t j = threadIdx.x; j < span; j += kThreads) {
        const float e = expf(row[j] - top);
        row[j] = e;
        sum += e;
    }
    const float inverse = 1.0f / block_sum(sum, red, kWarps);
    for (int64_t j = threadIdx.x; j < span; j += kThreads) row[j] *= inverse;
}

// A block per (row, query head) of head_dim threads: the span's values weighted by the row's softmax.
__global__ void mix_kernel(const float* __restrict__ scores, const __half* __restrict__ v_cache, const AttnArgs a,
                           const int64_t pos0, const int64_t span_cap, float* __restrict__ out) {
    const int h = blockIdx.x, t = blockIdx.y, d = threadIdx.x, hd = a.head_dim;
    const int64_t pos = pos0 + t, lo = span_lo(a, pos), span = pos - lo + 1;
    const int value_head = h / (a.heads / a.kv_heads);
    const float* row = scores + ((size_t) t * a.heads + h) * span_cap;
    const __half* value = v_cache + ((size_t) lo * a.kv_heads + value_head) * hd + d;
    const size_t step = (size_t) a.kv_heads * hd;
    float acc = 0.f;
    for (int64_t j = 0; j < span; ++j) acc = fmaf(row[j], __half2float(value[(size_t) j * step]), acc);
    out[((size_t) t * a.heads + h) * hd + d] = acc;
}

int64_t span_cap_of(const AttnArgs& a, int64_t last_pos) {
    return a.window > 0 ? std::min<int64_t>(a.window, last_pos + 1) : last_pos + 1;
}

}  // namespace

void attn_prepare(const float* qkv, const float* q_norm, const float* k_norm, const AttnArgs& a, int64_t pos0, int n_tok,
                  float* q, void* k_cache, void* v_cache, void* stream) {
    prepare_kernel<<<dim3(a.heads + 2 * a.kv_heads, n_tok), a.head_dim, 0, (cudaStream_t) stream>>>(
        qkv, q_norm, k_norm, a, pos0, q, (__half*) k_cache, (__half*) v_cache);
    if (!stream) cudaStreamSynchronize(nullptr);
}

size_t attn_scores_floats(const AttnArgs& a, int n_tok, int64_t last_pos) {
    return (size_t) n_tok * a.heads * (size_t) span_cap_of(a, last_pos);
}

void attn_mix(const float* q, const void* k_cache, const void* v_cache, const AttnArgs& a, int64_t pos0, int n_tok,
              float* scores, float* out, void* stream) {
    const int64_t span_cap = span_cap_of(a, pos0 + n_tok - 1);
    const dim3 grid(a.heads, n_tok);
    scores_kernel<<<grid, kThreads, 0, (cudaStream_t) stream>>>(q, (const __half*) k_cache, a, pos0, span_cap, scores);
    mix_kernel<<<grid, a.head_dim, 0, (cudaStream_t) stream>>>(scores, (const __half*) v_cache, a, pos0, span_cap, out);
    if (!stream) cudaStreamSynchronize(nullptr);
}

}  // namespace basalt::models::ergo
