// include/basalt/models/ergo/kernels.hpp - the Ergo kernels the shared ones do not cover: its grouped-query attention
// (query and key heads normed, rotary positions on the window layers only), the gated residual, the squared ReLU of its
// feed-forward blocks and the routed experts' normed, weighted sum.
//
// Every call takes any number of rows and a row's result does not depend on the rows beside it. All activations are fp32
// and all pointers device memory; `stream` may be null (the call then synchronises).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::ergo {

// ---- attention ----------------------------------------------------------------------------------------------------

struct AttnArgs {
    int heads = 64;            ///< query heads
    int kv_heads = 8;          ///< key and value heads; query head h reads key/value head h / (heads / kv_heads)
    int head_dim = 128;        ///< a multiple of 32, at most 256
    float eps = 1e-12f;        ///< of the query and key norms
    bool rope = true;          ///< a window layer: consecutive pairs rotate by the position; a full layer has no positions
    float rope_base = 1e6f;
    int window = 512;          ///< a window layer attends the last `window` positions, the row's own included; 0: every position
    float scale = 0.08838835f; ///< of the scores, 1 / sqrt(head_dim)
};

/// Width of one row of the fused projection: the query heads, then the key heads, then the value heads.
inline int qkv_width(const AttnArgs& a) { return (a.heads + 2 * a.kv_heads) * a.head_dim; }
/// Values of one position's keys (or values) in a cache: fp16 [kv_heads][head_dim].
inline int cell_width(const AttnArgs& a) { return a.kv_heads * a.head_dim; }

/// The attention inputs of n_tok rows at positions pos0 + t. `qkv` is the fused projection [t][qkv_width]. Writes
/// q [t][heads][head_dim] = rms_norm(query head) * q_norm (rotated on a window layer), and cell pos0 + t of the caches:
/// k_cache = rms_norm(key head) * k_norm (rotated the same way), v_cache = the value heads, both fp16 [cell][cell_width].
void attn_prepare(const float* qkv, const float* q_norm, const float* k_norm, const AttnArgs& a, int64_t pos0, int n_tok,
                  float* q, void* k_cache, void* v_cache, void* stream);

/// Floats of the `scores` workspace attn_mix needs for n_tok rows whose last row is at position `last_pos`.
size_t attn_scores_floats(const AttnArgs& a, int n_tok, int64_t last_pos);

/// out [t][heads * head_dim]: row t (position pos0 + t) attends the cells [lo, pos0 + t], lo = 0 on a full layer and
/// max(0, pos0 + t - window + 1) on a window layer: softmax of scale * q . k over them, times the values.
void attn_mix(const float* q, const void* k_cache, const void* v_cache, const AttnArgs& a, int64_t pos0, int n_tok,
              float* scores, float* out, void* stream);

// ---- residual and feed-forward --------------------------------------------------------------------------------------

/// out[t][i] = branch[t][i] + resid_scale[i] * x[t][i]: the gated residual, the branch's own gate already in its norm weight.
void gate_add(const float* branch, const float* x, const float* resid_scale, int n_tok, int n, float* out, void* stream);

/// out[i] = a[i] + b[i] over `count` values.
void add_rows(const float* a, const float* b, int64_t count, float* out, void* stream);

/// h[i] = max(v[i], 0)^2 over `count` values.
void relu_squared(const float* v, int64_t count, float* h, void* stream);

/// The same for routed experts, whose NVFP4 products come without the per-expert scales: row p belongs to expert
/// pair_expert[p] and h[p][j] = max(s_up u[p][j], 0)^2 * s_down with {s_up, s_down} = scales[2 * expert], so the down
/// product of h is the expert's true output.
void routed_relu_squared(const float* u, const int32_t* pair_expert, const float* scales, int n_pairs, int n_ff, float* h,
                         void* stream);

/// The routed experts' sum: out[t] = sum over k < K of weights[t][k] * rms_norm(d[pair_of[t][k]]) * norm_scales[ids[t][k]],
/// in the order of k. `d` holds one expert output row of n values per (row, expert) pair; `norm_scales` is [expert][n].
void routed_combine(const float* d, const int32_t* pair_of, const int32_t* ids, const float* weights, const float* norm_scales,
                    int n_tok, int K, int n, float eps, float* out, void* stream);

}  // namespace basalt::models::ergo
