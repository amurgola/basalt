// src/models/ergo/pack.hpp - the Ergo .basalt pack as the loader sees it: geometry, the tensor table and the experts
// layout, all from the pack's meta section (tools/convert/checkpoint_ergo.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::ergo {

struct Geometry {
    int n_layers = 0, n_embd = 0, n_vocab = 0;
    int n_dense = 0;           ///< leading layers with a plain feed-forward block instead of experts
    int n_ff_dense = 0;        ///< their hidden width
    int heads = 0, kv_heads = 0, head_dim = 0;
    int window = 0;            ///< positions a window layer attends
    int full_every = 0;        ///< layer i attends every position, without rotary positions, when (i + 1) % full_every == 0
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_ff_shared = 0;
    float expert_scale = 1.f, rms_eps = 1e-12f, rope_base = 1e6f;
    int64_t context_length = 0;

    bool full_layer(int layer) const { return (layer + 1) % full_every == 0; }
    bool moe_layer(int layer) const { return layer >= n_dense; }
    int n_moe_layers() const { return n_layers - n_dense; }
};

struct TensorRef {
    int type = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
    uint64_t offset = 0;           ///< absolute file offset
    uint64_t bytes = 0;
};

/// One MoE layer's routed experts in the experts section: expert e is `blob_bytes` at `offset + e * blob_bytes`, its up
/// rows ([n_ff_exp][n_embd]) then its down rows ([n_embd][n_ff_exp]).
struct ExpertLayer {
    bool present = false;
    int up_type = 0, down_type = 0;
    uint64_t offset = 0, blob_bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;   ///< per layer
    core::FileRange experts_range;

    const TensorRef* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not an Ergo pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::ergo
