// src/models/ergo/model.cpp - loads an Ergo pack: the dense tensors to the main card, its BF16 matrices rounded on the way
// to the 8-bit form when the card has the room and to the 4-bit form when it has not.
#include "models/ergo/model.hpp"

#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/ergo/expert_store.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>

namespace basalt::models::ergo {
namespace {

constexpr int kTypeF32 = 0, kTypeQ4_0 = 2, kTypeQ8_0 = 8, kTypeBF16 = 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
// device memory left for the kernels' modules, the sampler and the driver beside what the model counts
constexpr uint64_t kHeadroomBytes = 768 * kMiB;
const char* const kEmbedding = "token_embd.weight";

bool is_matrix(const TensorRef& t) { return t.type == kTypeBF16 && t.shape.size() == 2 && t.shape[0] % 32 == 0; }

uint64_t block_bytes(int type) { return type == kTypeQ8_0 ? 34 : 18; }

uint64_t matrix_bytes(const TensorRef& t, int type) { return t.shape[0] * t.shape[1] / 32 * block_bytes(type); }

// The tensors the forward reads: every layer's, a dense layer's, a MoE layer's.
const char* const kLayerTensors[] = {"attn_norm.weight", "attn_qkv.weight", "attn_q_norm.weight", "attn_k_norm.weight",
                                     "attn_output.weight", "attn_post_norm.weight", "attn_resid_scale.weight", "ffn_norm.weight",
                                     "ffn_post_norm.weight", "ffn_resid_scale.weight"};
const char* const kDenseTensors[] = {"ffn_up.weight", "ffn_down.weight"};
const char* const kMoeTensors[] = {"ffn_gate_inp.weight", "ffn_exp_probs_b.bias", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
                                   "ffn_post_shexp_norm.weight", "ffn_post_exp_norm.weight", "ffn_exp_scale.weight"};

uint64_t min_slot_bytes(const Pack& p) {
    uint64_t blob = 0;
    for (const ExpertLayer& layer : p.experts) blob = std::max(blob, layer.blob_bytes);
    return blob * 2 * ExpertStore::kBatch;
}

}  // namespace

ErgoModel::ErgoModel() = default;

ErgoModel::~ErgoModel() {
    for (auto& [name, t] : dev_)
        if (t.ptr) cudaFree(t.ptr);
    if (fd_ >= 0) platform::close_fd(fd_);
}

const DevTensor* ErgoModel::tensor(const std::string& name) const {
    auto it = dev_.find(name);
    return it == dev_.end() ? nullptr : &it->second;
}

bool ErgoModel::embedding_rows(const int32_t* tokens, int n, float* out) const {
    const uint64_t row = (uint64_t) geo().n_embd * sizeof(float);
    for (int t = 0; t < n; ++t)
        if (tokens[t] < 0 || tokens[t] >= geo().n_vocab ||
            !platform::pread_all(fd_, out + (size_t) t * geo().n_embd, row, embedding_offset_ + (uint64_t) tokens[t] * row))
            return false;
    return true;
}

// The first tensor the forward reads that the pack lacks, or empty.
std::string ErgoModel::missing_tensor() const {
    for (const char* name : {"output_norm.weight", "output.weight"})
        if (!pack_.find(name)) return name;
    for (int l = 0; l < geo().n_layers; ++l) {
        const std::string prefix = "blk." + std::to_string(l) + ".";
        for (const char* suffix : kLayerTensors)
            if (!pack_.find(prefix + suffix)) return prefix + suffix;
        if (geo().moe_layer(l)) {
            for (const char* suffix : kMoeTensors)
                if (!pack_.find(prefix + suffix)) return prefix + suffix;
        } else {
            for (const char* suffix : kDenseTensors)
                if (!pack_.find(prefix + suffix)) return prefix + suffix;
        }
    }
    return {};
}

uint64_t ErgoModel::dense_bytes(int matrix_type) const {
    uint64_t bytes = 0;
    for (const auto& [name, t] : pack_.tensors)
        if (name != kEmbedding) bytes += is_matrix(t) ? matrix_bytes(t, matrix_type) : t.bytes;
    return bytes;
}

// Q8_0 when the card holds the matrices in it beside the session and the fewest expert slots, else Q4_0.
int ErgoModel::choose_matrix_type(std::string& err) const {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) {
        err = "cannot read the card's free memory";
        return -1;
    }
    const uint64_t beside = session_bytes(geo(), context_) + min_slot_bytes(pack_) + kHeadroomBytes + (uint64_t) flags_.vram_reserve_mib * kMiB;
    for (int type : {kTypeQ8_0, kTypeQ4_0})
        if (dense_bytes(type) + beside <= free_bytes) return type;
    char text[256];
    std::snprintf(text, sizeof text, "the card has %.1f GiB free; the model needs %.1f GiB for its 4-bit matrices and %.1f GiB beside them (context %lld)",
                  (double) free_bytes / kGiB, (double) dense_bytes(kTypeQ4_0) / kGiB, (double) beside / kGiB, (long long) context_);
    err = text;
    return -1;
}

model::Result ErgoModel::plan_tensor(const std::string& name, const TensorRef& t, int matrix_type, int file, core::LoadPlan& reads) {
    DevTensor d;
    d.type = t.type;
    d.bytes = t.bytes;
    d.shape = t.shape;
    const bool matrix = is_matrix(t);
    if (matrix) {
        d.type = matrix_type;
        d.bytes = matrix_bytes(t, matrix_type);
    } else if (t.type != kTypeF32) {
        return {model::Status::Error, "ergo: " + name + " is neither an F32 tensor nor a BF16 matrix of whole blocks"};
    }
    // the prompt products (MMQ) read a row on to the next multiple of 256 values: zeros past the end keep that inside the allocation
    const uint64_t past = matrix && prefill::mmq::supported(d.type) ? prefill::mmq::read_past_bytes(d.type, (int64_t) t.shape[0]) : 0;
    if (cudaMalloc(&d.ptr, d.bytes + past) != cudaSuccess) {
        cudaGetLastError();
        return {model::Status::Error, "ergo: out of device memory loading " + name};
    }
    if (past > 0 && cudaMemset((uint8_t*) d.ptr + d.bytes, 0, past) != cudaSuccess) return {model::Status::Error, "ergo: cannot clear the tail of " + name};
    core::LoadItem item;
    item.file = file;
    item.off = t.offset;
    item.bytes = t.bytes;
    item.dev = d.ptr;
    item.device = device_;
    if (matrix) item.conv = matrix_type == kTypeQ8_0 ? core::Conv::Bf16ToQ8_0 : core::Conv::Bf16ToQ4_0;
    reads.add(item);
    dev_.emplace(name, std::move(d));
    return {};
}

model::Result ErgoModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                              std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.paths.empty()) return {model::Status::Error, "ergo: no model path"};
    if (req.sessions > 1) return {model::Status::Error, "ergo: one conversation at a time (--parallel 1)"};
    std::string err;
    path_ = req.paths.front();
    flags_ = req;
    if (!open_pack(path_, pack_, err)) return {model::Status::Error, "ergo: " + err};
    cudaGetDevice(&device_);
    const Geometry& g = pack_.geo;
    desc_.arch = "ergo";
    desc_.n_layers = g.n_layers;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_moe_layers() > 0 ? 1 : 0;
    desc_.context_length = g.context_length;
    context_ = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (g.context_length > 0) context_ = std::min(context_, g.context_length);

    const TensorRef* embedding = pack_.find(kEmbedding);
    if (!embedding || embedding->type != kTypeF32 || embedding->shape.size() != 2 || embedding->shape[0] != (uint64_t) g.n_embd ||
        embedding->shape[1] != (uint64_t) g.n_vocab)
        return {model::Status::Error, "ergo: token_embd.weight is not F32 [n_embd][vocab]"};
    embedding_offset_ = embedding->offset;
    if (const std::string missing = missing_tensor(); !missing.empty()) return {model::Status::Error, "ergo: the pack has no " + missing};

    fd_ = platform::open_fd_utf8(path_);
    if (fd_ < 0) return {model::Status::Error, "ergo: cannot open " + path_};
    const int file = reads.file_fd(fd_);
    const int matrix_type = choose_matrix_type(err);
    if (matrix_type < 0) return {model::Status::Error, "ergo: " + err};
    for (const auto& [name, t] : pack_.tensors) {
        if (name == kEmbedding) continue;
        if (model::Result r = plan_tensor(name, t, matrix_type, file, reads); !r.ok()) return r;
    }
    basalt::log::info("basalt ergo", "matrices as %s (%.1f GiB on the card), context %lld", matrix_type == kTypeQ8_0 ? "Q8_0" : "Q4_0",
                      (double) dense_bytes(matrix_type) / kGiB, (long long) context_);

    // the session sizes its expert slots from the memory the weights and its own buffers leave
    std::unique_ptr<model::ModelSession> session = make_session(*this, err);
    if (!session) return {model::Status::Error, "ergo: " + err};
    sessions.push_back(std::move(session));
    return {};
}

model::Result ErgoModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    for (const std::unique_ptr<model::ModelSession>& session : sessions)
        if (!warm_session(*session, err)) return {model::Status::Error, "ergo: " + err};
    return {};
}

}  // namespace basalt::models::ergo
