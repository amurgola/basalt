// src/models/ergo/model.hpp - a loaded Ergo pack: the attention, shared-expert and head matrices on the card (rounded
// from the pack's BF16 as they load), the token embedding read from the file by row, and the routed experts left in the
// file for the session's ExpertStore.
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/ergo/pack.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::ergo {

struct DevTensor {
    void* ptr = nullptr;
    int type = 0;                  ///< the ggml type on the card
    uint64_t bytes = 0;
    std::vector<uint64_t> shape;   ///< GGUF order, innermost first
};

constexpr int64_t kDefaultContext = 8192;

class ErgoModel final : public model::LoadedModel {
public:
    ErgoModel();
    ~ErgoModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return context_; }

    const Pack& pack() const { return pack_; }
    const Geometry& geo() const { return pack_.geo; }
    /// Device tensor `blk.<layer>.<suffix>` or a global name; null when absent.
    const DevTensor* tensor(const std::string& name) const;
    const DevTensor* tensor(int layer, const char* suffix) const { return tensor("blk." + std::to_string(layer) + "." + suffix); }
    /// The embedding rows of `tokens` into `out` ([n][n_embd] floats), read from the pack.
    bool embedding_rows(const int32_t* tokens, int n, float* out) const;
    const model::LoadRequest& flags() const { return flags_; }
    const std::string& path() const { return path_; }
    int fd() const { return fd_; }
    int device() const { return device_; }   ///< the main card's CUDA ordinal

private:
    std::string missing_tensor() const;
    int choose_matrix_type(std::string& err) const;
    uint64_t dense_bytes(int matrix_type) const;
    model::Result plan_tensor(const std::string& name, const TensorRef& t, int matrix_type, int file, core::LoadPlan& reads);

    Pack pack_;
    model::ModelDesc desc_;
    std::map<std::string, DevTensor> dev_;
    model::LoadRequest flags_;
    std::string path_;
    uint64_t embedding_offset_ = 0;
    int device_ = 0, fd_ = -1;
    int64_t context_ = kDefaultContext;
};

/// Bytes of device memory a session takes for `context` positions and its forward buffers, before its expert slots.
uint64_t session_bytes(const Geometry& g, int64_t context);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(ErgoModel& model, std::string& err);
/// Once the model's weights are loaded: a session of `make_session` brings in the experts of the profile it was
/// started with.
bool warm_session(model::ModelSession& session, std::string& err);

}  // namespace basalt::models::ergo
