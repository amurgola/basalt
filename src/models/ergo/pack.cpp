// src/models/ergo/pack.cpp - reads the Ergo pack's meta section.
#include "models/ergo/pack.hpp"

#include <sstream>

namespace basalt::models::ergo {
namespace {

using core::Json;

constexpr int kTypeNvfp4 = 40;
constexpr uint64_t kNvfp4BlockValues = 64, kNvfp4BlockBytes = 36;

double number_or(const Json* j, double fallback) { return j && j->is_number() ? j->num() : fallback; }

bool read_geometry(const Json& geometry, Geometry& g) {
    auto whole = [&](const char* key) { return (int) number_or(geometry.get(key), 0); };
    g.n_layers = whole("block_count");
    g.n_embd = whole("embedding_length");
    g.n_vocab = whole("vocab_size");
    g.n_dense = whole("leading_dense_block_count");
    g.n_ff_dense = whole("feed_forward_length");
    g.heads = whole("attention.head_count");
    g.kv_heads = whole("attention.head_count_kv");
    g.head_dim = whole("attention.key_length");
    g.window = whole("attention.sliding_window");
    g.full_every = whole("attention.full_every");
    g.n_expert = whole("expert_count");
    g.n_used = whole("expert_used_count");
    g.n_ff_exp = whole("expert_feed_forward_length");
    g.n_ff_shared = whole("expert_shared_feed_forward_length");
    g.expert_scale = (float) number_or(geometry.get("expert_weights_scale"), 1.0);
    g.rms_eps = (float) number_or(geometry.get("attention.layer_norm_rms_epsilon"), 1e-12);
    g.rope_base = (float) number_or(geometry.get("rope.freq_base"), 1e6);
    g.context_length = (int64_t) number_or(geometry.get("context_length"), 0);
    return g.n_layers > 0 && g.n_embd > 0 && g.n_vocab > 0 && g.heads > 0 && g.kv_heads > 0 && g.head_dim > 0 &&
           g.full_every > 0 && g.window > 0 && g.n_dense >= 0 && g.n_dense <= g.n_layers;
}

// The layouts the kernels run: whole heads, whole quantization blocks, the shared router's limits.
std::string unsupported(const Geometry& g) {
    if (g.heads * g.head_dim != g.n_embd || g.heads % g.kv_heads != 0) return "the query heads do not make up the hidden width";
    if (g.head_dim % 32 != 0 || g.head_dim > 256) return "a head width that is not a multiple of 32 up to 256";
    if (g.n_embd % 256 != 0 || g.n_embd > 8192) return "a hidden width that is not a multiple of 256 up to 8192";
    if (g.n_moe_layers() > 0 && (g.n_expert % 32 != 0 || g.n_expert > 512 || g.n_used < 1 || g.n_used > 16 || g.n_used > g.n_expert))
        return "an expert count the router does not take (a multiple of 32 up to 512, 1 to 16 routed)";
    if (g.n_moe_layers() > 0 && (g.n_ff_exp % 256 != 0 || g.n_ff_shared % 256 != 0)) return "expert widths that are not multiples of 256";
    if (g.n_dense > 0 && g.n_ff_dense % 256 != 0) return "a dense feed-forward width that is not a multiple of 256";
    return {};
}

bool read_tensors(const Json& table, Pack& p, std::string& err) {
    for (const auto& [name, t] : table.members) {
        TensorRef r;
        r.type = (int) number_or(t.get("type_id"), 0);
        if (const Json* shape = t.get("shape"))
            for (const Json& d : shape->items) r.shape.push_back(d.u64());
        r.bytes = (uint64_t) number_or(t.get("bytes"), 0);
        std::string section = "gguf";
        if (const Json* s = t.get("section"); s && s->is_string()) section = s->s;
        const core::ModelFile::Section* sec = p.file.find(section);
        const Json* offset = t.get("offset");
        if (!sec || !offset) {
            err = "tensor " + name + " names a missing section or has no offset";
            return false;
        }
        r.offset = sec->offset + offset->u64();
        p.tensors.emplace(name, std::move(r));
    }
    return true;
}

bool read_layout(const std::string& text, Pack& p, std::string& err) {
    const Geometry& g = p.geo;
    const uint64_t blob = ((uint64_t) g.n_ff_exp * g.n_embd / kNvfp4BlockValues * kNvfp4BlockBytes) * 2;
    p.experts.assign((size_t) g.n_layers, ExpertLayer{});
    std::istringstream in(text);
    std::string line;
    int seen = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream fields(line);
        long long layer, up_type, down_type;
        unsigned long long offset, bytes;
        if (!(fields >> layer >> up_type >> down_type >> offset >> bytes) || layer < g.n_dense || layer >= g.n_layers) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        if (up_type != kTypeNvfp4 || down_type != kTypeNvfp4 || bytes != blob) {
            err = "experts.layout: layer " + std::to_string(layer) + " is not NVFP4 up and down rows of " + std::to_string(blob) + " bytes";
            return false;
        }
        if (offset + bytes * (uint64_t) g.n_expert > p.experts_range.bytes) {
            err = "experts.layout: layer " + std::to_string(layer) + " ends past the experts section";
            return false;
        }
        p.experts[(size_t) layer] = {true, (int) up_type, (int) down_type, offset, bytes};
        ++seen;
    }
    if (seen != g.n_moe_layers()) {
        err = "experts.layout lists " + std::to_string(seen) + " layers, the model has " + std::to_string(g.n_moe_layers()) + " with experts";
        return false;
    }
    return true;
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "ergo") {
        err = path + ": not an ergo pack";
        return false;
    }
    const Json* geometry = meta.get("geometry");
    const Json* tensors = meta.get("tensors");
    if (!geometry || !geometry->is_object() || !tensors || !tensors->is_object()) {
        err = path + ": meta has no geometry / tensors";
        return false;
    }
    if (!read_geometry(*geometry, p.geo)) {
        err = path + ": meta.geometry is incomplete";
        return false;
    }
    if (const std::string why = unsupported(p.geo); !why.empty()) {
        err = path + ": an Ergo layout this engine does not run: " + why;
        return false;
    }
    if (!read_tensors(*tensors, p, err)) {
        err = path + ": " + err;
        return false;
    }
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> layout;
    if (p.geo.n_moe_layers() > 0 && (!p.file.read("experts.layout", layout, err) || !read_layout(std::string(layout.begin(), layout.end()), p, err))) {
        err = path + ": " + err;
        return false;
    }
    return true;
}

}  // namespace basalt::models::ergo
