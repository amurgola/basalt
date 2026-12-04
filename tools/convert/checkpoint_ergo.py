"""An ergo pack (Amazon Ergo: a mixture-of-experts transformer with gated residuals) straight from the official
NVFP4 release, for tools/convert/convert.py.

  experts             per MoE layer, experts 0..X-1 back to back, each blob up then down as type 40 NVFP4 rows (the
                        E2M1 codes and E4M3 block scales as stored, nibbles moved into 64-value blocks); no tail: the
                        per-expert scales (weight_scale_2) are the gguf tensor ffn_exp_scale
  experts.layout      one `layer 40 40 offset blob_bytes` line per MoE layer, offsets from the section's start
  gguf                every other tensor in llama.cpp-style names, F32 and BF16 values unchanged (copied as stored, or
                        transposed from the release's [in, out] kernels); each residual gate folded into two F32
                        vectors, computed in float64 and rounded once:
                          post_norm   = post_*_norm * sigmoid(w)
                          resid_scale = sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w))     (w the residual scale)
  tokenizer/*, meta   from config.json, generation_config.json, the tokenizer files and the model card

The release's shards are `part-NNNNN.safetensors` named by model.safetensors.index.json; a shard's header is read when
one of its tensors is first needed. Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, ModelWriter, Stream  # noqa: E402

ARCH = "ergo"
F32, BF16, NVFP4 = 0, 30, 40
EXPERTS_PER_JOB = 4          # about 150 MB of output per job on the full model
NVFP4_BLOCK_VALUES, NVFP4_BLOCK_BYTES = 64, 36


class Release:
    """The release's tensors by name, from model.safetensors.index.json: name -> (path, absolute offset, dtype, shape,
    bytes). A shard's header is read the first time one of its tensors is asked for."""

    def __init__(self, d):
        self.dir = pathlib.Path(d)
        cfg, index = self.dir / "config.json", self.dir / "model.safetensors.index.json"
        for p in (cfg, index):
            if not p.is_file():
                raise S.ConvertError(f"{p} not found")
        self.config = json.loads(cfg.read_text(encoding="utf-8"))
        self.text = self.config
        self.where = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        self.headers: dict[str, dict] = {}

    @property
    def files(self) -> list[pathlib.Path]:
        """The shards read so far."""
        return [self.dir / s for s in sorted(self.headers)]

    def entry(self, name):
        shard = self.where.get(name)
        if shard is None:
            raise S.ConvertError(f"the release has no {name}")
        if shard not in self.headers:
            path = self.dir / shard
            if not path.is_file():
                raise S.ConvertError(f"{path} not found (needed for {name})")
            head, base = S.read_safetensors_header(path)
            self.headers[shard] = {k: (path, base + v["data_offsets"][0], v["dtype"], list(v["shape"]),
                                       v["data_offsets"][1] - v["data_offsets"][0]) for k, v in head.items() if k != "__metadata__"}
        if name not in self.headers[shard]:
            raise S.ConvertError(f"{shard} does not hold {name}, which the index puts there")
        return self.headers[shard][name]

    def need(self, name, dtype, shape):
        _, _, dt, sh, _ = self.entry(name)
        if dt != dtype or sh != list(shape):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape)}")
        return self.entry(name)

    def values(self, name, dtype, shape) -> np.ndarray:
        """A BF16 or F32 tensor as float32, shaped."""
        p, off, _, _, n = self.need(name, dtype, shape)
        raw = np.fromfile(p, dtype=np.uint8, count=n, offset=off)
        x = S._bf16_to_f32(raw.view("<u2")) if dtype == "BF16" else raw.view("<f4")
        return x.reshape(shape)


class Geometry:
    """config.json's numbers, refused when the pack's layout does not cover them."""

    def __init__(self, c: dict):
        if c.get("model_type") != ARCH:
            raise S.ConvertError(f"config.json: model_type {c.get('model_type')}, expected {ARCH}")
        q = c.get("quantization_config") or {}
        for ok, why in ((c.get("global_attention_scale") is None, "global_attention_scale is set"),
                        (int(c.get("moe_latent_size", 0)) == 0, "moe_latent_size is not 0"),
                        (c.get("moe_routing_method") == "sigmoid_topk", f"moe_routing_method {c.get('moe_routing_method')}"),
                        (c.get("moe_expert_output_rms_norm") is True, "moe_expert_output_rms_norm is not true"),
                        (int(q.get("group_size", 0)) == 16, f"quantization group_size {q.get('group_size')}"),
                        (q.get("weight_format") == "NVFP4", f"quantization weight_format {q.get('weight_format')}"),
                        (not c.get("tie_word_embeddings"), "tie_word_embeddings is set")):
            if not ok:
                raise S.ConvertError(f"config.json: {why}; this converter's layout does not cover it")
        self.layers, self.hidden, self.vocab = int(c["num_hidden_layers"]), int(c["hidden_size"]), int(c["vocab_size"])
        self.dense = int(c["num_dense_blocks"])
        self.heads, self.kv_heads, self.head_dim = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        self.dense_inner = int(c["first_dense_intermediate_size"])
        self.experts, self.used = int(c["num_experts"]), int(c["num_experts_per_tok"])
        self.inner, self.shared = int(c["moe_intermediate_size"]), int(c["shared_intermediate_size"])
        if self.hidden % NVFP4_BLOCK_VALUES or self.inner % NVFP4_BLOCK_VALUES:
            raise S.ConvertError("config.json: expert widths that are not whole 64-value NVFP4 blocks")
        self.blob = 2 * self.inner * self.hidden // NVFP4_BLOCK_VALUES * NVFP4_BLOCK_BYTES

    @property
    def moe_layers(self) -> range:
        return range(self.dense, self.layers)


# ------------------------------------------------------------------ experts
def _expert_job(args):
    """Blobs of experts [e0, e0 + n) of one layer: up then down as type 40 rows. A string is an error."""
    up, down, hidden, inner, e0, n = args

    def rows(src, shape):
        path, off = src
        count = int(np.prod(shape))
        with open(path, "rb") as f:
            at = off + e0 * count
            f.seek(at)
            data = np.frombuffer(f.read(count * n), np.uint8)
            if hasattr(os, "posix_fadvise"):   # read once: keep it out of the cache, where the platform can
                os.posix_fadvise(f.fileno(), at, count * n, os.POSIX_FADV_DONTNEED)
        if data.size != count * n:
            return None
        return data.reshape(n, *shape)

    uc, us = rows(up[0], (inner, hidden // 2)), rows(up[1], (inner, hidden // 16))
    dc, ds = rows(down[0], (hidden, inner // 2)), rows(down[1], (hidden, inner // 16))
    if any(x is None for x in (uc, us, dc, ds)):
        return f"experts {e0}..: a short read"
    for s in (us, ds):
        if (s & 0x80).any() or (s == 0x7F).any():
            return f"experts {e0}..: an E4M3 block scale with the sign bit set or NaN"
    out = []
    for e in range(n):
        out.append(C.nvfp4_rows(uc[e], us[e]).tobytes())
        out.append(C.nvfp4_rows(dc[e], ds[e]).tobytes())
    return b"".join(out)


class Experts:
    """The `experts` section and the per-expert scales that become ffn_exp_scale."""

    def __init__(self, rel: Release, g: Geometry):
        self.rel, self.g = rel, g
        self.layout, offset = [], 0
        for l in g.moe_layers:
            p = f"layers.{l}.feed_forward."
            rel.need(p + "up_proj.weight", "U8", (g.experts, g.inner, g.hidden // 2))
            rel.need(p + "up_proj.weight_scale", "F8_E4M3", (g.experts, g.inner, g.hidden // 16))
            rel.need(p + "down_proj.weight", "U8", (g.experts, g.hidden, g.inner // 2))
            rel.need(p + "down_proj.weight_scale", "F8_E4M3", (g.experts, g.hidden, g.inner // 16))
            self.layout.append((l, offset))
            offset += g.blob * g.experts
        self.total = offset

    def layout_text(self) -> bytes:
        head = "# experts: layer up_type down_type offset blob_bytes (n_expert %d, total %d); a blob is up then down\n" \
               % (self.g.experts, self.total)
        return (head + "".join("%d %d %d %d %d\n" % (l, NVFP4, NVFP4, off, self.g.blob) for l, off in self.layout)).encode()

    def jobs(self):
        g, rel = self.g, self.rel
        for l, _ in self.layout:
            p = f"layers.{l}.feed_forward."
            where = lambda k: (str(rel.entry(p + k)[0]), rel.entry(p + k)[1])
            up, down = (where("up_proj.weight"), where("up_proj.weight_scale")), (where("down_proj.weight"), where("down_proj.weight_scale"))
            for s in range(0, g.experts, EXPERTS_PER_JOB):
                yield up, down, g.hidden, g.inner, s, min(EXPERTS_PER_JOB, g.experts - s)

    def chunks(self, pool, depth: int):
        for b in S.bounded_imap(pool, _expert_job, self.jobs(), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


# ------------------------------------------------------------------ gguf tensors
def residual_gate(norm: np.ndarray, w: np.ndarray):
    """(post_norm, resid_scale) of a gated residual, in float64, each rounded once to float32."""
    w = w.astype(np.float64)
    gate = 1.0 / (1.0 + np.exp(-w))
    softplus = np.logaddexp(0.0, w)
    return (norm.astype(np.float64) * gate).astype(np.float32), (np.sqrt(1.0 + gate) * np.exp(-0.5 * softplus)).astype(np.float32)


class Tensor:
    """One gguf tensor: its type, GGUF shape [in, out] and the part add_parts writes (a stored range, bytes or a Stream)."""

    def __init__(self, type_id: int, shape: list[int], part):
        self.type_id, self.shape, self.part = type_id, [int(d) for d in shape], part
        self.bytes = int(np.prod(self.shape)) * (4 if type_id == F32 else 2)


def _float_bytes(x: np.ndarray, name: str) -> bytes:
    if not np.isfinite(x).all():
        raise S.ConvertError(f"{name} has a non-finite value")
    return np.ascontiguousarray(x, dtype="<f4").tobytes()


def _bf16_transposed(rel: Release, name: str, shape) -> Stream:
    """A BF16 [in, out] kernel as [out][in] rows, the values unchanged; read when the section is written, so only one
    such kernel is in memory at a time."""
    p, off, _, _, n = rel.need(name, "BF16", shape)

    def chunks():
        yield np.ascontiguousarray(np.fromfile(p, dtype="<u2", count=n // 2, offset=off).reshape(shape).T).tobytes()
    return Stream(n, chunks())


class Plan:
    """The `gguf` tensors in pack order: the globals, then each layer's."""

    def __init__(self, rel: Release, g: Geometry):
        self.rel, self.g = rel, g
        self.tensors: dict[str, Tensor] = {}
        H, V = g.hidden, g.vocab
        self.stored("token_embd.weight", "tok_embeddings.weight", "F32", (V, H))
        self.stored("output_norm.weight", "norm.weight", "F32", (H,))
        self.stored("output.weight", "output.weight", "BF16", (V, H))
        qkv = (g.heads + 2 * g.kv_heads) * g.head_dim
        for l in range(g.layers):
            b, p = f"blk.{l}.", f"layers.{l}."
            self.stored(b + "attn_norm.weight", p + "attention_norm.weight", "F32", (H,))
            self.stored(b + "attn_qkv.weight", p + "attention.wqkv.weight", "BF16", (qkv, H))
            self.stored(b + "attn_q_norm.weight", p + "attention.q_norm.weight", "F32", (g.head_dim,))
            self.stored(b + "attn_k_norm.weight", p + "attention.k_norm.weight", "F32", (g.head_dim,))
            self.stored(b + "attn_output.weight", p + "attention.wo.weight", "BF16", (H, g.heads * g.head_dim))
            self.gate(b + "attn", p + "post_attention_norm.weight", p + "post_attention_residual.scale")
            self.stored(b + "ffn_norm.weight", p + "ffn_norm.weight", "F32", (H,))
            self.gate(b + "ffn", p + "post_ffn_norm.weight", p + "post_ffn_residual.scale")
            f = p + "feed_forward."
            if l < g.dense:
                self.stored(b + "ffn_up.weight", f + "up.weight", "BF16", (g.dense_inner, H))
                self.stored(b + "ffn_down.weight", f + "down.weight", "BF16", (H, g.dense_inner))
                continue
            E = g.experts
            gate = rel.values(f + "gate_kernel", "BF16", (H, E))
            self.add(b + "ffn_gate_inp.weight", F32, [H, E], _float_bytes(gate.T, f + "gate_kernel"))
            self.stored(b + "ffn_exp_probs_b.bias", f + "router_bias", "F32", (E,))
            self.add(b + "ffn_up_shexp.weight", BF16, [H, g.shared], _bf16_transposed(rel, f + "shared_up_proj", (H, g.shared)))
            self.add(b + "ffn_down_shexp.weight", BF16, [g.shared, H], _bf16_transposed(rel, f + "shared_down_proj", (g.shared, H)))
            self.stored(b + "ffn_post_shexp_norm.weight", f + "shared_expert_output_norm.scale", "F32", (H,))
            self.stored(b + "ffn_post_exp_norm.weight", f + "expert_output_norm.scale", "F32", (E, H))
            scales = np.stack([rel.values(f + w + ".weight_scale_2", "F32", (E,)) for w in ("up_proj", "down_proj")], axis=1)
            if not (np.isfinite(scales).all() and (scales > 0).all()):
                raise S.ConvertError(f"{f}*.weight_scale_2: an expert scale that is not finite and positive")
            self.add(b + "ffn_exp_scale.weight", F32, [2, E], _float_bytes(scales, f + "weight_scale_2"))

    def add(self, name, type_id, shape, part):
        self.tensors[name] = Tensor(type_id, shape, part)

    def stored(self, name, src, dtype, shape):
        """A tensor as stored: torch's [out, in] rows are GGUF's [in, out]."""
        p, off, _, _, n = self.rel.need(src, dtype, shape)
        self.add(name, F32 if dtype == "F32" else BF16, list(reversed(shape)), (str(p), off, n))

    def gate(self, prefix, norm, scale):
        H = (self.g.hidden,)
        post, resid = residual_gate(self.rel.values(norm, "F32", H), self.rel.values(scale, "F32", H))
        self.add(prefix + "_post_norm.weight", F32, list(H), _float_bytes(post, norm))
        self.add(prefix + "_resid_scale.weight", F32, list(H), _float_bytes(resid, scale))


# ------------------------------------------------------------------ metadata
GEOMETRY_KEYS = ("block_count", "embedding_length", "vocab_size", "context_length", "leading_dense_block_count",
                 "feed_forward_length", "attention.head_count", "attention.head_count_kv", "attention.key_length",
                 "attention.sliding_window", "attention.full_every", "attention.layer_norm_rms_epsilon", "rope.freq_base",
                 "expert_count", "expert_used_count", "expert_feed_forward_length", "expert_shared_feed_forward_length",
                 "expert_weights_scale")


def model_kv(rel: Release, g: Geometry, name: str) -> dict:
    c, d, A = rel.config, rel.dir, ARCH + "."
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if "license" in card:
        kv["general.license"] = card["license"]
    if "license_name" in card:
        kv["general.license.name"] = card["license_name"]
    kv.update({
        A + "block_count": g.layers,
        A + "embedding_length": g.hidden,
        A + "vocab_size": g.vocab,
        A + "context_length": int(c["max_position_embeddings"]),
        A + "leading_dense_block_count": g.dense,
        A + "feed_forward_length": g.dense_inner,
        A + "attention.head_count": g.heads,
        A + "attention.head_count_kv": g.kv_heads,
        A + "attention.key_length": g.head_dim,
        A + "attention.sliding_window": int(c["local_attention_window"]),
        A + "attention.full_every": int(c["global_attention_every_n_layers"]),
        A + "attention.layer_norm_rms_epsilon": C.f32(c["rms_norm_eps"]),
        A + "rope.freq_base": C.f32(c["rope_theta"]),
        A + "expert_count": g.experts,
        A + "expert_used_count": g.used,
        A + "expert_feed_forward_length": g.inner,
        A + "expert_shared_feed_forward_length": g.shared,
        A + "expert_weights_scale": C.f32(c["moe_routed_scaling_factor"]),
    })
    kv.update(C.tokenizer_kv(rel, ARCH, None, g.vocab))
    return kv


def license_meta(rel: Release, kv: dict) -> dict:
    out = {"name": kv.get("general.license.name") or kv.get("general.license", "")}
    text = rel.dir / "LICENSE.md"
    if text.is_file():
        out["text"] = text.read_text(encoding="utf-8")
    return out


# ------------------------------------------------------------------ the pack
def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    partial = pathlib.Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        rel = Release(a.checkpoint)
        g = Geometry(rel.config)
        name = a.name or "Ergo"
        kv = model_kv(rel, g, name)
        experts = Experts(rel, g)
        plan = Plan(rel, g)
    except S.ConvertError as e:
        die(str(e))
    partial.unlink(missing_ok=True)
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("experts", experts.chunks(pool, depth=2 * a.workers))
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            names = list(plan.tensors)
            offs = w.add_parts("gguf", [plan.tensors[n].part for n in names], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {n: {"type_id": plan.tensors[n].type_id, "shape": plan.tensors[n].shape, "bytes": plan.tensors[n].bytes,
                        "offset": off} for n, off in zip(names, offs)}
            meta = {
                "format": "basalt", "version": 2, "name": name, "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in rel.files],
                "gguf_kv": kv,
                "geometry": {k: kv[ARCH + "." + k] for k in GEOMETRY_KEYS},
                "tensors": tens,
                "license": license_meta(rel, kv),
                "hf_config": rel.config,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((rel.dir / "config.json").read_bytes()).hexdigest(),
                    "experts_nvfp4": "up_proj / down_proj E2M1 codes and E4M3 block scales as stored; weight_scale_2 in "
                                     "ffn_exp_scale (row e: up, down)",
                    "residual_gates": "post_norm = norm * sigmoid(w), resid_scale = sqrt(1 + sigmoid(w)) * "
                                      "exp(-0.5 softplus(w)), float64 rounded once",
                    "transposed": "gate_kernel, shared_up_proj, shared_down_proj ([in, out] kernels to [out][in] rows)"},
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
