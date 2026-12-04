"""Tests for checkpoint_ergo.py (convert.py --checkpoint DIR on an ergo release). A tiny synthetic release (one dense
layer, two MoE layers, NVFP4 experts, a toy SentencePiece-style tokenizer) is converted and the pack checked from its
bytes alone; with the tiny Ergo fixture beside it (ERGO_TINY_RELEASE / ERGO_TINY_PACK, default under
~/Desktop/Claude/ergo-basalt/tiny), its pack's experts are also checked against ergo_reference.Release.

    python3 tools/convert/test_checkpoint_ergo.py"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile  # noqa: E402
from test_checkpoint import basalt_values, modelopt_values, write_safetensors  # noqa: E402
from test_tokenizer import SP_CORPUS, sentencepiece_tokenizer_json  # noqa: E402

H, HEADS, KV, HD, LAYERS, DENSE = 128, 2, 1, 64, 3, 1
E, USED, INNER, SHARED, DENSE_INNER = 4, 2, 64, 128, 256
BLOB = 2 * INNER * H // 64 * 36
TINY = Path(os.environ.get("ERGO_TINY_RELEASE", Path.home() / "Desktop/Claude/ergo-basalt/tiny/release"))
TINY_PACK = Path(os.environ.get("ERGO_TINY_PACK", TINY.parent / "ergo-tiny.basalt"))
REFERENCE = TINY.parent.parent / "reference_forward"


def bf16_values(raw: bytes, shape) -> np.ndarray:
    return (np.frombuffer(raw, "<u2").astype(np.uint32) << 16).view(np.float32).reshape(shape)


class Fixture:
    """The release's tensors (name -> values, and NVFP4 parts) as written into part-00001.safetensors."""

    def __init__(self, d: Path):
        self.rng = np.random.default_rng(3)
        self.v, self.tens, self.nv = {}, {}, {}
        tj = sentencepiece_tokenizer_json(SP_CORPUS)
        self.vocab = len(tj["model"]["vocab"])
        self.f32("tok_embeddings.weight", (self.vocab, H))
        self.f32("norm.weight", (H,))
        self.bf("output.weight", (self.vocab, H))
        for l in range(LAYERS):
            p = f"layers.{l}."
            self.f32(p + "attention_norm.weight", (H,))
            self.bf(p + "attention.wqkv.weight", ((HEADS + 2 * KV) * HD, H))
            self.f32(p + "attention.q_norm.weight", (HD,))
            self.f32(p + "attention.k_norm.weight", (HD,))
            self.bf(p + "attention.wo.weight", (H, HEADS * HD))
            for n in ("post_attention_norm.weight", "post_attention_residual.scale", "ffn_norm.weight",
                      "post_ffn_norm.weight", "post_ffn_residual.scale"):
                self.f32(p + n, (H,))
            f = p + "feed_forward."
            if l < DENSE:
                self.bf(f + "up.weight", (DENSE_INNER, H))
                self.bf(f + "down.weight", (H, DENSE_INNER))
                continue
            self.bf(f + "gate_kernel", (H, E))
            self.f32(f + "router_bias", (E,))
            self.bf(f + "shared_up_proj", (H, SHARED))
            self.bf(f + "shared_down_proj", (SHARED, H))
            self.f32(f + "shared_expert_output_norm.scale", (H,))
            self.f32(f + "expert_output_norm.scale", (E, H))
            self.nvfp4(f + "up_proj", INNER, H)
            self.nvfp4(f + "down_proj", H, INNER)
        write_safetensors(d / "part-00001.safetensors", self.tens)
        (d / "model.safetensors.index.json").write_text(json.dumps(
            {"metadata": {}, "weight_map": {k: "part-00001.safetensors" for k in self.tens}}))
        (d / "config.json").write_text(json.dumps({
            "model_type": "ergo", "hidden_size": H, "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
            "num_key_value_heads": KV, "head_dim": HD, "vocab_size": self.vocab, "max_position_embeddings": 4096,
            "num_dense_blocks": DENSE, "first_dense_intermediate_size": DENSE_INNER, "num_experts": E,
            "num_experts_per_tok": USED, "moe_intermediate_size": INNER, "intermediate_size": INNER,
            "shared_intermediate_size": SHARED, "local_attention_window": 8, "global_attention_every_n_layers": 2,
            "global_attention_scale": None, "moe_latent_size": 0, "moe_routing_method": "sigmoid_topk",
            "moe_expert_output_rms_norm": True, "moe_routed_scaling_factor": 2.5, "rms_norm_eps": 1e-12,
            "rope_theta": 1e6, "tie_word_embeddings": False,
            "quantization_config": {"group_size": 16, "weight_format": "NVFP4", "quant_method": "ergo_nvfp4"}}))
        (d / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_p": 0.99, "eos_token_id": [1, 9]}))
        (d / "tokenizer.json").write_text(json.dumps(tj))
        (d / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<ctrl100>", "bos_token": "<bos>", "pad_token": "<pad>"}))
        (d / "chat_template.jinja").write_text("{{ messages }}")
        (d / "LICENSE.md").write_text("the license text\n")
        (d / "README.md").write_text("---\nlicense: other\nlicense_name: toy-license\n---\n# card\n")

    def bf(self, name, shape):
        x = (self.rng.integers(-64, 64, size=shape) / 64).astype(np.float32)
        self.v[name] = x
        self.tens[name] = ("BF16", shape, (x.view(np.uint32) >> 16).astype("<u2").tobytes())

    def f32(self, name, shape):
        x = self.rng.standard_normal(shape).astype(np.float32)
        self.v[name] = x
        self.tens[name] = ("F32", shape, x.astype("<f4").tobytes())

    def nvfp4(self, key, rows, cols):
        codes = self.rng.integers(0, 256, size=(E, rows, cols // 2), dtype=np.uint8)
        scales = self.rng.integers(32, 120, size=(E, rows, cols // 16), dtype=np.uint8)
        outer = self.rng.uniform(0.01, 0.1, size=(E,)).astype(np.float32)
        self.nv[key] = (codes, scales, outer)
        self.tens[key + ".weight"] = ("U8", (E, rows, cols // 2), codes.tobytes())
        self.tens[key + ".weight_scale"] = ("F8_E4M3", (E, rows, cols // 16), scales.tobytes())
        self.tens[key + ".weight_scale_2"] = ("F32", (E,), outer.tobytes())


def layout_lines(mf):
    return [list(map(int, l.split())) for l in mf.read("experts.layout").decode().splitlines() if l and l[0] != "#"]


class ConvertTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name) / "release"
        d.mkdir()
        cls.fx = Fixture(d)
        out = Path(cls.tmp.name) / "tiny.basalt"
        r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(out), "--workers", "2"],
                           capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stdout + r.stderr)
        cls.mf = ModelFile(str(out))
        cls.meta = json.loads(cls.mf.read("meta"))
        cls.gguf = cls.mf.read("gguf")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def tensor(self, name):
        t = self.meta["tensors"][name]
        return t, self.gguf[t["offset"]:t["offset"] + t["bytes"]]

    def f32(self, name, shape):
        t, raw = self.tensor(name)
        self.assertEqual((t["type_id"], t["shape"]), (0, list(reversed(shape))), name)
        return np.frombuffer(raw, "<f4").reshape(shape)

    def test_the_experts_are_e2m1_times_block_scale(self):
        lines = layout_lines(self.mf)
        self.assertEqual(lines, [[l, 40, 40, (l - DENSE) * E * BLOB, BLOB] for l in range(DENSE, LAYERS)])
        experts = self.mf.read("experts")
        self.assertEqual(len(experts), (LAYERS - DENSE) * E * BLOB)
        half = INNER * H // 64 * 36
        for l, _, _, off, blob in lines:
            f = f"layers.{l}.feed_forward."
            (uc, us, uo), (dc, ds, do) = self.fx.nv[f + "up_proj"], self.fx.nv[f + "down_proj"]
            scale = self.f32(f"blk.{l}.ffn_exp_scale.weight", (E, 2))
            np.testing.assert_array_equal(scale, np.stack([uo, do], axis=1))
            for e in range(E):
                b = np.frombuffer(experts[off + e * blob:off + (e + 1) * blob], np.uint8)
                np.testing.assert_array_equal(basalt_values(b[:half], H), modelopt_values(uc[e], us[e]))
                np.testing.assert_array_equal(basalt_values(b[half:], INNER), modelopt_values(dc[e], ds[e]))

    def test_the_kernels_are_transposed(self):
        v, f = self.fx.v, "layers.1.feed_forward."
        np.testing.assert_array_equal(self.f32("blk.1.ffn_gate_inp.weight", (E, H)), v[f + "gate_kernel"].T)
        for name, src, shape in (("blk.1.ffn_up_shexp.weight", "shared_up_proj", (SHARED, H)),
                                 ("blk.1.ffn_down_shexp.weight", "shared_down_proj", (H, SHARED))):
            t, raw = self.tensor(name)
            self.assertEqual((t["type_id"], t["shape"]), (30, [shape[1], shape[0]]))
            np.testing.assert_array_equal(bf16_values(raw, shape), v[f + src].T)

    def test_the_stored_tensors_are_unchanged(self):
        v = self.fx.v
        np.testing.assert_array_equal(self.f32("token_embd.weight", (self.fx.vocab, H)), v["tok_embeddings.weight"])
        np.testing.assert_array_equal(self.f32("blk.2.ffn_post_exp_norm.weight", (E, H)), v["layers.2.feed_forward.expert_output_norm.scale"])
        np.testing.assert_array_equal(self.f32("blk.0.attn_q_norm.weight", (HD,)), v["layers.0.attention.q_norm.weight"])
        for name, src, shape in (("output.weight", "output.weight", (self.fx.vocab, H)),
                                 ("blk.0.attn_qkv.weight", "layers.0.attention.wqkv.weight", ((HEADS + 2 * KV) * HD, H)),
                                 ("blk.0.ffn_up.weight", "layers.0.feed_forward.up.weight", (DENSE_INNER, H)),
                                 ("blk.0.ffn_down.weight", "layers.0.feed_forward.down.weight", (H, DENSE_INNER))):
            t, raw = self.tensor(name)
            self.assertEqual((t["type_id"], t["shape"]), (30, [shape[1], shape[0]]), name)
            np.testing.assert_array_equal(bf16_values(raw, shape), v[src], name)
        self.assertNotIn("blk.0.ffn_gate_inp.weight", self.meta["tensors"])
        self.assertNotIn("blk.1.ffn_up.weight", self.meta["tensors"])

    def test_the_residual_gates_are_merged_in_float64(self):
        v = self.fx.v
        for l, branch, norm, scale in ((0, "attn", "post_attention_norm.weight", "post_attention_residual.scale"),
                                       (2, "ffn", "post_ffn_norm.weight", "post_ffn_residual.scale")):
            w = v[f"layers.{l}.{scale}"].astype(np.float64)
            gate = 1 / (1 + np.exp(-w))
            np.testing.assert_array_equal(self.f32(f"blk.{l}.{branch}_post_norm.weight", (H,)),
                                          (v[f"layers.{l}.{norm}"].astype(np.float64) * gate).astype(np.float32))
            np.testing.assert_array_equal(self.f32(f"blk.{l}.{branch}_resid_scale.weight", (H,)),
                                          (np.sqrt(1 + gate) * np.exp(-0.5 * np.logaddexp(0, w))).astype(np.float32))

    def test_the_metadata(self):
        m, kv = self.meta, self.meta["gguf_kv"]
        self.assertEqual(m["arch"], "ergo")
        self.assertEqual(kv["general.architecture"], "ergo")
        self.assertEqual(m["geometry"], {
            "block_count": LAYERS, "embedding_length": H, "vocab_size": self.fx.vocab, "context_length": 4096,
            "leading_dense_block_count": DENSE, "feed_forward_length": DENSE_INNER, "attention.head_count": HEADS,
            "attention.head_count_kv": KV, "attention.key_length": HD, "attention.sliding_window": 8,
            "attention.full_every": 2, "attention.layer_norm_rms_epsilon": float(np.float32(1e-12)), "rope.freq_base": 1e6,
            "expert_count": E, "expert_used_count": USED, "expert_feed_forward_length": INNER,
            "expert_shared_feed_forward_length": SHARED, "expert_weights_scale": 2.5})
        for k, val in m["geometry"].items():
            self.assertEqual(kv["ergo." + k], val)
        self.assertEqual((kv["general.sampling.temp"], kv["general.sampling.top_p"]), (1.0, float(np.float32(0.99))))
        self.assertEqual((kv["tokenizer.ggml.model"], kv["tokenizer.ggml.pre"]), ("sentencepiece_bpe", "ergo"))
        self.assertEqual(len(kv["tokenizer.ggml.tokens"]), self.fx.vocab)
        self.assertEqual(m["license"], {"name": "toy-license", "text": "the license text\n"})
        self.assertIn("tokenizer/vocab.json", self.mf.names())

    def test_a_layout_it_does_not_cover_is_refused(self):
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            for p in Path(self.tmp.name, "release").iterdir():
                (d / p.name).symlink_to(p)
            cfg = json.loads((d / "config.json").read_text())
            (d / "config.json").unlink()
            (d / "config.json").write_text(json.dumps({**cfg, "moe_latent_size": 512}))
            r = subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(d), "--out", str(d / "x.basalt")],
                               capture_output=True, text=True)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("moe_latent_size", r.stdout + r.stderr)


@unittest.skipUnless(TINY_PACK.is_file() and (REFERENCE / "ergo_reference.py").is_file(), "the tiny Ergo fixture is not here")
class TinyPackTest(unittest.TestCase):
    def test_experts_equal_the_reference_decode(self):
        sys.path.insert(0, str(REFERENCE))
        import ergo_reference as R
        rel = R.Release(str(TINY))
        cfg = rel.config
        h, inner, n = cfg["hidden_size"], cfg["moe_intermediate_size"], cfg["num_experts"]
        mf = ModelFile(str(TINY_PACK))
        meta, experts, gguf = json.loads(mf.read("meta")), mf.read("experts"), mf.read("gguf")
        half = inner * h // 64 * 36
        for l, _, _, off, blob in layout_lines(mf)[::3]:
            t = meta["tensors"][f"blk.{l}.ffn_exp_scale.weight"]
            scale = np.frombuffer(gguf[t["offset"]:t["offset"] + t["bytes"]], "<f4").reshape(n, 2)
            for e in (0, n // 2, n - 1):
                b = np.frombuffer(experts[off + e * blob:off + (e + 1) * blob], np.uint8)
                for part, key, cols, i in ((b[:half], "up_proj", h, 0), (b[half:], "down_proj", inner, 1)):
                    want = rel.expert(f"layers.{l}.feed_forward.{key}", e)
                    got = basalt_values(part, cols) * scale[e, i]
                    np.testing.assert_allclose(got, want, rtol=2e-7, atol=0)


if __name__ == "__main__":
    unittest.main()
