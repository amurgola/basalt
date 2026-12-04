# Ergo pack

From Amazon's NVFP4 release of Ergo alone (`part-NNNNN.safetensors` shards named by `model.safetensors.index.json`, `config.json`,
`generation_config.json`, the tokenizer files, the chat template, `README.md` and `LICENSE.md`).
[checkpoint_ergo.py](../../tools/convert/checkpoint_ergo.py) is what `convert.py --checkpoint` runs on a checkpoint of model type
`ergo`; it refuses a configuration this layout does not cover (a global attention scale, a latent MoE, routing other than
`sigmoid_topk`, no expert output norm, NVFP4 groups other than 16).

```sh
python3 tools/convert/convert.py --checkpoint Ergo-NVFP4 --out Ergo-NVFP4.basalt --name "Ergo"
```

- `experts` and `experts.layout`: per MoE layer its experts back to back, each blob up then down as NVFP4 (type 40) rows, the E2M1
  codes and E4M3 scales of every 16 values bit for bit, regrouped into 64-value blocks; no tail. `experts.layout` has one
  `layer 40 40 offset blob_bytes` line per MoE layer, the offset from the section's start.
- `gguf`: every other tensor, F32 and BF16 values as stored: token embedding F32, output head BF16, the router (`gate_kernel`,
  stored [in, out]) transposed to F32 `ffn_gate_inp`, the shared expert's kernels transposed, and `ffn_exp_scale` F32 [2, experts]
  holding each expert's up and down `weight_scale_2`. Each residual gate `w` becomes two F32 vectors computed in float64 and rounded
  once: `*_post_norm = post_*_norm * sigmoid(w)` and `*_resid_scale = sqrt(1 + sigmoid(w)) * exp(-0.5 softplus(w))`.
- `meta`: `arch` `ergo`, `geometry` (the `ergo.*` keys without the prefix), `tensors`, `license` (with `LICENSE.md`'s text),
  `hf_config`. The tokenizer is SentencePiece's BPE ([tokenizer models](../model-file.md#tokenizer-models)).
- Experts are regrouped by worker processes, four experts to a job (about 150 MB on the full model), at most two jobs per
  worker waiting to be written; each shard is read once.
