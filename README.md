<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

## This fork: Basalt LumaByte

This repository is a fork of [jesdga95/basalt](https://github.com/jesdga95/basalt), a local inference engine for large
language models. [LumaBrowser](https://lumabyte.com) installs its releases as "Basalt LumaByte". Upstream runs on NVIDIA
Blackwell cards (RTX 50 series) only, and keeps older architectures out of its main path by rule. This fork runs the same
engine and the same `.basalt` packs on RTX 40 and RTX 30 series cards as well, and adds the features listed below. A
Blackwell card takes the kernels it takes upstream.

A release here is named `vX.Y.Z-luma.N`: upstream's version X.Y.Z with this fork's changes on top. The newest one is
`v0.11.0-luma.1`, on upstream 0.11.0, so models and features upstream added after that are not here yet. Everything
below this section is upstream's README as it stands. Where it names upstream's releases or its clone address, take
[this fork's releases](https://github.com/amurgola/basalt/releases) and `https://github.com/amurgola/basalt` instead: an
upstream archive refuses an older card.

### Cards

| Card | Compute capability | Upstream | This fork |
|---|---|---|---|
| RTX 50 series, RTX PRO Blackwell | 12.0 | every mode | every mode, the same kernels |
| DGX Spark, RTX Spark (Arm64) | 12.1 | every mode | every mode; the Arm64 archives hold 12.1 code only |
| RTX 40 series (Ada) | 8.9 | a second card that holds experts, for some models, in a source build with `-DPEER_ADA=ON` | the only card, the main card or a later card, in every mode a model runs but tensor |
| RTX 30 series, RTX A2000 to A6000 (Ampere) | 8.6 | the same, with `-DPEER_AMPERE=ON` | the only card, the main card or a later card |
| A100 (8.0), RTX 20 series and older | | 8.0 as that second card; the rest refused | refused |

- The x64 release archives (Linux and Windows) are one binary for 12.0, 8.9 and 8.6, and each card picks its own kernels
  at run time, so cards of different generations work together (an RTX 5090 with an RTX 3090 as its expert tier, for
  example). A source build needs `-DPEER_ADA=ON -DPEER_AMPERE=ON` for the same
  ([an Ada card](docs/configuration/gpus.md#an-ada-sm_89-card), [an Ampere card](docs/configuration/gpus.md#an-ampere-sm_86-card)).
- The RTX 40 code is the Ada port, [Ex3c4Def/basalt_ada](https://github.com/Ex3c4Def/basalt_ada), merged here with each
  upstream version ([port notes](ADA_PORT_NOTES.md)). The RTX 30 code is this fork's: Ampere has neither the E4M3
  conversion nor E4M3 tensor cores, and its forms of those kernels give the bits an RTX 40 card gives.
- An older card is slower, most of all at reading prompts. Qwen3.8-27B on an RTX 3090 read cold prompts at about 1,050
  tok/s and wrote 69 to 95 tok/s, where an RTX 5090 reads at about 14,000 and writes 200 to 281. Qwen4-35B-A3B fits an
  RTX 3090 whole and wrote 135 to 300 tok/s there.
- What has run on which card, and the GPU tests that fail on older cards: [GPUs](docs/configuration/gpus.md#an-ampere-sm_86-card).
  With 0.11.0, Qwen4-35B-A3B, Qwen3.8-27B and Muse Glimmer 1.5 have run on an RTX 30 card. Mistral 5 Nano does not run
  there yet, and no RTX 40 card has run this fork's build of 0.11.0.

### Added features

- **Sleep on Windows.** Upstream's `--idle-sleep` needs the driver's process checkpoint, which Windows does not have. Here
  Qwen3.8-27B moves its own weights, K/V and session state to page-locked RAM and puts them back at the same addresses:
  26 GiB at a 262,144 context in 2.5 s down and 0.8 s back on an RTX 5090, with the conversation still in its slot.
  `--keep-sleep-ram` keeps that RAM between sleeps, so later sleeps take 0.6 s ([sleep](docs/running.md#sleep---idle-sleep)).
- **`POST /v1/sleep`** puts a model to sleep at once instead of after the idle time, so another program can have the card.
- **`--cached-reads`** reads the pack and stored conversations through the OS file cache. It pays only while another
  program keeps the pack's pages in memory; without that it is slower than the default.
- **`--exact-tail N`** (Qwen3.8-27B) reads a prompt's last N tokens in decode windows, at BF16 where a prompt chunk rounds
  to FP4 ([precision](docs/precision/qwen38-27b.md#the-prompts-last-tokens)). Open fault: N past 16 loses prompt rows.
- **Ergo, experimental.** Amazon's 1.1 trillion parameter model as a model of its own (`ergo`): a converter from the NVFP4
  release, its chat and tool-call dialect, expert profiles, `--route-prior`, and a second card that computes the most
  used experts. Its 567 GiB of experts stay in RAM and in the file, so it writes 1 to 2 tokens a second
  ([Ergo](docs/models/ergo.md)). No pack is published.
- **Starts on a Windows PC with little RAM.** The load's RAM check gives the mapped experts' pages back and reads again
  before it stops a start, so memory Windows can take back no longer ends it with `RAM ran out loading`.

### Differences to know about

- Fork archives carry no signed `release.json`: upstream's signing key signs upstream's archives only, so the check in
  [release manifest](docs/release-manifest.md) does not apply to them.
- `--gpu-mode peer` of Qwen3.8-27B takes a Blackwell or RTX 40 second card, not an RTX 30 one. Its `--gpu-mode split`
  has run on two RTX 3090s.
- `--gpu-mode tensor` (Qwen4-35B-A3B and Mistral 5 Nano on two cards, each with half of every layer) needs Blackwell
  cards: its kernels have no form for older ones, and the engine says so at the start. The other modes take older cards.
- Upstream's `-DPEER_AMPERE=ON` also covers 8.0 cards as an expert tier. This fork's option of that name makes 8.6 a
  whole architecture instead, and holds no 8.0 code.
- Older cards are outside upstream's [scope](CONTRIBUTING.md#scope). A fault seen on an older card or only with this
  fork's build is not upstream's to fix: reproduce it with an upstream release on a Blackwell card before reporting it
  there.

---

Basalt is a local inference engine for large language models: **Qwen3.8-Flash-Next**, **DeepSeek-V4.1-Flash**, **Qwen3.8-27B**, **Qwen4-35B-A3B**, **Qwen3.6-35B-A3B** (opt-in), **Hy4-flash**, **Inkling 2 Mini**, **ERNIE-5.5-Flash**, **Gemma 4**, **GLM-5.3-Flash**, **Mistral 5 Nano** and **Muse Glimmer 1.5**. It runs
on an NVIDIA Blackwell GPU (sm_120) on Linux and Windows x64, and on the integrated Blackwell of the DGX Spark and the RTX Spark
(Arm64, sm_121), with what does not fit in VRAM
(the experts of a mixture-of-experts model) in system RAM, and optionally on more GPUs. The server speaks the OpenAI and Anthropic APIs. Website: [basaltllm.com](https://basaltllm.com).

<p align="center"><img src="docs/img/frontend.webp" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

Installing a release for the first time? Follow the [step-by-step installation guide](docs/install.md).

## Requirements

- Linux x86-64 with AVX2, or Windows 10 1903+ x64, with an NVIDIA Blackwell GPU (compute capability 12.0) ([platforms](docs/platforms.md)).
- Or a DGX Spark or another GB10 machine: Linux Arm64 with its integrated Blackwell GPU (12.1) ([Arm64](docs/arm64.md)).
- Or an RTX Spark laptop: Windows on Arm with the N1X's integrated Blackwell GPU (12.1) and CUDA 13.4+ ([Arm64](docs/arm64.md#windows-on-arm)).
- An NVIDIA driver of the R580 branch or newer, and the CUDA 13 toolkit (or its cuBLAS package): Basalt loads cuBLAS at run time.
- To build: CMake 3.30+ with Ninja and GCC 13+ on Linux, or Visual Studio 2022+ with its C++ workload on Windows.
- Enough system RAM for the experts that do not fit in VRAM.
- The prebuilt Linux archives need glibc 2.38 and a libstdc++ with `GLIBCXX_3.4.32` (GCC 13's), so they do not run on Ubuntu 22.04 (glibc 2.35). Build from source or use the container image there ([platforms](docs/platforms.md#release-archives)).
- For the v0.9.0 Windows archives, install the
  [Visual C++ v14 Redistributable](https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist)
  matching the archive (x64 or Arm64). Without it, even `basalt.exe doctor` can exit silently with `0xC0000135`.
  Current source builds link the MSVC runtime statically by default.

## Quick start

Either unpack a prebuilt archive (Linux and Windows, x64 and Arm64) from a
[release](https://github.com/jesdga95/basalt/releases) and make the server's Python environment in its folder with
[uv](https://docs.astral.sh/uv/getting-started/installation/):

Use a **v0.8.0 or newer** prebuilt archive for the commands below. Replace `X.Y.Z` and the platform with the
folder name you unpacked. Run `uv sync` in the folder containing `pyproject.toml`, `uv.lock` and `serve/`.
If uv cannot find `pyproject.toml`, check whether you are inside `bin/` or one level above the extracted folder.

The v0.7.3 archive ships `requirements.txt`. Follow the [v0.7.3 instructions](https://github.com/jesdga95/basalt/blob/v0.7.3/README.md#quick-start)
for that release or extract the newer archive into a fresh folder. Copying individual files from main mixes versions.

```sh
cd basalt-vX.Y.Z-linux-x64
uv sync                                 # .venv with the packages uv.lock pins, and a Python 3.12-3.14 if the machine has none
```

Or build from source, which also makes `.venv` (and fetches uv when it is not installed):

```sh
git clone https://github.com/jesdga95/basalt
cd basalt
cmake --workflow --preset release       # default models: bin/basalt, bin/basalt-bench, bin/basalt-vision, and .venv
```

Qwen3.6-35B-A3B is deprecated and requires `-DBASALT_MODELS=qwen35moe`. The following example builds only its successor’s architecture, `qwen4exp`.

```sh
cmake --preset release -DBASALT_MODELS=qwen4exp
cmake --build --preset release
```

The preset builds with Ninja on Linux and with Visual Studio on Windows, so no Developer prompt is needed. A build of
some models only, the tests, or a generator of your own: [building](docs/building.md).

Then check the machine. `basalt doctor` names each missing piece (driver, GPU, cuBLAS, Python packages) in one line with
its fix, and warns when FFmpeg is missing for video; `basalt serve` runs the same checks before it starts. The Windows archive needs the CUDA 13 cuBLAS DLLs at
run time: download a CUDA 13 `libcublas` zip from NVIDIA's redist folder
(`https://developer.download.nvidia.com/compute/cuda/redist/libcublas/windows-x86_64/`, or `windows-arm64/` on Arm64)
and copy `bin\x64\cublas64_13.dll` and `bin\x64\cublasLt64_13.dll` (`bin\arm64\` on Arm64) beside `basalt.exe` (or put
that folder on `PATH`), or install the CUDA 13 toolkit; `doctor` names the cuBLAS DLL it could not load:

```sh
bin/basalt doctor
```

On Windows, run `.\bin\basalt.exe doctor` from PowerShell.

This example uses one Blackwell card. From the Basalt folder, download the [Qwen4 NVFP4 pack](docs/models/qwen4-35b-a3b.md):

```sh
uv tool run --from huggingface-hub hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir models
```

`uv tool run` runs the Hugging Face CLI in a separate Python environment. If CMake fetched `uv` during a source build,
replace `uv` in the command with the executable path printed after `made by` in the configure output. Quote the path if it
contains spaces. In PowerShell, use `& "<path-to-uv.exe>" tool run ...`.

Put the settings in `basalt_config.json`:

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "alias": "qwen4", "gpu": 0, "kv": "int8", "max-context": 8192 }],
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

On Windows, start it with `.\bin\basalt.exe serve --config basalt_config.json`. The console logs `loaded` when the weights are ready. A client can check the `loaded` field at `http://127.0.0.1:8080/health`.

Send the first message with the OpenAI-compatible API:

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
```

In PowerShell:

```powershell
$body = '{"model":"qwen4","messages":[{"role":"user","content":"Reply with the word ready."}],"max_tokens":32,"reasoning_effort":"none"}'
(Invoke-RestMethod -Uri 'http://127.0.0.1:8080/v1/chat/completions' -Method Post -ContentType 'application/json' -Body $body).choices[0].message.content
```

See [configuration](docs/configuration/index.md) and [example configurations](docs/configuration/examples.md) for other context sizes and multi-GPU setups.
The server's own API reference is at `/openapi.json`, rendered as Swagger UI at `/docs` and ReDoc at `/redoc` ([api](docs/api.md)).

## Models

| Model | Context | Drafter | Images | Pack | Precision |
|---|---|---|---|---|---|
| [Qwen3.8-Flash-Next](docs/models/qwen38-flash-next.md) | 262K, longer with YaRN | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | [precision](docs/precision/qwen38-flash-next.md) |
| [DeepSeek-V4.1-Flash](docs/models/deepseek41.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) ([STQ](docs/models/deepseek41.md#community-stq-packs)) | [precision](docs/precision/deepseek41.md) |
| [Qwen3.8-27B](docs/models/qwen38-27b.md) | 262K | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | [precision](docs/precision/qwen38-27b.md) |
| [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md) | 1M | DFlash 2, MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen4-35B-A3B-Basalt) ([STQ](docs/models/qwen4-35b-a3b.md#community-stq-packs)) | [precision](docs/precision/qwen4-35b-a3b.md) |
| [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md) | 262K | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Qwen3.6-35B-A3B-Basalt) | [precision](docs/precision/qwen36-35b-a3b.md) |
| [Hy4-flash](docs/models/hy4-flash.md) | 1M | DFly2 | yes | [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) ([hybrids](docs/models/hy4-flash.md#community-hybrid-packs)) | [precision](docs/precision/hy4-flash.md) |
| [Inkling 2 Mini](docs/models/inkling2.md) | 1M | DSpark | yes | [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | [precision](docs/precision/inkling2.md) |
| [ERNIE-5.5-Flash](docs/models/ernie55.md) | 1M | DSpark | no | [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) | [precision](docs/precision/ernie55.md) |
| [Gemma 4](docs/models/gemma4.md) | 262K | assistant drafter | 26B A4B and 31B | [Hugging Face](https://huggingface.co/jesdga/Gemma-4-Basalt) | [precision](docs/precision/gemma4.md) |
| [Mistral 5 Nano](docs/models/mistral5.md) | 1M | MTP | yes | [Hugging Face](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) | [precision](docs/precision/mistral5.md) |
| [Muse Glimmer 1.5](docs/models/museglimmer.md) | 1M | DFlash 2 | yes | [Hugging Face](https://huggingface.co/jesdga/Muse-Glimmer-1.5-Basalt) ([STQ](docs/models/museglimmer.md#stq-packs)) | [precision](docs/precision/museglimmer.md) |
| [GLM-5.3-Flash](docs/models/glm-5-3-flash.md) | the pack's own | next-n, off by default | no | [convert from Unsloth's GGUFs](docs/models/glm-5-3-flash.md#pack) | [precision](docs/models/glm-5-3-flash.md#against-the-bf16-reference) |
| [Ergo](docs/models/ergo.md) | the pack's own | none | no | this fork, experimental: [convert from the NVFP4 release](docs/models/ergo.md#pack) | not measured |

Every model reads documents (PDF, text), and its drafter is on by default unless the table says otherwise.

STQ-Trellis packs use Hadamard-rotated trellis coding with mixed-bitrate allocation (1.50 to 4.00 bpw) for smaller VRAM/RAM footprints (measured weights, sizes, and BF16 KLD comparisons in [precision](docs/precision/index.md)): per-expert (`v8`) for [DeepSeek-V4.1-Flash](docs/precision/deepseek41.md#1214-stq-packs) (`1214` 1.75 to 3.25 bpw and `1017`; single GPU, two-GPU `--gpu-mode split`, and multi-GPU `--gpu-mode peer`) and [Qwen4-35B-A3B](docs/precision/qwen4-35b-a3b.md#stq-packs) (`v3` 2.00 to 4.00 bpw for 6 to 24 GB single GPUs; `--gpu-mode peer` for decode), and dense per-projection (`PAIR1`) for [Muse Glimmer 1.5](docs/precision/museglimmer.md#stq-packs) (2.00 to 3.50 bpw MLP / 2.50 to 4.00 bpw attention for 12 to 24 GB single GPUs and multi-GPU `--gpu-mode split`), with further models to follow.

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen4-35B-A3B, Qwen3.8-Flash-Next, Qwen3.8-27B and Muse Glimmer 1.5 read video; DeepSeek, Hy4-flash, Inkling 2 Mini, ERNIE-5.5-Flash, Gemma 4, GLM-5.3-Flash and Mistral 5 Nano do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **About:** [what Basalt is and who makes it](docs/about.md).
- **Run:** [running](docs/running.md), [metrics for sizing](docs/metrics.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Qwen4-35B-A3B](docs/models/qwen4-35b-a3b.md), [Qwen3.6-35B-A3B](docs/models/qwen36-35b-a3b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md), [Gemma 4](docs/models/gemma4.md), [Mistral 5 Nano](docs/models/mistral5.md), [Muse Glimmer 1.5](docs/models/museglimmer.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality-suite.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/architecture/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **Coding agents:** In a Basalt checkout, ask your agent to read [AGENTS.md](AGENTS.md) and follow [CONTRIBUTING.md](CONTRIBUTING.md) before changing or benchmarking Basalt.

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata) (MIT), where Basalt started; [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and [NInfer](https://github.com/Neroued/ninfer) (Neroued and contributors, Apache-2.0), whose FP8, int8 and expert
  kernels are adapted. Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini), [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), [Google](https://huggingface.co/google) (Gemma 4), [Mistral AI](https://huggingface.co/mistralai) (Mistral 5 Nano) and [Meta](https://huggingface.co/meta-models) (Muse Glimmer 1.5), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
left a [tip](https://github.com/sponsors/jesdga95).

## License

MIT, see [LICENSE](LICENSE).
