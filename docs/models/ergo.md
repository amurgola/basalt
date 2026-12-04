# Ergo

Amazon's Ergo, from the NVFP4 release `Tesseract3D/Ergo-NVFP4`. Architecture id `ergo`, code in `src/models/ergo`.

**Status (2026-12-03): experimental. It runs the released weights and answers correctly; it writes about one token a
second on one card, up to 1.9 with a second card and a Gen5 drive.** In this fork's releases from 0.5.7 Luma 3; no published pack.

## Measured

On an RTX 5090 (Gen5 x16 slot, Q8_0 dense matrices), 110 GiB of page-locked RAM (`--resident-budget-gib 110`), the pack on
a Samsung 990 PRO in a Gen4 x4 slot, through `basalt serve`:

| | |
| --- | --- |
| Prompt, 1,239 tokens (one chunk) | 127 s |
| Prompt, 138 tokens with a tool list | 54 s |
| Writing, chat replies of 74 to 260 tokens | 0.8 to 0.9 tokens a second |
| Writing, 64 tokens continuing a 5 token text, nothing cached | 1.2 tokens a second |
| Experts over the session | 62% copied from RAM, 38% read from the file, none kept on the card |
| Time waiting for file reads | 449 s of about 570 s of work |

The drive sets the speed: a chunk of a prompt passes nearly every expert whatever its length (so a long prompt costs
little more than a short one), and a written token reads about a fifth to two fifths of its 504 experts from the file.

An RTX 3090 (24 GB, Q4_0 dense matrices, a narrower slot) wrote 24 tokens in 69 s.

### More RAM, and a second card

The same chat (a 72 token prompt, 250 tokens written, greedy) straight from the engine, nothing cached at the start, with
3 GiB of the RTX 5090 left to the desktop (`--vram-reserve-mib 2250 --max-context 2048`: Q8_0 dense matrices, 16 expert
slots, prompt chunks of 1,024 rows):

| | 110 GiB of RAM | 150 GiB of RAM | 150 GiB and an RTX 3090 (`--gpu 0,1 --gpu-mode peer`) |
| --- | --- | --- | --- |
| Writing 250 tokens | 239 s, 1.04 a second | 200 s, 1.25 a second | 175 s, 1.43 a second |
| Reading the prompt | 58 s | 72 s | 66 s |
| Experts computed by the second card | | | 27.8% (632 slots, 22 GiB) |
| Experts copied from RAM | 70.5% | 76.7% | 50.7% |
| Experts read from the file | 29.5% | 23.3% | 21.4% |
| Waiting for file reads | 222 s | 178 s | 164 s |

About 6 points of each file share are the prompt's chunk, which reads nearly every expert once. The drive still sets the
speed in all three. The prompt takes longer with more RAM because the RAM is page-locked as it is first filled.

### Kept experts and a profile

The same setup with both cards and 150 GiB of RAM, one run each. "Fridge" is the chat above; "code" is a 76 token prompt
asking for a Python function, 250 tokens written. The profile is the one the fridge run saved
(`--expert-profile-save`), placed with `--expert-profile`.

| | Start | Reading the prompt | Writing 250 tokens | Second card | From the file |
| --- | --- | --- | --- | --- | --- |
| Fridge, no experts kept on the main card (`--expert-cache 8`) | | 68 s | 168 s, 1.49 a second | 29.3% | 20.7% |
| Fridge, 10 kept on the main card | | 71 s | 170 s, 1.47 a second | 28.9% | 21.2% |
| Fridge, from the fridge profile | +51 s | 35 s | 152 s, 1.64 a second | 35.2% | 18.3% |
| Code | | 68 s | 200 s, 1.25 a second | 23.9% | 25.6% |
| Code, from the fridge profile | +51 s | 39 s | 204 s, 1.23 a second | 23.7% | 25.0% |

- **The main card's kept slots change nothing here.** With 3 GiB left to the desktop the card has room to keep 8 to 12
  experts, which served 0.4% of the lookups. They need more room than this setup leaves them to matter.
- **A profile halves the first prompt**, also for a conversation it was not learned from, and moves that time to the
  start (51 s to bring in 4,900 experts, 173 GiB). It speeds up the writing only when the conversation resembles the one
  that made it: 11% for the same chat, nothing for the other one.
- The drive's controller reached 104 C in these runs (a Samsung 990 PRO). A run right after five
  others wrote the code reply in 222 s instead of 204 s with the same share of file reads, so let the drive cool between
  timed runs.

Chat, thinking (`reasoning_content`), a follow-up turn on the cached conversation and a tool call
(`get_weather` with its arguments) all came back right from the released weights.

### Route prior

`--route-prior [LAMBDA]` (off by default, **changes the output**) makes the router of each generated token prefer the
experts that are in memory: an expert on either card or in RAM has LAMBDA added to the score its top 8 is taken from
(the sigmoid plus its bias; the flag alone is 0.05). The weights stay the router's own scores of the picked experts.
Prompt chunks route as the model does. What the flag is: [quality](../precision/quality.md#lossy-routing-flags); here
"held" also counts RAM, because the file is what costs the time.

Both cards, 150 GiB of RAM, started from the fridge profile, the drive cooled to 66 C before each run. Speed and drift on
the fridge chat with the reply's 250 tokens forced, so every run reads the same text; drift is against the first run
with the flag off, whose repeat gives the run to run noise.

| `--route-prior` | Writing 250 tokens | From the file | KL from the reference | Same top token | Loss on the forced tokens |
| --- | --- | --- | --- | --- | --- |
| off | 164 s, 1.53 a second | 19.6% | | | 0.204 nats |
| off, again | 164 s, 1.53 a second | 19.6% | 0.006 nats | 99.6% | 0.201 nats |
| 0.02 | 133 s, 1.87 a second | 15.4% | 0.070 nats | 94.0% | 0.228 nats |
| 0.05 | 111 s, 2.24 a second | 12.2% | 0.091 nats | 91.6% | 0.259 nats |
| 0.2 | 79 s, 3.18 a second | 7.4% | 0.195 nats | 86.4% | 0.377 nats |

The code chat written freely from the same profile: 204 s with the flag off, 143 s at 0.05 (16.6% from the file) and
90 s at 0.2 (8.7%); both replies read as sound reasoning about the task. One chat of 250 tokens is a trend, not a
quality gate. The gain comes from file reads the flag avoids, so a faster drive makes it smaller.

### A faster drive

The same pack copied to a Samsung 9100 PRO in the CPU's Gen5 x4 slot (XFS), everything else as above: both cards, 150 GiB
of RAM, one run each. Direct reads of the pack in 36 MiB blocks measured 6.4 GiB/s on the 990 PRO and 9.4 to 10.9 GiB/s on
the 9100 PRO; the engine's file waits moved by about as much (6.3 to 8.7 GiB/s over the time it waited).

| | 990 PRO, Gen4 x4 | 9100 PRO, Gen5 x4 |
| --- | --- | --- |
| Fridge, cold: the prompt, then 250 tokens | 71 s, then 170 s (1.47 a second) | 48 s, then 131 s (1.90 a second) |
| Bringing in the fridge profile at the start | 50 s | 38 s |
| Fridge from the profile, tokens forced: the prompt, then 250 tokens | 35 s, then 164 s (1.53 a second) | 24 s, then 129 s (1.94 a second) |
| The same with `--route-prior 0.05` | 111 s (2.24 a second) | 98 s (2.55 a second) |
| The same with `--route-prior 0.2` | 79 s (3.18 a second) | 75 s (3.33 a second) |
| Code from the fridge profile: the prompt, then 250 tokens | 39 s, then 204 s (1.23 a second) | 27 s, then 166 s (1.51 a second) |

The drive is still what the engine waits for (107 of 129 s with the flag off). With `--route-prior 0.2` the file waits
(44 s) are no longer than the waits for the card to reach each layer's routing (37 s), so the drive matters little there.
The 9100 PRO stayed at 71 C or less. Against the 990 PRO's reference run the forced run with the flag off measured
KL 0.024 nats (same top token 96.4%), which is how far two runs with two cards can be apart; the flag's drift was the
same on both drives (0.084 nats at 0.05, 0.185 at 0.2).

## Checks

- `ergo_kernels_parity`, `ergo_expert_batch_parity`, `ergo_slot_lru_test`, `ergo_pair_plan_test`, `ergo_hot_set_test`,
  `ergo_expert_usage_test` and `ergo_warm_plan_test` pass.
- **Kept experts and profiles, the small random model.** Every layer's state came out the same bits as before on one
  card and on two, with the card keeping 216 experts and 8, with a profile saved by one run and placed by the next, and
  with RAM forced down to 22 experts.
- **A batch of experts on two cards** (`ergo_expert_batch_parity`, random weights, an RTX 5090 and an RTX 3090). Each
  card is 0.9% from a CPU reference that does not round the activations. The two cards give the same bits at 2,048 wide
  and differ by 4e-7 of the output's norm at the model's size, where the product splits its sums by the card's size.
- **Two cards against one, the small random model.** Every layer's state came out the same bits, also with RAM forced
  down to 22 and to 91 experts and the second card down to 4 slots.
- **Two cards against one, released weights** (the chat above, 12 tokens). Until a rounding falls the other way a layer's
  state differs by about 1e-7 of its norm; from there the two runs drift apart as two chunk sizes do. The first 10
  tokens were the same, with distributions 0.007 nats apart on average (KL, at most 0.03); the two runs then chose
  different tokens, each a sound line of thought about the same answer. Which experts the second card has at a given
  layer depends on when their copies land, so two runs with two cards need not choose the same tokens either.
- **Released weights, layer by layer** (`Q8_0` dense matrices, a 12 token prompt). Each of the 64 layers, given the
  engine's own input, matches a NumPy reference of the release that emulates the engine's rounding: 0.09% of the state's
  norm at the median layer, 0.35% at the worst, with 6,045 of 6,048 routed experts the same. Against the same reference
  without any rounding of the dense matrices and activations the median layer is 0.22% off and the worst 1.4%. The five
  likeliest next tokens are the same in all three.
- **Q4_0 against Q8_0 dense matrices, released weights.** Over 24 written tokens both chose the same token every time.
  The distributions differ by 0.08 nats on average (KL, at most 0.22) and the last layer's state by 25%, so Q4_0 is the
  weaker choice and only what a 24 GB card has room for.
- **A small random model** (8 layers, 2,048 wide, 32 experts) in the release's layout: each layer, given the engine's own
  input, matches a NumPy reference that emulates the engine's rounding to about 1% of the state's norm, for a prompt in
  one chunk (66 and 700 rows), in chunks of 16 and of 4 rows, and for written tokens. With the caches forced down to 16
  experts on the card and 22 in RAM every layer's state came out the same bits. Two runs of a random model that differ
  in chunk size drift apart over the layers (its routing turns on rounding); each still matches the reference per layer.

## Pack

One file built from the release's 65 safetensors shards by `tools/convert/checkpoint_ergo.py`:

- Routed experts: the release's NVFP4, regrouped to Basalt's type 40 blocks without rounding again. An expert is its up
  matrix then its down matrix, 36 MiB, with no tail; the two per-expert scales are in the dense tensor `ffn_exp_scale`.
  The 16,128 experts (63 layers of 256) are 567 GiB and stay in the file.
- Attention, dense block, shared expert and output head matrices: BF16, as released. The engine rounds them as it loads.
- Norms, router, expert norm scales and the token embedding: F32, as released. The embedding stays in the file and is
  read by row.
- The residual gates are merged as it converts: each branch's post norm weight is multiplied by `sigmoid(w)`, and the
  residual's own factor is kept as `attn_resid_scale` and `ffn_resid_scale`.

## Architecture

64 layers, 8,192 wide, a vocabulary of 262,144.

- **Attention:** 64 query heads over 8 key and value heads of 128, queries and keys RMS normed. Every fourth layer
  (3, 7, ..., 63) attends every position and has no position encoding; the others attend the last 512 positions with
  RoPE (base 1e6).
- **Feed forward:** layer 0 is a dense block (8,192 to 32,768 and back, squared ReLU). Layers 1 to 63 route each position
  to 8 of 256 experts by sigmoid scores; an expert is `down(relu(up x)^2)`, RMS normed and scaled per expert, and the 8
  are summed by their normalized scores times 2.828. One shared expert (8,192 inner) is added.
- **Residuals:** each branch is RMS normed and added to the gated stream, `x = norm(branch) * g + s * x`.

## Memory

A token passes 504 experts (18 GiB of weights), far more than a card holds, so the experts live in three places and the
card computes all of them:

- **The card** holds the dense matrices (Q8_0, 22 GiB, when they fit beside the session; else Q4_0, 12 GiB), the
  attention caches and as many expert slots as the memory left allows.
- **RAM** holds page-locked experts, grown in steps of 32 up to what the system has free above its reserve
  (`--resident-budget` sets it).
- **The file** holds the rest, read without the page cache.

RAM gives up its least recently used expert. A layer's experts are computed in batches of 8, the card's first and the
file's last in batches of their own, and the next batch's file reads run while the current batch computes.

A token passes 8 experts of each of the 63 routed layers, so slots that give way by recency keep nothing from one token
to the next unless there are more than 504 of them. The card therefore keeps experts by use:

- All but 8 of its slots hold the experts used most; the other 8 serve the batch that is passing through. An expert
  stays when it has been used more often than the least used one kept. Keeping costs no copy: the expert stays in the
  slot the batch brought it to, and it needs no place in RAM.
- With a second card, the main card keeps only experts the second card neither has nor wants.
- The uses of a pass over the layers (a prompt chunk, or a token) count from the next pass on, so an expert of an early
  layer is not compared with later layers the pass has not reached.

With less room than a token's experts the prompt chunk takes the room it needs first (up to 2,048 rows), because every
chunk passes nearly all the experts; the slots get what is left (`--vram-reserve-mib` and `--max-context` move it).

### Profiles

A profile is a ranking of the experts by use, in the format of `data/profiles`.

- `--expert-profile-save FILE` saves the run's ranking when the engine ends and every `--expert-profile-save-every`
  minutes (default 10, `0`: at the end only) as a request begins: the experts the cards hold first, then the others by
  the run's uses, then by the profile the run started from.
- A start with that file already there, or with `--expert-profile FILE`, places from it once the weights are loaded:
  the most used experts go to the second card, the next ones to the main card's kept slots, the ones after them to RAM
  until it is full, the least used of those first so that they are the first to give way. The first request then
  finds its tiers filled; the start takes that much longer (RAM's size over the drive's speed).
- The profile also seeds the ranking: its first expert counts like 48 uses, halving by rank 128, so a conversation's own
  routing outweighs it within some tens of tokens.

The engine ships no profile for Ergo.

### A second card

`--gpu 0,1 --gpu-mode peer` gives the experts used most to a second card, which computes them itself: the main card
sends a layer's input rows and reads the outputs back, so those experts cross no bus and take no RAM.

- The tier is ranked by use like the card's kept slots: an expert enters when it has been used more often than the
  least used one there. The count runs over the conversation, prompt and written tokens alike.
- An expert is taken in as the main card's path brings it through RAM, at most 8 per written token and 8 per layer of
  a prompt chunk, so the tier fills over the first prompt and the tokens after it. RAM keeps a place until its copy
  has landed, and lends none when that would leave it fewer than 16 places of its own.
- The second card's sums run in another order than the main card's, so a two card run is not the same bits as a one
  card run (see Checks).
- RAM stays ordered by recency. On a recorded conversation, ranking RAM by use read 23% of the experts from the file
  where recency read 16.5%: which experts are in use drifts as the text moves on.

The attention caches are fp16 by position for every layer: 256 KiB a position, 2 GiB at the default context of 8,192
(`--max-context` sets it).

## Limits

- Two cards at most (`gpu-mode peer`); `split` is refused.
- One conversation (`--parallel 1`).
- No drafter, no images, no saved conversations: a conversation that is evicted is read again.
- No CPU expert path: an expert in RAM is copied to the card to be computed.
- A request that is cancelled while the prompt is read ends at the chunk's end, which can be a minute or two away.
