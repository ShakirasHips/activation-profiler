# The browser chat (`front-end/chat/chat.html`)

Paths are relative to the repository's root. Commands, the layout and the current state are in CLAUDE.md.

A chat page that runs SmolLM2-360M-Instruct in the browser and loads its parts as it goes: the model when the page
asks (once; the browser keeps it), then each question is embedded on the device, its vectors go to the router
(`POST /route`), and the packages it picks
are downloaded (0.72 MB each) and added to the model. Served by the package server, so local and deployed are the
same: `activation-profiler serve` serves it at http://localhost:8787/ next to the router and the site's files, and
`deploy/deploy-frontend.sh` uploads it to the site's root.

```sh
$B chat-export --packs runs/site/packs/law-r2-<hash> --eval data/domains/law/eval.jsonl   # -> runs/site/models/
node front-end/chat/chat-selftest.mjs                                     # the page's model against Rust's, and its speed
```

- **The model file** (`chat-export`, `back-end/profiler/src/chat_web.rs`): `guesser.bin`'s format with the whole vocabulary, every
  layer's matrices at 4 bits (`web::quantize`, as `tiny::round4`), the embedding (tied with the output layer) at
  int8, the tokenizer's merges and each token's bytes: 225.6 MB, as `models/<name>-<hash>.bin` with
  `models/base.json` naming it. On 180 law conversations, 4 bits take the base from 22.0 to 23.9 and the base
  with the law package from 16.3 to 18.5, so the package's gain shrinks from −26% to −22.5%. On the teacher's
  law answers (200 conversations), a package trained against the 4-bit base (`pack-train --base-bits 4`,
  `runs/packs-q4/law-r2`) wins most of that back: base 4.17 at f32 and 4.85 on the page, the shipped package 3.61 and
  4.15 (−14%), the 4-bit-trained one 3.80 and 3.82 (−21%). It is worse at f32, which `ask` and the GUI use, so the
  shipped packages are still trained at f32. `BASE_BITS=4` before any command rounds the base's layer matrices
  as the page stores them when it loads (`load_as`), so every benchmark can measure the base and packages as the
  page runs them.
- **The forward pass** is the guesser's WebAssembly (`front-end/guesser/guesser-wasm/`), which already runs any Llama with
  grouped-query attention. A sequence can now carry a LoRA update (`lora_new`, `seq_set_lora`): every projection of
  its rows adds `scale · B (A x)`, as `model::Lora` does. Merging a package into 4-bit weights would round most of
  it away. `front-end/chat/chat-model.js` (`ChatModel`) streams the file straight into the module's memory (so it is never held
  twice), builds the chat template's tokens as `pack::chat_prompt` does, reads published packages, and
  `ChatSession` keeps one sequence per part of the mix (the base, or a package), runs only what is new since the
  last turn, and mixes the parts' next-token distributions by weight, sampling as `pack::reply` does. Each sequence
  starts with room for 2,048 positions and grows with the conversation up to the page's context (keys and values:
  80 KB a position for SmolLM2-360M, 24 KB for Qwen3.5-0.8B, 12 KB on the CPU since 2026-11-04, where they are kept
  at half precision); those not in the current mix are freed.
- **Threads** (2026-10-31): the CPU model's matrix products are shared between threads. `sh
  front-end/guesser/build-wasm.sh` also builds `guesser-wasm-mt.js` with nightly Rust (atomics and a shared memory,
  the standard library rebuilt with them: `rustup toolchain install nightly --component rust-src --target
  wasm32-unknown-unknown`); where the page is cross-origin isolated, `chat-model.js` runs it with up to three helper
  threads (one per core beyond two; `chat-thread.js`), each the same module on the same shared memory with a stack of
  its own (`__stack_pointer`), so the model is held once. `matvec` cuts each product's output rows into chunks of 16
  that the calling thread and the helpers claim from one 64-bit counter holding the job's generation, chunk count and
  next chunk (so a helper can only claim a chunk of the job it read), and helpers spin about a millisecond before they
  sleep, since a step's products come back to back. Anywhere else it is the single-threaded build as before. Chromium
  on a desktop, the same outputs bit for bit: reading a prompt 74 → 162 (2 helpers) → 196 tokens/s (3), writing 36.5 →
  64.5 → 79 tokens/s; a voice turn's end to the reply's first sound 2.47 → 1.34 s. Cross-origin isolation is three
  headers on every response (COOP same-origin, COEP require-corp, CORP same-origin): CloudFront's FolderIndex function
  adds them on responses (`deploy/packs.yaml`), `serve` and the tests' server too. A page with them may only start
  workers whose scripts have them as well, so the tests' stand-in workers get them (`ISOLATED` in helpers.mjs).
  Since 2026-11-01, a device with many cores gets up to seven helpers, leaving four cores for the page and voice
  mode (`helpersWanted`: 3 at most up to 7 cores, 4 with 8, 7 with 11 or more): Qwen3.5-0.8B in Chromium on 32 cores
  wrote 40–46 tokens/s with 3, 50–58 with 7 and 52–61 with 12.
- **Sharing more than the products** (2026-11-04): with Qwen3.5 the helpers sat idle through everything that wasn't
  a product, which on one thread is 9% of a token, and with seven helpers became a quarter of it; attention grew with
  the conversation on one thread, so after 4,293 positions writing was 24.5 tokens/s and reading the prompt took 57 s
  (75 tokens/s). A job is now up to four products of one input (`matvecs`: a DeltaNet layer's qkv, z, b and a, an
  attention layer's q, gate, k and v, the FFN's gate and up), the input rounded once and the threads meeting once,
  or any `n` calls of a function (`each`, which the helpers claim one at a time as they claim chunks): a DeltaNet
  layer's heads (each its own memory, its rows in order, after every row's convolution), and attention in blocks of
  128 positions (`BLOCK`). A block of a KV head is done for each head of its group in turn, so its keys and values
  come from memory once instead of once for each of the four heads, and a row's blocks are folded in order (`fold`:
  each block's largest score, Σ e^(score − largest) and the weighted values, as the GPU's `attn_part` and
  `attn_join`). A token or two (writing) shares the blocks; a prompt shares its rows' KV heads, each folding its
  blocks itself, the same arithmetic, so a row gives the same numbers alone, in a prompt or after a saved state, with
  any number of threads (checked to the bit, with and without a package). The rounding of a product's input is in
  SIMD (as `f32::round`, half away from zero; it was a libm call per value while the helpers waited), and so is the
  convolution (its weights transposed once). SmolLM2 and the guesser give what they gave bit for bit; Qwen3.5's
  logits move by up to 2e-3 (the blocks' order of summing), within 1.0–1.6e-3 of PyTorch on the self-test's cases
  (1.8e-3 before), the replies the same. Greedy writing from a saved state, decoding only (the prompt timed
  apart), Qwen3.5 at 7 helpers on the second CCD of the Ryzen 9 7950X (`taskset -c 8-15`, as the desktop Firefox had
  the first's busy), before → after:

  | | Firefox 158 | Chromium 156 | WebKit (local) | Node, 3 helpers on 4 cores |
  |---|---|---|---|---|
  | writing, 60-position prompt | 74.6 → 90.5 tokens/s | 73.9 → 90.4 | 66.3 → 78.0 | 48.9 → 54.9 |
  | writing after 4,293 positions | 27.7 → 69.4 | 26.5 → 69.0 | 33.8 → 57.4 (2,122) | 21.8 → 44.7 |
  | reading the 4,293-token prompt | 78 → 214 | 74 → 215 | 95 → 221 (2,122) | 103 → 150 (its first 512) |

  Unpinned in Chromium on all 32 cores, short and after 4,293 positions: 3 helpers 55 → 62 and 24 → 41, 7 helpers 62
  → 78 and 27 → 69, 12 helpers 75 → 94 and 26 → 67. A reply through `ChatSession` (softmax, DRY and sampling in
  JavaScript, about 1 ms a token) writes about 80 tokens/s at 7 helpers on the CCD. What is left is mostly reading
  the weights: 374 MB a token (the layers' 4-bit matrices 280 MB with their scales, the output layer, which is the
  embedding, 94 MB at 8 bits; 333 and 53 MB said here at first were wrong), and the output layer alone runs at about
  57 GB/s with 8 threads (47 GB/s is what a simple native read from a CCD measured), so writing is about 80% bound by
  memory on this desktop (its floor about 8 ms a token), and a device with fewer cores by the kernels.
- **Inputs at 8 bits** (2026-11-04, where the browser has relaxed SIMD): `build-wasm.sh` also builds both modules
  with relaxed SIMD (`guesser-wasm-rx.js`, `guesser-wasm-mt-rx.js`), and `chat-model.js` loads one of them where a
  module using the i8 dot product validates (`RELAXED_SIMD`; Firefox 158, Chromium 156, the local WebKit and Node 26
  all have it), the others otherwise; only the module used is loaded (the build makes each a chunk of its own, kept
  for offline use as every asset is). There Qwen3.5's 4-bit products take their inputs at 8 bits (`quantize8`, as
  `quantize` but to ±127; the 8-bit matrices, the output layer and each DeltaNet layer's b and a, keep 16) and
  multiply them with `i32x4_relaxed_dot_i8x16_i7x16_add`: a weight's four bits as stored (0 to 15, the i7 operand,
  so every engine gives the same) by sixteen inputs at once, 8 · Σ x taken off for the + 8 the stored values carry,
  four groups gathered into one vector and their four scales widened and applied together (`matvec_rows_q8`; the
  scalar work per group, an f16 scale converted and two scales multiplied, had cost as much as the SIMD). It gives
  exactly an f64 sum of its rounded inputs (1.6e-7 relative, 1 to 9 rows). SmolLM2 and the guesser keep 16-bit
  inputs (`I8_INPUTS` is set by `init_hybrid`) and give what they gave bit for bit in either module. Quality, in
  PyTorch on 5,427 held-out assistant tokens (the page's weights, every product's input rounded as here): KL from
  16-bit inputs 0.0009, the same likeliest token 98.6%, perplexity 4.930 -> 4.934 (the 4-bit weights cost KL 0.068
  from the original; with 8-bit inputs 0.069); in the page on the eight prompts above, the likeliest token differs
  at 1.1% of positions, mean KL 9.8e-4. One thread on the CCD writes 23.1 -> 30.1 tokens/s, two 31.7 -> 37.9, four
  55.3 -> 60.7, eight the same (82, memory); Firefox 34.4 -> 43.6 on one helper, 86.8 -> 90.2 on seven, reading a
  prompt 166 -> 253 tokens/s. A second row in a step costs 1.16 times one row at 7 helpers (1.20 before), 1.28 at 3.
  `chat-selftest.mjs` runs the module a page would (`--plain` for the other) and checks a hybrid model with 8-bit
  inputs against PyTorch with the same rounding (`qwen35_reference.py inputs8` adds `logits8` and `greedy8` to the
  cases): an 8-bit rounding flips with the least difference before it (half-precision keys and values, another
  order of sums), and each flip is as large as the rounding, so its logits are judged by KL (at most 0.01; 3e-5 to
  2.7e-3 on the four cases, PyTorch's 8-bit from its 16-bit 2e-4 to 2.4e-3) besides the likeliest and greedy tokens.
- **The GPU: fewer dispatches, less read back, drafting** (2026-11-04). A token on the RTX 4090 moves 374 MB of
  weights, 0.4 ms at its bandwidth, yet took 5.0 ms: the GPU is bound by the driver's cost per dispatch and the
  sync that reads the logits back each token, not by its memory. Three changes in `chat-gpu.js`:
  - *Fused kernels*: 309 -> 135 dispatches a token. `matvec4` runs up to four matrices of one input in one dispatch
    (a DeltaNet layer's qkv, z, b, a; an attention layer's q, gate, k, v), the layer's RMSNorm folded in (`stage_x`
    norms the row into workgroup memory, with the same sums as `rms_norm`, and writes it out for a package's
    steps); `gate_up_norm` folds the FFN's norm in the same way; `delta_layer` is `delta_conv`, `delta_conv_keep` and
    `delta_rule` in one (a workgroup per head, its rows in order: each thread's channel of q, k and v convolved,
    the rule, then the head's channels of the saved inputs shifted); `norm_rope_store` is the query and key norms
    and `rope_store` in one (a workgroup per head of a row); `attn_join` multiplies by the output gate itself. The
    logits moved by 7.9e-6 at most (contraction differs), 1.8-2.2e-5 from PyTorch as before, going back exact, the
    self-test's packages the same. A bare token (a forward with every logit read back) 5.50 -> 4.42 ms (1.24x).
  - *Only the logits sampling can use come back* (`logit_max`, `logit_pick`): the largest logit, then by chunks of
    1,024 tokens those within 4 of it (sampling takes none under a twentieth of the likeliest, e^-3; DRY only
    lowers), each chunk's count and pairs into 64 slots; the page expands them into a logits array with -Infinity
    elsewhere, so `pick`, DRY and the mix see the same distribution (every candidate's logit identical to the full
    one over 240 positions, 8.9 candidates a position, 197 at most; a chunk past its slots has the page read every
    logit, 0 times in those). 46 KB read back instead of 367 KB, and no exponential over 91,683 tokens in
    JavaScript. Replies the same as before, greedy and sampled, on four prompts; a whole reply through `ChatSession`, this and the
    fused kernels together, 6.11 -> 5.18 ms a token (1.18x; 164 -> 193 tokens/s).
  - *Drafting* (the MTP head, below, on the GPU): the head's file goes into room reserved after the model in the
    file buffer (base.json's `mtpBytes`, so the worker can reserve it before the head arrives); a sequence keeps the
    head's keys and values in the pool (`mk`, grown as the reply goes), the updates a speculative step holds back
    (`pend`), and the last step's final hidden states in the work buffer (`A.hid`, one sequence's at a time:
    `hidOwner`). One submit a step: the head's rows (`headSteps`: fc over `norm_rows` of the next token's embedding
    and the hidden state each row goes on from, its layer through the same fused kernels with the head's rows after
    the step's in the rows buffer and the rotation's position in word 7, the final norm, the draft logits and
    `draft_pick`'s guess into work memory), then the two rows, the second's token read from that guess by `embed`
    (or the closing word), `delta_layer` holding the second row's update back in `pend` (its output from the memory
    as it would be), both rows' candidate logits, and one readback of the guess with them. `delta_commit` makes the
    held-back updates at the start of the next step (or before a state is saved); a rejection drops them. Greedy
    replies the same with and without, with Think, a second turn and a package; guesses kept 36-72% as on the CPU
    (`chat-selftest.mjs --gpu ... --mtp`). A second row costs about 0.45 of one (a step 3.9 -> 5.5 ms), so a guess pays only when kept
    about half the time: with the pause rule (below) greedy replies on four prompts 5.74 -> 5.14 ms a token (1.12x: a
    story with 37% of guesses kept 4.93 -> 4.95, a canvas page with 71% 4.70 -> 4.25, a Think reply 5.59 -> 4.50, the
    law package 7.75 -> 6.88), sampled at 0.7 5.57 -> 5.27 (1.06x).
- **Firefox's 100 ms wait for the GPU** (2026-11-08; the user: "webgpu on firefox seems slow"). Firefox answers a
  wait on the GPU (`mapAsync`, `onSubmittedWorkDone`) only when it next polls the device, on a 100 ms timer or after
  a submit (`WebGPUParent`'s `POLL_TIME_MS`; Mozilla's bug 1870699, assigned, waiting on wgpu changes), so every
  token waited 100 ms there for its logits: at most 10 tokens/s on the GPU. Timed with 137 tiny dispatches and a
  256-byte readback, so the GPU's own work is next to nothing (Firefox 159.0.1 and Dawn's Node package on the RTX
  4090, Linux): an empty submit's `onSubmittedWorkDone` 100 ms in Firefox against 0.016 ms in Dawn, a map 100 ms
  against 0.024, the token-like step 100 ms against 0.28; encoding and submitting cost next to nothing in both.
  `ChatGpu.create` now times an empty submit once the queue is idle (`pollsSlowly`: over 20 ms means the timer is
  there; 110 ms once in Firefox, at load), and where it is, `read` submits nothing every millisecond while a map
  waits, yielding on a channel of its own in between: the token-like step through `read` 100 -> 3 ms in Firefox (in
  a worker, as the page), while Dawn finds no timer and never submits. Without the millisecond between submits it
  jammed Firefox (200 readbacks hadn't finished after two minutes) and slowed Dawn's 0.3 -> 10 ms. While it waits
  in Firefox the worker keeps one core busy (a token's GPU time, about 5 ms). A whole reply in Firefox hasn't been
  timed yet (the GPU was busy with another job). `tests/unit/gpu-read.test.mjs` checks `read` and `pollsSlowly` on
  stand-in devices.
- **The GPU's kernels waiting on memory** (2026-11-08; the user: "do you see a way of speeding up tokens/s for people
  on gpu or cpu?"). The 2026-11-04 reading above (a token bound by the driver's cost per dispatch) was wrong: 137
  dispatches that do nothing take 0.76 ms a token with the encoding and the readback, and timed one by one (each in
  a pass of its own with timestamps, Dawn on the RTX 4090, 325 positions) the kernels took 4.0 ms of the 4.9. They
  waited on memory, one load at a time, with too few threads to cover it: `attn_part` 207-255 us a layer (each
  thread two 256-long dot products and then 512 values, a load each, in 8-32 workgroups), `logit_max` 230 us (one
  workgroup of 64 reading all 91,683 logits), `matvec4` 30 us and `delta_layer` 25 (a thread a column walking a
  head's 128 x 128 memory twice, a row at a time). On the Radeon in the Ryzen 7950X (2 compute units, RADV; Dawn
  finds it beside the RTX 4090, and no display is on it), 95 ms a token, almost all the matrix products, at 2.7-4
  GB/s: each workgroup of 64 loaded (and for `matvec4` and `gate_up_norm` normed) the whole input row for four
  outputs, four times the bytes of its own weights. In `chat-gpu.js`:
  - `attn_part`: a workgroup per key/value head (for its four query heads, so each key and value is read once, not
    four times) and 128 positions, 256 threads: two a position for the scores (half the head each, four values a
    load), one a pair of columns and every other position for the values (four positions a loop); `attn_join` with
    256. 207 -> 27 us a layer at 325 positions, 278 -> 101 at 12,025.
  - `logit_max`: a workgroup per 1,024 logits, `logit_pick` taking the largest of their maxima (the same
    candidates). 228 -> 8 us. `draft_pick` with 256 threads.
  - `delta_layer`: 256 threads, two a value column (each half the memory's rows, four at a time), and the memory
    read once a row: the output Mᵀq after the update is decay · Mᵀq + δ (q · k) before it, so one pass gives Mᵀk and
    Mᵀq, and the update's pass has nothing waiting on it. 25 -> 19 us.
  - `matvec`, `matvec4` and `gate_up_norm`: workgroups of 256 for 16 outputs (`OUTS`), the input staged once in
    workgroup memory as vectors of four (by `TILE`s for the unnormed products, whose input can be wider than it), the
    norm with `rms_norm`'s sums; two groups (4-bit) or four words (int8) a loop with every load out before the sums,
    in the order they were summed before. `matvec4` 30 -> 15 us, `gate_up_norm` 25 -> 14, the o, out and down
    products 11.5 -> 11.2 (15 before the inputs were vectors: 64 workgroups for 1,024 outputs left half the RTX
    4090 idle), the output layer 125 -> 113.
  - Encoding ahead: right after a step is submitted, the next one-token step of the sequence is encoded with its
    parameters written (`prepare`; the queue keeps them for after the step running), and the next `forward` submits
    it with its token's row if it is that step (`takeAhead`: same sequence, length, room, package, buffers); any
    other encoding drops it. Encoding a step took about 0.45 ms of the CPU's time, which the GPU had waited for.
    Not after a speculative step (the next is one of two shapes) nor where a held-back update is pending.

  Every logit within 2.6e-5 of the kernels before over a 1,500-token prompt and 300 tokens written (15 parts of
  attention; `ab.mjs`-style, both on the RTX 4090 and on the Radeon), within 4.0e-5 / 6.1e-5 / 4.7e-5 of PyTorch on
  the 0.8B's, 2B's and 4B's self-tests, greedy replies the same with and without drafting, a growing sequence and
  going back exact, the 11,631-token recall passing. The pipelines are made under WebGPU's least limits (16 KB of
  workgroup memory, 256 threads). Before -> after, the 0.8B:

  | | RTX 4090 | Radeon (Ryzen 7950X) |
  |---|---|---|
  | a token, 325 positions | 4.90 -> 1.98 ms | 95.2 -> 57-59 ms |
  | a token, 4,025 / 12,025 positions | 4.98 -> 2.19 / 5.53 -> 2.64 ms | |
  | a reply through `ChatSession`, greedy / sampled at 0.7 | 197 -> 452 / 191 -> 418 tokens/s | |
  | reading a prompt (the self-test's cases) | 521-694 -> 1,283-1,586 tokens/s | |

  The 2B's prompts 642-768 tokens/s, the 4B's 277-325. Drafting stopped paying on the GPU: a drafting step 3.1-3.3
  ms against a plain one's 1.9 on the RTX 4090 (its encoding isn't ahead, and its second row's DeltaNet waits for
  the first), and on the Radeon 116 against 57 (every row reads the weights again, so where memory or arithmetic is
  the limit two rows cost two steps; replies 71 ms a token with drafting, 57 without). So the pause rule now goes by
  the device's own step times (below): drafting on the RTX 4090 within 3% of none either way (code 3% ahead, prose
  2-3% behind), on the Radeon 5% behind on the first reply and then off. Left: a speculative step encoded ahead (both
  of its next shapes) and products that read the weights once for every row of a step (drafting, and reading a
  prompt: on the Radeon a row costs as much as a whole token, so a step of 64 rows takes about 4 s, and a command
  buffer that long is near what a driver allows: the amdgpu driver reset the GPU on one of 10 s); 4-bit products
  with 8-bit inputs (`dot4U8Packed` where WGSL has `packed_4x8_integer_dot_product`), for GPUs where the arithmetic
  is the limit, as on the Radeon.
- **The GPU's 4-bit products with 8-bit inputs, rows together, drafting encoded ahead** (2026-11-08, the same evening;
  the user: "how can we make it go faster", then "yes do 1, 2, 3, 4"). On the Radeon 80% of a 4-bit product was
  arithmetic: of `matvec4`'s 968 us, loading the weights and scales took 192 and staging its input 127 (each timed
  alone), the rest unpacking each weight into a float and multiplying it. In `chat-gpu.js`:
  - *Inputs at 8 bits* (`q8Kernels`: `qmatvec`, `qmatvec4`, `qgate_up_norm`, where `navigator.gpu.wgslLanguageFeatures`
    has `packed_4x8_integer_dot_product`: Dawn on the RTX 4090 and the Radeon, Firefox 157, Chrome): a 4-bit
    product's inputs rounded as the CPU's `quantize8` rounds them (groups of 32 scaled so the largest is 127, half
    away from zero), and a group of 32 weights times its inputs exact in i32, `dot4I8Packed` taking four of a word's
    nibbles as stored (`w & 0x0F0F0F0F`, `(w >> 4) & ...`) against four inputs at once, 8 · Σ q off for their + 8, then
    times both scales. The inputs are normed and rounded in the workgroup, eight threads a group of 32 (one thread a
    group made `qmatvec4` slower than the float kernel on the RTX 4090); an 8-bit matrix in a `qmatvec4` (a DeltaNet
    layer's b and a) takes its inputs as floats, normed as they are read, and the output layer stays on `matvec`, as
    the CPU's do. Quality on 1,722 tokens of held-out teacher answers, read a token at a time against the float
    kernels: KL 0.0011, the same likeliest token 98.5%, perplexity 5.142 -> 5.144 (the CPU's 8-bit inputs: 0.0009,
    98.6%, 4.930 -> 4.934).
  - *Rows together*: a workgroup takes up to 8 rows of a step (4 where a tile of the input is 64 groups: `q8Rows`),
    each weight read and unpacked once for all of them, each row's sums apart and in the same order, so a row's
    numbers are the same alone, in a prompt or in a speculative step (greedy replies the same with drafting, going
    back exact). Reading a prompt in 64-row steps 1,107 -> 2,393 tokens/s on the RTX 4090; on the Radeon in 8-row
    steps 18 -> 90 (a 64-row step had taken about 4 s there, near the driver's 10 s).
  - *Which*: `ChatGpu.tune`, once the file is on the GPU, times six one-token steps each way in turn (the first two
    a warm-up) and keeps the 8-bit inputs unless they write half as slow again (a GPU emulating the dot product;
    another program on the GPU moved a closer call by a third); a conversation keeps the one chosen. The RTX 4090's
    steps are about level (1.81 against 1.79 ms a step's pass), the Radeon's 24 against 56 ms. If the after-load
    check (`selfCheck`) fails with 8-bit inputs, the worker tries the float kernels before the CPU.
  - *Drafting*: a speculative step's next is encoded while it runs, both ways it can go (its guess kept: two rows on,
    held back, the head going on from two rows; dropped: one), each in a region of the parameter buffer of its own
    (`PARAM_REGIONS`; `prepareDrafts`, `takeAhead` comparing what each depends on: `aheadKey`), from a view of the
    sequence as it will be (`Object.create(s)`; not where the head's keys need more room). The head's embedding and
    two input norms are one dispatch (`head_in`, the norms' weights copied into the work buffer beside the
    embedding's window), its last norm folded into its draft product (`mv4`), the logits read from the final hidden
    states kept for the head instead of normed twice, and a speculative step's two rows' `logit_max` and
    `logit_pick` one dispatch each. A speculative step 3.1-3.3 -> 2.3-2.5 ms on the RTX 4090 (a plain one 1.8).
  - `delta_layer` reads eight rows of the memory a loop: 19.4 -> 17.8 us.

  The 0.8B, before this (this morning's kernels) -> after; the RTX 4090 shared with a desktop Firefox:

  | | RTX 4090 | Radeon (Ryzen 7950X) |
  |---|---|---|
  | a reply, greedy: drafting off / on | 466 / 534 tokens/s (452 / 442 before) | 41 / 44 (17 / 14) |
  | a reply sampled at 0.7: drafting off / on | 432 / 500 (418 / 411) | |
  | reading a prompt | 2,393 tokens/s (1,107) | 90 (18) |
  | an 11,631-token conversation read, then writing | 3.8 s, then 239/s (7.3 s, 252/s) | |
  | the real page in Firefox 157 | 391 tokens/s (362) | |

  The 2B's and 4B's self-test files got their 8-bit references (`qwen35_reference.py inputs8`, as the 0.8B's), and with
  8-bit inputs (the CPU's or the GPU's) the self-test lets a likeliest or greedy token differ where the reference's
  is within the case's logit error of it (a near tie, which one rounding flip decides): the 2B's "What" for "How"
  0.025 apart, the 4B's "B" for "Be" 0.052, and the CPU's 0.8B case 3 ("It" for "That", 0.047), which had failed
  with 8-bit inputs since 11-06. `--inputs8 on|off` forces a path in `chat-selftest.mjs` and `long-selftest.mjs`, and
  `ADAPTER=RADV` picks the Radeon. Every GPU path passes the self-tests of all three models with drafting, the
  long-conversation test, the unit and page tests. Left: `attn_join` and others into the next product (about 2%
  on the RTX 4090: a step's work can't be split across workgroups without a sync WGSL doesn't give), and a
  DeltaNet layer over more workgroups (its output norm would move into the next product's staging).
- **Drafting the token after next** (2026-11-04, the CPU with three helpers or more; the GPU since the same evening,
  above): Qwen3.5's checkpoint has a
  multi-token prediction head (`mtp.*`: fc over the normed embedding of the next token and the normed final hidden
  state, embedding first, after the model's final norm; one gated attention layer with its FFN; a final norm; the
  tied output layer), which guesses the token after next. Each step of a reply runs the token decided and the head's
  guess at the one after it (`forward_spec`), and keeps the guess when sampling gives it, so a step of the model's
  weights writes two tokens where the head was right. In PyTorch (`mtp_accept.py`-style checks, greedy, the head's
  guess against the model's own next token): the original model 73.6% with the head attending to the whole
  conversation, 70.5% to the reply only (65.9% sampled at 0.7); the page's 4-bit edited model 63.5% to the reply only;
  the head's layer rounded to 4 bits 56.6%, at 8 bits 64.0%; a draft vocabulary of the 16,384 tokens most frequent in
  the teacher's answers (97.8% of their tokens) at 4 bits 59.4%. So `scripts/mtp_export.py` writes the head at 8 bits
  with that draft output layer at 4 (30 MB, `models/qwen3.5-0.8b-mtp-<hash>.bin`, base.json's `mtp`; the full
  output layer would read 94 MB a guess). In guesser-wasm (`Mtp`, `init_mtp`, `mtp_begin`, `mtp_draft`): the head's
  keys and values are the sequence's own (`Seq::mk`), for the reply's rows only (`mtp_begin` at a reply's start, so
  nothing about saved states or going back concerns it); a forward keeps its rows' final hidden states
  (`Seq::hid`) for the head's next rows, each a position and the token after it. A speculative forward's last row
  (the guess) keeps its DeltaNet updates back (`Seq::pending`: each head's key, δ and decay, and the row's convolution
  input; its output computed from the memory as it would be, `delta_peek`) until `seq_commit` makes them, as an
  ordinary forward would have, bit for bit (`delta_apply`), or `seq_discard` drops them; its keys and values are
  written where its position is, which the next row run there writes over. The attention layer is shared with the
  model's (`gated_attention`: each row's rotation position, slot and keys and values). In `ChatSession.reply`, one
  `decide` step serves both ways (the closing words written for it, DRY, the stop rules, sampling, the reply's text or
  thinking), and `pick` takes the draft with exactly the chance its distribution gives it, otherwise a token from the
  rest renormalised, so every token comes as often as without drafting (`tests/unit/pick.test.mjs`), and greedy replies
  are the same token for token (with Think, its budget's closing words, a second turn and packages:
  `chat-selftest.mjs --mtp <file>`). The head runs every step, its guess replaced by the closing words when they come
  next (a guess that can't be wrong). One part only (a mix of packages runs as before), and not on the GPU, where a
  second row costs 1.28 times one (1 row 5.0 ms, 2 rows 6.3-6.7 ms on the RTX 4090). Guesses kept and writing, 7
  helpers on the CCD (a reply through `ChatSession`, DRY on): greedy 44-74%, 12.26 -> 10.29 ms a token (1.19x; then
  9.67 with `likelihoods`); sampled at 0.7 45-62%, 1.15x; the law package at 0.7 about half, 1.10x; the HTML package
  at 0.1 (code) 80-83%, 1.28x. With three helpers 1.11-1.14x, with one 1.03x, so the page drafts only with three or
  more (`MTP_HELPERS`; the worker fetches the file, keeping it in the Cache API, only then, after the model is ready).
  One part's reply samples from `likelihoods` (e^(l - largest) for the logits within 30 of the largest, unnormalised:
  `pick` and DRY only compare them) instead of a softmax over all 91,683 tokens, 12.26 -> 11.64 ms a token without
  drafting. The worker's `done` message says how many guesses a reply ran and kept (`drafts`). A guess pays only
  when it is kept often enough to cover the second row's cost, so (since the GPU's drafting) a reply judges its
  guesses twelve at a time (`DRAFT_WINDOW`): kept less often than that (`draftNeed`: a drafting step's time over a
  plain one's, less one, plus a tenth, each the median of the device's last 16, `stepCost`, kept on the model across
  replies; until both are known 0.5 on the GPU and 0.25 on the CPU, as the rule was fixed at until 2026-11-08), it
  writes the next eight tokens without (`DRAFT_PAUSE`), doubled for each window in a row that didn't pay, up to 256
  (`DRAFT_PAUSE_MOST`, at once where no guess could: the Radeon's drafting step costs two plain ones), then starts
  the head afresh from where it is and tries again. Plain steps are timed only while it goes without, so where one's
  time isn't known, or not since 256 drafting steps, the pause measures it (`tests/unit/draft-rule.test.mjs`).
- **A parallel drafter, measured and not built** (2026-11-10, `scripts/verify_cost.mjs`; DSpine, arXiv 2609.36173: a
  five-layer drafter guesses 16 tokens in one pass and the model checks them in one, 4.8 accepted a round on
  Qwen3-8B on server GPUs). It pays only where checking many positions costs little more than writing one. One step
  over R new positions after 1,000, on the RTX 4090 through Dawn (the last row's logits only; a check needs every
  row's, which costs more): the 4B 6.5 ms for one, 1.58x that for 4, 2.24x for 8, 3.69x for 16; the 2B 3.3 ms, 1.55x,
  2.08x, 3.43x; the 0.8B 2.2 ms, 1.68x, 2.33x, 3.29x. At 16 a round with 4.5 accepted, the check alone costs what
  writing the tokens one by one does, before the drafter's own pass; a short block (4 positions, about 3 accepted at
  best) would give perhaps 1.3-1.6x on this GPU, part of which the MTP head's drafting already has, and less on a
  slower GPU, where a step is all arithmetic. Not built.
- **Keys and values at half precision** (2026-11-04, the CPU): a hybrid model's sequence keeps them as IEEE halves
  (`Seq::kh`, `vh`; `to_half` rounds to nearest, ties to even, and saturates at ±65,504; `unhalf8` widens eight
  exactly, subnormals too, in four SIMD operations per four: the same as `Math.f16round` on 4,000,032 values with
  ties, subnormals and the edges), 12 KB a position instead of 24, so the CPU holds all of the menu's 64K (79,872
  positions fit; 39,936 before). Attention reads a KV head's block once for every head of its group
  (`attend_group`), widening each key and value once. Against f32 keys and values on eight prompts (two of 2,800
  tokens) with the f32 build's greedy replies fed to both, the likeliest next token differs at 1 of 1,096 positions
  (a near tie), mean KL 7.7e-8, the largest logit difference 8.6e-3; within 2.7-3.0e-3 of PyTorch on the self-test
  (1.0-1.6e-3 with f32), the reply the same, going back exact, any number of threads the same to the bit. Writing
  at 7 helpers on the CCD 82.8 -> 86.5 tokens/s on a short prompt and 62.0 -> 70.6 after 4,293 positions. The GPU
  keeps f32 (its attention already takes the same time at any length); halves there would halve its pool, which
  needs a store pass of its own (a pair of halves a word).
- **The reply's stats line** (2026-11-04): "174 tokens (+512 thinking) in 9.6 s · writing 71.4/s · context 12%
  full". Until then it said "174 tokens in 9.6 s (18.1/s)": the answer's tokens over the reply's whole time, which
  holds the thinking (whose tokens it didn't count) and reading the conversation first, so with Think on it
  understated the speed several times over (the user asked what the 18.1 meant). The worker's `done` now says the
  thinking's tokens (`thought`) and the time from the first token written, thought or answer, to the last
  (`writeMs`), and the line gives every token written over that time. A worker that doesn't say (the tests' stand-in)
  gets the old line.
- **Slow replies** (chat-app.js `speed`): the writing speed of each reply (first word to last, so reading a long
  conversation first doesn't count) is kept for the last three; when their median is under 8 tokens a second (about
  reading speed, and only just ahead of the voice), the reply's stats line and the talk screen suggest the other
  device: the GPU where WebGPU is and the CPU is in use, or the CPU if the GPU is the slow one, with a button that
  switches. Once a device; "No thanks" is remembered.
- **Start-up**: the worker gets its `init` first thing. It used to be the page script's last line, after reopening the
  saved chat, which threw (reopening takes the starter questions' box, and its More button, off the page before the
  button's handler was set); every question then failed with "can't access property path, P is null" (`base`), since
  the worker never learned where the model is. A saved chat that can't be shown is set aside instead.
- **Context** (the page's menu, remembered in the browser; 2026-11-02): 1K to 64K tokens, 16K by default (8K on
  phones since 2026-11-03, whose tabs have far less memory to spare: thinking takes up to 3,072 tokens of a reply and
  gets only what the answer leaves, which 4K made about 1,000 once a conversation had 2,000 tokens; 4K before, and
  until 2026-11-02 2K, 1K on phones, and at most 4K). Qwen3.5 keeps
  keys and values in only 6 of its 24 layers (24 KB a position, against SmolLM2-360M's 80 KB), and a conversation's
  memory grows with it: a sequence starts with room for 2,048 positions and doubles as it fills (`ChatModel.grow`;
  guesser-wasm's `seq_grow` and `ChatGpu.growSeq` keep its keys and values, its DeltaNet state and the states it
  saved), so a long context costs nothing until a conversation is long. What a device holds (`limit`; larger sizes
  are greyed out): on the CPU what fits beside the model in the module's 2 GB, with room for a sequence growing
  (39,936 positions for Qwen3.5 until 2026-11-04; since its keys and values are kept at half precision there, 79,872,
  so all of the menu's 64K); on the GPU 80% of the largest buffer it allows, the
  key/value pool's limit (65,536 on a desktop GPU that binds 2 GB; past it the pool throws rather than letting
  WebGPU make an unusable buffer without a word). SmolLM2's one-pass attention keeps a score per position in
  workgroup memory, so its GPU context still stops where that runs out (4,032 positions in WebGPU's least 16 KB; the
  RTX 4090 allows 48 KB); a hybrid model's attention runs in parts of 128 positions and has no such cap (its copy of
  the one-pass kernel is made tiny), but its working memory for those parts is sized by the most it holds (258 MB
  for 64K). The rotary tables are built for the most the model reads: the file's `max_position_embeddings`, or
  base.json's `context` where that says more (`ChatModel.load`'s `maxContext`): Qwen3.5's file was exported for
  4,096 positions (`chat-export --context`) and a new file would mean downloading it again, so base.json says
  262,144. Changing the size makes the sequences again (the next reply reads the conversation again; packages stay
  loaded). A reply can be up to 2,000 tokens (1,000 until 2026-11-05; 4,000 with a web package or for a model
  answering alone, as the 2B and 4B do), and the conversation keeps room for one (or for half the context, if
  less); thinking first shares what is left with the answer (`ChatSession.reply`). `node front-end/chat/long-selftest.mjs
  [model] [positions] [--gpu <node_modules>]` checks that a growing sequence gives exactly the logits of one with room
  from the start, that going back to a state saved before it grew does too, and that a code said at the start of a
  long conversation is recalled at its end: every step identical on the CPU and the GPU (2,048 -> 4,096 -> 8,192);
  the code recalled from the start of a 58,464-token conversation on the GPU (RTX 4090, shared with another job:
  read in 462 s, then 22 tokens/s) and of a 13,185-token one on one CPU thread in Node (read in 1,194 s, then 4.1
  tokens/s; the page's threads are several times faster, and a conversation is read a turn at a time, all at once
  only when the context or the device changes).
  A 3,841-token prompt (Node, RTX 4090): 17.6 s on the GPU, 137 s on one CPU thread, the same greedy reply.
- **Auto compact** (`front-end/chat/compact.js`): past the context, the oldest exchanges aren't dropped but summarised
  by the base model (greedy, up to 200 tokens, in the third person, a few seconds on the GPU and about 20 on one CPU
  thread), and what the user wrote in them is kept as quotes (up to 800 characters, earliest first), since the
  360M's summaries keep the gist and drop names and numbers. The memo goes into each later question as notes in front
  of it; a later compaction summarises the old summary with the next exchanges. The page shows "Earlier messages
  summarised" above the question, with the summary on a click, keeps the memo (`memo`, sent with every `ask`) and
  forgets it on New chat. So the next question needn't wait for it, the worker compacts as soon as a reply (and its
  follow-ups) are done if a next question of 160 tokens wouldn't fit, while the user reads and types, in a session
  of its own so the conversation's keys and values stay; the next question uses that memo if it covers the same
  turns, waits for it if it is still being written, and summarises more after it if the question is longer. On the
  CPU at a 1K context (Node, 40 s between questions), the question that needed compacting got its first token after
  3.5 s instead of 30 s. Where the memo goes mattered on the 360M (a 1K context, a conversation about repainting
  cabinets that opened with "My name is Priya and I have a golden retriever called Biscuit who is 3"): after the
  system prompt it refused ("I don't have access to personal information"), as an exchange of its own it only said
  "I'll keep that in mind", at the start of the first turn kept it said the quotes back as its own; as notes in
  the question it answers "The name and age of your dog is Biscuit." and ordinary questions as before, but a
  detail its summary left out (the colours it had suggested) is gone.
- **Checked against Rust** (`front-end/chat/chat-selftest.mjs`, cases from `chat-export`): the tokenizer, the prompt's tokens,
  the last logits on three conversations within 1e-4 with and without the law package, and greedy text identical.
- **Speed** (Node, one thread, Ryzen CPU): the prompt at 74 tokens/s, writing at 37 tokens/s (27 ms a token).
  The matrix products round each row's input to i16 in groups of 32 (a scale per group) and multiply eight
  weights at a time in integers (`i32x4_dot_i16x8`, `matvec_rows_q` in `guesser-wasm/lib.rs`) instead of widening
  every weight to f32: from 46 and 21.6 tokens/s (46 ms a token), the same greedy replies, the largest logit
  difference from Rust 3.5e-3 (was 5.5e-5; the self-test allows 1e-2). The guesser's self-test stays within its
  1e-3 (8.3e-4) with every suggestion identical, typing 15 → 11 ms a keystroke. Between tokens the reply yields
  with a message on a channel of its own, not `setTimeout(0)`, which browsers hold back 4 ms after five in a row
  (measured 3.96 ms in Chromium's worker, about 40% of a token on the GPU). Before both, headless Firefox wrote
  10–18 tokens/s.
- **GPU** (the page's **GPU** switch, shown where the browser has WebGPU, on by default and remembered): `front-end/chat/chat-gpu.js` (`ChatGpu`) runs the same file with the guesser's WebGPU kernels
  (`guesser-gpu.js`), plus two kernels for a package's `scale · B (A x)` on every projection, with the factors in
  f32 in the key/value pool. A step runs up to 64 tokens of one sequence, so its working memory is sized for that,
  not for the context. `ChatModel.useGpu()` switches to it, and where it fails the page says why and stays on the
  CPU. With the GPU on, the model downloads into an ordinary buffer (`ChatModel.load`'s `plain`), goes up to the GPU and
  is let go; the CPU model is made only if the GPU fails or is switched off (`useCpu()`, from the browser's cache).
  Before, it went into the WebAssembly memory first, which never shrinks, so the page held the 225 MB model twice; on
  a phone, whose GPU shares its memory, that with voice mode (about 600 MB) crashed the tab (Chromium at phone size:
  1.07 GB for a talk session on the CPU). The switch also moves a loaded model either way (`dropGpu()` goes back; the worker's `device` message): the
  conversation's keys and values and the loaded packages belong to the old device and are freed
  (`ChatSession.close()`), so the next reply reads the conversation again and packages reload from the browser's
  cache. In Node, a law reply came out the same on the CPU, the GPU, the CPU again and the GPU again (2.0 s against
  0.27 s). Before this, the page loaded a model already in the cache as soon as it opened and disabled the switch
  for good. `node front-end/chat/chat-selftest.mjs --gpu <node_modules>` runs the self-test on it with Dawn's Node package.
  On the RTX 4090 (with a game using it at about 40%, so not idle), Dawn's Node package: the prompt at 860–960
  tokens/s against 43 on one CPU thread, a 15-token reply in 175 ms (first token after 41 ms), and a second turn of
  20 tokens in 195 ms against 1,419 ms. The largest logit difference from Rust is 3.4e-5, and every greedy reply is
  identical. A browser's timing hasn't been measured.
- **Qwen3.5-0.8B** (2026-11-01; live since then, release `site-20261101-0716`, the front end first, as the pages before
  it couldn't run it): the page runs Qwen/Qwen3.5-0.8B's text model in place of SmolLM2. Of its 24 layers, 18 are Gated DeltaNet (linear attention: a causal convolution of width 4 over
  each head's query, key and value, then a memory per head [128, 128] that decays and moves toward each value,
  read by the query, normed and gated by SiLU(z)) and 6 gated attention (8 query heads and 2 KV heads of 256, a
  norm on each head's queries and keys, rotation of their first 64 dimensions only, the output times
  sigmoid(gate)); zero-centred norms (1 + w), a 248,070-token vocabulary, tied embeddings.
  - *Export*: `chat-export --model Qwen/Qwen3.5-0.8B --out runs/site-q35 --rounded runs/build/qwen35-gptq.safetensors
    --input-stats runs/build/qwen35-stats.safetensors --keep-tokens runs/build/qwen35-vocab.json` (`chat_web.rs`'s
    `export_hybrid`) writes the text model only (no vision tower or multi-token head) as the page
    reads it: norms as 1 + w, each attention q_proj split into queries (`q_proj`) and gate (`gate_proj`),
    −exp(A_log), and the tokenizer's tables at 32 bits with its split pattern and NFC (`meta.tokenizer`). 379 MB
    (225.6 MB for the 360M): the layers at 4 bits are 280 MB and the int8 embedding, cut to 91,683 tokens, 94 MB.
  - *A vocabulary for English* (`--keep-tokens`): Qwen's 248,070 tokens cover every language, and with all of them
    the embedding was 254 MB of a 544 MB file. 74.3M tokens of the project's English text (teacher and domain
    conversations, data/*.txt, the Wikipedia articles) use 85,199 of them; `qwen35_reference.py vocab` keeps those,
    every token without letters (emoji, symbols, digits; 4,721), every single character and special token, and the
    two parts of every kept token's merge, 91,683 in all. The export renumbers them in order, keeps only the merges
    that make kept tokens (`trim_tokenizer`; a text that used only kept tokens is tokenized exactly as before, any
    other is split into smaller kept pieces) and the embedding rows of kept tokens, and stores each token's
    original id (`tok.original_ids`, for the tools). The page needs no change. Nothing measurable is lost: on the
    held-out teacher answers KL 0.0599 → 0.0598 and 0.0707 → 0.0706, the original putting 0.03–0.04% of its
    chance on the tokens left out; of English the count never read, typed questions use none of them and public
    guides 0.07% (their Spanish, Polish, Russian and Chinese bits, and code words). Other scripts are now read as
    small pieces, so it is an English model, as the 360M is. Smaller and faster: 544 → 379 MB, the output layer
    11.2 → 4.1 ms a token, writing 20.1 → 23.5 tokens/s on one thread. The embedding at 4 bits as well
    (`--embed-bits 4`) would save 42 MB more, but the 4-bit output layer is slower on the CPU (17.6 ms against
    10.5 ms a token with every token) and loses more (KL +0.026 rounded alone).
  - *Rounding* (the same file format either way): the layer matrices are rounded by GPTQ (`scripts/qwen35_reference.py
    gptq`, a few minutes on the CPU: column by column, each column's rounding error spread over the columns not
    yet rounded through the inverse of its inputs' second moments, on 80 teacher conversations from the training
    halves; each group's scale the one of largest / 7 · α, α from 1 to 0.5, that leaves the least error), and
    `--rounded` stores them as given (`web::pack4`). Without it, each group's scale is chosen by its error weighted
    by the inputs' mean square per column (`qwen35_reference.py stats`, `--input-stats`; `web::quantize4_search`).
    On 30 held-out teacher conversations of the domains calibrated on (`qwen35_reference.py eval`), against the
    original weights: weighted scales KL 0.133, the same likeliest token 81.6%, perplexity of the answers 4.72 →
    5.02; GPTQ KL 0.060, 87.8%, 4.72 → 4.92 (+4%; the 360M's, rounded by the largest weight, on law answers 4.17 →
    4.85, +16%). On writing, tech and smalltalk, which neither read: weighted 0.130 and 81.9%, GPTQ 0.071 and
    86.4%. An earlier study on 24 conversations: KL 0.158 with the largest weight / 7, 0.140 by error, 0.122 by
    weighted error; rounded alone, the FFNs lose most (0.069), the DeltaNet's output projection next (0.033),
    attention's queries least (0.003). SmolLM2 is still rounded by the largest weight, as its packages were trained
    against.
  - *The page's model*: guesser-wasm's `Hybrid` (`init_hybrid`) on the CPU, `ChatGpu.hybridLayers` with WebGPU
    (kernels `delta_conv`, `delta_conv_keep`, `delta_rule` — a workgroup per head, a thread per value dimension,
    the step's rows in order — `attn_part` and `attn_join` below, and `sigmoid_mul`; `rope_store` rotates only the first `rotated` dimensions and
    stores the rest of a key as it is, and `attention` sums heads wider than 64, both unchanged for SmolLM2 and
    the guesser, which give bit for bit what they gave before). A sequence keeps its attention
    layers' keys and values and its DeltaNet state as of its last position (20 MB: every layer's memory and last
    three convolution inputs), so going back (a reply's text read back differently, follow-up questions, voice
    mode's reading ahead, a retry) can't just move the position: `ChatModel.checkpoint` saves the state where new
    prompt text starts (three kept; when full, the one closest before another goes), and `rewind` loads the latest
    at or before where the conversation still matches and reads the rest again. Voice mode's `prefill` also saves
    it where the question's words end. Every turn of a session gives exactly the replies a fresh session gives.
    Packages made for it update its own matrices (below); where base.json says `packages: false` (the live site,
    whose packages are SmolLM2's) the worker turns routing off and it answers alone. The prompt has no system turn
    unless base.json gives one (`system`, below), and each reply starts after an empty thinking block (non-thinking
    mode, as `pack::Template` writes Qwen's) unless it thinks first (below).
  - *Checked against PyTorch* (before Rust ran DeltaNet layers; see *In Rust* below): `chat-export` writes the cases' prompts and ids,
    `scripts/qwen35_reference.py` (the voice venv's transformers 5) adds the logits and greedy tokens of
    `Qwen3_5ForCausalLM` on exactly the page's matrices, and `chat-selftest.mjs front-end/chat/chat-selftest-qwen3.5-0.8b.json
    runs/site-q35` compares: the tokenizer on 12 pieces (contractions in capitals, combining accents, other
    scripts' digits), the prompts, logits within 1.8e-3, greedy text identical, and going back to a saved state
    giving the same logits as a fresh sequence. SmolLM2 gives bit for bit what it gave before (tokens, prompts,
    logits, two-turn replies), and the guesser's self-test is unchanged.
  - *Speed*: in Node on one thread, the prompt at 45 tokens/s and writing at 23.5 tokens/s (42.5 ms a token, 4.1 of
    it the output layer; the 360M 39 tokens/s). In headless Chromium, cross-origin isolated with 3 helper threads,
    a law question and two follow-ups written at 32–34 tokens/s, the first token after 0.29–0.43 s; a voice
    question read ahead while said, its first token 0.6 s after it was asked. On the GPU (RTX 4090): with Dawn's
    Node package the logits within 2.3e-5 of PyTorch, prompts at 500–790 tokens/s, going back exact. The heads'
    attention (256 wide, one workgroup per head and row) slowed as a conversation grew: in headless Chromium the
    same three questions were written at 128, 90 and 72 tokens/s (337, 661 and 897 positions). `attn_part` splits
    it into workgroups of 128 positions each (their scores' largest, the sum of e^(score − largest) and the
    weighted values), and `attn_join` puts them together, so a token takes 5–6 ms on the GPU whether the
    conversation is 64 or 3,584 positions long (Dawn in Node), and Chromium writes the three at 138–141 tokens/s
    (the first token after 36–51 ms). The CPU's attention does the same by blocks of 128 positions since 2026-11-04
    (*Sharing more than the products*, above), which made it 2.5 times as fast after 4,293 positions.
  - *The pages* follow `models/base.json`: chat-export writes `packages: false` for Qwen3.5, and then the chat's
    heading line gives its size from the model's name ("0.8B parameters"), its lede leaves the packages out, its
    Packages row, Packages and On device switches and router line are hidden, the page asks for no packages (and
    keeps none on the device), the line under the box says nothing typed leaves the device, and the About page names
    the model and its download and says the packages are made for SmolLM2-360M. The tests' base.json names SmolLM2,
    so their pages and screenshots stay as they were. The page keeps what it learnt (`chat-model` in localStorage:
    the heading line, `alone`, and whether the model can think) and draws the next visit's first frame with it
    (`data-alone` and `data-thinks` on `<html>`, set in the head), as rewriting the lede once base.json came moved
    the whole page up a line 40-250 ms after it opened (a layout shift of 0.12-0.14 on the desktop; now 0 on a visit
    after the first).
  - *Released*: `runs/site/models` holds it, and base.json names it; checked live in headless Chromium, on the CPU
    and with WebGPU: "Qwen3.5-0.8B, 379 MB to download once", "0.8B parameters", each answer "Packages off: the base
    model alone". `runs/site-q35` (`serve --site runs/site-q35`) is the same site for trying exports locally.
  - *SmolLM2's path went* (2026-11-04, the user: "you can remove smollm stuff"): the chat runs Qwen3.5's hybrid model
    only. `chat-model.js` refuses a model file without `layer_types` and no longer describes a Llama model to
    guesser-wasm (whose `init` and Llama forward stay, for the guesser); `chat-gpu.js` has its own copy of the
    shared WGSL (so its kernels can change for Qwen3.5 alone) without SmolLM2's one-pass attention, and refuses a
    model that isn't hybrid; the About page no longer has the line for packages made for SmolLM2; the self-test's
    default cases are Qwen3.5's; and SmolLM2's file left `runs/site` (to `runs/build/`; the bundle 1.2 GB -> 1.0 GB,
    released in site-20261104-0629), so going back to it would mean its file, base.json and packages again. The
    back end's tools still run Llama models (`pack-train --model HuggingFaceTB/SmolLM2-360M-Instruct` and the rest).
  - *In Rust* (2026-11-01, night): `model.rs` runs it too (`HybridConfig`; the Gated DeltaNet in `hybrid.rs`), from
    the page's own weights: `chat-export --rust-model runs/models/qwen35-page` writes every weight as the page computes
    with it (f32, 2.4 GB, with the cut tokenizer and the norms as stored), so `pack-train`, `pack-answer`, `pack-dpo`,
    `judge` and the rest run exactly the page's model (`BASE_BITS` and `--base-bits 4` change nothing there: it is
    4-bit already; Hugging Face's Qwen3.5 folder is refused with a message saying so). Training and prompts run the
    DeltaNet in chunks of 64 positions, as `transformers`' `torch_chunk_gated_delta_rule` does (within a chunk the WY
    form, W = (I + strictly-lower(β kkᵀ ⊙ decays))⁻¹, inverted block by block, which keeps the gradient and sums no
    series whose terms could grow and cancel when keys repeat; the memory carried from chunk to chunk), and new
    tokens one at a time; all in f32 but the convolution (the model's dtype: in bf16 its four shifted products had
    been most of a training step's memory). A left-padded batch's padding adds nothing to the convolution or the
    memory. Against PyTorch (`cargo test --release qwen35_matches_pytorch -- --ignored`): logits within 3.6e-5 on the
    four cases, greedy text the same token by token from a cache, and a left-padded batch the same as each row alone.
    `chat-export` now writes the self-test's logits from Rust, with each package in `--packs` too.
  - *Packages for it* (results in `docs/packages.md`): the page applies them on the CPU (guesser-wasm's `Lora` keeps
    eight places a layer: an attention layer's q, k, v, o, gate, up, down and output gate; a DeltaNet layer's qkv, z
    and out in the first three, and gate, up and down as any layer's) and on the GPU (`hybridLayers` adds `lora_a` and
    `lora_b` after each matrix, gate and up then apart rather than in `gate_up`). `ChatModel.packMatrices` says which
    goes where, and a package for another base (missing a layer's matrices) is refused. The page with a Qwen package
    is within 1.8e-3 of Rust (the package moves logits by 5–9). Whether the router is asked is base.json's to say
    (`packages: false` where the published packages aren't the model's); `takesPackages` is gone. The About page names
    the model from base.json whenever it isn't SmolLM2-360M.
  - *Thinking* (Think, in the settings, for a model with thinking blocks, which the worker's `ready` says; on by
    default since 2026-11-02 (the user's call; off before), remembered, never in voice mode; since 2026-11-06 a
    three-way choice, Auto, On, Off, Auto the default on phones: *Think on Auto*, below; sent with every question,
    the first too, and a model that can't think ignores it): the reply starts with an open `<think>`, as Qwen's template does with
    thinking on, and its thoughts come as `thinking` messages, folded above the reply ("Thought for 12.3 s"); earlier
    turns keep only the answer. It thinks at most 3,072 tokens (`THINK_TOKENS`; 1,024 until 2026-11-03, when the base
    was edited so its thinking ends, below, and phones went to an 8K context to hold it): then Qwen's words for a thinking
    budget ("Considering the limited time by the user, I have to give the solution based on the thinking directly
    now."), `</think>` and a blank line are written for it (`pack-answer --think` does the same,
    `distill_chat::ThinkBudget`). Qwen3.5-0.8B thought past 1,024 tokens on all 39 questions of the comparison below;
    cut there without those words, 8 of its 39 answers went on thinking aloud ("Wait, I need to re-read…"), and with
    them none did (median answer 399 → 314 words). On one CPU thread a thinking reply took 114 s (median) against 105
    s for a plain one, which is a long answer; the thinking itself is about 20 s at the page's 50 tokens/s on the
    desktop CPU and 7 s on its GPU. A reply that thinks always answers (2026-11-02): one that would end inside its
    thinking gets `</think>` and the blank line instead, and after them the stop tokens get no probability until the
    answer has a word (`ChatSession.reply`; `pack-answer --think` does the same). The packages are trained on answers
    after an empty thinking block, so with Think on they wrote their answer as thoughts and ended there, and the page
    said "(no reply)" with the answer in the fold. On 19 typed questions with the page's code on the CPU (two seeds
    each, temperature 0.7, the repetition guard) 13 of 38 replies with a package were empty, among them the smalltalk
    package's 8 of 8 and the writing package's email request both times; Qwen alone none of 38 (it thought to the
    1,024-token cap in 37). With the fix none of the 38 is, but a package writes its answer twice, a draft as thoughts
    and then the answer, so those replies take about twice as long.
  - *Think on Auto* (2026-11-06; the user: "is there a way to limit thinking for only when it needs it"). Qwen3.5
    thinks whenever its template says to, so the choice has to be made before the reply: with Think on Auto the
    worker asks the model itself first (`ChatSession.needsThinking`): a fixed instruction with nine examples
    (`JUDGE`: Yes for maths, code, puzzles, planning, comparing options, several steps; No for greetings, small
    talk, simple facts, definitions, rewording), the question (and the question before it, for a follow-up), ` ->`,
    and the first token's logits for Yes against No, on the base model alone. Yes must lead by more than 1
    (`JUDGE_MARGIN`): on 26 labelled questions (`runs/build/q35-sizes/autothink.mjs`, 14 simple, 12 to think
    through) the 0.8B's Yes led by 0.0-0.9 on simple questions it then answers straight (the capital of France, is a
    tomato a fruit) and by 0.8-2.3 on the others, the 2B's by under 1 on all simple ones but a two-line email (2.5)
    and by 2.1-3.2 on the others: 25 of 26 each with the margin (the 0.8B's one miss: dense sourdough, 0.8, answered
    straight; the 2B's: the email, thought through), 19 and 22 without it, and 14 of 26 for the 0.8B before the
    examples (it said Yes to nearly everything). The instruction and examples are read once a session: the judge's
    sequence keeps its state after them (`checkpoint`), and each question reads only its own tokens after a
    `rewind`. The reply's summary says "thinking chosen" or "thinking skipped" and how long the choice took. Voice
    mode never thinks, as before. Since the same day a "thinking tokens" menu beside Think (512, 1K, 2K, 3K) is the
    most it thinks: 3K on a desktop as before, 512 on a phone (the user: "cap think on phones to 512 tokens", "also
    have a selection for this"), remembered in this browser and sent with each question (`thinkTokens`).
  - *Thinking that goes round in circles, and the edit that ends it* (2026-11-03). Qwen3.5-0.8B's thinking loops:
    given 8,192 tokens on the long typed questions (`pack-answer --think --think-budget 8192`, without the repetition
    guard), it ended its thinking by itself on 8 of 220 and 13 of 330 (4%); 211 and 317 ended in a loop (eight in ten
    of the last 512 tokens repeating 8-token runs written before), often within the first 1,000 tokens ("*Wait, I
    need to check the most common usage.* *Actually, the standard distinction is:* …" over and over), and 95 of the
    330 answers after it did too. "Weight-Space Programming" (rikiyat.github.io/blog/weight-space-programming, its
    Experiment 8) has an LLM edit this very model's weights to stop it: two rank-one changes,
    `W = W0 - 6 u (mask * u W0)` on the down_proj of layers 15 and 19 (64 neurons each, 131,072 weights), u the
    repetitive-minus-productive direction of the residual there; on math with 32,768 tokens MATH-500 7.9 -> 48.1%
    (51.0% re-run by others), IFEval 21 -> 62% with thinking. Its diff (`edit.npz` in the post's logs, kept in
    `runs/build/wsp/logs`) applies bit for bit to the checkpoint we export (sha256 as the post's): it is exactly rank
    one, alpha 6, no weight gets larger, and 4% of the 4-bit groups get a scale 1.06-1.11 times as large, so GPTQ
    rounds it as well as the original (KL from the edited bf16 model 0.0597, the live file's from the original
    0.0598); the edit adds 0.008 to the KL from the original on held-out teacher answers (0.0598 -> 0.0676,
    perplexity 4.92 -> 4.93). Exported (`runs/site-q35-wsp`, `runs/models/qwen35-page-wsp`), the page's JavaScript
    gives Rust's logits within 1.8e-3 with each of the 16 packages. On our questions it ends the loop: thinking ended
    by itself on 218 of 220 and 329 of 330 (median 2,011 and 2,054 tokens; within 1,024 only 2%, within 2,048 51%,
    3,072 84%, 4,096 97%), answers ending in a loop 95 -> 8 of 330. It doesn't make the model know more (the post's
    Gemma result; a confused thought is still confused, it just stops). As the chat runs it (1,024 tokens, the
    guard) both are cut nearly always (1 and 10 of 550 end by themselves) and the edit shows as fewer hesitations
    ("Wait" 9.9 -> 6.4 a thought) and answers ending in a loop 6 -> 0 of 550; without the guard 92 -> 13 (thinking
    127 -> 1), so the guard matters far less. Without thinking it changes nothing (598 -> 587 words, no loops either
    way); the packages answer as on the live base (152 -> 151 words with Think, 158 -> 152 without; with Think they
    end their thinking by themselves 450 -> 491 of 500). Claude's blind reading of 24 Think replies: the edited 13,
    the live 10, one tie.
    *Our own edit* (`scripts/direction_edit.py`, no LLM): from the live model's own looping thoughts on questions
    1-20 of each topic, the 128 tokens where a loop starts against the 128 before it (`--contrast before`), or a
    passage repeated against where it was first written (`same`), one pass each records every layer's residual and
    neurons. Unprompted it picks the post's two layers (the MLPs of 19 and 15 write the most along the direction,
    0.21 and 0.17; next 16, 0.12), a direction with cosine 0.71-0.72 to the post's at each, and 40 and 28 of its 64
    neurons (chance: 1), in 87 s on the CPU. On 23 held-out loops (`score`) it moves log probability as the post's
    does (repetitive -0.110, productive -0.049 nats a token; the post's -0.119 and -0.052; a random direction of the
    same size -0.000 and -0.008), but in generation it ends the loop less often: 238 of 330 (72%, median 3,496
    tokens). Stronger is worse (alpha 10: 37 of 55, alpha 14: 17, 128 neurons: 33, layer 16 too: 30; the post's
    written into the page weights the same way: 54): what ours has that the post's hasn't reads as wrapping up
    ("respectively", "thereby", "accordingly", "再一次" once again), since inside a loop the model keeps trying to
    conclude, so pushing against it also keeps the model from concluding. The post's direction was tuned with 50
    rounds of generating; ours only on log probabilities. Crossed (`write --swap`, into the page weights, the same 55
    questions): the post's direction on our 64 neurons ends 55 of 55, ours on its neurons 43, so the neurons ours
    picks are as good and the direction is what falls short; a contrast that keeps the model's attempts to conclude
    out of the repetitive side is the next thing to try. `runs/logs/wsp-eval*.sh` and `wsp-screen.sh` are the runs;
    the answers (with their thinking: `pack-answer --think` keeps it now) are in `runs/answers/wsp`.
    *Checked before release* (live -> post's edit, the same 550 questions; Qwen3-8B's judge paired, 95% intervals):
    Qwen alone with Think 5.87 -> 6.05 (+0.18 [+0.07, +0.30]), without 5.67 -> 5.70; with the packages and Think
    6.23 -> 6.31 (+0.08 [-0.03, +0.19]), without 6.15 -> 5.99 (-0.16 [-0.27, -0.05], every one of the ten topics a
    little lower: the packages were trained against the unedited base, so retraining them on it is the next step);
    without the guard 5.42 -> 5.82. The fact check (110 questions, Qwen alone): false claims a reply 1.92 -> 1.49 with
    Think, 3.48 -> 2.99 without (both within noise, neither more). IFEval prompt-level strict (`pack-ifeval --think`
    thinks first as the page does): 49.9 -> 47.9% without thinking (108 of 541 prompts differ: 49 better, 59 worse,
    z -0.96), 47.9 -> 48.1% with. MMLU on its five topics' subjects 29.5 -> 29.9%, TruthfulQA MC1 26.2% both. The web
    packages on it (the routing session's check: held-out requests whose code ran, Fix, asking for code not pasted):
    288 vs 278 of 360, 68 vs 71 of 94, 135 vs 137 of 180, all within noise. Ours was a little worse on the facts
    (3.90 and 2.24 false claims a reply) and isn't used. Letting the edited model finish (`--think-budget 3072`): its
    thinking ends by itself on 447 of 550 (median 2,207 tokens) and the judge gives 6.16, +0.29 [+0.18, +0.40] above
    the live chat (+0.11 [0.00, +0.21] above the edited model at 1,024), for about 9 s more a reply at the median on
    the page's GPU (25 on the CPU). Released (the user's call, the 379 MB downloaded again by everyone being worth it)
    as `models/qwen3.5-0.8b-856ff9b9.bin` (bundle `site-20261103-0855`; the unedited file stayed in `runs/site` until 2026-11-05; going
    back is base.json's `path`, `runs/build/wsp/base-before-wsp.json`), with `THINK_TOKENS` 3,072 and phones at an
    8K context. The real chat in WebKit at iPhone size with the 8K context, Think on and no package (the page
    process's dirty memory, as for the model file below): 674 MB loading the model from its file, 705 MB thinking
    (624 words), 882 MB at most answering, 843 MB after; a reply thinking all 3,072 tokens late in a long
    conversation grows the sequence past 4,096 positions, about 100-150 MB more (24 KB a position, and the old copy
    while it grows; on the CPU half that since 2026-11-04), still far under the 1.8-2.3 GB that crashed the user's iPhone.
  - *A system prompt* (base.json's `system`, given to the model as `setSystem`; the model file is named by its
    contents, so a prompt there would mean downloading the whole model again). See *Compared* below for the ones
    tried.
  - *Compared* (2026-11-02): 39 typed questions (two long and one short from each of eleven topics, plus held-out
    writing and small-talk requests; `runs/build/compare/questions.jsonl`) answered with the page's own code on the
    CPU (`answer.mjs`: temperature 0.7, the repetition guard, up to 1,000 tokens, one seed a question) by SmolLM2 with
    its packages, Qwen3.5 alone, with its packages, with two system prompts and thinking, side by side
    (`build.py` writes the page; published as the private artifact "Qwen3.5 vs SmolLM2 Answers"), with the judges'
    and the fact check's results on 550 more (`docs/packages.md`, *Qwen3.5-0.8B as the base*). Qwen3.5 alone writes
    long markdown (median 598 words) and makes the most false claims (3.56 a reply, 43% of its claims); its packages
    (156 words, 1.50, 22%) and the brief prompt (55 words, 1.14, 19%) each more than halve them, as SmolLM2 with
    packages did (184 words, 1.46, 19%). Thinking cuts them less (1.98) and is slow. Qwen3-8B rates the packages
    highest (6.12, against 5.67 alone); Llama-3.1-8B rates Qwen alone highest (7.92) and the shortest answers lowest.
- **Tools** (2026-11-09, `chat/tools.js`, not released yet; the user: "add tooling to the page so the model can know
  the time and whatever it can get access to"). The model can call two: `check_time` (the date, time and day of the week
  where the user is, or in another time zone) and `system_info` (system, browser, screen, light or dark, language,
  network, battery where the browser tells it, processor threads, memory, and the model and whether it runs on the
  GPU or the CPU). The page reads it all itself (`pageFacts`, sent with each question as `facts`); nothing is sent
  anywhere, and **Tools** in the settings turns them off (remembered as `chat-tools`). Qwen3.5 calls tools in its own
  format, its template's: the tools listed in the system prompt (`TOOL_SYSTEM`, the template's words, each tool as
  Python's `json.dumps` writes it), `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`, and the
  result as a user turn of `<tool_response>…</tool_response>`. Those are special tokens every vocabulary chat-export
  cuts keeps, at fixed places from `<think>` (`ChatModel.toolIds`), so no model file changed; the page's prompts for a
  conversation with a call give the template's text exactly (checked against `apply_chat_template`).
  - *Asked first, as Think on Auto is.* The packages learnt without a system prompt, so the tools aren't in what a
    reply reads unless one was called. Where the question's words might want one (`mightWantTool`: the time, dates,
    days, the device, the browser; 600 characters at most), or a tool was called for the question before, the base
    model is asked with the tools listed (`ChatSession.toolCalls`; the system prompt, about 400 tokens, read once a
    session and its state kept) whether its first token is `<tool_call>`, which must lead by 1.5 (`TOOL_MARGIN`); then
    it writes the calls greedily. In PyTorch (bf16 0.8B) it called the right tool for 9 of 10 questions about the
    time or the device ("what time is it in Tokyo right now?" with `timezone` Asia/Tokyo) and none for 9 others. On
    the page's 4-bit 0.8B `<tool_call>` led by 2.0-5.0 on all ten, and by at most 1.36 on 15 others ("Good morning!"
    1.36, Japan's best season 1.0, a GPU for games 0.95, all below the margin). A follow-up is asked with the call
    before it shown: "and in New York?" led by 3.2 that way and trailed by 1.4 without.
  - *What the page does for it.* The 4-bit 0.8B can't write a parameter: its vocabulary lost Qwen's `<parameter`
    token, so after `<function=check_time>` it writes `</parameter>`. The place comes from the question instead
    (`placeOf`: "in Tokyo", "the time in the UK", "London time"; `zoneOf` knows IANA names, cities, countries and
    abbreviations). It can't count days either: given only the date on 9 November it said Christmas was 13 days
    away, so a question about a day the page can count to (Christmas, New Year, Easter, US Thanksgiving, a weekday,
    "3 March") gets the count in the result ("46 days until Christmas Day (Friday 25 December 2026)"), and such a
    question (`wantsCount`) looks the date up even where the model doesn't ask (mid-conversation it answered "how
    many days until christmas?" from an earlier date, "approximately 13 days").
  - *The answer.* The call and its result go in the question's turn as the template writes them (`withTool`, after a
    private mark the worker strips from the page's text), the conversation then read with the tools listed, and the
    worker keeps them for the questions after (`toolTurns`, as `spokenTurns`), so the keys and values still match. A
    turn with a tool is answered by the base model alone, unrouted: given the time, the small-talk package answered
    "That's a pretty interesting date! November 9th is a bit of a special time of year", the base "It is currently
    **14:05** on Monday, November 9, 2026, in London time (UTC+00:00)". Told the result in a note after the question
    instead, it doubted it ("This date is in the future relative to the current real-world date (which is November
    2025)"). A reply never writes a tool token itself. The router's line says what was looked up ("looked up the
    time in Tokyo on this device"), its result on a tap.
  - *Measured in the real page* (the Vite build, headless Chromium, the CPU, a Melbourne time zone): "what time is it
    in Tokyo?" 9:31 AM Monday, right; "and in New York?" 7:31 PM Sunday, right; "what browser am I using?" Chrome 156;
    "how many days until christmas?" 46 days; "How do I boil an egg?" no tool. Asking costs about 0.4 s where no tool
    is called and 0.8 s where one is (about 1.7 s the first time a session, reading the system prompt); other
    messages nothing. "is it the weekend yet?" late in that conversation called none and answered from the dates
    above it, right in the end ("not yet a weekend") but muddled.
  - *A calculator, timers and chance* (the same day; the user: "lets do calculator and unit conversion and timers and
    randompicks"). Three more tools: `calculate` (`chat/calc.js`: a parser of its own, not eval: arithmetic,
    percentages, "84 + 15%", powers, roots, factorials, and conversions of length, mass, volume (US cups unless named
    imperial), area, speed, time, data, energy, pressure, power, temperature and fuel economy), `timer` (a while or a
    time of day, within a day; the page keeps it: a chip above the question box with the time left and a cancel
    button, kept in localStorage through a reload, waited for by a dedicated worker, `timer-worker.js`, since a tab in
    the background runs its own timeouts once a minute; it rings with beeps, the tab's title, a vibration and a
    notification where allowed: `chat/timers.js`), and `random` (dice, coins, a number in a range, a pick or a
    shuffle, from the browser's cryptographic random numbers). Each needs a value, and the 0.8B can't open a
    parameter (`<parameter` was cut), so the page writes each required parameter's opening and the model only its
    value, to the `</` that ends it. Names were the next trap: Qwen writes `<function=set_timer>` and `random` with
    tokens the cut vocabulary lost ("=set", "_timer", "=random"), so the 0.8B called `get_device` for "set a timer
    for 10 minutes"; with "<function=" written for it, it chose by its first token, and "check" (of `check_time`)
    leads there on nearly any question (21-26 against `calculate`'s 23 on sums), so it called `check_time` for
    "roll a d20". So the tools were renamed to names Qwen writes as "=" and kept tokens (`get_time` -> `check_time`,
    `get_device` -> `system_info`, `set_timer` -> `timer`), and **the model says whether, the question's words which**
    (`toolsFor`: a list a tool; where several match it chooses among those, where none match, among all, as for "and
    in New York?"). The page also checks what it is given: `random` counts the question's own words first (asked to
    "roll a d20" the 0.8B asked for 2d6, the description's example) and the model's options only where the question
    names them ("pizza or tacos": it added sushi); a timer's label is the question's ("remind me to check the oven":
    the model made up "Breakfast reminder"); a call the tool can't use is dropped (`useTool`'s `applies`: "tell me a
    random fact", "how many calories are in an apple?"), and a pick or a sum the question makes by itself is called
    whatever the model says (`pageCalls`: "shuffle these names: Ana, Ben, Cal, Dee" led by only 1.29). On the page's
    4-bit 0.8B (CPU), 27 questions for a tool and 11 not: all 27 called the right tool with the right value and got
    the right answer ("17 times 23 equals 391", "A 20% tip on $46.50 is $9.30", "350 °F is equivalent to
    approximately 176.67 °C", "I've set a reminder to check the oven in 20 minutes", "I rolled a 20-sided die (d20)
    and got a 6", "It is currently 9:05 … in New York time"), none of the 11 called one. In the real page (the Vite
    build, headless Chromium, the CPU) a 20-second timer rang (chip "pasta DONE", title "Timer: pasta"), no console
    errors. Asking costs 0.4 s where no tool is called and about 1 s where one is.
- **No comments in the built scripts** (2026-11-09; the user: "remove all the comments from chat-worker js and run it
  through a minify"). The build already minified the worker (identifiers renamed, comments dropped), but a minifier
  leaves a string's insides alone, and chat-gpu.js's shaders are template literals marked `/* wgsl */`: 177 lines of
  WGSL comments went out in the live worker. `front-end/wgsl-min.mjs` (a Vite plugin, for the pages and the workers)
  takes their comments, indentation and blank lines out (63,340 -> 43,010 characters), and the scripts go out with
  `comments: { legal: true, annotation: false, jsdoc: false }` (no `@__PURE__` notes; licences kept). The sources keep
  their comments. The minified shaders compile on the Radeon (Dawn, the 0.8B's and 4B's shapes, every pipeline), only
  whitespace and comments differ (`unit/wgsl-min.test.mjs`), and the built page runs the real model.
- **The page** (`chat.html`, `chat-app.js`) shows the model's download, the packages loaded, and under each question
  what the router picked and whether the package was downloaded or already there. `chat-worker.js` runs the model
  off the page's thread and keeps the packages in the Cache API and the model as a file (below; every file is named by
  its contents but `base.json`). `?server=` points it at another package server.
- **The model kept as a file** (2026-11-03, `chat/model-file.js`): the 379 MB model is kept in the origin private file
  system (OPFS) and read back in 8 MB pieces straight into the model's memory (a view on the WebAssembly memory, or
  the GPU's upload buffer), where the browser gives a worker a sync access handle; elsewhere (or while another tab
  holds the file) the Cache API as before. The user's iPhone "randomly crashed": Safari (WebKit) holds a Cache API
  response whole in the page's memory as it keeps it and again as it gives it back. The real chat in WebKit at iPhone
  size (Playwright's WebKit on Linux), the page process's dirty memory (what a phone counts against a tab): the first
  download peaked at 2,330 MB and a load from the cache at 1,778 MB (the model itself is 380 MB; an iPhone closes a
  tab long before that); from the file, 743 MB, and about 700 MB once loaded. A download is written to the file as it
  comes (`ChatModel.load`'s `onChunk`), marked done by an empty `<name>.done` beside it (a file without one is
  downloaded again), and older models' files are deleted. A model already in the Cache API moves into the file as it
  loads (Chromium: no download again; peak 607 MB against 1,216 for the old first load), except in WebKit, where
  reading it back is the trouble, so there it is downloaded once more. Moving to the CPU after the GPU reads the file
  into the module's memory in place (`ChatModel.source`), the GPU's copy let go first, instead of holding both.
- **Loading the model** (2026-11-02): the status row and, while a question waits for the model, its reply show the
  load in steps: "Downloading: 141 of 379 MB · 12 s left" from the network (the time left from the last 4 s, by the
  second under 15 s; "stalled, waiting for the network…" after 3 s with nothing), "Loading from this device" from the
  browser's cache (it said "Downloading" before), then "Starting the model…" once the file is in, its meter marching
  if that takes over 0.6 s (the GPU's setup). The words change at most every 250 ms; the reply's label stays the same
  through a step, with the meter (fixed width) and figures on one row under it, so the reply's height doesn't change.
  The meters (`chat/meter.js`, also on the talk screen for voice mode's downloads) are drawn once a frame, gliding to
  the latest figure and never back. Before, each of the ~4,400 progress messages of a download set the width behind a
  0.2 s CSS transition, which restarted before it could begin: in a 10 s download (the 379 MB file at 40 MB/s, headless
  Chromium) the meter stood still in 568 of 581 frames and moved in 12 jumps of up to 44 px; now it moves in 579 of
  581, and the status text changes 41 times instead of 386.
- **Downloads that carry on, and are kept** (2026-11-02): a download whose connection drops, ends short or brings
  nothing for 20 s asks the server for the rest (`chat/resume.js`: an HTTP Range request from the byte it got to, after
  1, 2, 4 … up to 15 s, six times in a row at most), so a phone that loses its signal 300 MB in doesn't start again;
  a server that can't send the range ends it as before. Checked with the real model in headless Chromium against a
  server that cut the connection at 150 MB: the rest came from byte 150,011,904 a second later, the cache held all
  379,234,156 bytes, and the model answered. After a fresh download the page asks the browser to keep the site's
  storage (`navigator.storage.persist()`: Chromium decides by itself, Firefox asks once), and the worker checks the
  model really went into the cache (`kept`): a private window takes the download and drops it (Chromium put 268 MB of
  it in memory and never finished), and the status row then says it will download again next time. A browser that
  offers less room than the model (`navigator.storage.estimate()`, sent with `base`) is told so before downloading
  (Chromium's private windows still report gigabytes, so only the check after catches those).
- **The model downloaded gzipped** (2026-11-04, `chat/unzip.js`): the model went out as it is, 379.2 MB with no
  Content-Encoding (CloudFront compresses neither octet-streams nor files over 10 MB, and `deploy-backend.sh`
  uploaded `models/` as they were). Gzipped it is 340.7 MB, 38.5 MB less for every first visit; little more is to be
  had without changing the weights: brotli -q 11 gives 335.2 MB, zstd -19 339.6, and the bytes' own entropy is about
  335 MB (the 4-bit codes 3.64 bits of 4, the int8 embedding 7.15 of 8, the f16 scales 10.9 of 16 with a table per
  matrix; a code or scale given its neighbour, or a code given its group's scale, is no easier to tell). It isn't
  served with Content-Encoding, which would cost two things: `resume.js` can't carry on an encoded body (a range
  counts the bytes as sent), and `ChatModel.load` would keep every piece and copy them in at the end instead of
  writing each where it belongs (not knowing the length). So `deploy-backend.sh` uploads `<model>.bin.gz` (`gzip -9
  -n`, once, named by the model's contents as the file is) as plain bytes beside the file and adds `gzip: { path,
  bytes }` to the base.json it uploads; the worker (`network`) downloads that through `resume.js` and undoes it with
  `DecompressionStream` (`gunzipped`), a response of the file's own length with nothing encoded, so the rest is as
  before. The page says the copy's size ("340.7 MB to download") and counts the download in the network's bytes
  (`download`); the room asked for and what is kept stay the file's. Without a copy (base.json from before, or the
  copy missing on the server) or `DecompressionStream` (Safari before 16.4) it downloads the file as before, so
  either release can go first. Checked with the real copy against a server that cut the first download at 150 MB:
  the same 379,234,164 bytes as the file (SHA-256), going on from the byte it got to, in Node (1.5 s from localhost)
  and headless Chromium (1.2 s, 340.7 MB over the network); not run in WebKit (Playwright's needs ICU 74 here).
  `tests/unit/unzip.test.mjs`.
- **Other sizes: Qwen3.5-2B and 4B in the settings** (2026-11-05, released that day, `scripts/qwen35_reference.py`,
  `chat-export --as-other`, `runs/profiles/chat-models.json`). The Qwen3.5 small series is 0.8B, 2B, 4B and 9B, all
  the page's design (DeltaNet and gated attention layers), the same tokenizer (so `runs/build/qwen35-vocab.json`,
  the tokens English uses, serves each). The 2B and 4B went through the 0.8B's export: GPTQ rounding, now on the GPU
  (`Q35_DEVICE=cuda`; the 0.8B's CPU path takes hours on them) with the rounded matrices stored as the page's codes
  (u8, a quarter of the f32 values; `chat-export --rounded` reads either), the input moments in RAM where the GPU
  can't hold them with the model (`Q35_HESS=cpu`, 16 GB for the 4B), the model built on the device and filled a
  tensor at a time (a 4B is 16 GB in f32, and the first try, which copied it in RAM, ran the machine out), and the
  checkpoint's files mapped rather than read whole in `chat-export`. `eval` runs the original and then the page's
  model, one on the device at a time.
  - *Qwen3.5-2B*: 965.8 MB (the layers at 4 bits 779 MB, the int8 embedding 188 MB; gzipped 866 MB), its own MTP
    head 79.9 MB (`mtp_export.py` now names the file by the page file's model: its first run made the 0.8B's head
    for it). On the 30 held-out teacher conversations KL from its original 0.0440, the same likeliest token 89.8%,
    perplexity 3.83 -> 3.89 (the 0.8B 4.74 -> 4.93: the bigger model predicts the teacher's answers better by a
    point, and loses less to 4 bits). The page runs it as it is: the self-test against PyTorch passes on the GPU
    (logits within 2.3e-5) and the plain CPU module (within 3.6e-3), greedy replies the same with drafting (18 of 42
    and 23 of 36 guesses kept on the CPU, 13 of 30 on the GPU); with relaxed SIMD the KL from PyTorch's 8-bit inputs
    is 1e-4 but one near-tied greedy token of case 3 flips ("ingredients" for "chicken"), the tie the comment on
    `KL_8` describes. In the chat page (headless Chromium, two replies of 330-474 tokens, no thinking): the CPU
    writes 43-51 tokens/s where the 0.8B writes 95-101, the GPU 130-133 where the 0.8B writes 182-190. Offered in
    the chat's settings (below), not live.
  - *Qwen3.5-4B*: 32 DeltaNet value heads for 16 key heads (each key head's query and key serve two value heads in
    a row, `transformers`' repeat_interleave), which `chat-export` refused, and at 2,251 MB its file was over the 2 GB
    the CPU module and a GPU binding hold. It runs everywhere now (the same evening): the Rust model
    (`HybridConfig.linear_num_key_heads`, `hybrid.rs`'s `shared`), the WebAssembly (`Hybrid.key_heads`, the
    description's word 26; each key head's query and key are normed once, before the value heads' pass, and the
    value heads in a row read them: the same sums for the 0.8B and 2B), the WebGPU kernels (`delta_layer`,
    `delta_commit` and `delta_rule` take the key heads, `delta_channel` places q, k and v; the first value head of a
    group saves the shared channels). The module's memory is 4 GB (`build-wasm.sh --max-memory`, `CPU_MEMORY`, the
    shared memory's 65,536 pages), so pointers past 2 GB, which the module returns as i32, come back through
    `unsigned` (chat-model.js), and chat-selftest.mjs reads a file over 2 GiB in pieces (readFileSync refuses). On
    the GPU the file stays one buffer (1 TB allowed) but a storage binding is 2 GB at most, so the kernels bind it in
    two windows: window 0 from the file's start, for the embedding (the first blobs: `embed` and the output layer's
    matvec, a step's sixth element), and window 1 from the embedding's end (`shift`, aligned to 256; the MTP head's
    room after the model as far as the window allows, 131 MB for the 4B, so its head is at 4 bits, 91.5 MB) for all
    else, with those blobs' offsets rebased. And the staged input of `matvec4` and `gate_up_norm` (`xs`) was a fixed
    2,048 floats, which the 4B's 2,560-wide hidden state overflowed (the first GPU run was wrong by logits of 15: a
    kernel bug, not the windows); it is as wide as the model's hidden size now (`commonSrc`). Self-test: GPU logits
    within 4.1e-5 of PyTorch, the plain CPU module 5.1e-3, relaxed SIMD KL 1.4e-4 from PyTorch's 8-bit inputs,
    drafting the same (20 of 39 guesses kept on the GPU, 21 of 38 on the CPU). In the chat page on the desktop: the
    CPU writes 19-25 tokens/s, the GPU 73-78. Its file (`runs/build/q35-sizes/site-4b`,
    2251.1 MB, gzipped 2,032 MB; the rounding 25 minutes with the input moments in RAM): KL from its original
    0.0321, the same likeliest token 91.9%, perplexity 3.44 -> 3.48, so each size up loses less to 4 bits (0.060,
    0.044, 0.032) and predicts the teacher better (4.74, 3.83, 3.44). The Rust model with grouped key heads
    (`runs/models/qwen35-4b-page`) gives PyTorch's logits within 5.7e-5 on the self-test's cases, greedy the same, so
    packages could be trained for it now. Offered in the chat's settings with the 2B. A site bundle with the three
    is 3.6 GB, so `bundle-site.sh` splits the tar into parts under GitHub's 2 GB limit per asset, which the back-end
    workflow joins; the unedited 0.8B's file left `runs/site` for `runs/build/q35-sizes/unedited-08b` (it stays on
    the site's bucket).
  - *The vocabulary and code* (the same night; the user tested the 2B: "<!DMSP: <!DMSP:" for a page): `vocab`'s
    texts were the teacher's forum answers and the domains, not the web ones (`data/teacher-web2`, `teacher-web4`),
    so DOCTYPE, `.getElementById`, `AnimationFrame`, `.getContext`, `addEventListener` and ` ctx` weren't kept, and
    the cut tokenizer writes them in pieces the models never saw. The 0.8B's web packages were trained on those
    pieces and write them; the 0.8B alone (Packages off) and the 2B and 4B, with no package, write "<!Dive into the
    physics world!>" and `canvas['width']` instead. `vocab` reads every teacher's answers now (`data/teacher*/`):
    93,977 tokens (2,294 more, none dropped, in `runs/build/qwen35-vocab-code.json`), and the 2B and 4B were
    exported again on it (970.6 MB and 2,257.1 MB, gzipped 870 and 2,037; the same KL, 0.0440 and 0.0321; every
    self-test as before) and write a bouncing-balls page as one expects. The 0.8B keeps its 91,683: its packages
    are trained against those ids, and a new vocabulary there means every package retrained. That wasn't the end
    of it: the 4B drew its balls with fillRect three replies running, thinking "I'll replace fillRect with arc" and
    never managing to, because `.arc`, `.beginPath`, `.lineTo`, `.moveTo`, `.PI`, `.vx` and `ctx` at a line's start
    weren't in the teacher's answers either. A keep-list drawn from what our texts happen to hold will always miss
    something, so the rule is now the user's: cut only other languages. `vocab` keeps every token whose text is
    printable ASCII (127,733: all English and all code) and the non-ASCII ones the texts use (accented words,
    symbols, emoji), 140,758 of 248,070 (`runs/build/qwen35-vocab-ascii.json`; `vocab <model> <out> text` gives the
    texts-only list); what goes is other scripts' words, which single characters still spell. The embedding grows
    by 47K rows: 96 MB on the 2B, 120 MB on the 4B, and the output layer a little slower. The 2B and 4B are
    exported on it (the 4B first, the 2B with its loop edit below).
  - *Do they loop?* (the same night; the user asked whether the 0.8B's loop edit, *Thinking that goes round in
    circles* below, applies to them). The same check on questions 21-22 of each topic (22; `pack-answer --think
    --think-budget 4096` on the Rust models, no guard; `runs/answers/sizes`, counted by
    `runs/build/q35-sizes/count_loops.py` as the 0.8B's were): the 2B ends its thinking by itself on 5 of 22 and
    16 end in a loop (the 0.8B before its edit: 4% ended by themselves), its answer looping once; the 4B ends it by
    itself on 21 of 22 (median 1,182 tokens) and loops nowhere. So the loops are the small models' (Qwen's card says
    so of the 0.8B), the 4B needs no edit, and the 2B needs one of its own: the post's direction and neurons are the
    0.8B's weights, so `direction_edit.py` would have to find the 2B's (its loops are there to learn from), and the
    chat meanwhile cuts the 2B's thinking at 3,072 tokens with the guard, as it cut the 0.8B's before the edit.
  - *The 2B's own loop edit* (the same night, the user: "we should fix the looping in the 2b with the direction
    edit"). Its looping thoughts on questions 1-20 of each topic (220, `pack-answer --think --think-budget 4096`
    on the Rust model, 9 minutes: 159 end in a loop, 60 by themselves; `runs/answers/sizes/2b-long-think-nodry.jsonl`),
    `direction_edit.py direction` on them (67 loops with a productive window before, 49 to fit, 18 held out;
    `runs/build/dir-loop-2b`): the MLPs writing most along the direction are layers 19 (0.71) and 15 (0.53), the
    0.8B's and the post's two, then 16, 14 and 23 (0.69 in its top 64). `score` on the held-out 18, layers 15 and
    19, k 64: alpha 4 moves repetitive text -0.109 nats a token and productive -0.060, alpha 6 -0.186 and -0.096
    (the 0.8B's ratio); a random direction 0.00. Written into the Rust model (`write --page`) and run on the 22
    held-out questions: unedited 5 of 22 end their thinking by themselves and 16 loop; layers 15,19 alpha 4: 19 end,
    2 loop, median 1,856 tokens, 17 within the chat's 3,072 (13 within 2,048); alpha 6: 18 end, 0 loop, median 2,332,
    16 within 3,072; layers 15,19,23 alpha 4: 11 end, 12 loop (23 hurts, as it did on the 0.8B). Alpha 4 on 15 and
    19 is the edit: it concludes soonest and changes least. Written into a checkpoint (`runs/models/qwen35-2b-loop-hf`),
    rounded by GPTQ and exported under the 2B's name on the ASCII vocabulary (the layer matrices from the edited
    rounding, the embedding and norms from the original, which the edit doesn't touch, as the 0.8B's was made):
    KL from the edited checkpoint 0.0446 (the rounding), from the original 0.0485 (the edit adds 0.004; the 0.8B's
    post edit added 0.008), the likeliest token 89.9%. The exported model on the 22 questions: 20 end their thinking
    by themselves, 2 loop, median 2,732 tokens. In the chat, Think on, it wrote the bouncing-balls page with circles
    after 882 tokens of thought. `direction_edit.py` builds the model on the device a tensor at a time now (the 4B in
    f32 in RAM, 24 GB at peak, had systemd-oomd kill the study below and swap out the user's session).
  - *Does the direction sit at the same depth in every size?* (the user's pick among the ideas offered that night;
    `scripts/loop_direction_compare.py`, `runs/build/dir-loop-{08b,4b}-read2b`, `runs/build/q35-sizes/compare3.txt`).
    The 0.8B and the 2B both loop from layers 15 and 19 of 24, so the question was whether the 4B, which doesn't
    loop, carries the same direction at the same depth (its layers 20 and 25 of 32). All three were given the 2B's
    looping windows to read (the 4B makes none of its own), and each layer's direction was read through the shared
    vocabulary (the final norm, then the tied embedding: what tokens it promotes and demotes), since the hidden sizes
    differ. The 0.8B and 2B agree more the deeper the layer (correlation 0.11 at layer 0, 0.52 at 23; of each layer's
    1,000 most demoted tokens they share 40 at layer 15 and 124 at 19, 4 by chance), and the direction reads the
    same in both: it promotes the loop's own markers ("...*", "...**", "…]") and demotes the qualifying words of
    productive prose (" typically", " often", " rather", " under"); the 0.8B reading the 2B's loops gets layers 23
    and 15, not its own 19 and 15, so whose loops are read matters too. The 4B is another matter: its MLPs writing
    most along the direction are layers 27 and 29 of 32 (0.84 and 0.91 deep), not 20 and 25; its correlation with
    the 2B is half the small models' (0.14 against 0.24); its layer 27 reads as giving up and starting over (" ok",
    " nope", " sorry", " wait" promoted, "…it", "…but" demoted) rather than loop markers; and `score` on the 18
    held-out loops finds little to remove: at layers 20 and 25, alpha 6 moves repetitive text -0.036 nats a token
    and productive -0.019 (the 2B's -0.186 and -0.096), at 27 and 29 -0.083 and -0.062, a ratio of 1.3 against the
    small models' 2. So the answer is no: the same-depth direction is the small, looping models' (and between the
    0.8B and 2B, with 24 layers each, the same depth is the same layer), and the 4B, which separates repetitive from
    productive text along no single MLP direction, needs no watching for this. The firm part of the result is the
    two small models agreeing on where and what the direction is, found without an LLM; the write-up stops there.
  - *The 4B on Firefox's WebGPU, and switching models* (the same night; the user: the 4B on Firefox's GPU wrote
    `!""!!!!!!!!` and "(no reply)"). Firefox's `maxBufferSize` is 2 GB, like a binding's (Chrome allows 1 TB),
    so the 4B's 2.4 GB buffer was invalid there and the kernels read nothing. The file goes up in two buffers now,
    the embedding's and the layers' (window 0 and 1, the same offsets as the two windows had; the 4B's layers are
    2,143 MB, 4 MB under the limit), and the MTP head in a third of its own (`loadMtp`, window 2 for the head's
    steps), so no buffer is over 2 GB. Checked with Dawn (the three models' self-tests, drafting the same) and in
    Playwright's Firefox with WebGPU on (`runs/build/q35-sizes/ask-ff.mjs`): the 4B writes the bouncing-balls page.
    And switching models downloaded the one switched back to again: a finished download removed every other model
    file from the browser's store, to let a replaced model go; `modelFile`'s `keep` names the models the site offers
    (the chat's and its others), and only files not among them go.
  - *A self-check after loading, and phones* (the same night; the user: "can you detect these kind of errors and
    give a warning"). A device that computes wrongly says nothing by itself, so after a model loads on either device
    the worker runs a known prompt (`model-checks.js`, written by `scripts/model_checks.py` from each model's
    self-test file: 18 tokens and the three tokens PyTorch puts first) and compares the likeliest token: on the GPU
    a miss (or a logit that isn't a number) drops the GPU for the CPU and the model line says why ("it answered a
    known prompt wrongly (its first token was "!", not "Hello"), so the CPU answers instead"); on the CPU a miss is
    a warning on the model line and read out. The GPU's buffers are made through `buffer()`, which refuses one over
    the device's `maxBufferSize` with its size, and `create` keeps a validation error scope open from the buffers
    through the kernels ("the GPU refused the model: ..."); before, only the kernels' building was watched. And
    the biggest model isn't for phones (the user's iPhone: the 4B's 2.4 GB wouldn't download): the model menu
    lists it there greyed out, "needs a desktop"; the 2B, whose 1 GB file closed Safari's tab on the iPhone once, can
    be chosen there past a warning dialog (the user: "give a major warning"), "may crash this phone" in the menu
    (`PHONE_MOST` 1.6 GB, `PHONE_SAFE` 0.6 GB: a phone's tab has about 1.5 GB whatever the phone holds, and a
    model needs its file and about 0.4 of it again).
  - *The 2B's memory on a phone* (the same night; the user: "can we look into optimising it maybe?"). The chat in the
    local WebKit at iPhone size, the web process's dirty memory sampled every 200 ms (`runs/build/q35-sizes/wk-mem.mjs`):
    the 0.8B's first download and load peaked at 1,042 MB and a load from the kept file at 677; the 2B's at 2,367
    MB, steady at 1,400-1,900 after (the download's pieces until collected), where the model itself takes 1,139 MB
    of the module's memory after a prompt (the file's 1,068 and 71 more; the 0.8B 434). The pieces were the fat: a
    download went into the model and the file at once, holding each piece as well. It goes into the file first now
    and the model loads from it, where the browser offers the room (`room()` against the file's size, else into the
    model as before, so a short store downloads nothing twice). Measured on the 0.8B, whose file the local WebKit
    keeps: the first visit peaks at 873 MB (1,042 before), a load from the file at 729. The 2B's file WebKit can't
    keep (below), and streaming it into the model still peaked at 2,381 MB, store or no store. The pieces were the
    fat after all, read in fresh buffers WebKit frees late: reading the 1 GB file and dropping it peaks 475 MB over
    the page, 140 read into one buffer given back each time (a BYOB reader, `runs/build/q35-sizes/wk-garbage.mjs`),
    and reading it into WebAssembly memory the first way 1,420 over. So `resumable()`'s response has `readInto(view)`
    (the resumed download through the caller's buffer; `pieces()` reads a response that way where it can) and the
    model and the file are filled through it; WebKit gets the file itself, not the gzip copy, whose undone pieces are
    fresh buffers again (11% more to download); and a store without the room for the file isn't written to. The 2B's
    download and load then peak at 1,307 MB at a phone's download speed (`slow-proxy.mjs`, 25 MB/s; at localhost's
    300 MB/s the stream's backlog adds 0-600 MB from run to run), the model's 1,139 and the page. A long reply is the
    next thing: a 275-token reply takes WebKit to 1,967 MB and leaves 1,647 where the 0.8B's leaves nothing behind
    (`wk-mem.mjs` runs 4-7 and `wk-mem-2b-slow.log`). A reply's logits rows (141K floats a row, two a drafted step,
    and the probabilities sampled from) are copied into rows the model keeps for it now (`copyRow`, `scratch`), which
    took 130 MB off the peak; the module's own memory stays at 1,138 MB through such a reply in Node
    (`wasm-reply-mem.mjs`), and re-rendering the reply's markdown 300 times costs 6 MB (`wk-render.mjs`), so what
    grows is still to be found (the helpers' threads are the difference between the Node and WebKit runs). Two
    walls remain on an iPhone: WebKit's storage quota is 1 GB an origin by default (the local WebKit's 1,049 MB;
    Safari asks for more only as an installed app), so the 2B's 1,068 MB file and the 0.8B's 379 beside it aren't
    kept and come down again each visit (the phone's warning dialog now says what storage the browser offers and
    whether it will keep the file), which is also why the user's 4B "won't download"; and a tab gets about 1.5 GB of
    memory, which the 2B's load (1.3 GB) nearly fills and a long reply (2.0 GB here) passes. Under the quota, and
    under the tab, the 2B would need a smaller file: its English vocabulary as the 0.8B's (the embedding's 288 MB
    becomes 188), the 8-bit scales (43 MB), the embedding at 4 bits (94 more): 1,068 → about 830 MB.
  - *A 2B for phones* (the same night; the user: "it still crashes on iphone", "onces it goes starting the model it
    crashes": the file whole in memory, then the helpers, the self-check and the MTP head). The 2B exported again from
    the same rounded weights (its loop edit included) on the English-and-web-code vocabulary
    (`runs/build/qwen35-vocab-code.json`, 93,977 tokens: the embedding 192 MB where the ASCII vocabulary's is 288):
    971 MB, KL from the original 0.0484 and the same likeliest token 89.9% as the full file (the tokens left out carry
    3.9e-4 of the original's probability on the teacher's answers), its own MTP head (53 MB). base.json lists it as
    one of `others` with `phones: true` and a `note`: a phone lists it in place of the full 2B, a desktop leaves it
    out. On a phone a model over 0.6 GB loads no MTP head (its file and the copy are memory first), and a store short
    of the room for the model chosen drops the other models kept (`dropOtherModels`: WebKit's 1 GB holds the 0.8B or
    the 2B, not both; the one switched back to downloads again). In WebKit at iPhone size, downloading at 25 MB/s
    (`runs/build/q35-sizes/chain-phone-mem.log`): download and load peak at 1,189 MB (the full file 1,307), a 262-token
    reply at 1,208 (the full file 1,967), so the reply-time growth above came with the MTP head's drafting; the
    helper threads cost nothing measurable (0 helpers 1,167, 7 helpers 1,189, 3 helpers 1,230, and writing 10.5, 33
    and 29 tokens/s), so phones keep them. The user's iPhone closed the tab at 1.3 GB; whether it holds 1.19 is the
    phone's to say. `chat-helpers` in localStorage sets the helper count for measurements like these. Next for the
    phone: the embedding at 4 bits and the 8-bit scales (#47), about 140 MB more off the file. The phone file closed
    the user's tab too, right after the download, so the tab's limit is below the 1.1 GB the file and the page take:
    `/memtest/` (front-end/memtest/index.html) takes WebAssembly memory 64 MB at a time, touching every page, and
    keeps the number reached in localStorage, so a phone can say where its tab closes (open it again after).
  - *The phone refuses the file* (2026-11-06). The user's iPhone: the tab holds 1,984 MB, grows WebAssembly memory
    without copying, and its file storage refuses the file test before a byte is written ("failed: UnknownError, 0 MB":
    what the local WebKit says in a context that keeps nothing). So the 2B never went into a file there, and where
    the chat had no file it fell back to `cached()`: the download read into the model with a copy going into the
    Cache API, which WebKit holds whole in the tab as it is put. Measured in WebKit at iPhone size
    (`runs/build/q35-sizes/wk-garbage2.mjs`, the 971 MB file read into WebAssembly memory): with the copy going into
    the Cache API the tab peaks at 4,210 MB; plain reads alone 1,890 (WebKit frees the pieces late); plain reads with
    each piece's buffer detached right after it is copied (`ArrayBuffer.prototype.transfer(0)`) 1,168; BYOB reads
    1,202. Two changes: a WebKit without a file keeps no Cache API copy either (the model downloads again next time,
    and the page says so), and `pieces()` detaches a piece the body gave in a buffer of its own once the next is
    asked for, so a fetch without BYOB reads costs no more than one with them. `/memtest/` now says what the browser
    is, the storage it offers and whether the page may open the file storage, the file test says which step failed
    and why, and a "Download test" downloads the phones' 2B into WebAssembly memory through `pieces()` and nothing
    else (buffer-reusing reads yes or no, the pieces counted). At 25 MB/s the plain reads peak at 1,533 MB, detached
    1,040, BYOB 1,042. The user's phone passed the download test (971 MB in memory, buffer-reusing reads, 1,595
    pieces) and still closed the tab at "Starting the model": its Safari has WebGPU, and the GPU switch is on by
    default, so the 2B took the GPU's loading, which holds the file twice (downloaded whole into a plain buffer,
    then its copy on the GPU; and a GPU that fails copies it into the CPU module beside the buffer): 1.9 GB of a
    1,984 MB tab, where the CPU's loading takes 1.2 GB (the 0.8B's two copies are 0.76 GB, so it worked). Since
    2026-11-06 a phone runs a model over 0.6 GB on the CPU whatever the switch says, and the page says why ("no GPU:
    a phone's memory can't hold this model twice, as the GPU's loading needs"); the 0.8B keeps the GPU. The user,
    with the CPU working: "why cant you load it into the gpu piece meal?" So, the same day, the GPU gets the file
    piece by piece (`ChatModel.loadToGpu`): the header comes first and says where every matrix lies
    (`describeFile` in guesser.js describes the blobs without the file), the GPU's buffers are made from that
    (`ChatGpu.create` with no memory), each piece goes into the window or windows it falls in as it arrives
    (`ChatGpu.write`, whole words, the odd bytes carried to the next piece), and only the tokenizer's blobs, the
    file's last 3 MB, are kept in the page. A GPU that won't have the model (no WebGPU, a buffer it refuses) gets
    the same pieces sent on into the CPU module instead, with `gpuError` saying why; a GPU model moved to the CPU
    later (a failed self-check, the switch) reads the kept file, or downloads again (`restream`), since nothing
    of the file is held. The self-test streams the file the same way (`--stream`): the phones' 2B on the GPU
    within 3.6e-5 of PyTorch's logits, the fallback as the CPU before. The phone rule above went with it: a phone
    may use its GPU for any model it lists. The user's iPhone then ran the 2B on its GPU ("it works"), so the
    phone-only file was withdrawn the same day (the user: "the regular 2b on phones"): base.json lists the regular
    2B for every device (the `phones` mechanism stays in the page for a file that may need it again), and a phone
    with the model on its GPU gets the MTP head too. The phone's store is 1,000 MB ("storage: 1,000 MB offered, 3 MB
    used"), so neither 2B is ever kept there; the 0.8B is, through IndexedDB (below).
  - *IndexedDB where OPFS is refused* (2026-11-06). The user's iPhone (iOS 18.7, Safari 26) refuses `getDirectory()`
    from the page and from a worker with UnknownError, "the operation failed for an unknown transient reason", the
    error WebKit's contexts that keep nothing give; the cause on the phone isn't known (not a quota: 3 MB used). So
    `model-file.js` keeps the model in IndexedDB where OPFS won't open: 8 MB pieces keyed `<name>:<index>` and a row
    per file ({ bytes, done }), written as the download comes (each piece gathered whole first) and read back a
    piece at a time into the model's memory, the piece's buffer detached once copied. In the local WebKit's
    no-storage context, 386 MB of pieces write in 0.6 s against the same quota, survive a reload and read back whole
    (`runs/build/q35-sizes/wk-idb.mjs`; the reading held 470 MB of pieces before the detaching). The same `room()`
    rule applies, so the 0.8B is kept on that phone and the 2B isn't.
  - *Documents from replies* (2026-11-06, #49; the user: "it should just show up as a file and they can also view
    it in browser, and just say generating"). A question for a document (`documents.js`'s `documentKind`: a request
    to write, draft, make… a letter, report, CV, memo, minutes, proposal and the like, a spreadsheet, slides or a
    PDF; questions *about* documents aren't) gets its reply as a file: the page says "Generating the Word
    document…" (spreadsheet, slides, PDF) while the reply is written, nothing of its text showing, then the file at
    the top of the reply with its kind, name (the reply's first heading, else the question's words) and size, and
    View, Save and Text. View shows the document in the side panel, which gains a bar with the file's name and a
    Close of its own (a document page has none): a Word document as a page, a spreadsheet as a grid per sheet,
    slides as cards, a PDF as itself. Save downloads it. Text unfolds the reply as written. A kept chat shows the
    file again. Every file is written in the page with no library: `md.js`'s `parse` gives the Markdown as blocks
    (headings, paragraphs, nested lists, code, and tables, which the chat renders now too); `zip.js` writes a zip of
    stored entries; `documents.js` writes Word (document, styles, numbering, tables), the spreadsheet (a sheet per
    table or CSV block, numbers typed, the header bold; the reply's lines when there is no table), slides (a slide
    per heading, what follows as bullets, nested lists as levels; a master, layout and theme of our own) and PDF
    (A4, Helvetica and Courier, wrapped by Helvetica's widths, lists, tables ruled, code on grey, WinAnsi text).
    Checked with Python's readers (python-docx, openpyxl, python-pptx, pypdf in `runs/build/docs-venv`) on sample
    files, besides the unit tests that read the zips back. Not yet: which model each kind of document wants (the
    blind reading of ten document tasks, after tonight's GPU job).
  - *Follow-ups and looks for documents* (2026-11-06). The user asked for a PDF packing checklist for a week of
    camping, then "can you adjust the style of the document to give it kind of a camping theme": the follow-up names
    no kind of file, so it went to the model as an ordinary question, which answered "I cannot directly generate a
    downloadable .pdf file" with design tips for Word or Canva. Now `documentTurn(question, prev)` reads each
    question against the one before it (`documentTurns` over the conversation, also when a kept chat is opened): if
    that one made a document and this one asks to change it (adjust, add, remove, shorten, make it…, put it in…, a
    look or a colour; not a question such as "is there anything I missed?" or thanks), it is that document written
    again (`revise`), as the kind it names ("now as slides") or the same kind. The worker tells the model to write
    the whole document again with the change, and that its colours, fonts and layout are given to it, so it
    describes none. A request for a look (`themes.js`: theme, style, colours, fonts, nicer, more festive…, or a
    colour by name) gets one of nine, picked from its words (camping, hiking, forest: outdoors; beach, sea: ocean;
    recipe, menu: kitchen; birthday, kids: party; Christmas, winter: festive; wedding, formal: elegant; business,
    modern: modern; garden, flowers: garden; autumn, Halloween: autumn), else from what the document is about (the
    request that made it), else modern; "make it blue" (or "green and orange") recolours it, "a different theme" goes
    to the next, "plain" takes it off, and later changes keep it. A first request asks for a look the same way ("a
    fun birthday invitation"); without one a document is plain, as before. The PDF takes the most: the look's
    paper, a frame, its typefaces (Helvetica, Times or Courier, each wrapped by its own widths from Adobe's core font
    metrics, as pypdf carries them), headings in its colour over a rule (dashed for the outdoors), its bullets (pines
    for the outdoors), tables with its header colour and banded rows, page numbers, and the title and the short line
    under it in a banner with a picture drawn in it: mountains, snow caps, a sun and pines (outdoors), a sun setting
    into waves with gulls (ocean), gingham (kitchen), confetti, snow, flowers, leaves, or circles and a stripe
    (modern); elegant centres the title between gold ornaments instead. Word takes the paper, a page border, the
    typefaces, coloured headings with the rule, the banner (a Title and Subtitle style shaded in its colour), the
    bullets and table colours; slides a background, a band along each slide's top and the colours; a spreadsheet
    its header row. Checklists in any form the models write them ("- [ ] Tent", "☐ Tent" lines, "[x]", "✓", in
    tables too) are drawn as boxes, ticked when done, in every kind and plain or not (the PDF had dropped "☐" with
    the emoji). Checked with the unit tests, Python's readers, pypdf in strict mode on every look, and pages
    rendered with pdftoppm and Chromium.
    Colours by part (2026-11-06; the user: "so if i say make the mountains purple it couldnt do that?": it turned
    the whole look purple, as a colour was only ever the look's main one). `colourAsks` reads each phrase of a
    request for its colours (about 50 names, light, pale, pastel, soft, dark or deep before one, and hex codes) and
    the part named with them: mountains, trees, sun, snow, waves, gulls, flowers, leaves, confetti, gingham, the
    stripe, the banner (or sky), the title, headings, text, page, table, lines, frame, icons, bullets and boxes
    ("purple mountains with an orange sun", "make the mountains and trees dark purple", "headings in navy"). A part's
    colour changes only it and keeps the look ("make the sea purple" on a camping document isn't the ocean look), and
    later changes add to it; a colour with no part is the look's main colour as before. Words that are also things
    (coffee, olive, rose, gold…) are colours only for a part or after "make it", "in", "colour" ("a menu for my
    coffee shop" stays as it was). A banner or table header given a light colour gets dark text.
    Printed pieces (2026-11-06; the user: "Create me some wedding invitations for Jayden & Conchita, this does not
    result in a pdf": invitations weren't among the document words). Invitations, save-the-dates, greeting, birthday,
    thank-you and wedding cards, postcards, flyers, posters, certificates, brochures, leaflets, orders of service,
    bookmarks, gift and name tags, menus and announcements are documents: a PDF unless another kind is named ("in
    Word"), in a look of their own even unasked (their words', else elegant: a wedding is elegant, a birthday party)
    and a card layout: everything centred and larger, the content moved into the middle of its page (under the
    banner where the look has one), no page number; Word's paragraphs centred. The model is told to write the piece
    itself in a few short lines (who, what, when, where, how to reply), placeholders in brackets for what isn't given.
    The model chooses the format where the lists name none (2026-11-06; the user: "how are we deciding the format
    the person is asking for", then "lets do 2"). The lists (`documentKind`) catch a named kind or a common
    document word, and missed "make me a handout", "create a worksheet", "make a revision timetable", "is it
    possible to make me a CV?" (a question word first) and anything else said differently. Now, where they name
    nothing and the message asks for something (`mightWantFile`: make, create, write, need, want, design, print…;
    not passwords, slogans, captions or names), the worker asks the model before routing (`ChatSession.formatOf`,
    built as `needsThinking` is): `FORMAT_JUDGE` lists Chat, Word, PDF, Slides, Sheet and Picture with what each is
    for and nine examples, and the first token's logits choose, a file only when it leads Chat by `FORMAT_MARGIN`
    (1). The page hears it (`format`), shows "Generating…" from then, and keeps the choice with the chat
    (`formats`), so a kept chat shows the same files; a picture chosen so is asked of the drawing package with no
    thinking first. On 65 labelled messages (`scripts/format_judge.mjs`, the 0.8B, about half a second a message
    on the CPU): the lists alone 45 right, the judge alone 45, the two 55 with two files where the chat was wanted;
    the lists then took design (it wasn't among the request words), budgets, trackers and rotas (sheets), signs,
    printables and colouring pages (PDF) and "I'd love a picture…", work on text the person has ("make my essay
    intro better: …") stays in the chat, and the two give 62 of 65 with none where the chat was wanted (the same
    messages they were tuned on; a fresh set is to come). The judge leans to Word for anything document-like (a
    sign, a menu, a budget), which the lists now take first.
    Printed pieces however they are asked for (the user: "i have to specifiy as a pdf for it to work"): "Christmas
    card for my grandma", "can you do a…", "can I have a…", "I'd like a…" are requests (a bare one leads with the
    piece; "I got a lovely Christmas card from my grandma" doesn't), any other message naming one goes to the judge,
    whose Word for one is the PDF card, and a question ("what should I write in a Christmas card?") is never judged
    into a file. 70 of 73 labelled messages right, none a file where the chat was wanted. Each kind of piece is told
    what to write (`pieceOf`: a card is a warm message to the person, signed off, with no dates or places; an
    invitation who, what, when, where and how to reply; a poster, certificate or menu their own), its headline as
    the title ("Merry Christmas, Grandma!", where a Christmas card had come back as an invitation with [Date],
    [Time] and [Location]); a greeting line ("Dear Grandma,") stays in the body, not the banner.
    Cards that look like cards (the user, of a Christmas card that came out as a long plain document with ">" marks:
    "what hell is this", "not good enough"). A card or an invitation is an A5 page: its picture across the top 44%
    (for Christmas a wood of evergreen pines on a snowy hill under falling snow and a gold star, `snowpines`; the
    other looks' pictures fill it as they fill a banner), the greeting under it in Times Bold Italic between two
    ornaments, and the message in Times Italic, centred in what is left. Quotes ("> …", and a bare ">" between their
    paragraphs) are quotes in every kind (an indented italic block with a bar beside it in the PDF, Word's Quote
    style, a blockquote in the view), not text with the marks. Checked in Firefox too (Playwright's), from a fresh
    profile: "Christmas card for my grandma" made the card with no errors; the 0.8B's words are weaker than the 4B's.
  - *Documents with a form* (2026-11-06; the user: "how well do you think a document api will work?", then "sure go
    ahead with that. Come up and test and design as many ideas as you can. Pull from examples too"). Eleven kinds of
    document are written as a header of fields (front matter, as blogs and static sites write it) above their
    Markdown, and laid out from what each part is (`forms.js`, `layouts.js`, the PDF's drawing in `pdf-kit.js`, moved
    out of `documents.js`): a **card** folds (A5, two pages: its front the look's picture with the occasion's picture
    at its heart and the greeting under it, its inside the message in italic); an **invitation** (A5) sets the names
    large, the date in letter-spaced capitals between rules, the venue, and the reply and dress at its foot; a **CV**
    has its name and contact (by icons) in a header over a main column of jobs (dates set right) and a side column of
    skills; an **invoice** works out its own lines, subtotal, tax and total, exactly (in pence), whatever its table
    calls its columns; a **menu** centres its courses between rules; a **recipe** sets its facts by icons over its
    ingredients in a box beside numbered steps, tips under; a **flyer** is a headline over the look's picture, its
    details by icons and an action across its foot; a **certificate** is landscape, framed, with the name large, lines
    to sign and a seal; a **letter** is a letter; an **itinerary** is a timeline a day; an **agenda** works out when
    each item starts and when it ends. Each form has fields, the words that ask for it, a look of its own (or the
    request's subject's: a beach itinerary is the ocean look), and the file it is usually wanted as (a PDF; a CV or a
    letter Word, as people edit them; a format named wins). In Word, slides and sheets a form's fields are set out as
    Markdown (an invoice's table with its sums). A reply without a header is made as before.
    What the model is told, and what it is made to write. Told the header with empty fields, the 0.8B wrote it back
    empty (and on a card, "---" for ever); so the note shows an example of the form on another subject (Anna's
    birthday card to her brother Tom), and the engine writes the header's keys itself (`forcer`, through a new
    `force` hook in `ChatSession.reply` that writes text as the thinking's closing words are written): the opening
    ---, each key where the line before ends, the closing --- after the last, and straight after a key no new line
    (a value or "none"). On eight requests in the page, none of the old replies had a header; with the keys written,
    all eight did and laid out (`runs/build/forms/real08b`). The 0.8B still copies the example now and then (an
    invoice's "Mrs Shaw", a flyer's cat Biscuit, a card from Anna) and, thinking first, put a whole message in a
    card's greeting; so forms skip thinking on the 0.8B, and are written at temperature 0.4 at most. A documents
    package for the 0.8B, trained on the teacher's documents in this format, is in the night job of 2026-11-06
    (`runs/logs/docs-pilot.sh`, `scripts/docs_data.mjs`: 664 requests, the teacher's answers kept where they are the
    form asked for, the package against the base on 71 held out, scored for header, type, filled fields, the example
    copied and layout, and drawn side by side in `runs/build/docs/sheet.png`).
    The 2B (thinking first, about a minute a document on the CPU) wrote all eight with the keys written for it, all
    laid out, without copying the example (the invoice to the bakery, not from it; a school bake sale, not the
    example's cat), and with [placeholders] where the request gave nothing (`runs/build/forms/real2b`). Planners
    (meal plans, timetables, chore charts with boxes to tick, workout plans; A4 landscape grids) and business cards (an
    A4 sheet of ten, 85 by 55 mm, with marks to cut by) were added the same night: thirteen forms
    (`runs/build/forms/all-forms.png`).
    A finished document also went from "Generating…" to its text typed out, which then folded away under the file
    (the user: "the text quickly shows then fades away"); now the text goes in folded and at once, and the page test
    looks every frame to see that it never shows.
  - *Changes to a document, checklists, and the model choosing the document* (2026-11-07). The user made a wedding
    invitation and changed it four times ("more maroon", "make the heart black", "make the border red", "make the
    dress code Fancy"), all files; then "Can you move the heart to the bottom" went to the chat (no editing verb
    for moving), where the 0.8B thought 43 s and wrote the invitation's text twice. Now a follow-up that moves,
    places, hides, enlarges or shrinks counts as a change, the icon is a part (heart, icon, logo, emblem, motif,
    seal: "make the heart black"), and a layout knows where its icon goes (`themes.js`'s `layoutAsks`: top, bottom,
    none, big, small; the invitation draws it under the reply and dress at its foot, the card's front any size, and
    where it was moved survives a new look). A change to the look alone (colours, parts, a style, where the icon
    goes; no word that changes what it says: `CONTENT` in `documents.js`) is `restyle`: the page lays the reply before
    out again in the new look without asking the model ("The same document in its new look: laid out again, no model
    needed"), at once, and while the model loads. A change to what it says is written again by the model, and on the
    0.8B without thinking first (a checklist written again for winter thought 2,806 tokens, 31 s).
    The user's "Create for me a camping check list pdf, with a camping vibe and mountains. This is for a school camp"
    came back as camping advice under bullets, and "the formating of the document can be better" and "this is in
    winter so can you give it a more snowy feel" both went to the chat. Now: a request for a checklist (check list,
    packing list, to-do list, what to bring: `isChecklist`) has every bullet given a box whatever the model wrote
    (`boxItems`; not under a heading of things not to bring), a list of four or more short boxed items is set in two
    columns (down the first, then the second, each page's share split), and the model is told to write the things to
    pack or have ready as checklist items under group headings, not a timetable or advice; what is said of how the
    document looks ("the formatting can be better", "this looks bad", "tidy it up": `FEEDBACK`) is a change to it;
    "feel", "vibe" and "mood" ask for a look; winter, snow, ski, frost and alpine are a **winter** look of their own
    (icy blues, the mountains with snow falling over them, a pale sun), no longer the festive red; and "this is in
    winter" (what the document is for) has it written again, not only laid out again. The 0.8B in the page still
    wrote the school camp's checklist as a day's routine (wake up, explore) and didn't add winter clothes when asked:
    the layout is right, what goes in it is the model's (the documents package is the fix being tried).
    **The model choosing the kind of document** (the user: "are we not asking the model what kind of document is
    best?"). Since 2026-11-06 the model is asked the kind of file (`formatOf`: Chat, Word, PDF, Slides, Sheet,
    Picture) where the word lists find none and the message asks for something (`mightWantFile`). Tried: one word from
    21, the six and a form for each printed piece (`ChatSession.documentOf`, `DOC_JUDGE`: Card, Invite, CV, Invoice,
    Menu, Recipe, Poster, Certificate, Letter, Trip, Meeting, Plan, Business, Article, Cover; each label's first token
    its own). Measured with `node scripts/format_judge.mjs <model> --forms` on the 73 labelled messages (the kind),
    the user's 24 design prompts (kind and form; the lists were widened on these, so they flatter the lists) and 30
    fresh requests written after the lists were last changed (kind and form):

    | | 73 labelled | 24 design | 30 fresh |
    |---|---|---|---|
    | the lists alone | 63 | 20 | 13 |
    | the 0.8B's judge alone | 49 (9 files not wanted) | 5 | 13 |
    | the 2B's judge alone | 64 (3) | 12 | 25 |
    | as the page decides now, 0.8B (lists, then `formatOf` where `mightWantFile`) | 69 | 20 | 14 |
    | the 0.8B: lists, then `documentOf` where `mightWantFile` | 64 | 20 | 15 |
    | the 0.8B: lists, then `documentOf` on every other message | 61 (10) | 20 | 20 |
    | as the page decides now, 2B | 68 | 20 | 19 |
    | the 2B: lists, then `documentOf` on every other message | 67 (3) | 20 | 28 |

    With 21 answers the 0.8B says Word to nearly everything; the 2B chooses well where the lists miss (a hen do's
    invite, an award, a price list, the running order for a board meeting, a slideshow for an 80th: the lists found
    none of these, and `mightWantFile`, needing a verb, didn't ask), and says Word to designed pages, which the lists
    catch first. The bottleneck on fresh phrasing is the gate, not the judge. So (the user: "yes") a model answering
    alone (the 2B, the 4B: base.json's `packages: false`) is asked `documentOf` of every message the lists don't make a
    file (about 1.2 s a message on the CPU for the 2B), and the file is made in the form it chose (kept with the chat
    as { kind, form }); the 0.8B keeps what it does now (`formatOf` where `mightWantFile`). The worker decides which,
    from the model it runs, so a question asked before the page knows is decided the same way (the page sends
    `decide` with every message, `might` for the 0.8B's gate). In the page the 2B made "card to say thanks to my kid's
    teacher" a card. The 4B not measured.
  - *The layout schema* (2026-11-07; the user: "we need to create a document schema, for describing layout. Pull 1000s
    of documents from hugging face and parse them, and see if we can regenerate the document from the schema. We then
    need to train packages for all the models on that schema", then, after Claude's pushback that small models can't
    place things on a page (the drawing pilot) and that packages for the 2B and 4B should wait for measurements, "yes").
    `front-end/chat/schema.js`: a document is front matter (type, look, colours, page, font, columns, header, footer,
    backdrop, fit) over Markdown, with blocks Markdown lacks as fenced divs (`::: name`, Pandoc's and Docusaurus's
    syntax): stats, chart (bar, line, pie from a table), callout, columns, sidebar, picture (shape, size, side), split
    (a picture beside the blocks), panel (a coloured panel), quote (a pull quote), fields, signature, contents, action,
    bottom (the page's foot), cover, pagebreak, and footnotes. Nothing in it is a position. `docPdf` flows the blocks
    into pages, columns and a side column; a one-page piece (poster, flyer, invitation, card, certificate) is fitted to
    its page (its type at the largest scale that fits, then its pictures grown into the room left) and centred; `fit:
    N` keeps a document to N pages; words always read on their page (WCAG contrast, a colour too close giving way to
    black or white). The forms (forms.js) stay as they are; a reply in the schema that isn't a form is laid out by it.
    **Word and slides** take the blocks as their own (the user: "Does this extend to slides and docx?"): in Word, tiles
    and fields are tables, callouts, sidebars and panels shaded boxes, a chart's bars shaded paragraphs as long as their
    values (Word's own text, editable), columns a section's, contents Word's TOC field (updated on opening), a picture
    a drawn placeholder, a running header and a footer with the page number; in slides, the title and subtitle are the
    cover and each ## section a slide, its bullets beside or under its block (tiles, bars with their labels, a pull
    quote, a picture's place, a callout, a button). A sheet takes the words alone (`schemaMarkdown`).
    **Round trip** (`scripts/doc_data.mjs` fetches, `scripts/doc_schema.mjs` converts, renders and scores): 2,000 pages
    of DocLayNet v1.2 (reports, manuals, laws, articles, tenders, patents; each box labelled, its text from the PDF) and
    2,000 print designs from Crello (posters, flyers, invitations, cards, certificates, menus, resumes, invoices,
    newsletters, brochures; each element's box, font, colours and text), each written in the schema by rules (reading
    order by columns, a section's level by its size, a table's grid from its cells' lines and left edges, a picture's
    shape, share of the width and side; for designs, a photo under the page a backdrop, a picture down one side a
    split, a coloured shape with words on it a panel, what sits near the foot `bottom`, the largest words the title),
    rendered, and scored against the original: the original's words found on the regenerated page, how far each
    element's words are from where it was (centre to centre, a share of the page's diagonal), the reading order
    (Kendall's tau), and whether one page stays one. DocLayNet, all 2,000: words 90.8% (median 94.4%), place 13.1%,
    order 0.70, one page 1,943 of 2,000 (with `fit: 1`; 816 of 1,152 before it); by kind, laws 95%, manuals 90%,
    patents 83% (their line numbers). Crello, all 2,000: words 92.7% (median 95.8%), place 15.1%, order 0.94, one page
    1,980 of 2,000 (a resume or newsletter with `fit: 1`), after the schema gained backdrop, split, panel and bottom (before them: the photo behind a poster
    became a box beside its words, and the words shrank to fit) and display titles (a poster's "40% OFF" across the
    page). What doesn't come back: text inside pictures (not counted), decorative shapes (the look's own ornaments
    stand in), words set on their side (set upright), a design's own fonts, and pictures (placeholders with the icon of
    what they show). Contact sheets: `runs/build/docschema/sheet-*.png`.
    **Training data** (`scripts/docschema_data.mjs`, `runs/logs/docschema.sh`, `docschema-slides.sh`,
    `docschema-train.sh`): Qwen3-8B writes requests for 42 kinds of document on 48 subjects in six ways people ask
    (1,848, a tenth held out), then each document under the schema's guide (`SCHEMA_GUIDE`, with a filled example: the
    first guide's template lines were copied into documents, "A short subtitle line (optional)"), and the request
    behind each Crello design (back-translation); a second batch of slide decks (eight kinds). Checks (`judgeDoc`): it
    parses, has a title (a letter needn't), lays out, a piece on one page, only known blocks and looks, no positions,
    no template text or scraped "[email protected]", no heading naming a block, nothing of the note's example. Then
    **Claude reads a sample** (the user: "Can you put yourself in there as a verification step"): `review` writes 72–84
    of what passed, as text and drawn; Claude writes `verified.json` (rejected ids, rules found, a verdict), and `build`
    refuses to write the training set without "train". After training, Claude reads the package's and the base's
    documents for the held-out requests blind (`blind`: each pair as 1 and 2 in an order kept in a key Claude doesn't
    open; `unblind` counts the verdicts) before anything is reported. The chat model's note (`SCHEMA_NOTE`, about 1,300
    characters, a filled flyer as its example) is what the package learns with and what the chat will send.
    **What Claude's reading found** (two samples of 96, as text and drawn; `runs/build/docschema/verified.json`): the
    teacher's words were good (coherent, specific, [placeholders] where the request gave nothing) and its blocks
    weren't: it put every block in every document. Tiles of things that aren't figures ("Format: Video + PDF"), a bar
    chart of them, "Label: 12,500 | 2023: 11,200" tiles, charts as "April | 1,200" lines with no table (drawn empty),
    a picture's place in a cheat sheet, a button on a press release ("Discover More"), a sidebar in a product sheet, a
    foot of nothing but "[Company Name] · [Email] · [Phone]" on almost everything (1,716 of 1,991), A4 landscape on
    1,436 nobody asked to turn, "Slide 1:" before slide headings, blocks left open, a deck's schedule repeated in a
    split, a letter's lines to sign after its sign-off, and the guide's example copied for a pottery request ("Clay
    Days", "[price] for six weeks"). Each became a rule (`tidy`, then `judgeDoc`), applied to every document, not only
    the ones read: 1,796 of 1,991 kept (1,603 to train on, 193 to measure it), feet 1,716 → about 465, buttons 1,536 →
    1,023, charts 353 → 243. The reader became lenient where the 0.8B will slip the same way (`tileOf` reads a tile
    however it is written; a chart from "label | value" lines and a "Title:" line). Crello's designs aren't trained
    on: the converter's structure is noisy (a title split across panels, every coloured shape a panel, many designs are
    templates with "NAME: PREP TIME: Step 1:"), so they shaped and tested the schema only. Renderer faults the reading
    found, fixed: a banner's title at display size overflowed it; a pale title on a pale band; a banner's scattered
    picture over the subtitle; a title set on a panel, or under a line above it, read as no title.
    **The 0.8B's package** (`runs/packs-docschema/docschema-r2`: rank 2 on the edited base, 2,000 steps, conversations to
    1,536 tokens, 11 minutes): test perplexity of the teacher's documents 4.42 → 2.51 (−43%). On the 235 held-out
    requests (the teacher's tenth, its decks' tenth, the user's 24 design prompts), both told the schema
    (`SCHEMA_NOTE`): documents fit to use (`judgeDoc`: parses, lays out, known blocks and looks, no example copied)
    233 of 235 with the package, 17 with the base alone (the base invented looks 111 times, wrote no header 63 times,
    copied the note's "Summer Fun Run" 38 times, and often looped: `::: fields` / `::: action` dozens of times, a
    film programme's "Film Screening" ten times). Claude's blind reading of 40 pairs (each request's two documents as
    1 and 2 in an order Claude didn't see; `blind/verdicts.json`): the package's better 37 times, the base's 2 (an
    invoice in plain Markdown that read better than the package's, which listed its fields twice; a formal letter
    with the address, date and subject a letter needs), the same once. The blinding was partial: the base's
    copying and looping were easy to tell. On the user's 24 design prompts all 24 were documents and laid out
    (`runs/build/docschema/bench-pack/sheet.png`: tiles and charts in the reports, the Art Deco gala in gold and black,
    a 70s poster), but the package ignores specific asks: two columns, landscape, a 90×55 mm card, three themes; and
    the schema has no drop cap or vertical text. Mistakes of fact remain the 0.8B's (a pottery worksheet fires clay in
    an oven at "550–600°C"). Not released. On this computer the chat asks in the schema with `?schema=1` (2026-11-07,
    the user: "is it on local, can you give me an example"; `SCHEMA_ON` in `chat-app.js`, kept in the browser's
    `chat-schema` until `?schema=0`): the ask carries `document.schema` and no form, and the worker gives `SCHEMA_NOTE`
    (the looks named where the model answers alone, since the 2B and 4B made them up); without the 0.8B's package
    published, the 0.8B writes in it badly (17 of 235 fit to use), so it is for the 2B and 4B. A page test
    (`?schema=1 asks for documents in the layout schema`) checks the switch with the stand-in model. Run for real
    (the 4B in headless Chromium, Think off, "Make a one-page Q3 report for my bike shop, Spoke & Chain, as a PDF…",
    `runs/build/docschema/local-4b`; 681 and 848 tokens at 12–17 a second), the page's faults it found were fixed: a
    chart closed before its table (`::: chart bar | Title |`, `:::`, the table) drew empty axes and now takes the table
    after it (an empty chart is left out, an opener's trailing `|` dropped); a first row named "Total revenue" was
    drawn as a totals row (only the last row is now); a column of changes in a chart ("Variance", "vs Target") was a
    series (now left out where other series remain); tiles written "Value | 84% | Label: Target Achievement" were
    labelled "Value"; "⚠️ Below Target" and "Missed Target" weren't coloured as statuses; and "one-page" in the request
    ran to three pages: a page count asked for ("one-page", "two pages", "a one-pager") is now the PDF's `fit` unless
    the header gives one, its pictures shrinking to a fifth before the type does. The 4B's own faults stay its own:
    Q3 as September to November, "engine rebuilds" at a bike shop, 15 new customers against 40 "On Track", a
    Download button in a PDF.
    **Designs tested as a person uses them** (2026-11-07, the user: "test it like a human would, then if you find an
    issue make a test then fix", "I expect high quality", "this is mostly just for designs, ask follow ups and see if
    it follows instructions"). `runs/build/docschema/local-4b/human.mjs` drives the chat in headless Chromium with the
    real 4B (Think off; `?schema=1`): each conversation a new chat, each message typed, the file saved, View opened,
    the reply's text kept; `turns.mjs` makes a run's turns again with the page's code as it stands, `shot.mjs` a deck's
    view. Six conversations a round (a jazz poster, a unicorn invitation, an Italian menu, a certificate, a yoga flyer,
    a pitch deck), each with three to five follow-ups (colours, a date, an added line, a page size, a bigger title,
    details moved, two columns, no picture, a dark theme, a slide added), four rounds (`d1`–`d4`), every file read:
    - *The page.* A follow-up about thin content ("its kind of light on information") wasn't taken for one: the model
      wrote the deck again as text with its blocks empty (`THIN`; and a schema reply after a document is a file
      whatever the lists say). Content written on the `:::` line ("::: stats (- 60% | Brown Material)") was lost;
      a block closed before its content ("::: callout tip | Dress code", ":::", the words, ":::") was drawn empty;
      empty boxes, charts and style-only blocks ("::: colour palette") are left out. A section was a slide per block
      (six became eleven), two headings in a row an empty slide, tables bullets: now a slide a section with real
      tables (PPTX `a:tbl`), text shrunk to 72% before a slide is split, a button a line. Columns put the third of
      three items on a page of its own (a poster then shrank to nothing), split a list item, and the foot overlapped
      the deeper column. Every follow-up turned the model's look into the page's default: the page's look replaces
      the model's only where the person named one (themes.js's `named`); "The Blue Room" was a colour; "gold text"
      was new words, sent to the model, which wrote the poster four times. "Make the title bigger", "move the details
      to the bottom", "put it in two columns", "make it A5 landscape", "remove the picture", "use a dark theme",
      "green and white" and "make the border green" did nothing or half: the page does each now (layoutAsks: title
      size, details, pictures, columns, page; `nopics`, `dark`, a white page, a frame). A design's picture was a pale
      box with a stray icon (a torch for "a dimly lit room", a bed for "room", a bulb for "in the background"): now an
      emblem in a ring, the subject's icon first. Menus are set as dishes with prices (`menuItems`), signatures side
      by side, a title without a word alone on a line, the banner as tall as its lines, a deck untitled by the model
      titled and named from the request.
    - *The note.* The 0.8B's SCHEMA_NOTE is a shorthand the 4B copied; a fuller note with an example of each part had
      its values copied ("colours: navy and gold", "page: A5 landscape", "Dress code: Smart casual"); one of every
      kind in slots made an invitation without a title and a menu without the prices it was asked for. So a model
      answering alone is shown the shape of the one kind asked for, in slots (`schemaNoteAlone`; the page sends
      `what`), with the looks described; unfilled slots are dropped, filled ones unwrapped. A follow-up's change is
      said again in the note: "add a line saying featuring the Sam Okafor Trio" came back unchanged before, done
      after. Writing stops where a second document begins (the 4B wrote its poster five times, each with a header).
    - *Later rounds* (`d4`–`d6`: a wedding invitation, a garage sale flyer, a Christmas card, a water-cycle deck for
      year 5, a business card, a lemonade sign, then four with Think on). "More minimal" turned an elegant
      invitation modern (now the same look without pictures and frame), "change the font to serif" and "use black
      and white" did nothing (a typeface and the plain look are the page's now), "make it bright yellow" showed no
      yellow (one light colour is the page now), "make it less red" made a card redder (`less`), "make it more
      colourful" kept the model's look, "make the name bigger" went to the model as new words, and "add a picture of
      a lemon" came back unchanged (the page sets the picture's subject; a fruit icon). A business card got the
      report's shape on A4 (its own shape and size now). The model wrote requests into the document ("A bright
      yellow background for high visibility", "A list of items for sale: …"), the note's rules under a card and a
      sign, style notes ("Background: …", "Paper: 5.5x7.5 inches") and a paragraph describing the card's design, a
      box-drawn line under a title (printed "?????"), slot words as text, and its poster five times over: each is
      left out or stopped now, and a change to a document is asked without a skeleton. Menus are set as dishes in
      Word too (a dotted tab to the price).
    - *Think on, and the 2B* (`d6`, `d7`). With Think on (a desktop's default) the 4B's thinking ran to the 3,072-token
      cap before nearly every design, about three minutes for 140 words, and 178 s before adding a school's name to a
      poster; its designs without thinking were as good. A document now thinks 1,024 tokens at most and a change to
      one doesn't think at all (on every model; a page test reads what the page asks). "Make it look vintage" went to
      the model as an edit (a look now), a rewrite that lost its header's type was laid out as a report (the kind
      asked for now), a deck's cover was gold on gold (its ink reads on its banner now), a checklist or menu "put in a
      spreadsheet" was a column of lines (a table now), and a Text view showed the schema's header and `:::` lines
      (the words now). The 2B is three to ten times as fast (5–17 s a turn) but follows the slot note less: it kept
      values in their slots' brackets ("type: <invitation>", "Time: <3:00 PM>"), left slots unfilled and invented a
      date against the request; the page now tells a filled slot from an unfilled one, but its content wants the
      documents package the plan gives it.
    - *New kinds* (`d8`: a lost-dog poster, a fishing birthday card, a concert programme, a recipe card, a first aid
      certificate, a book club newsletter, Think on, capped). A concert programme was a Word report of placeholder
      tiles (a programme is a printed design with a running order now, and "write a program in python" no longer
      made a Word document), a recipe card's ingredients were tiles and its baking time a chart (recipe, letter and
      invoice shapes now; every form has one), "a brown labrador" made a poster brown (a colour said of a thing isn't
      the design's), a lost dog had "Price: Free", "make the ingredients a checklist" came back unchanged (the page
      boxes a section now), "make the phone number bigger" had no effect (details sized), a certificate's name was
      barely bigger than its words (set large in italic after "Presented to"), a newsletter was all "[Title]" and
      "[Author]" (only personal details are placeholders now), and parts of the model's own naming ("::: Member
      Attendance") lost their names (kept as small headings).
    - *Those kinds again, and one flyer changed ten times* (`d9`, `d10`). The 4B changed the phone number it was
      given ("Call 0400 242 334" for 0400 222 333: a number or email the request gives is the document's now),
      appended a jumble for "add an interval after the third performance" (the page puts an item at a place in a
      list), sent a certificate back unchanged for "add a signature line for the instructor, Dana Wu" (the page adds
      signature lines, and they add up) and a recipe's method and checklist lost their numbers and boxes on a
      centred card (set as a left-aligned block in the middle). A change that comes back unchanged now says so under
      the file. On the bake-sale flyer every one of ten changes held through the rest (colours, a list, a bigger
      title, a picture, a day, details moved, A5, a serif, the picture removed): two went to the model, eight the
      page did in a second. "Undo that", "change it back" and "go back to how it was" now take back the last
      change (they were answered in the chat, or kept the change), and "put a picture of mountains in the
      background" puts one behind a poster.
    - *Tickets, name tags, charts, letters and a CV* (`d11`–`d13`: a gig ticket, conference name tags, a chore chart,
      a fun-run sign-up sheet, a reading deck for an assembly, a cover letter, a barista's CV). "Design a ticket" was
      answered in the chat and a ticket the model called a poster was laid out on A4; name tags were a conference
      poster with none of the names (a tag each now, in the PDF, Word and slides); a chore chart's and a sign-up
      sheet's tables without bars at their ends were printed as text, and a sign-up sheet's three placeholder rows
      became blank rows to write in; a small design with more than its page holds moves up a size rather than onto a
      second tiny page. In a deck, "add a slide about choosing a good book after the second slide" was taken for a
      list item (the model's now), "remove the last slide" and "change the title to …" are the page's, and "make the
      text bigger" sets the slides' words larger. The cover letter was in the party look ("Bright Studio" read as
      bright: a describing word in a name isn't the subject, and a letter, CV, invoice or agenda keeps its own plain
      look), under a banner titled "Cover Letter Application" (a letter has no generic title), with notes on its
      type, size and colours under the signature, a made-up street, phone, email and a 2023 date: made-up contact
      details become placeholders unless the conversation gives them (then those), and the date is the day it is
      written. The CV's "::: Contact Information :::" printed its details as loose lines (a block named between
      marks is opened by them; its details go under the name, each "[placeholder]" named by its key).
    - *The deck again, a lost cat, a wedding and a food truck* (`d14`). The slide was added where asked, but the 4B
      wrote the deck again under a bare `---`, so it was laid out as plain Markdown and "remove the last slide" and
      "make the text bigger" did nothing: a rewrite that loses its header now keeps the one it rewrites
      (`withHeaderOf`). "Make the title red" left a poster's title black (a title without a banner was drawn in the
      headings' colour; it has its own now, in the PDF, Word and the view), and "put the phone number at the bottom in
      big text" enlarged the details, not the "Call 0400 111 222" the model put at the foot (a contact line is sized
      where it is). The wedding invitation's title, "You Are Invited to Celebrate the Marriage of Sarah and James", ran
      off both sides of the page in every look (a long title's display size was forced up to the usual one; it wraps
      at that size now), and "make the names bigger" went to the model, which moved the names into a small subtitle
      (the names are the title's size now, the page's). Made-up web addresses, a seven-digit "555-0199" and bare
      "[placeholder]"s became "[website]", "[phone]" and "Call [phone]"; only in a printed piece, a letter or a CV,
      where the details are the person's own (a report's helplines and sources are real). Every other follow-up held:
      a reward added, the names bigger, navy and gold, an RSVP line, a vegetarian section, A5, a yellow background.
    - *A dinosaur party, a yoga flyer, a certificate and a science fair* (`d15`), with the 4B's choice of look read
      against every round's: it chose Christmas for a science-fair certificate, a December unicorn birthday and a
      charity fun run, art deco for a primary school's reading assembly and a science fair, autumn for a November
      newsletter (spring here) and a garden for a dinosaur party. A look of an occasion or era (festive, art deco,
      winter, autumn) now needs the conversation's words (`lookSuits`), and a subject's (garden, ocean, outdoors,
      kitchen) gives way where the request is about another (`lookFor`); a lemonade stand's kitchen stands. "Make it
      calmer looking" went to the model, which wrote "look: calm, serene, soft", laid out in the default navy: calmer,
      softer, muted or pastel is the page's now (the look's colours greyed and lightened, `soft`), and a rewrite's
      made-up look keeps the one before. "Make the price stand out more" came back unchanged (a detail asked to stand
      out is set large, bold and in the accent colour, in the PDF and Word: `stress`), "move the date to the top" went
      to the model, which dropped the details' names (the page's, where no new value is given), a time's colon split
      "10:00 AM" into a key and a value, the note's look description ("outdoor: camping, hiking, yoga") was printed
      before a second header, and a certificate was portrait with a made-up 2023 date (an award certificate is
      landscape and dated today, a long one with tables stays portrait). The dinosaur party's five changes all held.
    - *A guitar school, a café menu, a water deck and a 30th* (`d16`; 13 of the 16 follow-ups were the page's, all
      held). "Put it in two columns" on the menu left the second column empty (a page's columns only filled one after
      another; a piece's are balanced now, each section kept whole), "add (GF) after the gluten-free dishes" put the
      marks after the prices, which fell into the descriptions (marks go by the name), "(555) 123-4567" became
      "([phone])", "add a slide with a chart of where household water goes" came back as bullets of percentages
      (drawn as a chart where one was asked for; the 4B's add to 115%), "add a picture of a guitar" drew a music note
      (a guitar icon), a tap slide had no icon and "The Power of Simple Habits" a battery. Found by the regression
      check: a 2B "service ticket" was laid out as an event ticket on a postcard (a service, repair or job ticket is
      a document now).
    - *A garage sale, a recipe card, a pitch deck and a school newsletter* (`d17`). Read before the model was asked:
      "double the quantities" wasn't a change to the recipe card (answered in the chat, the card's look lost after
      it; scaling a recipe is a change now, and the 4B doubled every quantity and the servings), "swap slides 2 and 3"
      went to the model (the page's now, in order with slides taken out; and "delete slide 2" had counted from the
      first slide after the cover, unlike the view), and a light blue background was a mid blue. Then: "All items are
      sold as-is" was folded into the list of what's for sale (only items indented under a detail join it), words
      asked "in small text" were the usual size (those words are set small), the garage sale's emblem was a cooking
      pot from its picture's "kitchenware" (a price tag; a title's particular subject before a picture's list),
      "add a picture of cookies" drew a birthday cake and pushed the recipe card's method onto a second page (a
      cookie, as a small emblem, the card kept to one page), "make the headings orange" came out black on the
      cream deck (an asked colour is darkened only as far as it reads), and "put it in two columns" did nothing to
      the Word newsletter (Word gets the columns from the first heading on, and its view). A dinosaur party now has
      a dinosaur, and the 4B's garden for it gives way to the party look even where "dinosaur theme" named a look.
    - *Forty common follow-ups read through the page, and the 2B* (`d18`). Reading forty design follow-ups through
      `documentTurns` before any model ran found "make everything bold", "underline the title" and "reduce the
      spacing" answered in the chat (changes now), and "a darker blue", "a fancier font", "make the title all caps",
      "printer friendly", "make the entry fee stand out", "make it brighter", "make the headings smaller" and "remove
      the subtitle" sent to a model that can't do them in the schema (the page's now). The same reading of each round's
      scenarios found "make it A6" set on A4, "add the coach's signature line, Coach Dana Wu" sent to the model, and
      "make the name bigger" on a certificate enlarging its title rather than the recipient. The 2B (5–17 s a turn)
      then: a Christmas look for a library book swap, a sign-off written in its slot ("<Jo>", dropped as unfilled), an
      A6 card whose picture ran off the page (a piece's first item in a frame was placed whole past the foot and the
      fit never saw it), a meal plan's first column squeezed to a third and set tiny, "make the headings blue" with no
      headings but a table's, the note echoed in backticks, "a page size of A4 is recommended", and Mia signing her
      own certificate: each the page's to fix, and fixed. It didn't make the meal plan vegetarian (the model's: the
      documents package is for it).
    - *More follow-ups read through the page, and an essay* (`d19`). Two more readings (thirty follow-ups on a deck and
      a report, twenty-eight on an invitation and a menu) found "number the headings" and "mark the spicy dishes"
      answered in the chat, "use bigger fonts" doing nothing (the plural), "make it double spaced" impossible (line
      spacing is the page's now, in the PDF and Word), "move slide 4 to the end", "remove the pictures" on a deck,
      "change the background to dark", "make it rustic", "make the font cursive", "make it smaller" (a page size
      down), "make the text darker" and "watercolour" sent to the model, "remove the date" hiding every detail, "use
      Times New Roman" changing the look (its "New" read as "a new look") and "give it a new look" doing nothing (now
      the next look that suits). With the 4B: a university essay of a thousand words with a clear argument, but with
      tiles and a bar chart of figures it made up and no references (an essay is prose now, with its own note: a
      conclusion and references, only known sources or [source]); when asked, it invented its references (one dated
      "(22022)"). The Word view showed none of the page's own changes (numbered headings, a section moved, a subtitle
      removed) and printed a title's "=====" underline: it, and the Text view, are written from the document as the
      page has it now (`docMarkdown`). A deck's "make the title all caps" didn't reach its slides, and its last slide
      listed the 4B's design notes as bullets ("Color Palette: Gold, deep red, and cream"). The ticket and the bakery
      flyer held every change.
    - *First requests, CVs and letters read through the page, and the essay again* (`d20`). Thirty first requests:
      a price list, a jar's label, a gift tag, a door hanger, a book cover, an infographic, a calendar, a packing list,
      a quiz or score sheet, an award and a seating plan weren't taken as documents by the page's lists (they are
      designs now, each its own shape), and "a programme for Greenfield High School's graduation ceremony" was a Word
      report (a programme for any occasion is the printed one). On a CV and a letter: "put education first", "move
      the skills section to the top" and "remove the references section" went to the model (a section named is the
      page's to move or take out), "change the font to Arial" set a serif, "make the section headings smaller" went to
      the model, and "make it a pdf" had the model write the letter again (the same document as a PDF or in Word is
      laid out again). "Add the national anthem after the welcome" is placed after the item named where the model
      leaves it out. The 4B's essay under its own note: a conclusion and references (one real-looking, one
      [source]), prose a first-year marker would accept, but in the party look (an essay is plain now unless asked),
      1,068 words of the 1,500 asked (said under the file now), and with errors of fact the page can't catch
      ("Germany ordered France to declare war on Germany", a "1912 Anglo-Belgian treaty", a quotation attributed to
      A.J.P. Taylor that looks invented).
    - *A part rewritten alone* (`d20`, continued). Asked to "make the introduction state the argument more clearly",
      the 4B wrote the whole 1,334-token essay again, word for word, in three minutes. A change aimed at one part of a
      long document (its introduction, its conclusion, a section named: "expand the militarism section", "the section
      on colonial rivalry") now asks the model for that part alone, shown as it stands, and the page puts the rewrite
      back where it was (`partOf`, `withPart`; documents of 350 words or more). Also from `d20`: "Campus" drew a tent
      for a university open day (a graduation cap now), "type: modern" on a résumé lost it the CV's plain heading (a
      look's name is no kind), and a graduation programme sat in small type at the top of an empty page (a programme
      is a printed piece).
    - *Parts in the real page, and sections that aren't there* (`d21`). The 4B's next essay had no section headings
      at all, so the introduction couldn't be found and it was written whole again (94 s; it did change): an essay
      in plain paragraphs now has its first paragraph as its introduction and the one that concludes as its
      conclusion. "Put the recommendations first" and "remove the conclusion section" on a report with neither did
      nothing, silently: a section asked for by name that isn't there is said under the file. "Remove slides 5 and
      6" and "change slide 2 title to …" are the page's. The beach clean-up poster (a turtle now) and the vegan menu
      (two columns, "(GF)" by the names, the prices standing out) held every change.
    - *Part rewrites live, and casual asks* (`d22`, `d23`). In the real page with the 4B, "make the introduction
      state the argument more clearly" came back as 142 tokens in 37 s (the whole essay had taken 94 to 185 s), a
      clearer thesis ("This essay argues that…") with the rest untouched. "Make the conclusion stronger" then lost the
      essay's references (a plain "References" line counted as part of the conclusion; it ends a part now), and "add a
      counterargument section before the conclusion" was taken for a conclusion rewrite, so the counterargument
      replaced the conclusion (an addition is the whole document's change now). A reading of casual asks found "too
      plain" choosing the plain look and "I don't like the green" making it green (both the other way now), and "make
      it pop", "jazz it up", "tone it down", "bigger pic", "everything is too small", "easier to read", "put the phone
      number in bold" and "can the title be on one line" sent to the model or answered in the chat (the page's now).
    - *The kinds the lists missed, made* (`d24`: a jam label, a price list, a book cover, a seating plan, an
      infographic). With only the shape of a card or a poster to go on, the 4B wrote the jam label as a greeting card
      ("Dear Friend, … With all my love"), the novel's cover as an event poster (a date, a venue, a price), the
      seating plan as a grid of guest groups against tables ("Left Side", "(3)") with a guide to using it, and the
      recycling infographic as an event poster in a 1920s look ("When: Every Sunday", "Where: Your Home Kitchen";
      its type "artdeco (1920s, galas, jazz)", the note's description). Each has a note of its own now (a label: what
      it is, who made it, a few details; a cover: title, author, picture, tagline; a seating plan: a section a table
      with a line a seat; an infographic: a few points and a tip), a label its own small page, a seating plan its
      tables three to a row on a landscape page with lines to write names on, and a lighthouse its icon. The price
      list was good; its "::: contact" sentence was being dropped since "contact" became a details block (kept).
    - *The new notes in use* (`d25`). With their own notes the 4B wrote a real jam label (name, maker, date, weight
      and ingredients as placeholders), a real book cover (title, author, a picture of a lighthouse in fog, "The
      light never lies."), a real seating plan (six tables of eight) and an infographic of three points and a tip.
      What the page still had to mend: a slot filled after its own words ("<a short line: Made by Nonna Rosa>", "a
      line under it: The Grand Ballroom"), "[weight placeholder]", 48 invented guests (names the conversation
      didn't give are lines to write on), and the infographic laid out as a short report at the top of a plain page
      (a printed piece now, in a look with pictures).
    - *Casual asks live* (`d26`). "Too plain", "tone it down a bit", "I don't like the pink", "make the time stand
      out", "jazz it up", "everything is too small" and "put the address at the bottom" were all the page's and did
      what was asked. "Bigger pic" on an invitation turned its emblem into a pale box with a small icon (the emblem is
      larger now), "can the title be on one line" left it on two (it is sized to fit one now, its banner too), and a
      coding club's emblem was a star (a laptop now; not for a dress code). University writing (a literature review,
      a dissertation chapter, a reflective journal entry, an annotated bibliography, a policy brief) was answered in
      the chat; it is made as a Word document now, the reflective pieces as essays.
    - *The new notes on the 2B* (`d27`). The 2B (5–12 s a turn) rewrote an essay's conclusion as a part (135 tokens)
      but ignored the label's note (a long product sheet with no header), copied the book cover's note back with
      every slot unfilled, and filled the seating plan with "<Guest 1>" slots. The page now gives a reply asked in
      the schema without a header the kind asked for (the seating plan was laid out as plain Markdown), turns
      "Guest 1" seats into lines to write on (shown as a rule in the words views: underscores were Markdown's
      emphasis), reads a header of type and look lines without its `---` (it was printed), treats a slot "filled"
      with its own description as unfilled, and says when a reply is the note's outline written back unfilled.
      The 2B needs the documents package for these kinds.
    - *A cover letter, a tutorial deck and a CV again* (`d28`). The letter kept the given phone, put placeholders for
      the invented street and email and dated itself today, but its made-up "London, SW1A 1AA" and "United Kingdom"
      stayed under [address] (a made-up address's town, postcode and country go with it now, UK and Australian
      ones too). The CV printed "Header: Minimalist, dark grey" and "Footer: Contact details placeholder" (design
      notes, left out now). The deck's slides of six two-line bullets were split with half the slide empty, two of
      them onto a slide holding one bullet (room for 12 lines where no icon stands by the words, and never a slide
      for one bullet; the hiking fixture showed a slide with an icon needs the narrower width counted).
    - *More phrasings* (`d29`). Read first: a café's specials board with pumpkin soup took the autumn look (food's
      now), "make it look like a chalkboard", "make it beachy" and "make the text huge" went to the model, "add a
      photo of us" asked for a picture of "us", and "colour code the subjects" changed nothing silently. In the real
      page afterwards every follow-up of the three conversations was the page's and held: a chalkboard board with
      its prices standing out, a beachy save-the-date with people in its emblem and the names bigger, an office door
      sign in huge red type.
    - *Brochures* (after `d29`). A tri-fold brochure was laid out as a one-page poster and "make it a tri-fold" or
      "fold it in three" went unread: a brochure has its own note (a cover, panels, how to reach it) and is three
      panels across a landscape A4, its cover picture in the first panel (across the page it pushed a panel onto a
      second page). A slide's room counts the icon beside its words (`d28`'s hiking fixture).
    - *A dentist's tri-fold, a school newsletter, a money deck* (`d30`). Every follow-up was the page's and held
      (teal, bigger headings, two columns, numbered headings, slides 5 and 6 removed, slide 2 renamed, brighter).
      Looking at the brochure: its three sections went into two panels and the third stayed empty (columns that all
      fit were filled greedily; they are cut now so the tallest is as short as can be and then the columns as even
      as can be, `evenCuts`, which also evened a poster's two columns of list items, 4 lines and 1 before, 2 and 3
      now), the 4B's `::: Text` was printed under a heading "Text" (a block named text, body or content is its
      words alone), the photo's frame drew a lightbulb from the description's "soft green background" and the
      family it mentioned rather than the dentist (a tooth icon, the title's particular subject first in a frame
      too), and the garden look's flowers were stacked in the margin by the title, the rest of the band empty (the
      art keeps off the title's own width, not the band's).
    - *A careers fair poster, a concert programme, a Thai menu* (`d31`). Read first: "make the section headings gold"
      and "put the prices on the right" went to the model, "make the prices gold" recoloured the whole look, "use a
      more elegant font" swapped the look for the elegant one (its colours and pictures gone), and an interval asked
      for in a running order written as a table was lost. In the real page afterwards: once the details were bigger
      the key "Number of Employers" ran over its value (a key longer than its column wraps in it), the fair's
      picture was a gift ("representatives" holds "present"), the interval was numbered 4 with the acts after it
      renumbered (a break in a numbered running order splits the list, the acts numbered on, both halves set at the
      whole list's width), the programme was dated "June 15th, 2024" (an event's year gone by that the person didn't
      give is left off), and the gold section headings turned every dish name gold (dish names keep the look's
      heading colour). A picture's icon is chosen the same way in the PDF, Word and slides now (`pictureIcon`).
    - *A research poster, a study planner, a tutorial deck* (`d32`). "An academic research poster for my honours
      thesis… with introduction, methods, results and conclusion" came back as an argumentative essay ("This thesis
      argues…", "Critics might argue…") with none of those sections: "thesis" made it an essay. A research poster is
      its own kind now (`whatOf` → research, before the essay's words): a skeleton of introduction, methods (a list),
      results (figures only where given, else `[figure]`), conclusion and references, three columns on A3 landscape,
      flowing rather than set as an event's poster, its words as large as fill its one page. Read first: "make the
      results section stand out" went to the model (the section is set in a tinted panel now, also "highlight the
      methods section", "put the conclusion in a box", "make the key findings section pop", which no longer makes
      the whole look loud), and "make the titles bigger" on a deck went to the model and slides ignored a heading or
      title size anyway (both now, in the file and its view). In the real page: the planner was fine but "use pastel
      colours" gave a slate banner (pastel is light tints of the look's own hues now, dark words on them), and a
      deck's cover title of two lines with a subtitle of two ran off the top of its slide in the panel's view (the
      band grows with its words; a browser test, `e2e/doc-views.spec.mjs`). Then (`d33`, read first): "add a
      signature line for the instructor" with no name went to the model (the role under a line now), "make it A1
      portrait" lost its A1 (A0 to A2 are pages), and "make it more colourful" turned a science fair poster into the
      party look (more colour on its own look).
    - *The research poster again, a science fair poster, a first aid certificate* (`d33`). With its own skeleton the
      4B wrote the poster's introduction, methods, results, conclusion and references, but signed it "Dr. Sarah
      Chen; University of Sydney" (an author line naming no one the person did is `[Your Name], [University]` now),
      on A1 it filled only the top half (the fit goes further on a larger page), and a picture asked for went across
      the page above the columns, half of A3 (a research poster's opening blocks go into its columns, as a
      brochure's). "Methods" fell back to the kitchen look's pot (a flask; a recipe's "Method" keeps the pot). The
      certificate's 4B wrote "Dr. Aris Thorne" and "Chief Instructor, Emergency Response Academy" as two signature
      lines (a role written apart goes with the name before it; the startup one-pager's "Founder & CEO" too), and
      in the page a signer the person never named is left off, the role under the line. `turns.mjs` passes the
      conversation now, as the page does: which showed "make it more colourful" in the conversation turning the
      model's kitchen look into the party look (style words don't pick a look's topic). Read first: a report's "add
      a table of contents", "add a cover page", "add page numbers", "put the references on a new page", "justify
      the text" (not taken as a change at all) and "centre the title" went to the model; all the page's now, with
      "put the details in a box" (the details in a tinted panel).
    - *A report with references, a trivia flyer, a history deck* (`d34`). Every follow-up was the page's. The report
      "with references" came back with none and invented figures (the note asks for a References section where the
      request does: the worker's schema note is `schemaDocNote` in schema.js now, and tested), so "put the
      references on a new page" found nothing and said so; its Word view showed neither the table of contents nor
      the justified text the .docx had (the view and the words show the contents, a page begun anew as a rule, and
      justified text; Word's Normal style is justified where asked; "number the slides" puts the numbers in the
      .pptx). The flyer was right through four follow-ups (the date standing out, the details boxed, a darker
      purple, the title on one line, the festive look the model chose for a trivia night replaced); its emblem was
      the moon of "Night" (trivia and quizzes are a lightbulb). Colours as people say them (read first): "sage green
      and cream" was sage, then green, the cream lost (two-word names, and a light colour after another is the
      page's), "make the names gold" recoloured the look (the names now), "use a script font for the names" went
      to the model. Not done: "add a timeline slide" gives a slide of dated bullets, as slides draw a timeline;
      a timeline of years (not months) would need the timeline block to read years.
    - *The report again, a wedding invitation* (`d35`, and phrasings read first). With the note asking for them the
      report ended with ## References, but made up ("Smith, J. (2023)…"): a document that cites sources says to
      check them, when written or when its sources are asked about (`citedOf`; a page test). The invitation said
      "Sunday, 12 April 2027", a Monday (a weekday beside a full date is the calendar's now; two regression fixtures
      had wrong weekdays too), headed its `::: RSVP` "Rsvp" (acronyms kept), and drew the elegant look's star (a
      wedding is a heart). Found reading phrasings: **a look's own change asked first did nothing** on a document
      whose model chose its look: "make it dark", "make it elegant", "make it calmer", pastel, a font, minimal, "remove
      the pictures", "less blue" were laid out again unchanged, the page saying they'd changed (only colours, parts
      and moves counted as asked; they held only after one of those, which is why the rounds before missed it). A
      test now makes every restyle of a list of asks, asked first, on a poster, a report and a deck, and fails on
      any that changes nothing; it also found that slides drew no border asked for and a poster's text didn't go
      smaller. "Make the masthead bigger" is the title's size.
    - *Look changes asked first, live* (`d36`: "make it dark" on a book club poster, "use pastel colours" on a café
      menu, "make it elegant" on a thank-you card, each first). All held in the real page. The poster's emblem was a
      torch, from the picture's "warm glow from a lamp" (a title that names books, a library or reading gives the
      picture its book first; "Learn to Surf" stays the surf's). Word now honours the title's and the words' sizes
      ("make the title bigger" changed nothing in a Word report; the restyle test covers a Word report too). Read
      first: "put a unicorn picture at the top" was taken for a section called "a unicorn picture" (a picture of one
      now, where pictures go; there's no unicorn icon, so it shows the look's own), and "put the title slide in dark
      blue" turned the deck dark ("dark blue" is a colour). The heavy check after: nothing got worse.
    - *A spelling bee certificate, a unicorn party invitation, a netball newsletter* (`d37`). "Add a gold seal" (an
      emblem in the gold asked for), "make the border thicker" or "thinner" (its weight), "make it fancier",
      "posher", "classier", "more glamorous" (the elegant look) are the page's now, read first; in the real page the
      seal, the heavier border and the certificate dated today held. The invitation showed the weekday fix going too
      far: the person wrote "Saturday 14 March 2027", a Sunday, and the page corrected their own words; now their
      words stay and the clash is said under the file ("14 March 2027 is a Sunday, not a Saturday: say which you
      meant"); the model's own wrong weekdays are still put right. "Put the title slide in dark blue" on the Word
      newsletter turned it into a deck (a slide named isn't asking for slides). Last phrasings read: "make the
      prices bigger" (the prices larger, as standing out) and "put the date under the title" (the title went to the
      bottom; the details go to the top now, the title stays). The heavy check at the end: nothing got worse.
    - *Fonts of their own, and three arrangements* (2026-11-07, after the user asked whether the style was improving
      and I said the documents still read as one template in different colours: "do 1 and 2").
      **Fonts** (`chat/doc-fonts.js`, `chat/fonts/`): DM Serif Display, a high-contrast display serif, for the titles
      and headings of the elegant, festive, art deco, garden, autumn and kitchen looks, and Great Vibes, a formal
      script, for names (a certificate's recipient, set larger, and the title of a short card or invitation in the
      elegant look: "Sam & Alex", "Thank You") and wherever a script, cursive or handwritten font is asked for (for
      headings only; "a fancier font" is the display serif). Both are SIL OFL, subset with fontTools to the
      Windows-1252 characters the PDF writer uses (21 and 35 KB), their licences shipped beside them. The PDF embeds
      a font only where a page uses it: `pdf-kit.js` reads a TrueType file's widths (cmap format 4, hmtx), writes it
      as a FontFile2 stream with a WinAnsi TrueType font over it, and until the fonts are loaded (`loadDocFonts`,
      started with the chat; the build makes them assets the offline cache keeps) Times stands in. Word files embed
      the ones they use (fontTable, obfuscated .odttf, embedTrueTypeFonts); slides name them; the Word and slides
      views load them by @font-face. A script is never set in capitals, and its narrow space is widened.
      **Arrangements** (`schema.js`'s `arrangementOf`): a poster, flyer, invitation or card is centred under a band
      (as every piece was), *side* (its title on a panel of the look's colour, or a tint where the look has no band,
      down the left, the first picture's subject in a ring at the panel's foot, the rest beside it, left-aligned, in
      the middle of its room; A4 and larger) or *bold* (a large title to the left with a short accent rule under it,
      a bar of colour down the page's edge, the subject in a ring at the top right). Chosen by the title, so documents
      differ and one keeps its arrangement through its changes; art deco stays centred (symmetry is the look);
      "try a different layout" (counted, so a later colour change doesn't move it on), "put the title on the side",
      "make it look like a magazine cover", "use a centred layout", "back to the original layout" pick one. Faults
      found on the way, each tested: a long first word ran off the panel at the usual title size (a narrow title
      takes the size its longest word fits, over up to five lines), the line under it came out larger than the
      title, the words beside the panel were scaled nearly to the title's size (the fit stops at 1.7 for side, 2 for
      bold), a picture's caption was lost with the picture (kept in the flow), "make the title red" was ignored on
      the panel (a pale panel then), "remove the pictures" left the ring, and a centred pull quote sat in a
      left-aligned page. A design reproduced (the Crello round trip, `scripts/doc_schema.mjs`) keeps its own
      arrangement (`arrange: centred`; arranged by title, the distance its words moved rose from 15.1 to 16.9). In
      the real page (`d38`): the browser loads both fonts and the PDFs embed them; a long wedding title stays in the
      display serif (the script is for five words or fewer) and its picture is the heart (a title naming a wedding
      gives its heart first, as books do); a spring fair's side panel and its bold version read as designed pieces;
      "use a script font" set a certificate's title in the script, the recipient's name in it already.
    - *What stays the model's.* Invented details where the request gives none (a "Midnight Quartet", "pony rides", a
      certificate's date), a look that doesn't suit (Christmas for a science certificate, before the looks were
      described), vegetarian dishes not marked as such. Each fault found has a unit test (`schema.test.mjs`,
      `documents.test.mjs`) and four of the 4B's replies are regression fixtures (`fixtures/docs/models/4b-*`).
    **The 2B and 4B without a package** (step 4 of the plan the user agreed: their packages only if they fall short;
    `runs/logs/docschema-sizes.sh`): the 2B (with its loop edit) and the 4B answered the same 235 requests with the
    note. By `judgeDoc` as written, 25 and 10 were fit to use, but nearly all of their misses were looks that don't
    exist ("modern minimalist", "retro": the note doesn't list the looks, which the 0.8B's package learnt from its
    data, and the page picks one from the subject anyway); with those ignored: the package 234, the 4B 202, the 2B 170,
    the 0.8B alone 113. Claude's blind readings of 15 pairs each: the 4B alone against the 0.8B's package, 11 to 3 (1
    the same): richer, complete documents (an invoice with its order table and totals, a case study as challenge and
    solution, an itinerary keeping to the budget), with the note's words leaking in ("action button words: Book Your
    Spot Now", "::: signature (- Name: …)"). The 2B alone against the package, 3 to 11 (1 the same): it copied the
    note's example 28 times of 235 (a fun run for a sports day) and leaked syntax ("::: title", "Key: London"). So the
    4B needs no package; the 2B falls short. The reader now takes a button's words however a model wrapped them
    ("button words:", "Button:", "[Apply Now]").
    **At the level of a real report** (the user's Halcyon Q3 operations review, 7 pages: a hero panel of KPI tiles
    with changes against target, a scorecard with coloured status, a stacked chart, a flowchart, a Gantt roadmap,
    a risk table, a checklist, an appendix of code; "what about this level"): its content written in the schema by
    hand renders as 6 pages with its structure (`runs/build/docschema/halcyon/`). That showed a bug, characters the
    PDF's standard fonts lack printing "?" (the minus in "−0.2 pts", ≤, ▲, ▼; `pdf-kit.js`'s `nearest` now maps them:
    the minus an en dash, ≤ "<=", ▲ "+"), and three gaps, now closed: **inline styles** (md.js's runs read ~~struck~~,
    [links](https://…) and ***bold italic***; the PDF lays out a paragraph's or item's runs word by word in their own
    faces, words of one style as one string, justified by the PDF's word spacing, code on grey, a link underlined in
    the accent and clickable, a done checklist item struck through; Word has them as its own, links as hyperlinks);
    **a tile's change** (`- A$4.56M | Revenue | ▲ A$0.16M vs target`: a green or red triangle and the change under the
    label, the tile's edge in the same colour; "(good)" where down is good; Word and slides too); **tables that say
    how things stand** (a Status, Severity or Priority column's cells tinted green, amber or red by their words, a
    Change, Growth or "vs" column's signed figures green or red, a Total row bold over a rule; Word too). Then (the
    user: "Ok get started") **stacked bars** (`::: chart stacked | …`: a column a month, its series stacked in the
    look's colours, the total over each column, a legend) and **a roadmap** (`::: timeline | …` with "- Item | Nov 20"
    for a date and "- Item | Jan 11 to Mar 5" for a span, **bold** for the one that matters: names on the left, a line
    of time with weekly, fortnightly, monthly or quarterly ticks as the span needs, a diamond for a date, a bar for a
    span, the date beside each; years roll on where the months go back, Nov to Jan; Word and slides get it as a table
    and as bullets). Still missing for that level: a flowchart, date and @mention chips, kept code indentation, and a
    serif-over-sans look. The models can't write that much consistent
    content: the 4B might manage a two-to-three-page version.
    **Regression tests** (2026-11-07, the user: "build in regression testing for everything up to this point"):
    `front-end/tests/unit/docs-regression.test.mjs` makes every fixture (`front-end/tests/fixtures/docs`: the Halcyon
    review, the Ledgerly report, thirty real replies of the 0.8B's package and the 4B as written, plain Markdown, every
    form's example, the report in eight looks, two DocLayNet pages and two Crello designs through the converters, the
    teacher's raw documents through `tidy`) into PDF, Word and slides, checks every PDF (text inside its page, no two
    pieces of text overlapping on a line, no "?" the source lacked, at least 95% of the words it means to show on the
    page) and Word (its parts, its words), and compares each with a snapshot of what it made (`__docsnap__`: a PDF's
    strings with page, place, face and size; a Word file's paragraphs; a deck's slides). Writing them found eight
    faults, fixed: a schema reply whose type was a form's ("invitation", "menu", "itinerary") went to the form's
    layout, which knows none of its blocks (now a form only where the reply fills its fields or uses none of the
    schema's keys, and has no ::: blocks); a chart left unclosed swallowed the rest of a deck (a block that holds no
    blocks now ends at the next block or heading); boxes taller than a page ran off it (they now flow their blocks);
    a foot block nested in another was dropped; a long callout title ran past its box (wrapped); Word lost `::: caption`;
    "Make an operations review report as a PDF" wasn't a document ("review" read as the verb; now a noun after an
    article or a subject, and operations, annual or quarterly reviews are documents); a sentence after ":::" was read
    as a block of that name. A page test covers a schema reply becoming its PDF and its slides. Cards and invitations
    in the schema are A5 unless a page is named. `node scripts/docs_regress.mjs` runs the heavy checks against
    `scripts/baselines/docs.json`: the round trip (DocLayNet words 90.9%, moved 13.1%, order 0.703, one page 97.15%;
    Crello 93.1%, 15.2%, 0.935, 99%) and the held-out answers fit to use (the package 234 of 235, the base 111, the 2B
    alone 165, the 4B alone 198).
    **For everyone** (2026-11-08, the user's "yes" to taking the schema out from behind `?schema=1`): documents are
    asked for in the schema by default; `?schema=0` turns it off for that browser (forms.js's forms again), `?schema=1`
    back on (`SCHEMA_ON`, `schemaNow()` in `chat-app.js`). Three exceptions keep the documents of before: a spreadsheet;
    the 0.8B with packages switched off (without its documents package it writes the schema badly, 17 of 235); and a
    model alone whose `base.json` entry says `"schema": false`, the 2B (below). A document the model chooses for a
    message the word lists don't take for one (`decide`) is asked for in the schema too, its kind from the request's
    words (`kindWordOf`); it was written as a form or plain Markdown before. **The 0.8B's documents package** is
    published (`pack-publish` now publishes a package whose domain the router hasn't, which the router never picks:
    `docschema`, at 4 bits, 0.80 MB) and the worker asks for it by name for a document in the schema
    (`chat-worker.js`'s `docPin`), without thinking, as it was measured; the route line says "documents package", and
    it and the drawing package are left out of the package menu. Run for real in the page (headless Chromium, the 0.8B
    on the CPU, Think on; `runs/build/docschema/local-08b`, `human.mjs` with PORT): a bake sale flyer, a café's
    October report with tiles and a chart, slides on the water cycle, a wedding invitation, a running club's Word
    newsletter and a swimming certificate, each laid out in 3 to 10 s with no page errors; the 0.8B's facts stay its
    own ("70% of the water on Earth is stored in the Earth's crust", a report's "$8,100 increase" from nothing).
    **A change to a document's words** (the look and layout changes stay the page's, no model): the package learnt
    only new documents. Five changes in the page ("add that there will be a raffle", "change the time to 3pm and say
    dinner follows at 6pm", "add a section about the Christmas party", "add a section about staffing", "add a slide
    with a quiz"), four ways: asked of the package with the document before, as the note asks, it made one partly,
    wrote two back unchanged and dropped a newsletter's section; routed as before, three were made but the writing
    package wiped the newsletter ("**Christmas Party**" five times) and the router sent staffing to the html package
    and the quiz to js (a 4,000-token web page); the base alone ran away twice (2,000 tokens). Asked as a new request,
    the user's messages from the document's first (`document.asks`, the page's `docAsks`) without the document before:
    every document whole. Joined as paragraphs, three changes asked three times each were made 4 of 9 times; as one
    request, "…library. It must also include: there will be a raffle too." (`schema.js`'s `freshRequest`, polite
    openers dropped), 7 of 9, and 5 of 6 of the set above (dinner yes, but the time stayed at the first request's 2pm;
    the dogs line missed). Written afresh, its words change too (a garden open day's cake stall went once of three),
    and it came with a look of its own (the bake sale's party flyer came back in the kitchen look): the reply keeps the
    look, colours, page and the like of the one it replaces (`withStyleOf`; the page's own restyles stay as they are).
    A change to one part of a long document (`partOf`) is routed as before. **The 2B** alone was measured again with
    the note the page sends it (`schemaNoteAlone`, a skeleton of slots for the kind asked; it had been measured with the
    0.8B's note, whose example it copied): 39 of 235 fit to use, 103 with the page's own header added, but it copied the
    note's slots into 83 of them ("<a line under it>", "**Two or three short sentences that make people want to
    come:**") and wrote 28 headers without their opening ---. So `runs/site/models/base.json` gives both 2B entries
    `"schema": false` (the page's `schemaAlone`), and its documents stay as they were until it has a documents package
    of its own. That couldn't be trained yet (`runs/logs/docschema-2b.sh`, the 0.8B's training on the edited 2B):
    512-token pieces (with `--long 1536`) ran out of the 24 GB GPU on the first step, and so did 384; with
    `--gpu-paging` it took 20 GB of RAM and was killed; 320 and 256 are shorter than a request and its note, so the
    held-out conversations have no reply to score. The 2B's DeltaNet layers are twice the 0.8B's width; a backward
    pass that recomputes their states, or an evaluation that reads long conversations in pieces as training does,
    would let it train. The 4B writes in the schema alone, as tested all of 2026-11-07.
  - *Pictures* (2026-11-06; the user: "can we add 2d images?", then "both": pictures in documents and in the chat).
    **In documents** (`pictures.js`): a themed document gets an icon by each section heading and its banner's
    picture in every kind of file, not only the PDF. The icons are 61 of our own (tent, mountain, pot, first aid,
    money, calendar, gift…), drawn in a 100 box as paths of lines and cubic curves with up to four tones of one
    colour; a heading's icon is the one its emoji names (the models put 🏕️, 🍲, 📋 before headings; the emoji is
    then left out of the heading), else its words' ("Shelter & Sleep" a tent, "Budget" money, "Final checklist" a
    flag), else the look's own (a pine for the outdoors). The banner's pictures (`artShapes`) became shapes too, in
    the band's own frame. One set of shapes is drawn four ways: PDF operators, SVG in the pages in the browser,
    and DrawingML custom geometry for Word (a group of shapes in line with the text, inside `mc:AlternateContent`
    as Word itself writes it) and slides (shapes on the slide). So the PDF has an icon before each section heading;
    Word an icon before each heading and the banner's picture as a strip under the title, in the banner's colour so
    title, line and picture are one box; slides a cover (the banner across the top 61%, its picture at its foot,
    scaled from the A4 drawing; when the deck opens with a title and a line or two) and on every other slide its
    icon on a soft circle at the right, the text narrower beside it. The elegant look has none unless asked; "add
    some pictures" asks for them (and a look, if there was none), "no pictures" takes them off. Not seen in Word
    itself: the files open in python-docx and python-pptx, the PDFs in pypdf (strict), and the PDF and the pages
    were rendered and looked at; no Word or LibreOffice here to render the .docx and .pptx.
    **In the chat**: a request for a picture ("draw a cat", "sketch a house", "make me a logo for my bakery"; a
    drawing verb at the start, or make/create/design/give me… a picture word; not "draw up a contract", "draw
    conclusions" or a story about painting) is a document of kind `svg`: the model is told to draw it as one SVG in
    a code block (simple shapes, solid fills, background first, no text unless asked), with the packages off (they
    are trained on prose; the router line says "A picture: the base model draws it.") and the code temperature cap.
    The page says "Drawing the picture…", then shows the picture itself in the file's card, with View (the picture
    as an image in the side panel), Save (.svg), PNG (drawn on a canvas, 1,024 pixels on its longer side, on white)
    and Text. `svgFrom` takes the SVG from the reply and makes it whole and safe: closes a cut-off one, adds xmlns
    and a viewBox from its width and height, leaves out scripts, foreign objects, event handlers and javascript:
    links, and in the browser reads one that isn't well-formed XML as HTML does and writes it back as XML. It is
    shown as an image, which runs nothing. A follow-up ("make it blue", "add a hat") redraws it, named as the
    first; a reply with no SVG in it stays text; one cut off mid-tag loses that tag and is closed.
    What the models draw (2026-11-06, "Draw a cat", "Draw a house with a tree and the sun", "Make me a logo for a
    coffee shop called Bean There", the chat's instruction): the live 0.8B in the page drew nothing it could show,
    because its English vocabulary (`runs/build/qwen35-vocab.json`, 91,683 tokens) leaves out `svg`, `<path`, `<g`
    and `xmlns`: it wrote `<viewBox …>` and `<svgs>` for roots, the house looped to the 4,000-token cap and the
    logo was empty paths. The same 0.8B with its whole vocabulary (PyTorch, greedy, no thinking) draws something:
    a white face in a box for the cat, a box under blue arches for the house, a bean on a card for the logo (cut
    off at 1,200 tokens). The 2B, whose file keeps every printable-ASCII token, draws recognisable pictures: a cat
    with ears, head, eyes and body, a house with roof, windows, door and sun, a coffee bean.
    So the 0.8B gets a drawing package (the user: "add it to the nightly job and continue with the svg work"), as
    the web packages learnt to write DOCTYPE in pieces: the page asks for a picture with `pin: 'svg'` (the package
    where it is published, the base model where it isn't; the router line says which), with thinking off (the live
    0.8B thought to its 3,072-token cap before each picture) and the code replies' 4,000 tokens; a reply with no
    picture says so above its text, and where a bigger model is offered, that it draws better. The note the model
    is given is `picture-note.js`, which the package's training requests carry word for word. The pilot is in the
    night job after the packages (`runs/logs/svg-pilot.sh`, run by `wsp-packs.sh`): `scripts/svg_data.mjs` writes
    600 requests and 80 held out on subjects never in train (the three above among them); Qwen3-8B draws them in
    a flat clip-art style (`svg_data.mjs system`, thinking up to 1,024 tokens); `scripts/svg_check.mjs filter` keeps
    the drawings that parse, draw something (4% of the picture unlike its background, three colours) and keep to
    the plain shapes; a rank-2 package trains on the edited base (`runs/packs-svg/svg-r2`, 1,500 steps, `--long
    2048`: a 2B drawing is about 700 tokens on the 0.8B's vocabulary); then the package and the base alone draw the
    40 held-out requests as the chat does, and `svg_check.mjs sheet` puts them beside the teacher's
    (`runs/build/svg/sheet.png`). To publish it, its domain must be in `router.json`'s `packages` (the worker's
    `packageList`), though the router never routes to it.
  - *The model menu in the Model row* (2026-11-06; the user: "can we move the model selection to where the download
    is, also it looks kind of weird"): the site's models are chosen in the Model row itself, a small menu in front of
    its text (it was a select among the settings' switches), and the row's text no longer repeats the name the menu
    shows ("364 MB to download once, then kept by your browser.", "ready on the GPU (2.1 s)…"). On a phone the menu
    takes a line of its own above the text and names the model without its size (form controls are 16 px there, so
    the browser doesn't zoom on focus, and the cell is narrow); the size is in the text and in the warning dialog.
    The About page's "Built with" section went the same day (the user's call). The menus (the model's, and the
    settings' Think, thinking tokens and context) are drawn as the page's own controls, the chip look with a chevron
    of its own, not the browser's; and the page clips anything that overflows sideways (`overflow-x: clip` on html
    and body: the user's phone scrolled left and right; `hidden` would have made the body a scroll container and
    broken the page keeping its own place).
  - *8-bit scales, and a 2B that fits a phone's store* (2026-11-06, #47; the user: "lets do 1"). A 4-bit matrix's
    group scales were f16, 2 bytes per 32 weights; `chat-export --scale-bits 8` keeps each matrix's scales as a byte
    each into a table of 256 of its own, spaced evenly in the log between its smallest and largest (each table value
    an f16, so the rounding the Rust tools and the page compute is one and the same): `web::Quantized::scales_to_bytes`,
    the blobs `name.scale` as u8 and `name.table` as f32[256]. The readers tell the format by the scale blob's type
    (f16, u8 with its table, or f32 for int8 rows): guesser-wasm's `Mat` has a table pointer and a `scale()`
    (`init_hybrid` and `init_mtp` read six words a matrix now, `matDesc` in chat-model.js writes them; the guesser's
    own `init` keeps five), the GPU's `mat()` carries 1 + the table's word in the bits word's upper bits (`scale4`),
    and `qwen35_reference.py`'s `q4_scales` reads both. The study's measure held: the 0.8B's KL against its edited
    checkpoint 0.0598 as before (379.2 → 363.9 MB), the 2B's 0.0485 → 0.0487 (1,068.1 → 1,025.4 MB), the 4B's
    0.0321 → 0.0320 (2,378.5 → 2,267.3 MB). The embedding at 4 bits is not free: rounded to nearest in groups of 32
    the 2B's cost KL 0.0485 → 0.0676 (the likeliest token 89.9 → 86.7%); rounded by GPTQ for its use as the output
    layer (`qwen35_reference.py gptq-embed`, the final hidden states' moments as its inputs, `--embed-bits 4
    --rounded` taking the codes and selecting the kept tokens' rows) 0.0575, 88.5%. So the desktops' 2B keeps its
    8-bit embedding and phones get a file of their own again (`phones: true`, "fits a phone's storage"): 8-bit
    scales and the GPTQ-rounded 4-bit embedding, 889.7 MB, KL 0.0579, 88.4%, perplexity 3.83 → 3.94, which the
    user's iPhone's 1,000 MB store keeps where the 1,025 MB file can't be (the user: "release 2 versions of 2b, one
    for phones"). The MTP heads are unchanged (f16 scales, read as before). One trap: the GPU binds the file in two
    windows, the first from the file's start to the embedding's end, and `pack_quantized` wrote a 4-bit embedding
    after the layers, so every layer matrix fell outside its window and the phone file answered "!!!!" on the GPU
    (the self-test caught it); the embedding is written first whichever form it takes. Self-tests: the page's model against
    Rust's on every file, CPU and GPU, within the usual tolerances.
  - *Smaller and faster, measured* (the same night, the user's three agreed items; tracker #46-#48): the 0.8B as a
    draft model for the 2B and 4B (#46) was measured before building (`scripts/draft_agreement.py`,
    `runs/build/q35-sizes/rows_bench.mjs`): the 0.8B's likeliest token is the 4B's 67.3% of the time on held-out
    teacher answers (the 2B's 72.7%; the 2B's is the 4B's 73.8%), the 4B puts 0.58 on the 0.8B's pick, and a step
    of 5 rows costs the 4B 47 ms on the GPU against 16 for one row (the 2B 21 against 8); drafting 4 tokens at 67%
    yields 2.6 tokens a step, 26 ms a token on the GPU against 16 (slower), on the CPU about 47 against 50, 37 at 80%
    acceptance (1.35x at best, where the MTP head already gives 1.1-1.3x): not built. 3-bit FFNs on the 4B (#48;
    `qwen35_study.py gptq3 ffn`): KL from the original 0.0321 -> 0.1198, the likeliest token 91.9 -> 85.6%, worse
    than the 0.8B at 4 bits: not built. The 4B on the CPU is bound by its 2 GB of weights a token, so what is left
    is bytes a token: the 8-bit scales (#47, free, 5%) and the GPU's dispatches.
  - *A model chosen in the settings* (`base.json`'s `others`): `chat-export --as-other` writes a model into
    `models/` and adds `{ model, path, bytes, packages: false }` to base.json's `others` instead of making it the
    chat's model; `deploy-backend.sh` makes each its gzip copy and names it in its entry; an entry's `mtp` and
    `mtpBytes` are written by hand as the site's. The page's init tells the worker the choice (`chat-model-path` in
    localStorage), the worker takes that entry's path, bytes, gzip copy, MTP head and `packages` in place of the
    site's (the system prompt and context stay the site's; `chosen`, and the site's own in `site`, `sitePath`,
    `siteBytes`, go back to the page), and the settings show a **model** menu of the site's model and the others
    with their sizes ("no packages" where they aren't for it); choosing one starts the page again with it, since the
    worker and all the page knows of the model are the one it loaded. The test's fake worker does the same
    (`chosen`), and chat.spec.mjs has the choice. The About page names the others.
  - *What else the 0.8B's compression could give* (`scripts/qwen35_study.py`, the live file against its edited
    original, the same 30 conversations; `runs/profiles/chat-models.json`):
    - *Scales at 8 bits* (`scales8`): each group's f16 scale as a byte into a table of 256 scales per matrix, spaced
      evenly in the log (or fitted by Lloyd's algorithm, the same): KL 0.0597 -> 0.0598, the likeliest token 87.9 ->
      88.0%, 15.5 MB less (the 31 MB of scales halved). As an e4m3 float instead, 0.0694: 12.5% steps are too
      coarse. Nothing lost, so worth doing when the format next changes (a table per matrix, the kernels' scale
      read a byte and a lookup).
    - *3 bits* (`gptq3`, `eval-rounded`; GPTQ at -3 to 3): attention's q, k, v and o alone (6 of 24 layers, 8% of
      the layer bytes) KL 0.0801; with the DeltaNet projections 0.1555; everything 0.2894 (75.7%). The 0.8B is at
      the edge at 4 bits: no matrix kind takes 3 for a saving worth having.
    - *Healing* (`heal`): the 4-bit matrices' values train through their rounding (straight through, each group's
      scale fixed as the page's) to match the original's next-token distribution on teacher conversations, and the
      healed codes go out in `gptq`'s format for `chat-export --rounded`. 300 steps at lr 2e-5 (49 s on the 4090):
      KL 0.0597 -> 0.0581, 87.9 -> 88.3%, perplexity 4.93 -> 4.91; 1,500 steps (4 minutes) 0.0540, 88.9%, 4.89,
      with its training KL down to 0.019 on the 400 conversations it trains on, so it is short of text, not of steps;
      lr 5e-5 diverged. A tenth of the rounding's cost, not half of it: GPTQ already leaves little a short fine-tune
      recovers, and a healed file means every package retrained and everyone downloading 379 MB again.
    - *A recovery package* (`recover`, 2026-11-13; the "recovery LoRA" of Edge0, https://github.com/Edge0-AI/Edge0,
      which serves it unmerged beside a frozen 4-bit base as our packages are served): a low-rank update beside
      every layer matrix of the page's frozen 4-bit model, always on, trained to the original's next-token
      distributions (4,000 steps at lr 2e-4, 400 teacher conversations a domain, 10 minutes on the 4090;
      `runs/logs/recover.sh`, `runs/build/recover`). On 100 held-out conversations (19,111 answer tokens), KL from
      the original 0.0549 and the same likeliest token 88.3% without it: rank 2 (0.68 MB at 4 bits) 0.0496 and
      89.3%; rank 8 (2.7 MB) 0.0559 and 88.5%; rank 16 (5.4 MB) 0.0772 and 86.9%. A tenth of the rounding's cost at
      rank 2, as healing gave, and the wider ones worse: but every run is worse than the 4-bit model at step 1,000
      (rank 16: 0.1357) and still falling at the end, so this says the learning rate was too high for them, not
      that rank doesn't help. Trained and measured unrounded; a published package's own 4 bits are not in it.
    - *LittleBit-2* (`littlebit`, 2026-12-17; arXiv 2603.00042, Samsung's sub-1-bit method, code CC BY-NC so
      written again here): each of the 150 layer matrices as two paths of diag(h) sign(U) diag(l) sign(V)ᵀ diag(g)
      at 1 bit a weight (264 -> 61 MB, the file 364 -> about 161), started from the original's SVD rotated to the
      signs by Joint-ITQ (50 iterations; 3 minutes for all), then trained through the signs to the original's
      next-token distributions and hidden states. Untrained, 64% of a matrix's norm is lost and KL is 11.3 to 12.1
      (the likeliest token 0.1%); after 4,000 steps at lr 4e-5 (19 minutes on the 4090, 4,000 teacher
      conversations) KL 2.12, 38.0%, perplexity 4.74 -> 36.65, its training KL 2.86, 2.24, 1.91, 1.67, 1.72 at
      steps 800 to 4,000: flattening. The paper tests nothing under 7B, and its 1-bit Llama-3 8B goes 6.10 ->
      11.53 after far longer training. Dropped: the 0.8B has nothing like that to spare, and at 1 bit the
      arithmetic is no less than the 4-bit kernels' (2r(a+b) sign entries for a·b weights).
    - *Continuous quantisation* (`cq`, 2026-12-17; the recipe of `~/continuous-quantisation`'s SPEC.md: integers
      of any size times a step per row, from Fisher, and per column, from the inputs' Hessian, rounded with error
      feedback and counted by their entropy, 8 bits a scale; 260 teacher conversations for the inputs, 96 for the
      rows, 73 s). The same 30 conversations, the layer matrices only (the page's embedding in both):

      | | bits a weight | layer matrices | KL | likeliest token | perplexity |
      |---|---:|---:|---:|---:|---:|
      | the live file (GPTQ, 15 levels in groups of 32) | 4.25 | 264 MB | 0.0597 | 87.9% | 4.93 |
      | continuous, equal bits | 4.25 | 264 MB | 0.0192 | 93.4% | 4.84 |
      | continuous, equal bits | 3.5 | 218 MB | 0.0630 | 88.4% | 4.96 |
      | continuous, learnt bits | 3.5 | 218 MB | 0.0524 | 88.9% | 4.95 |
      | continuous, equal bits | 3.0 | 187 MB | 0.1392 | 82.7% | 5.35 |
      | continuous, learnt bits | 3.0 | 187 MB | 0.1082 | 84.8% | 5.10 |

      Learnt bits: one noise level a matrix, 400 steps of noise training with the size penalty (2 minutes). At 3.5
      on average: q_proj 2.91, qkv 3.01, z 3.20, gate 3.51, k 3.73, up 3.79, out 3.82, down 3.84, o 4.26, v 4.92
      (the order `~/continuous-quantisation` found on Qwen2.5-7B). So the live file's quality at 46 MB less, or a
      third of its rounding's cost at its size; where fixed 3-bit levels gave 0.2894, 3.0 entropy bits give
      0.108. Measured as values: nothing stores or runs these integers yet. They are entropy bits, so the file
      needs a coder, and the integers have no largest value, so the page's packed 4-bit kernels can't hold them
      as they are (that project's open question: a dictionary format 2.6 to 3.9 times slower on a core, or
      unpacking at load). Packages trained on the live rounding are untested on it.
      *From 1 to 3 bits* (the same day), equal bits then learnt bits: 3.0 KL 0.139 and 0.108 (the likeliest token
      82.7 and 84.8%); 2.5 (156 MB) 0.288 and 0.243 to 0.253 (75.6, 77.9%; perplexity 5.86, 5.77 to 5.86); 2.0
      (125 MB) 0.814 and 0.610 (59.4, 64.2%; 9.32, 8.10); 1.5 (94 MB) 3.88 and 2.43 (19.8, 33.8%); 1.0 (64 MB)
      9.65 and 9.34 (1.2, 2.2%). The 0.8B holds to about 2.5 bits and is gone under 2. Learnt 3.5 a second time:
      0.0484 (0.0524 the first: the noise training's own spread).
    - *Held in memory as dictionary codes* (2026-12-17, started; SPEC.md's appendix G): `activation-profiler
      dict-pack --codes <cq file> --out <file>` (`back-end/profiler/src/dictcode.rs`) packs each matrix's integers
      as 12-bit code words, each 1 to 8 consecutive integers of a row from a dictionary of the 4,096 likeliest
      strings, 1, 2 or 4 dictionaries a matrix (rows grouped by entropy), integers beyond ±R (7 to 127, by size)
      stored as 0 and listed by row, with a step per row and per column, and checks every matrix decodes to exactly
      its integers. The WebAssembly model takes such a matrix as `bits` 12 (`matvec_rows_d` in guesser-wasm: a
      row decoded once into int8, multiplied with the input as i16 already times the column steps, the listed
      integers added, times the row's step; `product` runs one matrix alone) and `node
      front-end/chat/dict-selftest.mjs <file>` checks it against the product worked out from the integers and
      times it beside the 4-bit kernel. The 0.8B's 150 matrices with learnt bits (`Q35_CQ_SAVE=runs/build/cq`):

      | entropy bits | held in memory | against the live 264 MB | weights a code word | one thread, one input row | the 4-bit kernel (16-bit inputs) |
      |---:|---:|---:|---:|---:|---:|
      | 3.50 (217 MB) | 3.90 (242 MB, +11.4%) | 22 MB less | 3.3 | 5.3 billion weights/s | 13.7 (2.6x) |
      | 2.50 (155 MB) | 2.89 (179 MB, +15.4%) | 85 MB less | 4.5 | 6.8 | 13.8 (2.0x) |

      Outputs within 8e-5 of the largest. The cost over the entropy is twice what Qwen2.5-7B's matrices gave (5 to
      8%), since these are small: a 36 KB dictionary is 0.55 bit a weight on a 512 x 1024 k_proj (the worst, 28%
      over). So at the live file's quality the codes save 8% of the memory for 2.6 times the layers' work on a
      thread: not a trade to make as it stands. Not done: dictionaries shared between matrices, strings of 16,
      the i8 dot product of relaxed SIMD, threads (where the 4-bit kernel meets the memory's speed first), the
      GPU, the page's loader and `chat-export` (nothing but the self-test makes such a matrix yet). The chat's
      own self-test passes on the modules built with the kernel in.
      *Shared dictionaries* (the same day): `dict-pack --shared 16` (the default) builds 16 dictionaries for the
      whole file, a row taking the one for its entropy (a matrix keeps its own where that is smaller), and the
      kernel reads them from the matrix's `s` and `t` words: held 3.69 bits at 3.5 (229 MB, +5.5% over the entropy,
      35 MB under the live file) and 2.70 at 2.5 (168 MB, +7.9%). 64 and 256 shared dictionaries code no better
      and only cost their own size.
    - *Making the codes faster* (2026-12-17). A row as four streams decoded side by side (the format has the
      field: header words 16 and 17) was slower, 4.4 against 5.1 billion weights/s at 3.5 bits, and 1.8% bigger,
      so rows stay one stream: the decoder waits on work, not on a code's length. A pass over all 150 matrices
      (`dict-selftest.mjs <file> --pass`, 497M weights, more than the cache holds) on one thread: 104 to 109 ms at
      3.5 bits and 81 ms at 2.5 against the 4-bit kernel's 36.5; with 16 copies running at once 120 and 94 against
      40.7, so on this desktop neither is waiting for memory and the ratio stays 2.2 to 3. *Fixed widths
      instead* (`Q35_CQ_LEVELS=3`: integers kept within ±3 on the same row and column steps, a fixed 3 bits for
      the packed kernels' speed): KL 4.49 as rounded and 0.495 after healing (69.0%, perplexity 7.16), where 3.0
      entropy bits healed give 0.083. The density is in the variable lengths. Not tried: the int8 kernel after
      unpacking at load (27 billion weights/s in the cache, twice the 4-bit kernel, for 497 MB of memory), which
      with the codes kept only where memory is short would make the download smaller for everyone.
    - *Healing the continuous weights* (`cq <bits> 400 3000 2e-5`, 2026-12-17): the rounded weights train
      through their rounding, steps fixed, to the original's next-token distributions and hidden states (4,000
      teacher conversations, 3,000 steps, 7.5 minutes; the teacher in bf16 beside it or the 24 GB card runs out).
      The integers' entropy doesn't move (2.510 -> 2.511, 3.008 -> 3.009):

      | learnt bits | layer matrices | KL as rounded | healed | likeliest token | perplexity |
      |---:|---:|---:|---:|---:|---:|
      | 3.0 | 187 MB | 0.108 | 0.083 | 84.7 -> 86.7% | 5.18 -> 4.97 |
      | 2.5 | 156 MB | 0.245 | 0.158 | 77.4 -> 82.1% | 5.74 -> 5.31 |

      A quarter to a third of the rounding's cost, where healing the 4-bit file gave a tenth; the training KL was
      still falling (2.5 bits: 0.142, 0.115, 0.107 at steps 1,000 to 3,000, the held-out 0.158), so it is short of
      text and steps. 3.0 bits healed is near the live file (0.060, 87.9%, 4.93) at 77 MB less.
    - *The 3-bit file in the chat, on the CPU and the GPU* (2026-12-17): the healed 3.0-bit integers, healed again
      with every integer kept within int8 (`Q35_CQ_CLIP=127`: KL 0.0823, 86.8%, perplexity 4.98, as without the
      limit), are a chat model file: `dict-pack --page <the live file> --out <folder>` writes the live file with its
      156 layer matrices as codes (dtype `dq`; Hugging Face's `q_proj` split into the page's `q_proj` and
      `gate_proj`, the 16 shared dictionaries as `dq.syms` and `dq.lens`; the embedding, the norms and DeltaNet's
      small int8 matrices as they were): 297 MB where the live file is 364, `models/qwen3.5-0.8b-d3f987a4.bin`,
      one of base.json's `others` (`packages: false`: the packages were trained on the 4-bit weights; `phones:
      false` keeps it out of a phone's menu; `note` is said in the menu). `qwen35_study.py cq-ref` builds the same
      model in PyTorch and writes the self-test's cases: the page's CPU model is within 2.9e-3 of its logits (the
      inputs go in as int16), the GPU within 2.5e-5, the greedy tokens the same.
      **The CPU** multiplies the codes as they are (`matvec_rows_d`; a job of four products with other kinds of
      matrix is split, DeltaNet's `b` and `a` staying int8), no 8-bit inputs: 33 tokens/s in Chromium on the
      desktop where the 4-bit file writes 78 to 100.
      **The GPU** can't walk codes whose lengths vary, so the CPU's module unpacks each matrix to int8 once
      (`dq_unpack`, `ChatModel.unpacked`) and the GPU multiplies it with its int8 kernels, the row steps as the
      scales. The column steps go where each matrix's input is made: into the norm's weights for the matrices
      that read a norm (`input_layernorm.weight.cq` for q, gate, k, v or qkv, z; DeltaNet's `b` and `a` read the
      plain norm in a second step; `post_attention_layernorm.weight.cq` for gate and up), into up's row scales for
      down (whose input is up's output times the gate), and in one new kernel, `scale_rows`, before `o_proj` and
      `out_proj`. So a model is first loaded on the CPU, then moved (`useGpu`): about 2 s. The GPU holds 497 MB of
      int8 where the file's codes are 197; 160 tokens/s on the RTX 4090 in headless Chromium without drafting
      (this file has no MTP head; the 4-bit file 182 to 190 so). Packages would need the plain norm's output
      (`A.xn`), which a layer with `.cq` doesn't make. Released 2026-12-17 (b293925; bundle `site-20261217-0413`,
      Release back-end 49974260730, Release front-end 49974821498): on the live site, in headless Chromium, 40
      tokens/s on the CPU and 319 on the RTX 4090.
    - *Fewer bits on the GPU, without decoding* (2026-12-17; none built into the page): the GPU holds the 3-bit
      model at 8 bits a weight, and codes of varying length can't be read at a known place. Layouts that can,
      counted or measured on the healed 3-bit integers: 4 bits everywhere with the rest listed (32 bits each)
      4.37 bits a weight (1.16% listed); a width a row of 2, 3, 4 or 5 bits with the rest listed 3.89, exact;
      rows of 2 or 4 bits with the rest cut (`Q35_CQ_ROWS=2,4`, 1.41% of the integers, healed through the cut)
      3.77 bits and KL 0.304 (74.5%, perplexity 5.91) where the model is 0.082: cutting the large integers is
      what costs. Codes of a fixed size for a fixed number of integers, every group forced to one of a book's
      4,096 (`Q35_CQ_VQ=12`: 12 bits for 3, 4 or 6 weights by the matrix's learnt bits, the group chosen whole
      inside the error feedback, steps 0.4 to 0.6 bits coarser so 89 to 97% of groups are in the book as
      rounded): KL 3.96 before healing (17.4%), the groups that don't fit being the ones with a large integer.
      The same exactly, what a book lacks listed (`dict-pack --fixed 4`: 16 bits for 4, 5, 6 or 8 integers,
      books of 65,536 shared by rows of like entropy, an entry differing in one place or the zero one and the
      difference listed): 4.375 bits a weight held (1.18% listed, 4.2 weights a code), 4.76 with 16 books a size.
      So a layout read in place costs about 0.9 bits over the entropy, which is what the varying lengths buy:
      the 3-bit model in one is no smaller on the GPU than the 4-bit file's 4.25 bits, which is closer to the
      original (0.060). Left: the codes decoded on the GPU, a row an invocation (3.2 bits, speed not measured).
- **The 3-bit model's codes multiplied on the GPU** (2026-12-17; the user: "it should be 3 bits in memory too"): the
  GPU held the 3-bit 0.8B unpacked to int8 (982 MB of buffers, and the CPU's copy of the file, 335 MB, in the tab).
  It now multiplies the codes as they are (`dot_codes_w`, `dot_codes_s` in `chat-gpu.js`; a matrix's kind word is 2,
  the strings' lengths' word above it): nothing is unpacked, a 12-bit word names a string of 1 to 8 integers, which
  is multiplied with the input where the row stands, and the row moves on by the string's length; the second half
  of a string is read only where it has one. The one thing walked in order is where each string starts, so
  `dict-pack` breaks every row into 16 equal runs of columns (no string crosses from one to the next) and lists the
  code word each starts at (header words 18 and 19): the kernels' 16 lanes an output each walk their own run. The
  CPU's kernel reads the same file as before. That costs 0.26 bits a weight (held 3.178 -> 3.436; the file 297 ->
  314 MB, `models/qwen3.5-0.8b-d466475d.bin`). The column steps are in the file for the GPU (`dict-pack --page`
  writes each norm's weights times them, `.cq`, and `.col` for o_proj, out_proj and down_proj, which `scale_rows`
  applies), so the file goes to the GPU as it arrives, with no CPU module: **700 MB on the GPU and nothing in the
  tab**. Checked against PyTorch as before (logits within 2.7e-5). The price is speed: 53 to 58 tokens/s in headless
  Chromium on the RTX 4090 where the unpacked matrices wrote 160 (319 on the live site), and prompts are read at
  about 100 tokens/s where they were at 1,100 (each input row walks the codes again). In Dawn 25 ms a token
  against 6: a code costs about 60 operations for its 3.9 weights. Tried and no faster: the staged input as a
  plain array. Not built: reading a prompt's rows together (the codes walked once for all of them). A file without
  the runs (the first 3-bit file, d3f987a4) is still unpacked (`ChatModel.unpacked`).
  Half a bit a weight on the 0.8B, the same day: rounded, KL 11.9 (0% the same likeliest token); healed 3,000 steps
  3.55 (23.1%, perplexity 154); LittleBit-2 at 0.5 bits trained 4,000 steps 2.89 (29.5%, perplexity 82). Not a
  model.
- **2 bits a weight, healed for longer** (2026-12-17, the user: "lower and denser, more intelligence per weight";
  `Q35_CQ_HEAL_PER=4000 ... cq ... 2.0 400 20000 2e-5`, 56 minutes): the healing had stopped at 3,000 steps on 4,000
  conversations with its loss still falling, so 20,000 steps on 29,519. At 2.025 bits a weight (126 MB of weights):
  KL 0.616 as rounded (64.3% the same likeliest token), **0.209 healed (78.6%, perplexity 4.74 -> 5.35)**; the
  3-bit model is 0.082 (86.8%, 4.98), the 4-bit file 0.060 (87.9%, 4.93). As a chat file (`dict-pack --page`, with
  the runs for the GPU): held 2.53 bits a weight (157 MB, 26% over the entropy: the runs' starts and shorter
  strings weigh more at 2 bits), the file 258 MB, `qwen3.5-0.8b-fe8027ec.bin`; PyTorch on the page's weights the
  same (`cq-ref`), the CPU's self-test passes, and in headless Chromium the CPU writes 42 tokens/s holding 310 MB
  (the 3-bit file 31 to 33, 367 MB). On the GPU (the code kernels) 644 MB held, 153 tokens/s in headless Chromium on the RTX 4090. Released the same evening in the 3-bit file's place in the model menu (the user: "put the 2bit model on the webpage, replace the 3 bit"; base.json's `others`, "2 bits a weight", no packages; on phones too, since nothing is unpacked now, untested on one).
- **The code kernels faster** (2026-12-17, the user: the 2-bit model "is about a 1/3" of the speed; file
  `qwen3.5-0.8b-ef8a41f5.bin`, 256 MB, in fe8027ec's place). Timed in Dawn on the RTX 4090 with parts of the kernel
  switched off: of 6.0 ms a token, 2.4 is everything but the products (the 4-bit file's whole token is 2.35), the
  inputs' multiplies 0.4, and the walk through the codes the rest. Three changes, logits as before (within 1.5e-5 of
  PyTorch): **a prompt's rows together** (`cmatvec`, `dot_codes_rows`: a workgroup walks a matrix's codes once for
  up to 8 rows; the norm first by `rms_norm`, gate and up apart then `silu_mul`; `mv4` and `gateUp` return lists of
  steps): prompts read at 660 to 900 tokens/s where they were at 270 to 300. **The code words as a stream of
  bits** (a word of the file read once for the 2.7 codes it holds). **Runs of equal numbers of code words** (header
  word 19 = 17: a row's table is the code words a run, then each later run's first column; no string is broken at
  a run's end any more, held 2.53 -> 2.48 bits a weight) and **each string's length beside it** (`dq.gpu`, four
  words an entry, 1 MB; the kernels' `DQW`): a token 6.0 -> 4.95 ms, a 20-token second turn 133 -> 110 ms. The
  kernels still read the files before (16 in word 19, no `dq.gpu`). In headless Chromium 160 tokens/s on the GPU
  (642 MB), 54 on the CPU (308 MB). What is left is the walk itself: about twice the 4-bit file's time a token.
  **1.5 bits a weight**, healed the same 20,000 steps: KL 2.44 as rounded (32.7%), 0.436 healed (70.8%, perplexity
  6.64), 95 MB of weights. In the menu beside the 2-bit file since 2026-12-18 (`qwen3.5-0.8b-21165108.bin`, 234 MB: the
  12-bit code words hold it at 2.13 bits a weight, 40% over its entropy, 6.6 weights a word): in headless Chromium
  206 tokens/s on the GPU (620 MB), 61 to 64 on the CPU (286 MB).
  **Strings that start with a run of zeros** (2026-12-18, header word 18 = 1; `ZEROS` in `dictcode.rs`,
  `matvec_rows_d` and the code kernels read both layouts): under a bit a weight most integers are zero, and a
  dictionary string may now be up to 240 zeros and then its values, so a code word stands for 16.3 weights on the
  4B below where it stood for 6.6 on the 1.5-bit file.
  **About half a bit a weight** (2026-12-18, `cq` at target 0.5 on the 0.8B, healed 20,000 steps on the advice
  conversations): 0.605 bits, KL 1.695, the same likeliest token 44.5%, perplexity 23.5. Not a model, not on the
  site. LittleBit-2 at 0.49 bits trailed it at every step of training (KL 2.60, 2.16, 1.94, 1.76, 1.65 at steps
  2,000 to 10,000 against 2.38, 1.93, 1.74, 1.58, 1.49) and was stopped at 10,700.
  **A broad test** (`broad_eval`, `cq-broad`): KL and the same likeliest token at every position of advice, other
  topics, general requests, chit-chat, thinking, plain text and web code (52,885 tokens). The live files against
  the original 0.8B: 4 bits 88.4% (KL 0.057), 2 bits 76.7% (0.310; web code 58.1%, which its healing never saw),
  1.5 bits 68.0% (0.608; web code 44.8%). **Healing on broad text** (`Q35_CQ_HEAL_BROAD=1`; with the model's own
  writing, `Q35_CQ_HEAL_OWN`): 2 bits healed 20,000 steps on it, 78.9% on the broad test (KL 0.232; web code
  92.5%) and 76.3% on the advice test where the live file has 78.6%. Half its pieces were web code (pieces were
  drawn evenly, and web code has the most), and whether the model's own writing helped wasn't measured. Not on the
  site.
  **Firing more evenly** (the user's theory: intelligence leans on too few neurons, and a smaller model should
  have more of them firing a token; `Q35_CQ_EVEN`, a penalty on the participation ratio of the FFN neurons'
  contributions, a token or a conversation): at 2 bits and 3,000 steps the penalty raised the ratio (36.5% ->
  40.5% a token) and changed nothing (KL 0.333 without, 0.332 and 0.337 with). Not tried at 0.5 bits or without
  the hidden-state loss.
  **The vocabulary table at fewer bits** (`cq-embed`, on the 2-bit 0.8B, not healed, not in the page): 8 bits as
  now KL 0.209, 4 bits 0.212, 3 bits 0.219 (78.3%), 2 bits 0.268. At 3 bits the 0.8B's table is 36 MB for 94 and
  the 4B's would be about 135 for 360.
  **The 4B at about half a bit** (`cq-big`, 2026-12-18 and 19; in the menu since 2026-12-19 as
  `qwen3.5-4b-9ca6a658.bin`, 761 MB, "0.6 bits a weight, experimental", without the 4B's package, `own: false`):
  the 4B and its optimiser don't fit 24 GB as `cq` runs them, so everything is at 16 bits; the row and input
  statistics and the rounding go four layers a pass; the bits are learnt with noise made again from its seed on
  the way back (`SeededNoise`); and healing keeps each matrix as its latent weight in steps at 16 bits and applies
  its update inside its own backward step (`Held`, `HealLin`: Adafactor's row and column second moments, no
  momentum, each matrix's gradient at unit norm, the 16-bit store rounded at random), each layer's graph made again
  on the way back (`torch.utils.checkpoint`; from one saved start the readings are the same to four decimals,
  5.6 -> 3.3 GB on the 0.8B, 1.45 times the time). On the 0.8B it heals as `cq` does for the first 1,000 steps
  (KL 6.49, 3.80, 3.17 at 250, 500, 1,000 against 6.34, 4.05, 3.05). Two layers at a time and a random quarter of
  the layers each 16 steps healed far slower and were dropped; bits a matrix borrowed from the 0.8B were replaced
  by bits learnt on the model itself (the user's objection). On the 4B: 800 steps of learning the bits (31
  minutes, 15.6 GB), 0.630 bits a weight where 0.5 was asked (q_proj 0.16, k_proj 0.83), KL 10.4 as rounded
  (0.6%); 16,000 healing steps on the broad text with every kind as likely as another (1.75 s a step, 17.7 GB,
  about 8 hours; the training KL level near 1.4 from step 11,000): 0.635 bits, 283 MB of weights, on the advice
  test KL 2.19, 42.1%, perplexity 3.44 -> 22.1, and on the broad test KL 1.75, 51.9% (web code 75.0%, chit-chat
  64.4%, thinking 55.8%, other topics 54.4%, advice 46.5%, general requests 43.6%, plain text 34.6%). About where
  the 0.8B is at the same bits a weight, and far behind the 2-bit 0.8B at less than half the size: put on the site
  at the user's request, as an experiment. The page holds its matrices at 0.862 bits a weight (384 MB, 37% over
  their entropy); the page's model matches PyTorch's on the CPU (logits within 1.2e-3) and the GPU (4.4e-5), which
  writes about 60 tokens/s in Dawn on the RTX 4090. `Q35_BIG_START=<rounded file>` heals again from a saved
  rounding (the run writes `cq-big-<target>-rounded.safetensors` before healing); `Q35_REF_ALONE=1` lets `cq-ref`
  make a 4B's self-test cases without the original beside it.
  *The loop edit on it* (2026-12-19, the user: asked for a page with an increment button, it wrote pages whose button
  only alerts, over and over; `qwen35_study.py cq-loop`, `runs/build/cq-4b/loop`). Its own replies to 120 held-out
  requests (no thinking, temperature 0.3, 400 tokens, no guard): 77 end in a loop, 25 end by themselves, 43% of
  positions start an 8-token run already written. Only 14 have 64 tokens that don't repeat before 64 that do (most
  repeat from the first lines), 11 to find the direction, 3 held out. The MLPs writing most along it are layers 27,
  31, 29 and 23 of 32. `W = W0 - alpha u (mask * u W0)` on down_proj, 64 neurons a layer, and the 30 held-out
  requests answered again with the same seeds (21 loop and 7 end unedited): layers 27 and 31 at alpha 4, 15 loop and
  12 end, the repeated share 44% -> 48%, the broad test 51.9% -> 50.1% (KL 1.75 -> 1.84); alpha 6, 16 and 12, the
  repeated share 76%, 48.5%; four layers at alpha 4, 18 and 9, 44%, 50.1%; every neuron of the two layers, 23 loop,
  80%, 48.0%; a random direction at alpha 6, 24 and 4, 42%, 51.0%. The edit takes as much from the text before a
  loop as from the loop (-0.058 and -0.076 nats a token at alpha 4, -0.166 and -0.164 at alpha 6; the 2B's -0.060 and
  -0.109): there is no one direction to remove. Not built into the file.
  *Healing it better at the same size* (2026-12-19 and 20, the user: "we are not doing more bits"; all in `cq-big`).
  Counting the whole numbers a healing run changed (the `.k` tensors of its start and end files) showed how little
  `cq-big`'s healing moves at lr 2e-5: 0.43% of them over the 4B's 16,000 steps, 0.0015% over 3,000 more at 1e-5.
  So a run on the model's own writing (`Q35_BIG_OWN=0.5`: half the pieces its own continuation of a real start,
  which the loss then corrects) tested nothing: 51.8% on the broad test, 90 of 120 replies ending in a loop.
  On the 0.8B from a fresh rounding, 1,000 steps: lr 2e-5 KL 4.87 (12.4% the same likeliest token), 1e-4 3.00
  (27.7%, 0.644 bits), 4e-4 2.54 (33.7%, but 0.695 bits: larger steps add bits), 4e-4 with the bits held
  (`Q35_BIG_HOLD=1`: a pull toward zero on every latent, turned up or down every 100 steps to keep the starting
  bits) 2.50 (34.4%, 0.631 bits), 1.5e-3 4.91. The numbers the file holds at full size anyway can learn too
  (`Q35_BIG_FREE=1`: the vocabulary table, the norms' gains, each matrix's row and column steps): the 0.8B's trial
  KL 4.87 -> 4.48, the 4B from its healed file 51.9% -> 52.9% on the broad test (KL 1.746 -> 1.696) with
  0.00012% of its whole numbers changed. The 4B continued from its healed file for 6,000 steps at lr 2e-4 with
  both: 0.633 bits, 53.7% on the broad test (KL 1.625; web code 77.1%, plain text 36.6%), 43.6% on the advice
  test, perplexity 19.3; its KL first rose from 1.36 to 2.33. 94 of its 120 replies still end in a loop (77
  before, noise about 13): closer to the original and no less repetitive. `runs/build/cq-4b-lr`, not packed
  (`dict-pack` doesn't take a learnt table, norms or steps yet), not on the site.
  The same from a fresh rounding for a whole run, on the 0.8B (20,000 steps at 4e-4 on broad text, bits held, free
  numbers learning): 0.629 bits, 48.3% on the broad test (KL 1.56; web code 74.1%, advice 45.5%) and 39.2% on the
  advice test (KL 1.99, perplexity 31.8). The run of 2026-12-18 (`cq`, advice text only, lr 2e-5, 0.605 bits) has
  44.6% on the broad test (KL 1.84; web code 26.4%, advice 49.8%) and 44.5% on the advice test. So a whole run ends
  about where the old one did, each better on the text it saw: the larger step is worth a lot early and little at
  the end, and half a bit a weight stays under half the original's words by this method.
  *On its own writing, at a step that moves* (2026-12-20; from that 0.8B file, 3,000 steps at lr 1e-4, bits held,
  free numbers learning, which a start file now hands on): of 119 replies 40 end in a loop from the start file, 42
  after 3,000 steps on the text alone (48.9% on the broad test), and 98 after 3,000 with half the pieces its own
  continuations (48.4%; the repeated share 28% -> 60%). The original, shown the student's repeating text, predicts
  more of the same, and matching it teaches the student to repeat. Dropped.
  *Rotating the residual stream* (2026-12-20, the user: "a way you can alter the weights of the program to get a
  better density"; `cq-rot`, `Q35_BIG_ROT`): an orthogonal Q on the stream (readers `W diag(1+g) Q`, writers `Q^T W`,
  the table `E Q` going in and `E diag(1+g) Q` coming out, so the head is untied) leaves the model's outputs as they
  were (perplexity 4.74 either way) and puts the stream's variance on few axes: by the transform-coding count 0.47
  bits a weight to gain where the model's own axes give 0.27 (the top 64 of 1,024 axes hold half the variance).
  Rounded and healed 1,000 steps as above: 0.645 bits, KL 2.46, 36.0%, against 0.631 bits, 2.50, 34.4% unrotated.
  Nothing gained: the rounding already weighs each input by how much it varies. In the page it would have cost a
  d by d matrix at the output.
- **Fixed-size codes from fitted books** (2026-12-17, the user: "a mathematical way so we don't have to decode";
  `Q35_CQ_VQ=12 Q35_CQ_KMEANS=1`, not in the page): codes vary in length because small integers are common; a book
  fitted to the weights by k-means (in units of their row and column steps, no rounding first) has its entries
  close where the weights are dense and far apart where they are rare, so every code is about as likely as any
  other, one size wastes little, and a code sits at a known place: a lookup, nothing walked. A book of 4,096 a
  matrix for groups of 3, 4 or 6 weights (4, 3 or 2 bits, by the matrix's learnt bits), each group chosen whole
  inside the error feedback (`vq_round`), then the books and row steps trained with the codes fixed (`Booked`,
  3,000 steps at lr 1e-3, 9 minutes; few enough parameters that a 4B's would fit the GPU). At 2.98 bits a weight:
  KL 0.259 as rounded, 0.182 trained (80.8%, perplexity 5.37), where the books of the commonest groups gave 3.96
  and the varying codes 0.082: about half a bit behind them, as theory has it for codes of one size (the
  2.5-bit model is 0.158). With groups of 3 or 4 only (`Q35_CQ_VQG=3,4`), 3.64 bits: 0.128 as rounded, 0.095
  trained (85.5%, perplexity 5.06). So read in place and fast it sits between the varying codes on the GPU (3.44
  bits, 0.082, a third of the speed) and the 4-bit file (4.25 bits, 0.060). Not tried: books of 65,536 for groups
  of 5, the weights themselves trained under the books.
- **The Memory row** (2026-12-17): under the Model row, what the model holds now: the page's bytes
  (`ChatModel.memory`: the module's memory, which only grows, or the file held for the GPU) and the GPU's (`ChatGpu.held`:
  its buffers for the model, the working floats and the conversations' keys and values), sent with the worker's `ready`,
  `device`, `context` and `done` messages, so it follows a conversation as it grows.
- **The first visit** (2026-11-02, `chat/intro.js`): with nothing of the chat's in localStorage and motion not
  reduced (or `?intro` in the address; `?intro=1.5` plays it at 1.5 times the length), the head sets `data-intro`, and
  the heading decodes out of noise: a band of flickering characters sweeps along the duck, the heading line, the
  title and the line about the page, each starting just after the one before, and leaves every character as it is;
  the dotted rule is drawn and the rest of the page comes up meanwhile, and the duck is pleased at the end. About
  2 s (1.3 s, tried first, was a little quick); on a computer it ends in the question box, and a key, tap or scroll shows it all at once. Nothing moves
  (tested frame by frame): the font is monospaced, spaces stay spaces so lines wrap where they will, the noise has
  no characters a line may break after, and what the band hasn't reached is there but transparent. Typing it out
  instead was tried first: at 3 s it was too quick to read as anything, at 5.5 s too slow to stand in front of the
  chat. It is shown anyway 3 s after the page opened should the script never come, and `chat-intro` keeps it from
  showing again once seen or skipped. The static heading line says "0.8B parameters" (base.json's model replaces it
  for another).
- **Smaller things, the same day** (2026-11-02): a screen reader is told the load in steps (downloading, each quarter,
  starting, ready) and each reply once it is written, through one polite status (`#announce`), where the status row
  and the conversation were live regions that read out about 40 download figures and every piece of a reply; the
  meters are progress bars with their figure. Before a download, a phone on mobile data or saving data, or a slow
  connection, is told so (Chromium's `navigator.connection`). Esc stops a reply being written and `/` goes to the
  question box. On a phone (480 px or less) the heading is shorter: a smaller duck, the heading line on one line and
  a short lede (the page is 105 px shorter). While the first download runs, the reply says under its meter what it is
  (the model comes once, then starts here in about a second, even offline); the room it and the download row take is
  kept under the conversation (`waitRoom`), as they go in one frame (about 100 px, more than SLACK) and moved the
  question. The question box has a network light on its top border (`net`): the worker reports each request for the
  chat's data from its resource timing (the router, a package, the model; not its own code), the light comes on with
  each and through a download, and its title says what the last one was; it stays dark otherwise. While a model
  thinks, the fold says for how long so far; each code block of a reply has its own Copy. The About page names Qwen3.5
  and its thirteen 0.8 MB packages from the start (law, held back at first, went out after Claude's blind reading),
  and its table gives Claude's blind verdicts on 40 typed questions (the package answer better in 33, Qwen alone in
  1, 6 ties; 25 of 40 acceptable with packages, 1 of 40 alone) in place of SmolLM2's judge scores.
- **The code page** (2026-11-02, `front-end/code/`: `index.html`, `code-view.js`, `web-code.js`): HTML, CSS and
  JavaScript in an editor beside the page they make, on a page of its own (first built as a dialog over the chat;
  then, at the user's request, its own page, the chat left as it was but for the buttons). Where the window is at
  least 1,140 px wide (`SIDE_MIN`) the chat shows it in a panel on its right, as Claude's artifacts and ChatGPT's
  canvas do (`sidePanel`: the code page as `/code/?embed`, without the site's bar and with **New tab** and **Close**
  in its own, which tell the chat by `postMessage`). It slides in from the edge while the chat moves over to make
  room (the body's `padding-right` and the panel's `transform`, 0.34 s, with the bar's `margin-right` moving in step
  so the bar stays put) and back out when closed, the code page fading its code in (and another reply's, sent to the
  same panel); none of it with reduced motion. The line between chat and panel is dragged (or focused and moved with
  the arrow keys) to size it, at least 380 px and leaving the chat 480, kept in localStorage (`code-panel-w`); by
  default it is the window less 720 px, between 420 and 960. It is fixed under the site's bar, up to the top once
  that has scrolled away. (For a while it was a floating window that could be dragged anywhere; the user preferred
  it docked, animated.) Narrower than 1,140 px (a phone), the same panel is a sheet over the whole chat, sliding up
  from the bottom as Claude's and ChatGPT's apps open an artifact, which Back closes (a history step of its own) and
  Fix with tiny-ai closes to show the reply; until 2026-11-03 it opened in a new tab, but a phone soon throws away a
  background tab holding the model (going back to the chat loaded it again), and an app installed on an iPhone opened
  the tab in Safari, whose storage it doesn't share, so the code wasn't there. The panel's frame goes from page to page
  with `location.replace`, so it adds no steps to the tab's history. The code blocks of the chat's replies are
  coloured as the editor colours them (md.js uses web-code.js's `highlight` for HTML, CSS, JavaScript and JSON; other
  languages stay plain), the colours in site.css (`--t-s`, `--t-a`, `.t-*`).
  A reply that writes a page shows it as it is written, as Claude's artifacts do (`liveWrite`, `liveDone`): once its
  HTML is two lines long, a wide window's panel opens on `/code/?embed#live` and the chat sends the code so far
  (`postMessage`, at most every 200 ms; the code page says `ready` once it has loaded, and messages wait for that),
  which fills the editor with "Writing the page…" in place of the page; when the reply is done the page is handed
  over and run as Run would (also for a reply too quick to be watched). Closed while a reply is written, the panel
  stays closed for that reply. The panel's bar has ‹ n / m ›, the conversation's pages in order (`chatPages`, every
  reply's pages as their Run buttons group them), to step back to an earlier one; versions of a page are the replies
  that rewrote it. When the page throws, the console offers **Fix with tiny-ai**: the code and up to three errors (with
  their lines) come back to the chat as the next question ("This code gives an error. Please fix it and give me the
  whole corrected code."), or into the question box if a reply is being written; from the panel, or from a tab of its
  own (to the chat that opened it, `opener`). Safari (WebKit, every browser on an iPhone) keeps a sandboxed page's
  errors from it ("Script error.", no line) unless they come from a script loaded from a `data:` address (WebKit's
  `canIncludeErrorDetails`), so run, each classic script of the page (its JS part and the HTML's inline scripts) is
  loaded from one (`pageOf`'s `scriptsFromData`), its text padded with blank lines so its lines are the page's and
  the tag on one line, the page keeping its lines (`async` and `defer`, which do nothing inline, go); saved as a file,
  the scripts stay as written. Inline handlers (`onclick="add()"`) are hidden too, so in WebKit the bridge makes each
  handler attribute a function that reports its own error (compiled as the browser would, `with` the document, form
  and element), on an element as it comes and on one given a handler later (`setAttribute`); one that doesn't compile
  (`onclick="-"`, as a calculator the JavaScript package wrote had) says its SyntaxError when its event first comes,
  once, as Chrome does (2026-11-03: left in place, WebKit compiled it on the tap and said only "Script error.", which
  the user's iPhone showed). WebKit has shown a `data:` script's errors since February 2022 (its commit b9c61bb6cf,
  "Stop obfuscating exceptions thrown by scripts in data URLs"), so every iPhone does as the local WebKit does. Checked
  in WebKit: "ReferenceError: Can't find variable: missing" at JS line 3, where it said "Script error." with no line;
  the 774 pages of the HTML, CSS and JS packages' held-out answers, run in its sandbox with their buttons pressed, say
  159 errors and none is "Script error." (4 were). Only code the page makes as it runs (an error raised inside
  `eval`'d code, a script it adds) and a script from another site (in every browser) can still say "Script error.",
  and the console says so. Firefox, though, counts a `data:` address as another site and hid every error of those scripts as
  "Script error." with no line (2026-11-04: the user's snowfall page, whose `snow` was used before its `let`; Fix with
  tiny-ai had nothing to send): each is now loaded with `crossorigin="anonymous"`, which a `data:` address always
  passes, and Chromium, WebKit and Firefox all say the error and its line (checked on the user's two prompts' 12
  replies: Firefox "can't access lexical declaration 'snow' before initialization" at line 47, where it said "Script
  error.", line 0). The browser tests run the code page's console tests in Firefox too (the `firefox` project, in CI). The sandbox has no storage of its own (an opaque
  origin), so a page's `localStorage` and `sessionStorage` would throw: a one-line script before the page's own
  (`STORAGE` in web-code.js) puts in-memory ones in their place, so a to-do list that saves its items works while the
  page runs (the browser test checks it, and that the site's own storage isn't seen). Images and scripts from other sites load in the page
  only if those sites allow it (CORP or CORS), as the site is cross-origin isolated: an `iframe credentialless` or a
  `credentialless` embedder policy for /code/ would lift that in Chrome, but Safari doesn't know either and would
  block the panel, so it is left as it is. Every page,
  and the site's bar, is `--page` wide, 960 px (the bar had followed each page's own width: 680 on the chat and
  About, 960 on Packages, the whole window on the code page; the user asked for one width, then for it wider on
  desktop), the code page's editor taking the whole window under the bar, and `scrollbar-gutter: stable` keeps room
  for a scrollbar on each, so nothing moves going between pages and tabs or when the panel opens.
  Going from page to page cross-fades (site.css: `@view-transition { navigation: auto }` with the bar its own
  `view-transition-name`, so it holds still; off with reduced motion; browsers without cross-document view
  transitions change page as before), and site.js adds speculation rules that fetch a page of the site when the
  pointer rests on a link to it (`eagerness: moderate`). A reply's HTML, CSS and JS blocks are grouped into pages (`groupsOf`): each HTML block
  starts one and the CSS and JS after it go with it, so index.html, style.css and script.js are one page and three
  versions of a page (the 0.8B often offers options) are three; **Run** goes under each page's last block. md.js
  keeps each fence's language on its block as `data-lang`; an untagged block counts as HTML if it plainly is. The
  foot's **Code** opens the page with your own code (localStorage `code-mine`). A reply's code goes over in
  localStorage (`handOver`: `code-<id>`, the id an FNV-1a hash of the code, the last 20 kept in `code-list`), and
  only its id goes in the address (`/code/#<id>`), so a link can't bring code with it to run on the site; an id
  this browser doesn't have opens your own code. Edits are kept with it (a reload, or Run on the same reply again,
  brings them back), and **Reset** goes back to the reply's. The parts are put together as one page (`pageOf`): a
  whole document or a piece of one, the CSS in its head and the JS at the end of its body, standing in for the
  `style.css` and `script.js` it names (links to a local stylesheet or script are taken out; full URLs stay).
  What goes in before the HTML's own text is on its first line, so an error's line in the HTML is its line in the
  page, and one in the JS says "JS line n". The page runs in a new `<iframe sandbox="allow-scripts allow-modals
  allow-forms">` each time (half a second after typing stops, or **Run**/Ctrl+Enter): without allow-same-origin it
  is an opaque origin, so it can't reach the code page, its storage or the site (the browser test checks
  `parent.document`, `localStorage` and `document.cookie` all throw). A one-line script at the top of its head sends
  each console call, uncaught error and unhandled rejection with `postMessage`; the code page takes them only from
  the current frame and shows them as text in **Console** (an error opens it). The frame inherits the site's
  cross-origin isolation, so a script or image from another site loads only if that site allows it (CORP or CORS;
  the usual CDNs do). The editors are text boxes over a coloured copy of their text (`highlight`, a few regular
  expressions per language; the unit test checks it changes no text); Tab indents, Enter keeps the line's indent
  and Escape leaves the editor. On a phone Page is a tab of its own (a reply's code opens on it). **Save**
  downloads the page as one HTML file, without the console script. On a wide screen the chat's foot buttons now
  have a row of their own, so the GPU switch appearing after load doesn't move them (the layout-shift test caught
  it). The first thing Qwen3.5 wrote when asked for a click counter didn't run (`<!main>`, a script of fragments
  like `document.` and `button.`): the page shows what the model writes, and the model can't yet write working
  JavaScript.
- **Code written steadily** (2026-11-03): a reply with the HTML, CSS or JavaScript package is written at temperature
  0.1 at most whatever the slider says, and a Retry of one at 0.4 at most, so it can come out different (the worker's
  `CODE_TEMPERATURE`, `CODE_AGAIN`). The user asked for "Write a website with an increment button" among the starter
  questions, always shown (with the sourdough one, among the first three of every visit; 25 starters now, More
  examples making up the last three from the first). Asked on the live site in a new chat each time, its counter
  counted (a click, then another, the number up by two, the console clean) 3 times in 8 at the slider's 0.7 (the rest
  wrote "011", "[object HTMLDivElement]1" or read an element that wasn't there), 7 in 8 at 0.3, 7 in 8 at 0.2 and 8
  in 8 at 0.1; with the cap, at the slider's 0.7, 8 in 8 on the local site. Harder pages fail either way (a to-do
  list's code clears its box by an id that isn't there in 12 of 12 at 0.7 and 0.2): that is the packages' to fix, not
  the sampling's. Other replies keep the slider's 0.7: nothing measured says a lower one helps them.
- **Complete programs** (2026-11-04, with the web5 packages, `docs/packages.md`, *Complete programs*): a reply with a
  web package may run to 2,000 tokens (the worker's `CODE_TOKENS`; other replies keep the settings' length, and voice
  mode its own): the teacher's Snake with a score, game over and keys is about 1,200 tokens, a to-do list that saves
  and escapes its text about 1,000. And the code page joins a DOM method's name the model split at a token boundary
  (`getElement ById`, `querySelector All`: 5 of the web5 packages' 84 benchmark answers; never valid JavaScript)
  before a page runs and in its editor (`joinNames` in `front-end/code/web-code.js`; CSS is left as it is).
- **A change to a page with a script goes to the JavaScript package** (2026-11-03, the worker's `keepScript`): when
  the reply before the question has a `<script>` or a JavaScript block and the router picks the HTML or CSS package,
  the JavaScript one answers instead. "Can you add a blue background to it" after the counter page went to the HTML
  package, which kept the button and dropped the script in 5 of 6; the JavaScript package changed it right in 6 of 8
  (with the packages trained on page changes, `docs/packages.md`), and the held-out changes kept their page 23 → 28
  of 36 times (`scripts/web_edit_chat.mjs`).
- **Pasted code goes to its web package** (2026-11-03, the worker's `keepCode`, `chat-route.js`'s `pastedCode`): when
  the router picks a topic's package or none and the question holds JavaScript, CSS or HTML, that web package
  answers ("let total = price + price * tax / 100 * qty" had gone to finance). `docs/router.md`, *Games, canvas,
  pasted code*.
- **Trying the page first** (2026-11-16; `code/page-check.js`, `docs/packages.md` *Retry and check*): a reply's page
  is run in a hidden sandboxed frame and used (clicks, keys, a drag, text typed), and a page that throws, shows
  nothing, is wired to do something and never changes, or has no script where the request wanted something that
  moves or answers, has its reply written again at temperature 0.7, up to four replies in all; the footer says how it
  went ("Page tried: it works, try 3 of 4"). `?check=0` turns it off for a browser (localStorage `page-check`). In
  the real chat on 80 requests for programs it took working programs from 15 to 21 (13 to 19 of the 29 the
  JavaScript package answered). The copy that is tried has a guard in its loops and functions (`guardLoops`), so a
  program that never returns is thrown out as an error after half a second and doesn't hang the tab.
- **The 4B's own JavaScript package** (2026-11-16, `docs/packages.md` *The JavaScript package on the 4B*): the 4B
  still answers alone, but a question the router gives to JavaScript is answered with its own package
  (router.json's `models`): programs a third as long, in about 20 seconds, and tried and written again like the
  0.8B's.
- **Asking again** (2026-10-31): the last reply's line has **Retry** (the same question answered again, with the same
  packages unless another is chosen; the keys and values up to the question are kept, so only the reply is written)
  and **Edit** (the question goes back into the box and its exchange goes; a chat left empty is taken off Chats). A
  question the worker failed on has **Try again**. Only the last exchange has them, so the conversation before it
  never changes under a summary (`memo`) made from it.
- **Choosing a package** (2026-10-31): the router's line, opened, has **Answer with**: the router's pick, any published
  package (by the router's scores, the rest after) or the base model alone. Choosing answers the question again with
  it and keeps it for the rest of the chat (saved with it as `chosen`). A chosen package skips the router (`ask`'s
  `pin`), and the line says "(your choice)". So a near miss under the cut-off (issue #35: the sourdough question)
  can be put right by the person asking.
- **On device** (2026-10-31; a switch in the settings, off by default, remembered): the worker keeps router.json,
  `router/router.safetensors` and every published package in the Cache API (about 14 MB with the embedder, once;
  `private` messages say how far it has got) and picks packages itself with `route-local.js`, router-core's scoring
  in JavaScript (the server's picks and scores on all 56 must-route conversations, `tests/unit/route-local.test.mjs`,
  from `tests/fixtures/router-local/make.mjs`). Nothing about a question leaves the device then: no `POST /route`,
  and no download that names a topic. The worker reads the centroids (and the classifier) with router.json in any case (570 KB, checked on
  every load), so when the server can't be reached it picks packages the same way from what it has kept, and a
  package never downloaded is answered by the base model ("offline:" on the router's line).
- **Offline and installing** (2026-10-31): `sw.js`, the site's service worker (`site.js` registers it on every page),
  keeps the pages and the small files that say what is published (from the network when there is one, so they are
  never stale; a page waits for it at most 4 s), and the built `assets/` for good, all of them (1.9 MB, without the
  Kokoro voice's runtime) as soon as it installs. It leaves the model, packages, embedder and voice models to the
  pages' own caches, so nothing is kept twice. With the model downloaded, the chat then opens and answers with no
  network; the kept pages keep their cross-origin isolation headers, so the model still runs on threads.
  `manifest.webmanifest` (Vite renames it like any asset; its icons, `icon-*.png`, are drawn from `favicon.svg`) lets
  browsers install it as an app, and where Chromium offers that to the page an **Install** button shows. The browser
  tests keep the service worker out (it would answer what their stand-ins replace), except `offline.spec.mjs`.
- **The repetition guard** (`dry.js`, 2026-10-31): the 360M often goes round in circles ("🍽️🍽️🍽️…",
  "again_again_again", a paragraph written again and again until the reply runs out of room), so every reply is
  sampled with DRY at llama.cpp's settings: a token that would continue a run of tokens the reply has already
  written loses e^-(0.8 · 1.75^(run − 2)) of its probability once the run is 2 tokens long, and a run stops at a
  token holding a line break, colon, quote or asterisk, so lists and headings can repeat their shape. Only the
  reply's own tokens count, so it can still quote the question. Follow-ups and summaries are written without it.
  Greedy, on every 13th IFEval prompt (42) with the page's own 4-bit base on the CPU, 300 tokens: replies with over
  30% of their 4-word runs repeated went from 19 to 1, repeated runs from 33.2% to 7.7% of a reply, 5 replies that
  ran on to the limit ended, none the other way, and 11 came out word for word the same. The one loop left is a
  broken table, "| **|**" line after line: every round holds breakers, so no run gets long (a loop of whole lines,
  such as "WAN WAN!" again and again, gets through the same way). Without the line break as a breaker repeated runs
  were 4.6%, with the same table left, but a list or table repeating its layout across lines would then be
  penalised, so it isn't used. Inside a code block (``` written an odd number of times, `inCode`; 2026-11-04) only
  runs of 32 tokens or more count, line breaks and all: code repeats its names on purpose, and with the guard as for
  prose the web packages bent them away from themselves (`canvas.getContext '2d'`, `ball.Radius`,
  `document.getElement_byId`), 3 of 64 programs working against 13 (`docs/packages.md`, *The repetition guard and
  code*), while a loop of whole lines still stops. `pack-answer --dry` and
  `pack-ifeval --dry` write as the page does (`back-end/profiler/src/dry.rs`), so the judge and IFEval can check
  what it costs. Measured on Qwen3.5 (2026-11-08, #41; SmolLM2's `runs/logs/dry-eval.sh` never ran): on the 550
  typed questions Qwen3-8B's judge rates the edited base +0.09 [0.00, +0.18] with the guard without Think and +0.23
  [+0.12, +0.34] with Think (`runs/answers/wsp/qwen3-8b/e-*` against `e-*-nodry`, from the loop edit's runs); IFEval
  (`runs/logs/next-1108.sh`, `runs/ifeval/wsp/scores-dry.json`) is the same without Think (prompt-level strict 48.1%
  with it, 48.2% without) and better with Think at 1,024 tokens (47.7% against 44.4%; without it a reply ran on in
  "ສີເປີດ" to its limit). So the guard costs nothing measured and stays.
- **Voice mode** (the **Talk** button, issue #19; `voice.js`): talk instead of typing, hear the reply, talk over it,
  all on the device. The microphone (`mic-worklet.js`, brought down to 16 kHz) feeds Silero VAD
  (`hear-worker.js`, 2.2 MB) frame by frame; `voice-turns.js` starts a turn after ~0.1 s of speech, keeps 0.3 s from
  before the start and drops turns under 0.25 s of speech. A turn's words go to Moonshine tiny at 8 bits and are
  asked as if typed (how a turn ends, and what talking over the reply does, are under "A conversation, not turns"
  below). The reply is said a sentence at a time as it is written (`speech-text.js`: Markdown dropped, a code block
  said to be on screen, long sentences split at commas), and the model is asked for one to three short sentences;
  it is stopped after three. When the user talks over it, the conversation keeps only the sentences that had
  started being said (marked "interrupted"). The models are the site's own (`python3 -I scripts/fetch_voice.py` → `models/`,
  named by their contents, and `models/voice.json`, checked on every load), on transformers.js 3.8.1 and its ONNX
  runtime (21.6 MB of WebAssembly, served brotli-compressed at 2.9 MB), loaded only when voice is turned on.
  Measured in headless Chromium on a Ryzen desktop: Moonshine hears 7 s of speech in 0.26–0.39 s (word-perfect but
  for "underproofed" → "undeproved"); Silero gives speech 0.999 and silence under 0.012. Kokoro-82M at 8 bits makes
  speech at 0.68× real time on one thread (1.08× at 4, 1.16× at 8, which need the page cross-origin isolated, and
  0.64× at full precision), too slow for conversation, so the voice is a student distilled from it (below) where
  `voice.json` names one, else the device's own (`speechSynthesis`, on-device voices only; `?voice=device`);
  `?voice=kokoro` uses Kokoro (its eSpeak NG phonemizer is GPL-3.0, loaded only then). A full conversation with the real models and a recorded "user" as the
  microphone (Chromium's `--use-file-for-fake-audio-capture`): the question heard 0.3 s after it ended, an
  interruption caught 0.9 s after it began. `tests/e2e/fake-voice.mjs` stands in for the models, the microphone
  and the voice in the browser tests.
- **The student voice** (issue #19): Kokoro-82M distilled into a 13.5M-parameter model that runs many times faster
  than real time on one CPU thread.
  - *Data*: `scripts/tts_data.py` (in `runs/tts-venv312`, Python 3.12 from uv, with kokoro, misaki and spaCy's
    en_core_web_sm) has Kokoro (af_heart) read the teacher answers as speech, smalltalk weighted three times, and
    saves each clip's phonemes (misaki's, as Kokoro was trained on), durations (frames of 600 samples, 25 ms),
    pitch and loudness curves (two a frame) and audio: 10 hours (4,066 clips, 1.7 GB) in `runs/tts-data/train` in
    about 15 minutes on the RTX 4090, and 300 held-out clips. Kokoro's decoder is 53.3M of its 81.8M parameters, so
    the saving is mostly there.
  - *Model* (`voice/student.py`): non-autoregressive. An encoder over the phonemes (4 transformer blocks, width 192,
    convolutions for feed-forward), durations, each phoneme held for its frames, pitch and loudness (4 ConvNeXt
    blocks), and a Vocos-style decoder (8 ConvNeXt blocks at width 384, then each 12.5 ms hop's log magnitude and
    phase and an inverse FFT, n_fft 1200, hop 300).
  - *Training* (`voice/train.py`; `runs/logs/voice-v1.sh` into `runs/voice/v1`, 100,000 steps of batch 16, about 9
    hours on the RTX 4090): every stage learns from Kokoro's own, with Kokoro's durations, pitch and loudness
    standing in for the predicted ones so the audio lines up sample for sample. Mel and multi-resolution STFT
    losses throughout, and from step 20,000 HiFi-GAN's multi-period and UnivNet's multi-resolution discriminators
    (least squares, feature matching); without them the phase is guessed and the voice sounds metallic. A step
    took 19 ms before them and 402 ms after. Held out at step 100,000 (its best): mel L1 0.2435, STFT 0.752,
    durations off by 0.24 frames, pitch by 18.6 Hz.
  - *Export* (`voice/export.py runs/voice/v1/student.pt runs/voice/web --compare`): `voice.bin`, every matrix at int8
    with a scale per row (14.2 MB), and `selftest.json`. int8 costs nothing measurable (mel 0.2380 → 0.2387, pitch
    18.1 → 18.2 Hz on 40 held-out clips), though the waveform moves (SNR 1 dB against f32): the predicted phase is
    sensitive, and the ear hears the spectrum.
  - *Runner* (`front-end/chat/voice-wasm/`, Rust, WebAssembly SIMD; `sh front-end/chat/build-voice-wasm.sh` writes
    `voice-wasm.js`, 67 KB; `voice-tts.js` wraps it): activations a row per phoneme or hop, every linear layer and
    convolution one blocked matrix product (4 rows by 4 outputs, each 16 int8 weights widened once), and a
    mixed-radix inverse FFT. `node front-end/chat/voice-selftest.mjs` checks it against PyTorch: durations within
    6e-6, audio at 79–85 dB SNR, 14× real time in Node on one Ryzen thread (12 s of speech in 0.86 s). The first
    version widened the weights to f32 at load (16–18×) and kept the dictionary as JavaScript objects, 137 MB in
    all, and voice mode crashed phones; the weights now stay int8 (the WebAssembly memory 75 → 30 MB, 90 → 46 MB
    after a 300-phoneme sentence) and the dictionary is searched as text (47 MB of heap → the text, ~12 MB;
    loading 433 → 22 ms).
  - *Text to phonemes* (`front-end/chat/g2p.js`): misaki's English G2P ported to JavaScript, with misaki's
    dictionaries and, for the words they lack, what misaki's eSpeak fallback said when the training data was made
    (`voice/lexicon.py`: 25,432 of the commonest unknown words in the teacher answers and real text, from 183,562 in
    the dictionaries; `lexicon.txt.gz`, 1.6 MB, with Kokoro's phoneme ids, sorted "word<TAB>phonemes" lines that
    `g2p.js` binary-searches in place). spaCy's tokenizer and tagger are
    rules: the tag matters for 790 words, mostly noun against verb ("use", "record"), guessed from the word before
    ("to" or a modal: verb; a determiner: noun; else misaki's default; defaulting to the noun did worse). Words
    in no dictionary are split into two known ones, else spelled out. `node front-end/chat/g2p-check.mjs` compares it
    with misaki on the training data's own clips: phoneme accuracy 99.61% (held out) and 99.21% (training), with 92.0%
    and 86.7% of clips exactly the same; most differences are stress on "that", "in" and noun/verb pairs, and
    brackets.
  - *In the page*: `student-voice-worker.js` loads `voice.bin` and the lexicon from `models/voice.json`'s `student`
    folder (`scripts/fetch_voice.py` copies `runs/voice/web` there, named by its contents), says each sentence and
    `voice.js` plays it through the page's audio, the next made while one plays; if it fails to load, the device's
    voice speaks instead.
  - *The talk screen* (`front-end/chat/talk-screen.js`): Talk opens it over the chat. The site's duck, big, in rings
    that swell with the microphone while you talk and with the voice's loudness (an AnalyserNode on what it plays)
    while it speaks, its beak opening with it; wide eyes while hearing, a squint while thinking. Under it what is
    loading (with a meter for a download) or what went wrong, in room kept for two lines, so a line that wraps
    doesn't move the duck (whose turn it is isn't written: the duck shows it, and screen readers alone hear
    the states, `#talk-sr`), the user's words as they are heard and the sentence being said, "Just talk, any time.
    Tap the duck to stop it.", and End (or Escape). Tapping the duck while it speaks stops the reply as talking over
    it would (`Voice.interrupt`).
  - *Memory* (Chromium, each worker on its own): the voice detector 148 MB on the ONNX runtime, the speech recogniser
    344 MB, the student voice 104 MB. Most of it is the runtime: each worker compiles its own copy of its WebAssembly
    (21.6 MB with WebGPU; the CPU-only build, 11 MB, saved 33 MB), and its memory options (no arena, no pattern
    planning) changed nothing. So the detector now runs in the voice's own WebAssembly (`Vad` in
    `front-end/chat/voice-wasm/`): Silero VAD v5's 16 kHz weights (`voice/vad_export.py`, `vad.bin`, 1.2 MB: a fixed
    STFT as a convolution, four convolutions, one LSTM step, a sigmoid), 31 MB for the worker, 0.35 ms a 32 ms frame;
    `node front-end/chat/vad-selftest.mjs` checks it against onnxruntime on recorded speech (within 7e-5, the same
    call on all 249 frames). `models/voice.json`'s `vad_wasm` names it; `vad` (the ONNX file) stays for pages loaded
    before.
  - *The speech recogniser in our WebAssembly too* (`front-end/chat/voice-wasm/stt.rs`, `hear-worker.js`): Moonshine
    tiny from Hugging Face's PyTorch weights (`voice/stt_export.py`, `stt.bin`, 27.8 MB, every matrix int8 with a scale
    per row; the int8 transcripts are the f32 ones on every test clip). Raw 16 kHz audio through three strided
    convolutions (the same int8 matrix product, reading runs of rows), 6 encoder layers with rotary positions on 32 of
    each head's 36 dimensions in interleaved pairs, then greedy decoding with cross-attention and a key/value cache,
    and SentencePiece pieces to text. `node front-end/chat/stt-selftest.mjs`: every clip's tokens exactly PyTorch's.
    The file streams straight into the module's memory. Chromium, the same 2.7 s question: +116 MB, loaded in 0.14 s,
    heard in 129 ms, against +360 MB, 1.05 s and 130 ms on the ONNX runtime. `voice.json`'s `stt_wasm` names it.
    So voice mode no longer loads the ONNX runtime at all (only `?voice=kokoro` does); with it loaded, a talk session's
    page held 410 MB where it held 684 MB that morning. Threaded too where the page is cross-origin isolated
    (`voice-wasm-mt.js` from `build-voice-wasm.sh`, up to three helpers through `chat-thread.js`): voice-wasm's `pool::par`
    shares out the matrix products by chunks of 32 output rows, the encoder's attention by head and GELU by chunks,
    with the chat's generation-tagged counter; attention's dot products are SIMD now. Chromium, the same text: a 2.7 s
    question 137 → 123 ms (SIMD) → 46 ms (3 helpers), 12.3 s of speech 756 → 715 → 239 ms. The student voice uses the
    same pool (at most 2 helpers, leaving 4 cores, since it speaks while the chat model may still be writing on the
    CPU): 15× → 44× real time with 3 helpers, the same audio (85 dB SNR against PyTorch); in a talk session the
    reply's first piece is ready 80 ms after it is written.
  - *Less memory still*: matrices that need no padding are read where they are in the file (`Reader::mat`), which
    then stays in memory, instead of being copied out of it (WebAssembly memory never shrinks, so the page held both):
    the recogniser's WebAssembly memory after a question about 62 → 34 MB, the voice's 30–46 → 27 MB. The detector and
    the recogniser share one worker and one instance (`hear-worker.js`, `Vad.within`), a worker less (about 30 MB):
    the detector's frames wait while a question is transcribed, tens of milliseconds, when nobody is talking over
    anything. Making room in WebAssembly memory can grow it, which detaches a buffer read before: `voice-tts.js` takes
    an address before reading `memory.buffer` (reading it first threw once the files were kept).
  - *Hopping in and out* (2026-10-31): Talk opens with a short spoken greeting, one of six at random ("What's on your
    mind?"), said as a reply of its own that the conversation doesn't keep; talking over it or tapping the duck stops
    it without touching the chat. Ending voice mode mid-reply used to let the sentences already made and waiting
    their turn play anyway (a cancel now starts a new `epoch`, and a sentence from an older one isn't played). The
    microphone is kept, muted, for 5 minutes after voice mode ends (or until the page is hidden), so opening it again
    doesn't ask again: Safari and Firefox ask each time it is taken anew. When the browser is going to ask
    (`navigator.permissions` says "prompt"), the talk screen says how to have it remember, in that browser's words
    ("Allow while visiting the site", "Remember this decision", Safari's Settings for This Website): no page can make
    that choice itself. The first piece of a spoken reply goes to the
    voice at the first comma after six words (`Sentences({ early })`), before its sentence ends, and the three-sentence
    limit counts whole sentences. Questions asked by voice keep their instruction in the conversation the model reads
    later (chat-worker.js `spokenTurns`), so the next turn reuses the session's keys and values. Measured (desktop CPU,
    two recorded questions): first word to first sound 2.0 s → 0.84 s and 1.7 s → 0.86 s. The second turn still read
    its 163 tokens afresh (2.5 s to the first word), because it went to the cooking package after the first went to
    the base model, and a package's part has its own keys and values; on the GPU that is about 0.2 s.
  - *Its own echo*: the device's voice plays through the system, whose echo cancellation removes it from the
    microphone, but most browsers don't cancel what a page plays itself, so the student voice kept interrupting itself.
    `EchoGate` (`voice-turns.js`) learns, while the voice is clearly playing, what share of it comes back in the
    microphone (against the loudest it played over the last quarter second, since the echo arrives late), and while
    it plays a frame counts as speech only if the microphone is 2.5 times louder than that echo explains. Simulated
    with the student voice's samples as the echo and a recorded question talked over it: echo alone gets through at
    most 2 frames in a row at 40% coupling and 4 at 150% (no echo cancellation; interrupting needed 8), and talking
    over it still interrupts. A margin of 2.0 let the 150% echo reach 8. It learns nothing while a turn is on: it
    would otherwise take a long interruption for a louder echo and shut the user out after about 0.6 s.
  - *A conversation, not turns* (2026-11-01). It used to work like a walkie-talkie: 0.7 s of quiet ended a turn,
    then the words were read, routed (the first question's package and notes loaded then, about 1 s), the
    conversation read and the reply written, so 2.5 s of silence passed between the user's last word and the
    reply's first sound (a recorded question in headless Chromium on the desktop CPU); a pause mid-thought sent half
    a question; talking over the reply did nothing until 0.25 s of clear speech, then stopped it for good, a cough
    included. Now:
    - *Reading ahead*: while the user talks, their words so far are read every 1.2 s (in turns under 10 s), shown
      on the talk screen and sent to the worker as `prepare`, which routes them, loads the packages picked (with
      their notes) and reads the conversation into their keys and values (`ChatSession.prefill`), so the question
      has only its own words left to read. At a pause (0.25 s of quiet, `pause`) the words are read again; if they
      sound finished they are asked ahead (`guess`, an `ask` the page doesn't show): its reply is written and made
      into speech but held back (`hold('ahead')`). If the user carries on (`resume`), that ask is stopped by its id
      and its messages ignored; once the turn is over (`commit`) the question is shown, the ask's messages so far are
      replayed (`adopt`) and the reply plays at once if ready. The worker runs asks one at a time in order and
      skips one stopped before it starts; `prepare` runs only when nothing is asked.
    - *When a turn is over* is set from its words (`voice-turns.js` `finished`, `waitFor`): 0.7 s of quiet after a
      question, 0.9 s after a sentence, 1.6 s after one left on "and", "the", "because", a comma or a dash, and 1 s
      if the pause's words aren't in yet. At first it was 0.42 s, 0.52 s and 1.4 s, and it cut people off at a pause
      mid-thought: the recogniser ends nearly everything it hears with a full stop or a question mark, so half a
      sentence sounds finished. It is never sooner than the 0.7 s of before, and the wait costs nothing: a reply
      asked ahead at the first pause is ready by then (see below).
    - *Thinking sounds*: if nothing of the reply is ready 0.45 s after the turn ends, a short "Hmm,", "Let me see."
      (after a question) or "Okay.", "Right." (after anything else) covers the wait, and "Just a moment." if it goes
      on 2.6 s more; made once when voice mode opens, not kept in the conversation.
    - *Talking over it*: it is turned down to a quarter at once (a gain on everything it plays), and no new sentence
      starts while the user talks (`hold('user')`). Listening noises ("mm-hmm", "yeah", "right"; `backchannel`) let
      it carry on; "stop", "wait", "hold on" (`stopWord`) stop it and ask nothing; 0.6 s of speech (`long`), or other
      words, stop it and are the next question. Talking again before the reply has said 1.5 s of itself carries the
      question on: the question and its reply are taken back (`retract`) and the two parts asked as one ("How do I
      stop my sourdough being so dense? It is made with rye flour.").
    - *One voice*: each piece of a reply is made on its own (`student-voice-worker.js`), cut where its first phoneme
      starts and trimmed of the silence the model leaves around it (0.35 to 0.5 s before each, the opening token's
      duration, and the full stop's pause after, keeping 60 ms after the sound), faded in and out over a few
      milliseconds, and scheduled on the audio clock after the one before, with 0.45 s after a sentence, 0.15 s
      after a comma and 0.3 s after a thinking sound. On three replies the quiet between sentences is 0.51-0.52 s:
      before, it was 0.73-0.9 s (the untrimmed silence), and the voice reading a whole reply in one go leaves
      0.35-0.58 s. The first version made each piece after the end of the one before (its last few words in front,
      only the new part kept), for its pitch to carry on, and left 0.24 s between sentences; it sounded worse: rushed
      (0.28 s between sentences, the same three replies 15-32% shorter), its pieces' starts cut out of running
      speech, and the pitch a little flatter (0.1-0.4 semitones less spread), so pieces are made on their own again,
      exactly as before apart from the trimming.
    - Measured with the same recording, the model already loaded: the first question's reply started 1.0 s after
      its last word (it was asked ahead 0.3 s into the pause, and its package and conversation were ready); the
      second, said over the reply, stopped it and was answered after a "Hmm," at 1.1 s, the reply itself at 3.6 s (2
      notes from the cooking articles to read, about 2 s on the CPU). The old code didn't hear that second question
      at all. With the model not yet loaded, the first question can't be asked ahead: a "Hmm," at 1.2 s, the reply at
      2.2 s.
    - With the longer waits and the pieces made on their own, the same recording on four of the desktop's cores
      (`taskset`; the reply's first words, from the last word): the first question 1.86 s → 1.07 s (before, a
      "Hmm," started at 0.86 s and the reply, ready soon after, waited for it; now the reply is ready as the turn
      ends, so there is none), the second, said over the reply, 3.25 s → 2.14 s (its "Hmm," 0.87 s → 1.34 s). Neither
      lost a microphone frame or underran the audio (`playoutStats`), so the voice and the microphone don't starve
      for CPU while the chat model reads ahead.
    - The browser can suspend the page's audio on its own (an output device changing or failing; headless Chromium
      does it under load, which leaves a browser test now and then with no microphone at all): voice mode resumes it.
  - *Kept for good* (2026-11-01): the voice's files (`stt.bin`, `vad.bin`, `voice.bin`, `lexicon.txt.gz`, 44.9 MB)
    were fetched with no cache of the page's own, so they lasted only as long as the browser's HTTP cache kept them
    (Firefox doesn't keep a file over 50 MB, phones drop big ones soon) and voice mode couldn't start offline. They
    now go in the cache storage as the model does (`voice-files.js`, `tiny-ai-voice-v1`), named by their folder's
    contents; those `voice.json` no longer names are deleted when voice mode opens, and "Downloading" shows only
    when something is.
  - *A warmer voice* (2026-11-09, issue #44, live in bundle `site-20261108-2203`, Release back-end 42531132715): the
    user auditioned Kokoro's stock voices and blends and chose af_sky at 0.7 with af_nicole at 0.3 (an original blend,
    not anyone's voice). `scripts/tts_data.py --voice af_sky:0.7,af_nicole:0.3` read the same texts, `voice/train.py`
    trained the student as before (`runs/logs/voice-sky.sh`, `runs/voice/sky`) and `voice/export.py --eval` checked it:
    held-out mel L1 0.2267 (af_heart's student 0.2435), pitch off by 15.2 Hz (18.6). The old voice is in
    `runs/voice/web-v1`.
  - *Reading as a person says it* (2026-11-09, after the user: "i want it to be better then kokoro";
    released the same day: bundle `site-20261109-0016`, Release back-end 42542347775, Release front-end 42542853651): misaki, and so Kokoro, reads "20–30%" as "twenty thirty percent", "e.g." as "ee-gee", "°F" letter by
    letter and "$5,000/month" as "five thousand dollars slash month". `speech-text.js`'s `spoken()` writes a sentence
    out as it is said before the G2P sees it (ranges, units singular or plural by what they count, temperatures,
    money with "million", fractions, times, abbreviations, symbols, slashes as "or"), and `plain()` drops Markdown's
    escapes (`\$`). `g2p.js` tells more words said two ways apart from the words around them (`twoWays`: read,
    close, live, present, produce, record…; `nounOrVerb` for the rest), says a spoken symbol as its word ("degrees",
    not spelled), and reads a word with accents as the word without them where only that is known. The lexicon was
    made again from the replies, the teacher's answers and the Wikipedia text (`voice/lexicon.py --extra 200000
    --min-count 2 --also ...`): 138,330 words beyond misaki's dictionaries (25,432 before), 2.5 MB. Measured with
    `scripts/speech_check.mjs` on lines from real replies (`tests/fixtures/speech`, each with what a person would
    say): the tuning set 163 of 163 said right (Kokoro's own reading 62), the held-out set 56 of 59 before it was
    looked at (Kokoro 16; 59 after its three were fixed); against misaki on 8,299 reply sentences the words said two
    ways agree 84.9% -> 91.6%; `g2p-check` clips exactly as misaki 276 -> 285 of 300 held out; words spelled letter
    by letter in the replies 4,879 -> 52.
  - *Less robotic* (2026-11-09, the user: "the voice and conversation still feels robotic";
    released the same day: bundle `site-20261109-0016`, Release back-end 42542347775, Release front-end 42542853651):
    - What it says. `scripts/voice_replies.mjs` asks the chat's model and packages, routed as the chat routes, 50
      questions as people say them (40 conversations, ten with a follow-up), as voice mode asks them, and measures
      the replies. With the note voice mode adds to a question alone: 53.8 words a reply (up to 132), lists in 2%,
      "I'm just a computer program" in 10%, 87% of contractions made. Another note did worse (64.2 words, lists
      10%); the base alone, without packages, wrote 57.2 words with half its contractions spelled out. A system prompt
      for voice mode (`chat-worker.js`'s `VOICE_SYSTEM`: talking out loud, like a friend on the phone, one to three
      sentences, no lists, greetings answered warmly without going on about being a program) with the note: 45.3
      words, no lists, 4% "I'm a program", 95% of contractions. Voice mode's questions and its reading ahead use it
      (`systemFor`); typed questions and summaries keep the model's own, so switching between typing and talking
      reads the conversation again once. Checked in headless Chromium with the real model: three spoken questions
      answered in three sentences each, the same typed question still a numbered list.
    - Most of the rest is the small-talk package: 936 of the 3,879 answers it learnt from (Llama-3.1-8B's, under a
      system prompt that asked it to say lightly that it is an AI when asked) bring it up, mostly unasked ("What
      should I make for dinner?" -> "I'm an AI, I don't have taste buds"); every other topic has 0-13. It says "I'm
      just a computer program" to a "Good morning!". `scripts/smalltalk_rewrite.py` has Qwen3-8B rewrite those answers
      without it (a few light words where the person asked about the assistant itself), and `runs/logs/smalltalk-v2.sh`
      trains the package again on them as the live one was. The first rewrite copied its instruction's example ("No
      sleep for me, but I'm all ears!" in 610 of 856), and the package answered "What should I make for dinner?"
      with it, so it wasn't released; told only to cut that part and keep the rest, the teacher rewrote 514 (412 that
      still said it left out, no sentence in more than 12). Released 2026-11-09 (bundle `site-20261109-0228`, Release
      back-end 42551216516): on the 50 voice questions "I'm a program" 4% -> 0%, 45.3 -> 41.7 words; typed, the
      small-talk replies 8% -> 0%, and "Tell me a joke." gets a joke, not "I'm an AI, just a computer program, no
      brain or feelings". Where someone asks about it ("what are you having for dinner?") it still says it doesn't eat.
    - How it sounds. Measured on the audio itself (YIN), the student's pitch moved 2.25 semitones on 40 held-out
      clips where Kokoro's moved 2.84, though the pitch it predicts moves 94% as much as Kokoro's: its decoder
      flattens what it is given. The runner now moves the predicted pitch further from its own mean, in log F0 over
      the voiced hops (`voice-wasm`'s `widen_pitch`, `speak`'s `range`): 1.4 gives 3.02 semitones, Moonshine tiny
      hearing as many words right (2.0% wrong at 1, 2.3% at 1.4). The page uses 1.35 (`student-voice-worker.js`'s
      `PITCH_RANGE`; `?pitch=1` for the voice as it was). At 1 the runner is unchanged (`voice-selftest.mjs`, 81-83 dB
      against PyTorch). Its pace, 161-173 words a minute with the pauses, is a person's, so the speed stays.
      `scripts/voice_render.mjs` speaks replies as voice mode does (pieces, `spoken()`, trimming, pauses) to WAV files,
      for hearing a change before it ships.
    - The user's listening, before it shipped (six replies as voice mode said them before and after these changes,
      made with it, `runs/build/voice-talk/listen`): after better 4 times, the same twice, before never; of the pitch
      at 1, 1.35 and 1.6, 1.35.
    - Downloads: `fetch_voice.py` now puts the student voice (`voice.bin`, the lexicon: 16.8 MB) and the speech
      detector and recogniser (`vad.bin`, `stt.bin`: 29.0 MB) in folders of their own, each named by its files, so a
      new voice or lexicon costs 16.8 MB to download again, not all 45.8 MB (the first release with it moves both).

**Request check** (2026-11-16, behind a button, the 2B and 4B only): a page a reply writes is also checked against a
list of what the request asked for, held through the conversation, and written again where something is missed
(`code/world.js`; `docs/packages.md`, *A list of expectations* and *The loop, built*). Since 2026-11-17 (local, not released) a model answering alone may write 6,000 tokens a reply, 8,000 with a context of 24K or more, never more than half the context (`aloneTokens` in the worker; 4,000 before), and the room kept for its reply is that much, so a long conversation is summarised before the reply would run into the context's end. Since 2026-11-17 (local, not released) each thing asked for also shows the thing seen that a small trained predictor puts nearest to it (`code/world-predict.js`, `code/world-predictor.bin`, the worker's `near`; `docs/packages.md`, *The predictor in the chat*), in the Claims box and the reply's claim store; and the judge has a stricter wording (*The judge's wording against the readers' key*). Since 2026-11-17 a program with no page also gets a test for each thing asked for, written by the model from the code and run in the sandbox (a passed or failed test is that expectation's verdict, the judge asked only where none ran; for pages the tests proved less right than the judge and are off, `?tests=pages`; `docs/packages.md`, *A test for each thing asked for*).

**Settings in a dialog** (2026-11-17, the user: "improve the settings look to be a pop out modal"): the switches that
sat in a row under the question box (folded behind Settings only on a phone) are a dialog over the page on every
screen (`#settings-box`, opened by Settings; Close, Escape or a click outside closes it), grouped as Answers,
Abilities, Checking code, and Speed and memory, each with a line saying what it does. Claims stays a button beside
Chats; Req check is a row in the dialog (shown for a model answering alone). The Packages switch is remembered apart
for a model that answers alone (`chat-packages-own`) and starts off there (the user: "turn off packages for 4b and 2b
by default"; with its JavaScript package the 4B answered a console program's every level as an HTML page): the 4B
uses its own package only once the switch is turned on. The 0.8B's stays on by default.


**Reading other sites through a relay** (2026-11-18, a prototype on this machine; nothing of it is in the page or
deployed). A page can't read another site (the browser's same-origin rule), so the model can't browse from the chat.
The prototype: a relay (`scripts/relay.mjs`: `GET /fetch?url=`, this machine only, http and https, no private
addresses, 3 MB, 15 s, no cookies) fetches the address and gives the bytes back with the header that lets a page read
them, and the chat's reader (`chat/web-read.js`, `readPage`) makes of the HTML, which is never run, a numbered list for
the model: the things for sale (from the page's data, JSON-LD or a framework's state, and from its layout: a price,
the box round it with a link, that box's name), a search box (a GET form), the links that lead on (the page's own
before its menus) and some text, in 4,500 to 6,000 characters where the page is 0.8 to 2.4 MB. It says when a site
refused us (`blockedBy`) and when a page is built by its scripts. On a search for "shorts" at 13 shops
(`scripts/relay_shops.mjs`, from this desk, a home connection): 7 give five or more things for sale (The Iconic 42,
Target 45, Amazon 42, Nike 20, Patagonia 16, Cotton On 13, Chubbies 7), 4 refuse (Kmart, Uniqlo and eBay with 403,
ASOS drops the connection: they tell Node's fetch from a browser) and 2 are built by scripts (Big W, Gymshark).
DuckDuckGo's plain page reads as links. The 4B browsing with it (`scripts/relay_agent.mjs`, `runs/logs/relay-agent.sh`:
each step it sees the task, what it has done and the page, and says one line, FIND, OPEN, GO n, TYPE n words or
ANSWER; the answer's prices are then held against the pages it read and its [n] become addresses) answered all six
tasks tried in 1 to 6 steps and 2 to 6 seconds, and no price in an answer was one it hadn't read. Two are what was
asked with the product's own link (linen shorts at Target $35, Nike running shorts $44), two are right from the search
page's own lines (Patagonia Baggies $99, a library's hours), one names a real pair and price but "cheapest" of 20
shown, unsorted, and one, after a shop answered "too many requests", gave search results' titles ("under $40") as
prices. Not built: the relay for the site (a tunnel that carries the page's own encrypted connection, so the relay
sees the host and not the page), limits a user. From a data centre (the same relay as a Lambda function in Sydney
behind a function URL and a key, `runs/build/relay/aws/relay-test.yaml`, made for the test and deleted after it): the
same 7 shops readable, the same 3 refusing with 403, ASOS and Big W timing out; so those that refuse do so for the
fetch not being a browser, not for where it comes from (one run, one address, a dozen requests).

**The Web switch** (2026-11-18; `chat/web-browse.js`, in the page, not released: the site has no relay). With a
relay set (base.json's `relay`, or `?relay=<address>` for a browser, taken only if it is on this machine so that a
link can't point someone at a stranger's relay, `?relay=0` to forget it) the settings show
**Web**, off until turned on. With it on, a message to go to the web for (`wantsWeb`: it starts with `/web`, names a
site, or asks to find, buy, look up or price something; never one for a document) isn't sent to the model as a
question: the model browses (`browse`), a line a step beside the conversation (`sideAsk`, the base alone, greedy; up
to 8 steps; the same address isn't fetched twice, the model is told it has seen it), the line above the reply says
what it is doing ("On the web: Reading target.com.au…", its tooltip the steps), and its answer is the reply: each
[n] it cites becomes a link named by its site, a price that was on no page read gets "Not confirmed: … was on no page
I read", and the sites read are listed. Stop ends it; a first question waits for the model to load. Replies now
render `[words](https://…)` as links (`md.js`; they open in a new tab). In the real chat with the 4B on the GPU
(`scripts/web_chat.mjs`, the local relay) the six tasks take 2 to 9 seconds and 1 to 3 steps: five answer what was
asked from a page read (men's shorts under $40: Champion at Myer, $23.99; linen shorts at Target $35; Baggies $99;
Nike Miler $44; the library's hours) and one answers from the wrong shop (asked for The Iconic's cheapest, it opened
"iconic.com.au", which isn't the shop, searched, and gave Factorie's). Without the switch the same 4B answered
"between AUD $45.00 and $85.00" for Target's linen shorts and "$119" for the Baggies, from nothing. On the CPU a step
is about 30 seconds (it reads 1,500 tokens of page each time). What a release needs: a relay of the site's own, which
is a new public endpoint anyone could fetch through (limits on who and how much, and the tunnel design if the relay
isn't to see the pages).

**The request check on the web** (2026-11-18; `browse`'s `check`, `claimsOf`; `code/world.js`'s `LIST_SYSTEM_WEB`,
`JUDGE_SYSTEM_WEB`). With Req check on (a model answering alone), a web question's two views: the model lists what
the answer must show ("The shorts are from Target Australia.", "The answer gives a link to the shorts."), held with
the chat as a page's list is; when it answers, the page records what happened in lines of its own (what the answer
says, each link it gives with the thing's name, price and site, the sites read, a price that was on no page read);
the model judges each line of the list against the record; and with something not met it is sent back to look, up to
two more answers while each meets more than the one before, the one that met most being the reply. Under the reply:
"Answer checked: 3 of 4 things asked for seen", the list with a mark each, and the run in the Claims box. Going
round in circles (the same address asked for twice running) the model is made to answer from what it has. The six
tasks in the real chat with the 4B on the GPU: five are judged all met (3 of 3, 4 of 4, 4 of 4, 4 of 4, 2 of 2) and
are right as read here, in 3 to 8 seconds; the sixth (The Iconic's cheapest, answered from Factorie) is judged 2 of
4, sent back, and comes back no closer, so the check says so under the reply but the model doesn't mend it. In a run
on the CPU (other numbers, other first steps) the check also judged a "sorry, I cannot find" answer 0 of 4. Its misses
seen: "cheapest" can't be known from a page not sorted, and an expectation the request never made ("does not include
prices from other countries") is listed and called met.

**The web extension** (2026-11-18; `front-end/extension`, not in any store yet; the Web switch itself went out
switched off with the front-end release of 6b03b23, Release front-end 44232228144). An extension does the relay's job
in the visitor's own browser, so nothing passes through us: `background.js` fetches an address for the chat (http and
https on the internet only, never this machine or a private network, GET, without the browser's cookies or logins, 3
MB, 15 s), and `bridge.js`, a content script on tiny-ai's own pages only, carries the page's requests to it
(`window.postMessage`: `fetch` and `result`, `ping` and `hello`). The chat takes pages from it where it answers
(`web-browse.js`: `extensionSource`, `watchExtension`; a relay otherwise, `relaySource`), and Web's line in the
settings says which. The switch now shows where there is an extension, a relay, a way to get the extension
(base.json's `webExtension`: `{ chrome, firefox }`, the store's page and the signed file) or on this machine; turned
on with nothing to fetch pages with, it opens a dialog that says why an extension is needed and has the button for
this browser (Firefox takes a signed file from our own site with its own prompt; Chrome and Edge only from the Chrome
Web Store, so the button opens the store's page), or, with no address yet, how to load it from its folder; the page
asks for the extension every two seconds while the dialog is open and turns Web on when it answers (after a reload
too: `chat-web-wanted`). Loaded from its folder into headless Chromium (`node scripts/relay_shops.mjs shorts <out>
extension`): the same 7 of 13 shops readable as through the relay, and DuckDuckGo's page answers it with "bots use
DuckDuckGo too", a challenge (`blockedBy` knows it now), where the relay got results the same hour; whether that is
the headless browser or the extension's kind of request was not known. In Firefox 160 (a fresh profile, headless, the
extension added as a temporary add-on) DuckDuckGo gives it ten results and The Iconic its page, so it was the
headless Chromium. Firefox runs no content script whose match names a port (`http://localhost:8787/*`: the page got no
answer and the dialog stayed), so the manifest's matches are `http://localhost/*` and `http://127.0.0.1/*` and
`bridge.js` holds the local site to ports 8787 and 8788 itself. To
publish: Mozilla's signing of the file (unlisted, automatic) and a Chrome Web Store listing, both under the user's
accounts, then `webExtension` in base.json. Signed by Mozilla on 2026-11-19 (0.1.0, unlisted; `set -a; . ~/.amo; set
+a; npx web-ext sign --source-dir front-end/extension --channel unlisted --artifacts-dir runs/build/extension`, the
key in `~/.amo`): the signed file is `front-end/extension/tiny-ai-web-0.1.0.xpi`, which the build copies as it is and
the deploy serves as `application/x-xpinstall`, and `runs/site/models/base.json` names it (`webExtension.firefox`,
written by hand: `chat-export` writing the first model anew would drop it). So Firefox shows the Web switch and its
dialog's button installs the extension; Chrome and Edge show nothing until the store has it.

#### A card of the page under the answer

2026-11-18, the user: "is it possible to have a little render of the page". Under an answer from the web is a card of
the page it was given from (`web-browse.js`'s `cardOf`, drawn by `webCard` in `chat-app.js`): the site's icon, the
page's title and site, then up to six of the things for sale it showed, a picture, a name and a price each, each a
link, the ones the answer cites first and outlined. A page with nothing for sale (an article) is its own picture, the
one it gives to be shared with (`og:image`); one price on such a page is not a shelf, and a page with neither gets no
card. The reader takes a thing's picture from the page's data (`image`, `thumbnail`, `imageUrl`…) or from the `<img>`
in its box, or the nearest box round it of up to 14 links (Amazon's is seven boxes up). The chat's page may show no
other site's picture itself (it is cross-origin isolated), so a picture comes through what fetched the page: the
relay's own address for it, or from the extension as a `data:` address (pictures only, 1.5 MB at most, no cookies).
In Firefox 160 with the real extension: all six pictures and the icon on The Iconic, Target, Amazon, Nike, Patagonia,
Cotton On and Chubbies, and Wikipedia's article as its picture. The user's first try showed a card of DuckDuckGo's results (two sites' logos): the model had
answered from the search results. An answer given there with no site read is now sent on to a result once ("these are
search results, not the site itself"), a search repeated on its own results is told to GO to one by its number, and
the card is never of the search page (answered from it all the same, the card is the last site read). A picture is
taken from a page's data only where it is a whole address (Target's data names a path its scripts build on, and the
`<img>` has the picture). The real 4B in the chat through the relay after that: Target's linen shorts, shorts under
$40 and Patagonia Baggies each answered from a shop's page in 11 to 16 s with a card of six, 5 or 6 pictures drawn.

The user's next try: "find me linen shorts at Target for a man" answered, then "can you find them in the color blue"
searched the web for blue and read a shop called Blue Bungalow, since a follow-up was browsed for alone. Now a message
after a web answer that goes on from it (`followsWeb`: short, pointing back or changing what was asked; not "thanks")
goes to the web too, and the model first writes it out whole from the request before (`FOLLOW_SYSTEM`; the 4B wrote
"Find me blue linen shorts at Target for a man." and "What do Patagonia Baggies shorts in the 7-inch length cost in
Australia?"; the line above the reply says what was looked for). Three things found on the way with the real 4B: a
FIND made on a shop it had just opened, or on any page of the site the task names, went to the whole web and ended on
another shop (Myer), so there it is typed into that site's search box; Target's search box names no address (its
scripts send it), so such a box goes to `/search`; and its newsletter's email box was taken for a search box (boxes
for an email, a postcode or a password are passed over). After them the Target request is answered from Target's
men's linen shorts with a card of six pictures. The blue follow-up stays on Target but answers the same shorts: a
shop's list doesn't say the colours, and the request check marks that as not seen.

The card is drawn when the answer is given and is
not kept with the chat: a conversation opened again shows the answer without it. Not built: a miniature of the page
itself in a frame without scripts (the page's own pictures and styles would have to come past the same isolation).

#### Tested with the real 4B, and what that changed

2026-11-19, the user: "can you test it and iterate with it". Two lists asked in the real chat (`scripts/web_chat.mjs`,
the 4B on the GPU, the local relay, Req check on; `runs/build/relay/iter1-tasks.json`, 21 messages in 15 conversations
of which 18 go to the web, and `iter4-tasks.json`, 17 more written after the first fixes), every answer read by Claude:
right is the thing asked for, from a site's own page, with a link that leads to it.

| | first list (18) | second list (17) |
|---|---|---|
| as released on 2026-11-18 | 6 | |
| after the first fixes | 15, then 14 | 8 |
| after the second | | 12 |

What was wrong, in the order found:

- **The model said its own line again.** What it had done was shown to it as its own lines ("4. FIND men's linen
  shorts (you did this already…)"), and it read the last one back: ten FINDs of the same words. Now what was done is
  told in plain words ("Searched target.com.au for “linen shorts men”: 39 things for sale on the page"), and a step
  that led nowhere is a note above its next line, said once, never written into the list. No loop in any run since.
- **Target's second search showed nothing.** Its results page has a search box named `search` in a form with no
  address, where its front page's is `text`: `/search?search=` is an empty page. A guessed box on a page that is
  itself a search takes that page's own address and word (`searchOf`), and a box that showed things for sale is
  remembered for the site's later pages (`boxes`).
- **The search engine's page was read as any page**: its menu and feedback links numbered, the advertisements first,
  no site by a result and a list of countries for its text. It has a reader of its own (`searchResults`): each result's
  title, its site and the words under it. With the site shown the model picks the shop's own (Cotton On's, Kathmandu's)
  where it took a reseller's before.
- **TYPE was written as the help put it** ("TYPE 2 words search box 3"). The help gives an example now, "search box"
  is dropped from the words, and a number that is no box means the page's box.
- **A price that was no thing for sale** ("Find out more | $7.95", "Free delivery over | $60") was cited as the
  thing's link: such names are left out (`NOT_SOLD`), a search box's number is never a link, and number 0 is the page
  itself, which an answer that cites nothing gets (an article, one thing's own page; not a price from a shop's list).
- **Colours.** One thing's page lists the colours its data gives, each with its own page ("Colours this comes in:
  [2] Denim Blue"): "can you find them in the color blue" is answered with Denim Blue and its link.
- **Shopify shops whose lists are built by scripts** (Kathmandu: three stray prices for 52 jackets): the products
  are read from the page's own scripts (`shopifyInline`: title, handle, price in cents), and failing that from the
  shop's search suggestions (`/search/suggest.json`; `/collections/<name>/products.json` is refused with 429 or
  missing).
- **A guessed search address that is wrong** (The Iconic's `/search` is "page not found"), or a search asked from
  the page of the site the task names with no box at all (Decathlon), goes to the web's search kept to that site
  (`site:`).
- **A page that would not show ended the looking**: the model was left on the error page with no numbers to follow.
  It stays on the page before it now, and is told to pick another.
- **A price limit**: of a long list the things under it are shown first ("the 9 under $150 first"; The Iconic's
  first 20 rain jackets were all dearer), and "cheapest" sorts by price. A shop's box is not sent the limit, nor
  quotation marks, nor the shop's own name.
- Smaller: "they" makes a follow-up ("do they come in a 7 inch length?"), the weather, a latest version and "who is
  the current…" go to the web, a page with no `main` is read without its menus (Target's began with 3,000 characters
  of Christmas categories).

Still wrong after them: shops that refuse to be read this way (Kmart, Big W, JB Hi-Fi, Asics, Dick Smith: the answer
then comes from a reseller's or a deals page, or says the page would not open); pages built by scripts with nothing
in them (the Bureau of Meteorology's forecast); a second follow-up ("which is the cheapest?" after "in blue") about
one time in two; and the judge passes a wrong kind (a down jacket for a rain jacket). One wording was tried and taken
back: "Speak to the person" made the answers "You found a…".

**Does this question need the web?** The user: "what about stuff like this how old is tom cruise". The word lists
(`wantsWeb`) don't send that anywhere. With Web on, a short question they miss (`mayWantWeb`: not a sum, not code, not
something to write) is put to the model first, one word back (`WEB_NEED_SYSTEM`, `needsWeb` in `chat-app.js`).
In the real chat with the 4B, of 12 questions that need looking up ("how old is tom cruise", "who is the ceo of
qantas", "did the Reserve Bank change interest rates this month?") 11 go to the web (not "who plays the lead in the new
Superman movie?"), and of 18 that don't ("why is the sky blue?", "how do I boil an egg", "who are you?") 17 stay ("is
it better to rent or buy a house?" goes). The first wording sent 7 of the first 10: it had no word for who holds a job
now, a film's cast or a building's figures. Answered alone, those three were made up or stale. The question costs
about a third of a second on the GPU.

**The question after a tool turn failed** (2026-11-19, the user's conversation: an email, "can you put in the date"
answered with `check_time`, then "can you fill in the details" got "Error: more than 1024 positions"). Think on Auto
(`needsThinking`) and the choice of a file (`#choose`) read the last question and the one before it, and the one
before carried its tool calls after `TOOL_MARK`: the prompt then took the tools' system text (about 1,100 tokens),
more than the judge's 1,024 positions. Both read the questions alone now (`questionOf`). Live since the tools were
released on 2026-11-09, for every question straight after a tool turn with Think on Auto. Replayed in the real chat
(`THINK=auto node scripts/web_chat.mjs`): the fourth message is answered.
