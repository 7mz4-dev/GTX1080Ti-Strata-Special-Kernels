# Inkling-2-Mini IQ3_S on the Tesla P100 (2026-11-26)

Thinking Machines Lab's Inkling-2-Mini, **ISTA-DASLab's GSQ-RCO IQ3_S** (11.4 GB), served by PolyStrata
(KurrynDev13/PolyStrata-Inkling2, commit fb9880ff) with Pascal kernels written for this card. It replaces the
Unsloth UD-Q8_K_XL setup of 2026-11-22..25, which was deleted on 2026-11-26 morning. That tree went with it, so the
old P100 kernels were not restored: the ones here were written again for this file's formats.

Everything below was measured on this PC: Tesla P100 16 GB (CUDA 12.9, sm_60), Xeon E5-2697 v3, 20 CPU threads,
`--kv q8_0`. Old Q8 numbers are from the logs of 2026-11-22..24, as recorded in the session transcripts.

## Where things are

- Model files (SATA SSD): `~/models-sata/inkling2/` (IQ3_S GGUF, picture projector, DSpark drafter).
- Engine and notes: `~/Inkling2-P100/` (`bin/` served binaries and launcher, `run/inkling-iq3s.json` the server
  config, `src/` the fork, the build and the patches, `tools/` and `tests/`, `results/`).
- llama-swap model **`inkling`** (aliases `inkling2`, `inkling-iq3s`). Smart is still the one preloaded at start.
  Config backup: `~/.config/llama-swap/config.yaml.bak-2026-11-26-before-inkling-iq3s`.

## What changed (all on the local git branch `p100`, patches in `src/patches/`)

1. **IQ1_S on the GPU.** Layers 0-2 keep their routed gate/up experts in IQ1_S, which the fork had no GPU kernel
   for: 384 experts ran on the CPU and the card waited 24.7 ms a token for them. Added (llama.cpp's own dot product
   and dequantizer). Same answer, token for token.
2. **All experts stay in VRAM.** The attention cache's growth always cut experts out of the cache, even with 5 GB
   of the card free. Now it takes the free VRAM first. 2,926 -> 3,072 experts in VRAM.
3. **Dense matrices** (`STRATA_KQ_DENSE_SM60=1`): the Q6_K/Q5_K/Q4_K/IQ4_XS/Q8_0 XMAD kernels from the Smart P100
   work (`kq_dense_sm60.cuh`).
4. **Routed experts** (`STRATA_SLOTS_SM60=1`, new `slots_sm60.cuh`): codebooks and sign masks in shared memory,
   activations staged as 16-bit pairs, 16-bit multiply-adds; IQ1_S, IQ2_XXS/XS/S, IQ3_XXS/S gate/up and IQ4_NL down.
   Each 32-value block's integer sum and scale arithmetic is the fork's own.
5. **Loop controllers** (`STRATA_INK_FAST_CTRL=1`, `STRATA_INK_CTRL_SM60=1`): 90 -> 30 us a layer step.
6. **Decode attention spread over the card** (`STRATA_INK_SPLIT_KEYS=32`): under 128 keys a row ran as 8 blocks.
   The join kernel then has to scan every split (fixed: a first try gave broken text).
7. **BF16 / F32 products** (`STRATA_P100_GEMV=1`): a warp a row instead of a 1,024-thread block a row.
8. **dp4a on sm_60** as PRMT + XMAD, in the fork's kernels and in llama.cpp's prompt kernels
   (`src/llama-sm60-xmad-dp4a.patch`): same integers.
9. **DSpark drafter** (`--draft-model inkling2-dspark.gguf --window 4`). ISTA ships none. Unsloth's
   `dspark-Inkling-2-Mini-Q8_0.gguf` is in a layout the fork does not read ("dflash"), and the engine re-packs any
   drafter to Q4_0 at load, so a Q8 file would only add a second rounding. The drafter was made from Thinking
   Machines' original BF16 `mtp.safetensors` (`tools/convert_inkling2_dspark.py`), as the old Q8 setup's was.
10. `--prompt-batch 2048` (prompt reading 336 -> 366 tok/s on 5.6K tokens).

Every switch is an environment variable in `run/inkling-iq3s.json`; removing it gives the fork's kernel back.

## Speed

Engine alone (CLI), greedy, 38-token code prompt, 256 tokens:

| step | tok/s |
|---|---:|
| fork as downloaded (IQ1_S experts on the CPU) | 28.5 |
| + IQ1_S on the GPU, all experts in VRAM | 30.8 |
| + dense kernels | 32.0 |
| + loop controllers | 35.3 |
| + expert kernels | 43.4 |
| + attention spread | 46.2 |
| + BF16 products, lane tuning | 50.4 |
| + DSpark drafter, window 4 | **67.9** |

5,626-token prompt: reading 289 tok/s (fork) -> **366 tok/s**; decode after it 29.1 -> **48.2** (50.0 with DSpark).

## Quality of the kernels

Teacher-forced check (64 prompt tokens + 448 forced, top-40 at every step, two texts: prose and Python), against the
fork's stock kernels on the same file (`tools/forced.sh`, `tools/topk_compare.py`):

| | same top-1 | mean KL |
|---|---:|---:|
| stock kernels run twice | 100% | 0 |
| one float-order change alone (dense kernels) | 96.7% / 96.7% | 0.0053 / 0.0054 |
| everything that is served | 95.8% / 97.3% | 0.0062 / 0.0040 |

All of it is summation-order rounding (the old Q8 port measured the same effect: KL 0.003 for the order alone).

## Against the old Q8 setup (through the server, model defaults: temperature 1.0)

The old test scripts were deleted with the tree; their task names, right answers, token limits and results are in
the transcripts. `tests/tasks.py` has five new tasks in the same five categories, graded the same way (an `ANSWER:`
line; 12 tests for the code), at the same limits (6,000 tokens at effort none, 12,000 at high). The prompts are new,
so the pass counts compare the models only roughly; the speeds compare directly.

| | Q8 (UD-Q8_K_XL, old P100 build) | **IQ3_S (this build)** |
|---|---:|---:|
| Files / VRAM | 22.9 GB file; 2,691 of 3,072 experts in VRAM | **11.4 GB file; all 3,072 in VRAM** |
| Short answer, 256 tokens (llama-swap / server) | 54.6 tok/s (one sampled request) | **58.8-60.0 sampled, 62.7-64.0 greedy** |
| Engine alone, 38-token code prompt, greedy | 52.3 tok/s | **67.9** (50.4 without the drafter) |
| Prompt reading | 363 tok/s (5,678 tok), 369.7 (8,670 tok) | **366** (5,626 tok), 347 (11,412 tok) |
| Decode after a ~5.7K prompt | 46 - 47.4 tok/s | **48.2** (50.0 with the drafter) |
| Tasks, thinking none | 2/5 (3 ran out of tokens), ~51 tok/s | **4/5** (1 ran out), 10,568 tokens, 53.4 tok/s |
| Tasks, thinking high | 4/5 (the code one ran out), 32,186 tokens in 628 s, 51.2 tok/s | **5/5**, 15,755 tokens in 281 s, 56.0 tok/s |
| Quality vs the full model (model cards) | Unsloth: UD-Q8_K_XL is their reference | ISTA: 99.2% of the base model's AIME25 / GPQA-D / LCB v6 average (xhigh) |

The tasks (right answers computed by brute force): permutations of 1..7 with no consecutive neighbours (646),
knights and knaves (A, E), O(n) count of subarrays with a sum divisible by k (12 tests), 3^2026 mod 1000 (329),
eight dice showing all six faces (665/5832). At effort none the model still thinks (the model card says the lowest
setting does not turn thinking off); T1 used the whole 6,000 tokens there and was right at high (9,221 tokens).

## Long context (the 256K setting)

- **227,771-token prompt** (fork docs with a code word hidden 5% in, through the server): read in 24.5 min (155 tok/s
  on average; 347 tok/s at 11K, slower as the 8 full-attention layer steps grow), then answered at 13.1 tok/s.
  The first try's 64 tokens all went to thinking; asked again (227,770 tokens reused, 13.6 s), it answered
  **"PELICAN-47", right**.
- 46K-token prompt (engine alone): reading 295 tok/s, decode 36.5 tok/s, all experts still in VRAM.
- Where long-context time goes: at 46K, attention is 31% of decode. The 8 full-context layer steps take 1.1 ms each
  (85 GB/s). The kernel is limited by instructions a key (three warp sums, six exponentials and eight int-to-float
  conversions for every key), not by memory: loading the next keys early changed nothing. A faster one needs
  integer dot products a key; not done.
- `STRATA_INK_ATTN_Q8V=1` (a lane reads 4 consecutive codes of the q8_0 cache): +1-3% at 5.6K and 46K, kept.


## Tried and not kept

- Global loads through L1 for the IQ kernels (`-dlcm=ca`): no gain (35.24 vs 35.31 tok/s).
- XMAD in place of VMAD for the fork's own dp4a: same speed (kept: identical results, faster in llama.cpp's MMQ).
- Expert kernel lanes / rows: 4, 8, 16 lanes a row and 1-2 passes; 8 lanes, 1 pass for gate/up kept (+2%).
- Dense kernel lanes for 2304-wide rows: 4/8/16 for the large matrices within noise; 8 for the small ones (+1%).
- Attention split 64 / 16 keys: 45.5 / 45.5 vs 46.2 tok/s at 32.
- DSpark window 2/3/5/6: 60.2 / 66.2 / 66.5 / 67.9 vs 67.9 at 4 (4 kept: less wasted work on harder text).

## Switches (environment, in `run/inkling-iq3s.json`)

`STRATA_KQ_DENSE_SM60`, `STRATA_SLOTS_SM60` (+ `STRATA_SLOTS_PASSES`, `STRATA_SLOTS_TPR`, `STRATA_SLOTS_DTPR`,
`STRATA_SLOTS_DPASSES`), `STRATA_INK_FAST_CTRL`, `STRATA_INK_CTRL_SM60`, `STRATA_INK_SPLIT_KEYS`, `STRATA_P100_GEMV`,
`STRATA_KQ_TPR_BIG` / `STRATA_KQ_TPR_SMALL`, `STRATA_INK_ATTN_Q8V`. Without one, the fork's kernel runs. Rebuild:
`cd ~/Inkling2-P100/src && ninja -C build-sm60 strata-poly` (PATH with ~/cuda-12.9/bin and the venv's ninja), then copy
`build-sm60/strata-poly` to `bin/`.

## DFlash 2 vs DSpark (2026-11-27)

`incoai/Inkling-2-Mini-DFlash2` (and `strata-engine/Inkling-2-Mini-DFlash2`, a re-quantized copy for official
Strata's own Inkling engine and its SQ-20 model format, which this engine does not run). The PolyStrata fork has no
DFlash 2 support, so the test ran on **llama.cpp b12777** (`src/llama.cpp-df2`, sm_60 build, the same XMAD dp4a patch),
which has DFlash 2 and DSpark drafting on the same target hooks.

Making DFlash 2 work for Inkling in llama.cpp took four local fixes (the first try accepted 3 of ~20,000 drafts):
1. Tap ids as in the checkpoint (5, 23, 41, 48 = layer visits ending at the final norm; the converter adds 1 for Qwen),
   `DFLASH_TAP_AS_IS=1` in `conversion/qwen.py`.
2. The real 200,058-token vocabulary (the converter took the padded 201,024 from the HF tokenizer and the draft
   proposed padding ids): `tools/fix_dflash2_vocab.py` takes the tokenizer from ISTA's DSpark file and cuts the
   selector codebooks to 200,058 rows.
3. Inkling's embedding norm (`token_embd_norm`) on the block's anchor and mask embeddings, as llama.cpp already does
   for Inkling's DSpark (`src/models/dflash.cpp`; the tensor is copied into the draft file).
4. The selector's soft cap after the path correction (`selector_softcap_mode: after_correction`), `DFLASH2_SOFTCAP_AFTER=1`.

File: `~/models-sata/inkling2/llamacpp/dflash2-Inkling-2-Mini-Q8_0-inkling.gguf` (Q8_0, 538 MB). DSpark: ISTA-DASLab's
`dspark-Inkling-2-Mini-Q8_0.gguf`. Same IQ3_S target, 2 rounds of 4 requests (`tests/spec_bench.py`,
`tests/drafters_matrix.sh`, results `results/drafters-2026-11-27/`); "per step" = tokens a verification step gives:

| llama.cpp, IQ3_S | code greedy | code sampled | prose sampled | reasoning (effort high) |
|---|---:|---:|---:|---:|
| no drafter | 25.2 tok/s | 25.1 | 25.2 | 24.2 |
| DSpark, 3 drafts | 28.3 (2.46 per step) | 25.5 | 21.4 | 29.5 (2.72) |
| **DFlash 2, 3 drafts** | **31.1** (2.69) | **27.4** | **22.8** | **32.9** (3.01) |
| DSpark, 7 drafts | 22.4 (3.20) | 17.4 | 13.0 | 21.0 (3.22) |
| DFlash 2, 7 drafts | 27.4 (3.82) | 22.9 | 17.1 | 27.5 (4.15) |

- On the same engine **DFlash 2 is faster than DSpark in every case**: +7-12% at 3 drafts, +22-31% at 7.
- Both are fastest at 3 drafts on this card: checking 8 rows costs much more than 4 on a MoE (more distinct experts).
- llama.cpp itself is half as fast here as the tuned PolyStrata engine (25 vs 50 tok/s without a drafter), so the
  served setup (PolyStrata + DSpark, window 4: 58-68 tok/s) stays the fastest. DFlash 2 would need a port into the
  fork's Inkling engine (a new block pass with the 2-tap convolution, a top-16 over the vocabulary, the selector walk);
  from the per-step numbers and its ~40% larger drafter, an estimated +5-10% there. Not done.
- The served drafter (`inkling2-dspark.gguf`, from Thinking Machines' `mtp.safetensors`) has the same layer bytes as
  ISTA's BF16 DSpark (checked by SHA-256; only the mask embedding is stored in another shape).

## DFlash 2 in this engine (2026-11-27, served since then)

Ported into the fork's Inkling engine (`src/poly/inkling2.cpp` `load_drafter_df2` / `df2_commit` / `df2_block`,
kernels `df2k::` in `kernels_inkling2.cu`). It runs on the DSpark plumbing (the same taps, the drafter's K/V rings,
prompt-cache rows, the draft window) with its own weights, context update (taps -> fc -> hidden_norm -> each layer's
K/V), block pass (5 layers, the 2-tap dynamic convolution before and after attention and FFN, attention over the
2,048-key ring plus the block), and head (the model's head on the drafted rows, top-16, the selector lattice with the
soft cap after the correction, greedy walk). Drafter file: `~/models-sata/inkling2/inkling2-dflash2-Q8_0.gguf` (the
llama.cpp conversion with the fixes above). Greedy output with the drafter is token for token the same as without.

Tuning (a draft round, effort-high reasoning): 7.7 ms as first written -> 6.2 (the 8 rows as two 4-column launches of
the Pascal dense kernel, which takes up to 6: `STRATA_INK_DF2_SPLIT=4`) -> 5.7 (top-16 staged in shared memory, 478 ->
~30 us) -> 5.1 ms (grouped-query attention, 4 query heads a K/V head). The full 8-row block as trained
(`STRATA_INK_DF2_FULL=1`) with 3 drafts checked (window 4) was best; windows 5 and 6 were the same within noise, 8
slower. Q4_0 drafter matrices (`STRATA_INK_DF2_Q4=ffn|all`): no gain (no Pascal fast path for Q4_0 here).

Engine alone, the same requests (`tools/drafter_cli_bench.sh`, results/drafters-2026-11-27/cli.txt), window 4:

| | DSpark | **DFlash 2** |
|---|---:|---:|
| code greedy | 68.8 tok/s | **73.8** (+7%) |
| code sampled, 2 seeds | 65.1 / 61.0 | **71.4 / 70.7** |
| prose sampled | 43.6 / 43.4 | **51.1 / 49.1** (+13-17%) |
| reasoning at effort high | 59.2 / 58.2 | **65.3 / 64.6** (+10-11%) |
| after a 5.6K prompt, sampled | 50.9 / 47.9 | 50.3 / 47.8 (same) |
| after a 46K prompt, greedy | 34.9 | 37.5 |
| prompt reading 5.6K / 46K | 357 / 292 tok/s | 361 / 291 |

Through the server (`tests/cmp_client.py`, results/iq3s-df2-2026-11-27): short answer greedy 70.4-70.6 tok/s (was
62.7-64.0), sampled 58.1-58.9 (was 58.8-60.0); tasks at effort none 5/5 at 59.1 tok/s (was 4/5 at 53.4), at high 5/5
at 58.0 tok/s (was 56.0). Back to DSpark: `run/inkling-iq3s.json.bak-dspark` (and `bin/strata-poly.bak-dspark`).

## Prompt products in FP16, long-context decode attention (2026-11-30, served since then)

Branch `p100-prefill-fp16` of the fork (details and every run: `NOTES-2026-11-29-prefill.md`, `tools/prefill-2026-11-29/`).
New switches in `run/inkling-iq3s.json`; without them the kernels before run.

- `STRATA_POLY_HGEMM_SM60=1` (`src/poly/hgemm_sm60.cu`): a prompt batch of >= 896 tokens multiplies its dense matrices
  and its cached experts in the card's FP16 instead of llama.cpp's MMQ (emulated dp4a on sm_60): weights decoded to
  halves by ggml's own code (i-quants through shared memory, same values), rows to halves times a power of two,
  split-K cuBLAS FP16 products in 4 slices, slices added in floats. Under 896 tokens MMQ stays (MMQ was ahead at 768
  tokens, 347 vs 329 tok/s; FP16 at 1,024, 393 vs 338).
- `STRATA_FAST_REL_BIAS=1` (the fork's, was off): the bias table from a transposed copy, same sums. Same tokens.
- `STRATA_INK_ATTN_ROWS=256`: 256 queries an attention pass of a prompt batch instead of 64.
- `STRATA_INK_ATTN_FD=1`: decode attention of the 8 global layers past 2,048 keys in one block for the window's rows
  and a KV head's 3 query heads (a key read and decoded once, not once a row), the softmax rescaled once a 128-key tile.
- `kq_dense_sm60.cuh` from the Smart P100 work (up to 8 columns, K-tiled Q8_0/IQ4_NL), so `STRATA_INK_DF2_SPLIT=0`:
  the drafter's 8 rows in one launch. 148,480 outputs bitwise equal to one-column calls.

Engine alone, same day, served build vs this one, 256 tokens after the prompt:

| prompt | reading | decode after it |
|---|---:|---:|
| 38 tokens | 64-65 -> 66 tok/s | 73.8 -> 75.3-76.3 |
| 5.6K | 356 -> 532 | 48.0 -> 51.9 |
| 32K | 313 -> 479 | 49.2 -> 57.9 |
| 90K | 240 -> 378 | 36.7 -> 49.7 |

Teacher-forced after the prompt (top-40 each step) against an FP32 reference of the same products
(`STRATA_POLY_HGEMM_SM60=2`: decoded to floats, cublasSgemm): 32K top-1 99.2% -> 100%, KL 4.0e-3 -> 2.5e-3; 90K 100% both,
KL 5.2e-4 -> 1.4e-4. The FP16 rows keep 11 bits where MMQ's Q8_1 rows kept 8.

Through the server after the switch: a 31-token code request 79.9 tok/s greedy (was 70.4-70.6); a 39,351-token prompt
read at 451 tok/s, answered at 54-56 tok/s.

Tried and not kept: the attention's value product in FP16 (no faster, KL 5.5e-3); `--prompt-batch 4096` (434 vs 434).
Back: `bin/strata-poly.bak-pre-fp16` and `run/inkling-iq3s.json.bak-pre-fp16`.
