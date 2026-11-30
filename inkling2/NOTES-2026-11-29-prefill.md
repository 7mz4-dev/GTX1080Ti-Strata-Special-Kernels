# Inkling P100: prompt and decode speed-up, 2026-11-29/30

Goal (user): do for Inkling what Gemini did for Smart/Qwen in Antigravity (session "Nvidia Tesla P100 Performance
Optimization"): much faster prompt reading at long context, faster decode above 32K.

## State

- **Deployed 2026-11-30**: `bin/strata-poly` is the new build, `run/inkling-iq3s.json` has the switches below.
  Backups: `bin/strata-poly.bak-pre-fp16`, `run/inkling-iq3s.json.bak-pre-fp16`. Checked through the server: 31-token
  code request 79.9 tok/s; 39,351-token prompt read at 451 tok/s, answered at 54-56 tok/s, answer correct.
- Source: `src/polystrata`, git branch **`p100-prefill-fp16`** (from `p100`), **not committed yet**.
- Test scripts, prompts, logs: `tools/prefill-2026-11-29/` (`ib.sh` = one CLI run with the served config,
  `forced.sh` = prompt + forced continuation with top-40, `top.py` = nsys kernel summary). Quality:
  `tools/topk_compare.py REF.err TEST.err`.

## Result (engine alone, same day, served binary + config vs new build + switches below, 256-token answers)

| prompt | prompt read: served -> new | decode: served -> new |
|---|---:|---:|
| 38 tokens (code) | 64-65 -> 65.8 tok/s | 73.8 -> 75.3-76.3 (+3%) |
| 76 / 768 / 1,024 tokens | 103 / ~300 / 338 -> 104 / 345 / 392 | |
| 5.6K | 356 -> 532 (+49%) | 48.0 -> 51.9 (+8%) |
| 32K | 313 -> 479 (+53%) | 49.2 -> 57.9 (+18%) |
| 90K | 240 -> 378 (+57%) | 36.7 -> 49.7 (+36%) |

Quality, teacher-forced after the prompt, against an FP32 reference (`STRATA_POLY_HGEMM_SM60=2`):

| | served (MMQ) | new |
|---|---|---|
| 5.6K | top-1 98.0%, KL 4.7e-3 | 98.5%, 3.3e-3 |
| 32K | 99.2%, KL 4.0e-3 | 100%, 2.25e-3 (2.54e-3 with the new decode attention) |
| 90K | 100%, KL 5.2e-4 | 100%, 1.4e-4 |

## Switches (all opt-in; without them the old kernels run)

1. `STRATA_FAST_REL_BIAS=1` (existing, was off): transposed relative-bias table, same arithmetic. Identical output.
2. `STRATA_POLY_HGEMM_SM60=1` (new, `src/poly/hgemm_sm60.{hpp,cu}`, wired in `Engine::lin_raw` and the cached-expert
   part of `Engine::moe_rows`): prompt matrices in the P100's FP16 instead of llama.cpp MMQ (emulated dp4a):
   ggml dequant to halves (i-quants staged through shared memory, 16-byte stores; bit-identical), rows to halves with
   a per-row power of two, split-K `cublasHgemmStridedBatched` (`STRATA_POLY_HGEMM_SPLIT`, 4), FP32 reduce.
   Only for batches of >= 896 tokens (`STRATA_POLY_HGEMM_MIN_ROWS`); shorter ones keep MMQ (measured crossover:
   MMQ ahead at 768 tokens, FP16 at 1,024). `=2` is the FP32 reference, for checks only. Prompt arena 1348 -> 1619 MiB;
   all 3,072 experts still in VRAM.
3. `STRATA_INK_ATTN_ROWS=256` (new, default 64): queries per prompt-attention pass (32K: 64 -> 393, 256 -> 434).
4. `STRATA_INK_ATTN_FD=1` (new, `inkling_attend_fd_q8_kernel` in `kernels_inkling2.cu`): decode attention over the
   q8 cache, one block for all window rows x 3 heads of a KV head, a thread a key for the scores, the softmax
   rescaled once per 128-key tile. Used for spans >= 2,048 keys (`STRATA_INK_ATTN_FD_MIN`), i.e. the 8 global layers
   at long context; sliding-window layers keep the old kernel. 90K decode 37.0 -> 49.8 tok/s.
5. `src/kernels/cuda/kq_dense_sm60.cuh` = Gemini's Qwen version (MAX_COLS 8, K-tiled Q8_0/IQ4_NL) + Inkling's lane
   switches. Parity: 148,480 outputs bitwise equal; served flags decode token-for-token like the served binary.
   With it `STRATA_INK_DF2_SPLIT=0` (the 8 draft rows in one launch; served has 4): +2% decode.

Tried and dropped: FP16 attention value product (no speed, worse KL); `--prompt-batch 4096` (no gain).

## How it was deployed

1. `cp bin/strata-poly bin/strata-poly.bak-pre-fp16` and `cp run/inkling-iq3s.json run/inkling-iq3s.json.bak-pre-fp16`.
2. `cp src/build-sm60/strata-poly bin/strata-poly` (with strata.service stopped or Inkling not loaded).
3. In `run/inkling-iq3s.json` `env`: add `"STRATA_FAST_REL_BIAS": "1"`, `"STRATA_POLY_HGEMM_SM60": "1"`,
   `"STRATA_INK_ATTN_ROWS": "256"`, `"STRATA_INK_ATTN_FD": "1"`, and change `"STRATA_INK_DF2_SPLIT"` to `"0"`.
4. Restart strata.service, load `inkling`, smoke test through the server, check `logs/inkling.log`.
Rollback: copy the two `.bak-pre-fp16` files back.

## Still open (smaller)

- Remaining prompt time at 90K: expert FP16 GEMMs (small per-expert products, ~9 TFLOP/s) and the prompt attention
  (FP32-compute cuBLAS + a materialized score matrix); a fused Pascal prompt-attention kernel is the next big one.
- Decode: the output head on the draft rows (Q5_K 200K x 2304) runs at ~230 GB/s (1.2-1.4 ms a step).
- Commit the branch and add a section to REPORT.md.

Build: `cd ~/Inkling2-P100/src/build-sm60 && PATH=~/cuda-12.9/bin:/mnt/models/strata/Strata-0.2.11/.venv/bin:$PATH ninja strata-poly`
Benchmarks need the whole card: `systemctl --user stop strata.service` first, start it again after.
