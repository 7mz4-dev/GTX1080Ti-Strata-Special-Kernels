# Inkling-2-Mini Q8 on the Tesla P100 (2026-11-22)

Thinking Machines Lab's Inkling-2-Mini, Unsloth's UD-Q8_K_XL, served by PolyStrata (KurrynDev13/PolyStrata-Inkling2,
commit 0336b27) with Pascal kernels written for this card.  Everything below was measured on this PC (Tesla P100 16 GB,
CUDA 12.9 build for sm_60, 20 CPU threads), greedy unless noted, `--kv q8_0`, 32K context.

## Results

| | fork as downloaded, original file | now |
|---|---:|---:|
| Decode, short code prompt (38 tokens, 256 generated) | 11.6 tok/s | **52.3 tok/s** |
| Decode after a 5,678-token prompt (64 generated) | - | **46 - 47.4 tok/s** |
| Prompt reading, 5,678 tokens | 130 tok/s | **363 tok/s** |
| Through llama-swap (`inkling`, one sampled request after deploy) | - | 54.6 tok/s |
| Experts in VRAM | 2,460 of 3,072 (10.3 GiB) | 2,691 of 3,072 (12.9 GiB) |
| RAM (max RSS) | ~19.9 GB | ~16.2 - 16.8 GB |

Inkling runs its 12 core layers 3 times per token (48 layer steps), so a token reads ~3x the bytes of a normal model
of its size.  That is why the 100 tok/s of Qwen3.6-35B-A3B is out of reach on one P100.

## Quality

Teacher-forced check: 64 tokens of the PolyStrata README as the prompt, the next 448 tokens forced, top-40
probabilities at every position, compared with the original UD-Q8_K_XL file on the fork's stock kernels
(tools/topk_compare.py):

| run | same top-1 token | mean KL |
|---|---:|---:|
| stock kernels, run twice | 100% | 0 (deterministic) |
| stock kernels + the rewritten small kernels (mix, norms, KV store, bias table) | 100% | 0 (bitwise identical) |
| original file, only the BF16 products' float summation order changed | 98.7% | 0.0032 |
| **what is served now** (attention + head in Q8_0, all P100 kernels) | **98.0%** | **0.0037** |

This model is sensitive to float rounding: the summation order alone gives KL 0.003.  The Q8_0 attention adds
only ~0.0005-0.0007 on top of that.

## What changed

1. **Model file**: `/mnt/models/inkling2/Inkling-2-Mini-UD-Q8_K_XL-p100attn.gguf` (18.0 GB) is the original with:
   - the 4 BF16 expert layers (20-23) as Q8_0;
   - the BF16 attention matrices (q, gate, k, v, output, rel) and the output head as Q8_0.

   It was made with `tools/requant_p100.py SRC DST attn`.  The original file is untouched.
2. **Engine** (`bin/strata-poly`), changes on top of the fork (git series in `patches/polystrata-p100-series.mbox`):
   - BF16/F32 decode GEMVs for Pascal, plus kernels for few-row and short-row matrices (loop controllers, router).
   - "Q8R": Q8_0 dense matrices repacked in VRAM (same bytes) for a Pascal GEMV (450-570 GB/s on the large ones).
   - NVFP4 expert kernel with 16-bit multiply-adds (XMAD): 210 -> 330 GB/s.
   - Decode attention over the q8_0 KV cache, with the relative bias computed in place.
     - 4-8x faster (1,000 keys: 243 -> 30 us a layer; 20,000 keys: 825 -> 176 us).
   - Block-AttnRes mix: one block per token became many blocks (it was 1/5 of a token's GPU time).
   - Small kernels rewritten to load once and keep values in registers (all bitwise identical).
   - MoE output zeroed by a kernel: the memset node was waiting behind expert uploads on the copy engine.
   - The output head no longer reserves a 1.85 GB float scratch: 1.7 GiB more VRAM for experts.
   - Prompt-batch bias table in shared memory: 1.9 s -> 0.16 s on a 5.7K prompt.
   - Second round (all bitwise identical to the kernels they replace, checked on the original file):
     - mix: each of a token's 1 + n_queries sums in its own block, the softmax done by the last block to finish;
     - loop-controller prep in two blocks; Q8R weight loads issued ahead in one even wave (head 970 -> 875 us);
     - one launch for a decode step's Q/K/R L2 clips, V's RMSNorm and the K/V cache stores (six before): +3.8%;
     - one launch each for the post-convs and their stream write/add: +1%.
     - Together decode went 48.7 -> 52.3 tok/s on the short prompt.
3. **llama.cpp** (the pinned copy the engine builds its prompt kernels from, overlay `patches/llama-03.tar.gz`):
   on sm_60 its dp4a is now prmt sign-extension + four XMAD.S16 instead of the byte-wise form (same integers,
   bitwise identical output): prompt reading 323 -> 363 tok/s.

## How to use it

- llama-swap has a new model **`inkling`** (aliases `inkling2`, `inkling-q8`).
  - Smart is unchanged and is still the one preloaded at start.
  - The config backup is `~/.config/llama-swap/config.yaml.bak-2026-11-22-before-inkling`.
- Without llama-swap: `~/Inkling2-P100/bin/inkling-launch ~/Inkling2-P100/run/inkling-q8.json 10099` (OpenAI API on
  127.0.0.1:10099).
- Engine log: `~/Inkling2-P100/logs/inkling.log`.

Switches for comparisons (environment):
- `STRATA_P100_GEMV=0`, `STRATA_NVFP4_SM60=0` or `2` (the VMAD form), `STRATA_P100_Q8R=0`: turn each Pascal kernel off.
- `STRATA_INKLING_ATTN_OLD=1`, `STRATA_INKLING_MIX1=1`: go back to the fork's attention and mix kernels.

## Tried and not kept

- **DSpark drafter** (`--draft-model inkling2-dspark.gguf`): it guesses 60-75% of tokens right, but decoding was not faster.
  - Short prompt: 46.3 vs 48.7 tok/s. Long prompt: 40.4 vs 45.1 tok/s.
  - It also costs 1 GiB of VRAM, so it is not in the served config.
- llama.cpp's dp4a as VMAD in the prompt's MMQ kernels: 9% slower than its own byte-wise form (the XMAD form above
  is 12% faster).
- An NVFP4 expert kernel decoding through a 256-entry shared-memory table (`STRATA_NVFP4_SM60=3`): 30% slower
  (bank conflicts).
- Q8R with XMAD: same speed.
- Prompt options on the 5,678-token prompt (decode after it in brackets): default 364 tok/s (47.4);
  `--prompt-batch 2048` 383 (46.7, 133 fewer experts cached); 1536 362; 512 306; `--stage-read-mib 0` / 4096 and
  `--cpu-share 0` / 0.3: within 1% of the default. Default kept.
- NVFP4 kernel variants (two or four rows a lane group; 8 blocks an SM; a lane per 64-value block): all slower
  (203-293 vs 330 GB/s). A Pascal Q8_0 kernel for the coda experts: 231 vs 137 us (`STRATA_Q8_0_SM60=1` only).

## Where the time still goes

Decode GPU time per token (128-token profile):
- NVFP4 experts ~5.1 ms, Q8R dense ~4.7 ms;
- ~2,000 small kernels per token, each 3-10 us;
- CPU experts for the 3% of misses.

Prompt reading: most of it is still llama.cpp's MMQ expert kernels (no dp4a on sm_60). An FP32 GEMM path with dequantization
in the kernel would be the next big step there.

## Files

- `~/Inkling2-P100/` holds the following:
  - `bin/` (engine, launcher), `run/` (server config, the llama-swap version);
  - `src/` (fork and pinned llama.cpp, build in `src/build-sm60`), `patches/` (overlays, patch series);
  - `tools/`, `results/` (every test log).
- Not needed anymore: `/mnt/models/inkling2/Inkling-2-Mini-UD-Q8_K_XL-p100coda.gguf` (19 GB, an intermediate step).
- The test-job runner is the `inkling-runner` user service. Stop it with
  `systemctl --user disable --now inkling-runner` once no more tests are wanted.
