# Qwen4-35B-A3B UD-Q4_K_XL on Strata (Tesla P100 `sm_60`) — Setup & Tuning Report

Date: 2026-12-04  
Hardware: 1× NVIDIA Tesla P100-PCIE-16GB (`sm_60`, 1328/715 MHz locked), Intel Xeon E5-2697 v3 (14C/28T Haswell AVX2), 125 GiB RAM, CUDA 12.9 (`/home/test/cuda-12.9`).

## 1. Installed Assets & Build
- **Model**: `unsloth/Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`, 2 shards + `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` + `mmproj-F16.gguf`) in `/mnt/models/strata-data/qwen4-35b-q4kxl/models/`.
- **Converted artifacts**:
  - 40-layer trunk GGUF (byte-exact slices, no re-quantization): `/mnt/models/strata-data/qwen4-35b-q4kxl/models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf`
  - Native pack (`--compat-bf16`): `/mnt/models/strata-data/qwen4-35b-q4kxl/packs/ud-q4kxl`
  - Compact `IQ4_NL` MTP drafter (~563 MiB VRAM vs 1.96 GiB Q8_0): `/mnt/models/strata-data/qwen4-35b-q4kxl/mtp/rt-iq4nl`
  - Trained 40×256 expert routing profile (7,465 tokens across 12 diverse non-benchmark prompts, seed backup at `.seed.bin`): `/mnt/models/strata-data/qwen4-35b-q4kxl/packs/expert-profile-qwen4-40x256.bin`
- **Separate Strata `v0.2.25` tree**: `/mnt/models/strata/Strata-qwen4` (branch `qwen4-p100`, upstream PRs `#7774`, `#7782`, `#7783`, `#7786` applied; live `/mnt/models/strata/Strata-0.2.11` for `smart` and `smart-ista` untouched).
  - Tuned P100 engine: `/mnt/models/strata/Strata-qwen4/build-q4lite-sm60/strata` (`-DSTRATA_GEOMETRY=q4_lite -DSTRATA_EXPERIMENTAL_SM60=ON`)
  - Clean reference baseline binary: `/mnt/models/strata/Strata-qwen4/build-q4lite-stock/strata`
  - Own-tower CPU vision binary: `/mnt/models/strata/Strata-qwen4/build-vision/bin/strata-vision`

## 2. Custom Tesla P100 (`sm_60`) Kernels & Engine Optimizations
All kernels passed unit parity tests with 0 failures before benchmarking:
1. **Full-rate XMAD `dp4a` (`dp4a.hpp`)**: bit-exact replacement for slow VMAD emulation on `sm_60`.
2. **XMAD K-quant / Q4_0 / Q8_0 / IQ4_NL dense MMVQ (`kq_dense_sm60.cuh`, `native_mmvq.cu`)**: covers all dense `Q8_0` projections, `Q6_K` LM head, and `Q4_0` `--mtp-q4 all` drafter projections + 40,525-token draft head (`draft_vocab_en.bin`); `native_dense_parity` & `native_dense_types_parity` 0 failures.
3. **XMAD grouped MoE experts (`kq_expert_sm60.cuh`, `iq_kernels.cu`)**: fused `Q4_K`/`Q5_K`/`Q6_K`/`IQ4_NL` gate+up+SwiGLU+q8_1 and `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL` down kernels (+8% to +29% micro-bench speedup across all Qwen4 trunk & MTP pairs, 0 of 6,144 floats differ vs reference).
4. **Generalized Pascal `HC_Q8` kernels (`fused_gr.cu`, `STRATA_GR_Q8_SM60=3`)**: generalized from Flash-Next `LR=320` to `(LR % 64) == 0` (`q4_lite` `LR=256`, `N=2048`), 2-launch `down` (136 CTAs) + `up` (128 CTAs).
5. **Warp-level 256×8 MoE router (`verify.cpp`, `layer.cpp`, `mtp.cpp`)**: wired `native_router_topk(256, 8)` (cut router overhead from 3.20 ms → 1.00 ms/window and unlocked `STRATA_LFUSE=1`).
6. **Fixed upstream `G=8` bug in `qsa_pattn.cu` (`STRATA_PATTN_SM60=1`)**: added exact `G=8` XOR butterfly reduction in `px_head`/`score_chunk_x` (passes `qsa_pattn_parity` 468/468 cases, 0 bits differ across 19.6M outputs).
7. **GP100 18.7 TFLOPS HFMA2 prefill GEMM & QSA block scorers (`gemm.cu`, `qsa_select.cu`, `verify_kernels.cu`)**: `STRATA_HGEMM_SM60=3` (dense + DMA-free Split-K MoE), `STRATA_SELECT_SIMT=3` (6.3× faster, 256/256 identical selections), `STRATA_SCORES_DX_HFMA2=1`, `STRATA_ARGMAX_ROWS_SM70=1`.
8. **Serving / caching / MTP stack**: `STRATA_VERIFY_DEVICE_HITS=1 --pcie-frac 0` (eliminated ~1.4 ms/window of empty PCIe-share waits; 5,435/10,240 experts resident = 93–95% hit rate), `STRATA_SH_STREAM=1`, `STRATA_SPEC_COST=1`, `--spec 6 --spec-min-p 0.35 --lookup-chain 2 --mtp-hnorm stream --mtp-draft-vocab draft_vocab_en.bin --mtp-q4 all`, `--max-context 262144 --kv int8 --kv-resident 20480` (2.58 GiB pinned RAM).

## 3. Measured Benchmarks (256K Context, int8 KV, Vision Loaded)
All measured on the same 6-case suite via `bench_qwen4.py` (`--max-context 262144`):

| Benchmark Case | Stock `q4_lite` (`stock-base`) | Tuned P100 (`final-cand-1`) | Tuned P100 Repeat (`final-cand-p30`) | Speedup |
| --- | ---: | ---: | ---: | ---: |
| first answer, code (500 tok) | 65.7 tok/s | **111.2 tok/s** | **107.6 tok/s** | +69% |
| code (500 tok) | 66.0 tok/s | **104.5 tok/s** | **109.2 tok/s** | +58–65% |
| prose — floor (500 tok) | 54.9 tok/s | **86.5 tok/s** | **87.6 tok/s** | +58–60% |
| thinking on, code (700 tok) | 63.2 tok/s | **109.5 tok/s** | **104.9 tok/s** | +66–73% |
| ~10K-token prompt (400 tok) | 60.5 tok/s (741 pp) | **102.1 tok/s** (1,014 pp) | **100.9 tok/s** (1,015 pp) | +69% dec / +37% pp |
| ~18K-token prompt (400 tok) | 64.3 tok/s (766 pp) | **103.2 tok/s** (1,087 pp) | **103.6 tok/s** (1,087 pp) | +61% dec / +42% pp |
| **6-case Summary** | **54.9 floor / 64.3 med / 62.4 avg** | **86.5 floor / 104.5 med / 102.8 avg** | **87.6 floor / 104.9 med / 102.3 avg** | **+65% avg** |

Verify window warm-up times dropped from `1:23 2:29 3:34 4:41 5:46 6:53 ms` (stock) to `1:18 2:20 3:23 4:26 5:29 6:33 ms` (tuned).

## 4. Quality & Live Functional Verification
- **KL & perplexity (`quant_quality.py`, 4,995 positions across 5 domains, 1,500 GPU experts)**:
  - Stock GPU vs Stock CPU oracle: `top-1 93.49%`, `KL 0.04751`, `PPL 6.344` vs `6.374`.
  - Tuned P100 vs Stock GPU: `top-1 93.19%`, `KL 0.04123` (within MoE GPU/CPU router noise floor), **`PPL 6.264`** (slightly lower than stock GPU `6.344` and stock CPU `6.374`).
  - `STRATA_VERIFY_DEVICE_HITS=1` and all 12 exact decode switches: `100.00%` top-1, `KL 0.00000` (bit-identical).
  - Batched prompt path (`pcompare`, 20 prompts, `HGEMM_SM60=3 + SELECT_SIMT=3 + PATTN_SM60=1`): **median KL `0.00101`**.
- **Live through `strata.service` / llama-swap (`http://127.0.0.1:8080/v1`)**:
  - `/v1/models`: `['qwen4', 'smart', 'smart-ista']`
  - Code decode: **108.7 tok/s**
  - Thinking effort `low` / `xhigh`: **108.3 / 113.0 tok/s**, structured `reasoning_content` + exact answer
  - XML tool calling (`get_weather`): valid OpenAI `tool_calls` JSON
  - CPU Vision (`mmproj-F16.gguf`): **120.9 tok/s**, all 4 quadrants identified accurately
  - 39,129-token needle test (exceeds 20,480 resident KV window, exercises 256K RAM KV streaming): **1,075.5 tok/s prefill**, **94.4 tok/s decode**, exact passkey retrieved (`PASS`)

## 5. Wired Configs & Rollback
- Run config: `/mnt/models/strata/run/qwen4-35b-q4kxl/qwen4-35b-q4kxl.json`
- Launcher: `/home/test/.local/bin/strata-launch-qwen4`
- Cache drop: `/home/test/.local/bin/strata-drop-cache`
- llama-swap: `/home/test/.config/llama-swap/config.yaml` (model `qwen4`, aliases `q4`, `qwen4-35b`, `qwen4-35b-a3b`; `smart` and `smart-ista` untouched, `preload: ["smart"]`)
- OpenCode: `/home/test/.config/opencode/opencode.json` (model `strata/qwen4`, 256K context, image+text, variants `off`/`low`/`high`/`xhigh`) and `/home/test/Desktop/Strata-OpenCode-laptop.md`
- Pre-change backup: `/home/test/strata-backup-2026-12-04-pre-qwen4`
