# Speeding up Strata on one Tesla P100: Qwen3.6, Qwen3.8-Flash-Next and DeepSeek V4.1-Flash

A report from a user's machine, October 24-25, 2026. Everything below was measured on the hardware listed next. The code
changes are in `strata-p100-patches.diff`, which comes with this report. Almost every change is an opt-in switch; with
them off, the main engine gives the stock logits bit for bit (checked for Qwen3.8, see below). Two are on by default:
the IQ1_S CPU rows (bit-identical to ggml's, checked; `DS4_IQ1S_AVX2=0` turns them off) and the Qwen3.6 sampler
rewrite (not checked for identical output).

## The hardware and software

| | |
| --- | --- |
| GPU | 1x NVIDIA Tesla P100-PCIE-16GB (GP100, compute capability 6.0), PCIe 3.0 x16, power limit 250 W |
| GPU clocks | application clocks set to 715 MHz memory / 1328 MHz graphics (`nvidia-smi -ac 715,1328`; the default is 1189 MHz). Measured 56 C / 115 W under load with an extra case fan |
| Second GPU | GeForce GTX 750 Ti (display only, not used by Strata; DeepSeek's CLI picks it up unless `CUDA_VISIBLE_DEVICES=0`) |
| CPU | Intel Xeon E5-2697 v3 (Haswell-EP), 14 cores / 28 threads, 2.6 GHz (3.6 GHz turbo), 35 MB L3, AVX2 + FMA + F16C + BMI2, no AVX-512, one socket |
| RAM | 125 GiB. Streaming read measured at about 60 GB/s with 14 threads (`ds4_gg_bench`'s "plain read"), 11.8 GB/s on one core. Module type and speed not read (needs root) |
| Storage | SanDisk SDSSDH3 500 GB SATA SSD (models and OS on the same disk) |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-38-generic, NVIDIA driver 580.178.04, CUDA 12.9 (nvcc 12.9.86), GCC 13.3.0 |
| Strata | app 0.2.4.1, engine 0.1.49.1. The models are served through llama-swap, one at a time |

## The models

| Name here | Model | File |
| --- | --- | --- |
| Qwen3.6 | Qwen3.6-35B-A3B | Unsloth UD-Q4_K_XL with MTP, 32K context |
| Qwen3.8 ("smart") | Qwen3.8-Flash-Next | Unsloth UD-Q4_K_XL, 256K context, MTP (`--spec 4`), `--kv int8`, PLE in RAM |
| DeepSeek | DeepSeek V4.1-Flash 1017 | IST-DAS GSQ-RCO 1.75 bpw (IQ1_S/IQ1_M/IQ2_XXS/IQ2_S experts, Q5_K/Q8_0 dense), 256K context, `--mmap-experts off --ssd-cache 0` |

## How the speed was measured

A small script (`tools/floor.py` in the patch) starts a fresh server on the model's config and sends six requests, each
sampled at the model card's defaults the way chat apps send them:

1. first answer after loading, code (500 tokens)
2. code (500 tokens)
3. prose: a 700-word story (500 tokens)
4. thinking on, code (700 tokens)
5. a ~10K-token prompt (a summary of DETAILS.md, 400 tokens)
6. an ~18K-token prompt (400 tokens)

The number that matters is the **floor**: the lowest decode speed of the six, not the best one. Each figure is one run.
Run-to-run noise on this box is about 3-4% (two identical Qwen3.8 runs gave 35.1 and 33.7).

## Summary

| Model | Floor before | Floor after | Best case before -> after | Quality |
| --- | ---: | ---: | --- | --- |
| Qwen3.6 | see below | 56.6 tok/s (prose) | warm benchmark 62.6 -> 88.1 tok/s; code 94-98 tok/s | neutral (KL at noise level, no expert skip) |
| Qwen3.8 | 31.6 tok/s | 36.0 tok/s | code 42.6 -> 50.3 | neutral (KL in the same band as stock against itself) |
| DeepSeek | 8.4 tok/s | 10.7 tok/s | first answer 9.9 -> 13.1 | bit-identical CPU kernel; the GPU kernel matches to ~2e-7, no KL run |

---

## 1. Qwen3.6-35B-A3B (the q36 engine)

### What was slow

- **Decode attention** (`k_attn_part`) read K uncoalesced and 8 times over (8 q heads share each KV head). At long
  context this dominated: 10K prompt 29 tok/s, 18K prompt 17 tok/s.
- **The sampler**: penalties in a `std::map` plus a `partial_sort` over all 248K logits took 7.7 ms a call at a
  30K-token history.
- **MTP only ran for greedy requests.** Chat apps sample, so they never got drafts.
- **The experts on the CPU**: about 41 us an expert, RAM-bandwidth bound. The prose case is slowest because its experts
  are less often in VRAM.
- GPU time at short context was ~12.4 ms a token (dense 5.2 near peak bandwidth, experts 2.3, small kernels 2.6).
  Hybrid mode turns off CUDA graphs (~700 launches a token).

### What was changed (all opt-in)

| Switch | What it does |
| --- | --- |
| `STRATA_Q8_SM60=1`, `STRATA_Q8_SM60_BPS=16` | existing: the Pascal Q8_0 dense kernel (the biggest no-code gain) |
| `STRATA_KQ_SM60=1` | new `src/kernels/cuda/kq_sm60.cuh`: Pascal Q4_K/Q5_K gate+up (a warp a row, activations in registers) and Q5_K down (half a warp a row) for n_embd 2048 / n_ff 512, hooked in `native_expert_grouped` |
| `STRATA_Q36_ATTN_G8=1` | new decode attention `k_attn_part_g8`: one block per chunk x KV head serves its 8 q heads, K tiles in shared memory, coalesced. Used from 2048 cells (`STRATA_Q36_ATTN_G8_MIN`) |
| `STRATA_Q36_MTP_SAMPLED=1` | sampled requests also run MTP: each verify row is drawn with the request's own sampler and a draft is kept only if it equals the draw (the output distribution is unchanged) |
| `STRATA_Q36_PROFILE=<file>` | per-layer routing counts saved after each request and loaded at start, so each layer's most-used experts are placed first (first answer after loading 73-77 -> 94 tok/s) |
| `STRATA_Q36_SWAPS=64` | slot swaps per rebalance (default 8: too slow to follow a change of subject) |
| (always on in the patch) | the sampler: flat-table penalties and a one-pass top-k instead of `std::map` + `partial_sort` |
| not kept | `STRATA_Q36_TAIL_SKIP` (skips the lowest-ranked CPU experts: +15-20% but prose KL 3.6e-2 to 7.1e-2, top-1 changed 9.6-12.2%: not quality-neutral); `STRATA_Q36_MTP_ADAPT` (slightly slower); a 2-rows-a-warp dense kernel (q8_sm60 already reads at 499-581 GB/s on these shapes) |

Served with `--mtp 2 --cpu-threads 20 --max-context 32768 --vision`.

### Results

Warm benchmark (`--bench-tg 256`), steps added one by one:

| Step | tok/s |
| --- | ---: |
| stock | 62.6 |
| + `STRATA_Q8_SM60=1` | 72-73 |
| + `STRATA_KQ_SM60=1` | 74.5 |
| + `--cpu-threads 20` | ~+1.5% (28 threads: much worse) |
| + 16K context / `--chunk 512` | +2-3% |
| + `STRATA_Q36_MTP_SAMPLED=1` (`--mtp 2`, 56% drafts kept) | 88.1 |

Server floor runs (sampled, 1328 MHz):

| Case | Old attention | All switches, no skip (served) |
| --- | ---: | ---: |
| first answer, code | 94 | 86 |
| code | 94-98 | 94 |
| prose | 56 | 56.6 |
| thinking on, code | 80 | 77 |
| ~10K prompt | 29 | 79 |
| ~18K prompt | 17 | 74 |

A stock server floor run was not recorded, so the stock comparison is the benchmark line above (62.6 tok/s).

Quality: teacher-forced KL against stock, expert slots frozen. The new kernels without skipping gave KL 4.7e-3 (prose)
and 1.4e-3 (code), at the noise level.

---

## 2. Qwen3.8-Flash-Next ("smart", main engine)

### What was slow

- The dense projections are all Q8_0, so `STRATA_Q8_SM60=1` applies directly. But on its own it gave **no gain**
  (floor 32.3): its packed copies (+2.95 GB) shrank the expert cache from 2837 to 1594 slots.
- `STRATA_MMVQ_IL` is on by default, and its interleaved path **bypasses the packed path**, so `STRATA_Q8_SM60` needs
  `STRATA_MMVQ_IL=0`.
- The experts: Q4_K gate/up (one layer Q5_K), Q5_1 down (Q8_0 on some layers), n_embd 2560, n_ff 640, top-10 of 512.
  The existing kernels are written for 2048/512 or for cards with `__dp4a`.
- About half of the experts a token run on the CPU pool (73 us an expert, 42.8 GB/s, RAM-bound). A diagnostic run with
  `STRATA_ROUTE_TAIL_SKIP=7` (not kept) was 7-19% faster, so the CPU half is part of the critical path.

### What was changed (all opt-in)

| Switch | What it does |
| --- | --- |
| `STRATA_DENSE_ORIG_HOST=1` | new in `src/core/native_dense.cpp`: when a Q8_0 matrix gets a packed copy, its GGUF-layout original goes to pinned, mapped host memory (2.7 GB here) instead of VRAM. Decode reads the packed copy, and the prompt path reads the original over PCIe. The shared expert and the head stay in VRAM (the MTP draft head reads the head matrix) |
| `STRATA_Q8_SM60=1`, `STRATA_Q8_SM60_BPS=16`, `STRATA_MMVQ_IL=0` | the existing Pascal Q8_0 kernel, now with the cache kept at 2523 slots |
| `STRATA_KQ_SM60=1` | new kernels in `kq_sm60.cuh` for 2560/640: `gu_w_kernel` (Q4_K, 8 lanes a row, the verify window's entries staged in shared memory, weights read once a window) and `down_q51_w_kernel` (Q5_1, 4 lanes a row). `tools/kq_sm60_w_check.cu`: parity < 1e-5 at 1, 3 and 5 entries; one entry gate/up 60.3 us (306 GB/s), down 36.3 us |
| `--pool-workers 19` (20 threads) | tested: no gain (33.7), the default is kept |
| `--vram-reserve-mib 832` | as the engine's own warning recommends: live with smart's four llama-swap variables the card dipped to 504 MiB free |

Smart also keeps its own settings: `STRATA_HC_Q8=1`, `STRATA_ROUTE_TAIL_SKIP=0`, and llama-swap's
`STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `STRATA_EXCHANGE_ROTATE=1`, `STRATA_DENSE_F32=1`.

### Results

| Case | Stock | Q8_SM60 alone | + DENSE_ORIG_HOST, MMVQ_IL=0 | + KQ_SM60 (served) |
| --- | ---: | ---: | ---: | ---: |
| first answer, code | 35.9 | 36.3 | 38.9 | 40.7 |
| code | 42.6 | 40.1 | 45.6 | 50.3 |
| prose | **31.6** | **32.3** | **35.1** | **36.0** |
| thinking on, code | 37.2 | 37.0 | 40.0 | 37.3 |
| ~10K prompt | 32.2 | 33.4 | 37.0 | 36.6 |
| ~18K prompt | 36.0 | 36.2 | 39.9 | 38.5 |
| expert cache | 2837 slots | 1594 | 2523 | 2523 |

A same-day run without KQ_SM60 gave a floor of 33.7 (noise against the 35.1 above). Prompt reading is about 4% slower
(about 340 against about 350 tok/s at 10-18K tokens).

**One caveat:** the stock run had smart's four llama-swap variables, but the patched runs in this table did not
(my script added them only for config file names containing "unsloth"). A later greedy A/B with them on both sides
(temperature 0, the same three questions): stock 32.1 / 37.4 / 33.6 tok/s, patched 37.9 / 40.6 / 36.7.

### Quality

`tools/quant_quality.py run --gpu-experts` (teacher-forced, 5 x 1000 tokens: code, docs, English, other languages, agent):

| Against stock | top-1 same | mean KL | PPL (stock 4.021) |
| --- | ---: | ---: | ---: |
| stock again | 100% | 0 | 4.021 |
| patched build, no switches | 100% | 0 | 4.021 |
| patched, all switches | 94.3% | 0.032 | 4.032 |
| KQ_SM60 only | 94.9% | 0.033 | 4.049 |
| dense path only | 94.8% | 0.031 | 4.060 |
| **reference: stock with 1400 GPU slots instead of 1500** | 94.6% | 0.030 | 4.080 |

Any rounding change lands in the same band as stock with a different expert placement, through near-tie flips in the
top-10-of-512 routing.

Prompt path (`quant_quality.py prompt` / `pcompare`, 20 prompts, full-vocabulary KL): patched against stock 100% top-1,
KL mean 0.0025 (max 0.032). The reference (stock, experts on the CPU instead of the GPU) gave 100% and 0.011.

---

## 3. DeepSeek V4.1-Flash (the dsv41 engine)

### Running it on a P100 at all

There is no sm_60 package, and the dsv41 sources did not build for sm_60. Changes (already in the base tree, so not in
the diff): `__dp4a` replaced by `STRATA_DP4A` from `strata/kernels/dp4a.hpp` in `ds4_iq.cu`, `ds4_gguf.cu`,
`vendor/exl3.cu` and `vendor/exl3_legacy.cu`. The WMMA kernels (`mx_set_tc_kernel`, `set_tc_kernel`) are compiled for
`__CUDA_ARCH__ >= 700` only (`tc_ok()` never launches them on 6.x). Build flags: `-DSTRATA_ENABLE_CUDA=ON
-DSTRATA_EXPERIMENTAL_SM60=ON -DSTRATA_BUILD_DSV41=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q6K_EXPERTS=ON
-DSTRATA_MMQ_KQUANTS=ON -DSTRATA_MMQ_TQ_OVERLAY=ON -DSTRATA_GGML_DIR=<llama.cpp>` (without `STRATA_ENABLE_CUDA` the
build quietly makes only the host benchmark). `ds4_iq_test` and `ds4_tq_test_portable` pass on the P100.

Serving settings that mattered (measured on 2026-10-24):
- `--ssd-cache 0 --mmap-experts off` copies all 108 GB of CPU experts into RAM: 8.0 -> 10.6 tok/s (CLI), p95 198 -> 111 ms.
- Without `--ssd-cache 0`, `--mmap-experts off` also builds the auto 48 GB store, and the RAM runs out.
- `--dspark` is not loaded on 16 GB (forcing it on was much worse: 1.85 tok/s).

### Where the time went (DS4_PROF, a 300-token CLI decode, 10.6 tok/s)

| GPU stage | ms a token |
| --- | ---: |
| attention | 32.5 |
| routing + shared expert | 9.6 |
| experts gate/up + down | 9.6 |
| **waiting for the CPU lane** | **39.6** |
| total | 91.4 |

The GPU and the CPU lane take turns in every layer, so both halves are on the critical path. Of the GPU time,
`mv_kernel<Q5_K, 1>` alone was about 25% (nsys): ~200 calls a token at ~135 us. The Q5_K matrices (`attn_q_b`,
`attn_output_a`/`b`, the shared expert, the output head) are about 4.9 GB a token, read at 150-224 GB/s.
`DS4_ATTN_SPLIT=1` changed attention only 32.5 -> 30.3 ms (not kept). `DS4_PROF` prints only in CLI mode, not in `--serve`.

### Change 1: a Pascal Q5_K GEMV (`DS4_Q5K_SM60=1`)

New `src/dsv41/ds4_q5k_sm60.cuh`, hooked in `iq::mv()` for Q5_K jobs with one column. Lanes of a row take 64-value
quarters of the super-blocks: 4 lanes for rows under 2048 values, 16 for longer ones, two rows a lane group. The
activation and each block's sum are staged in shared memory once a block. The integer dots are `sub_dot`'s; only the
float sum order differs.

`tools/ds4_q5k_sm60_check.cu` (random Q5_K, DeepSeek's shapes; largest difference <= 2e-7 of max |y|):

| Matrix | mv_kernel | new |
| --- | ---: | ---: |
| attn_q_b (k 1280, n 32768) | 151 GB/s | 374 GB/s (x2.47) |
| attn_output_a (k 4096, 8 x 1024) | 195 | 372 (x1.91) |
| attn_output_b (k 8192, n 5120) | 192 | 401 (x2.09) |
| shared expert gate+up (k 5120) | 184 | 340 (x1.85) |
| shared expert down (k 2304) | 150 | 265 (x1.77) |
| output head (k 5120) | 224 | 437 (x1.95) |

### Change 2: an IQ1_S AVX2 row kernel for the CPU lane

IQ1_S is 83 of the 120 expert tensors, and it had no Strata rows: ggml's `ggml_vec_dot_iq1_s_q8_K` ran one row at a
time. What I measured (`ds4_gg_bench`, rows of 5120):

- One core: 1.6 GB/s against a plain read of 11.8 GB/s. 14 threads: 20.1 GB/s against 60 GB/s. The speed grew
  linearly from 2 to 14 threads and **did not grow at all at 20 or 28 threads**. ggml's loop is about 37 instructions
  per 32 values, so it runs at the core's issue width and a second hardware thread adds nothing.
- My first rewrite stored the 32 grid indices of a super-block with one 256-bit store and read them back as 16-bit
  loads. That was hardly faster: on Haswell, that store-to-load forwarding stalls. Computing the indices one
  super-block ahead fixed it (+20% by itself).
- `vpgatherqq` was much slower on Haswell (1.31 against 2.2 GB/s). A smaller grid (fitting in L1) made no difference.

The kernel (`namespace iq1s` in `src/kernels/cpu/iq_avx2.cpp`, routed by `iq256x_rows` for type 19, `min_tokens(19) = 1`
in `ds4_gg_cpu.cpp`, `DS4_IQ1S_AVX2=0` turns it off):
- Two rows a pass: the activations and pair sums are read once for both.
- The 32 indices of a super-block computed in two vectors (qh's 3-bit fields shifted into place by a multiply), a
  super-block ahead, and read back two indices a load.
- Grid words built from 4 broadcast loads and 3 blends (no port-5 inserts).
- The grid shifted to 0/1/2 (a table built once), so one `maddubs` takes the int8 activations. The activations' pair
  sums (once a token) are then subtracted, which gives the same int16 pairs as ggml's two `vpsignb` + `vpmaddubsw`.
- The 8 blocks' scales and the delta term in one vector a super-block.

The 8 int32 lanes of every super-block and the float steps follow ggml's order exactly (including its `hsum_float_8`
order), so the output is **bit-identical**: `ds4_gg_bench --exact` showed 0 of 3,072,000 rows different, and the
engine's `own_ok` check passes.

| IQ1_S, full expert pipeline (`ds4_gg_bench --expert`) | ggml | new |
| --- | ---: | ---: |
| 14 threads | 19.8 GB/s | 24.1 GB/s (x1.21) |
| 20 threads | 19.8 | 25.5 |
| 28 threads | 19.9 | 25.9 |

### Change 3: SMT threads on Linux (`DS4_CPU_SMT=1`)

`node_cores()` reads `DS4_CPU_SMT` on Windows only. On Linux the lane always takes one thread per physical core, and
`--cpu-threads` can only lower the count. The patch makes Linux honour it too, putting every core's second thread
after all the first ones. With the new kernel there is now room for them, so this setup uses `--cpu-threads 20`. 28
was not used: the engine's own comment says a worker on every logical CPU can starve the kernel-launch thread.

### Results (server floor runs)

| Case | Stock | + DS4_Q5K_SM60 | + IQ1_S kernel | + DS4_CPU_SMT, 20 threads (served) |
| --- | ---: | ---: | ---: | ---: |
| first answer, code | 9.9 | 11.8 | 13.1 | 13.1 |
| code | 9.9 | 11.2 | 12.6 | 12.6 |
| prose | **8.4** | **9.4** | **10.5** | **10.7** |
| thinking on, code | 9.1 | 10.4 | 11.6 | 11.6 |
| ~10K prompt | 9.1 | 10.2 | 11.5 | 11.4 |
| ~18K prompt | 9.0 | 10.1 | 10.6 | 11.5 |

Prompt reading did not change (128 tok/s at 9.3K, 155 tok/s at 17.3K tokens). Before any of this, `--cpu-threads 20`
on the stock engine gave 8.5 (it still ran 14 threads).

---

## Other things worth knowing

- **systemd-oomd kills DeepSeek while it loads.** It locks ~113 GB, and reading the model files fills the page cache.
  The kernel then reclaims all the time, and on Ubuntu oomd killed the load ("memory pressure 56.88% > 50% for > 20 s"
  for the user's `user@1000.service`). Dropping the model files from the cache once before starting is not enough.
  Dropping them every 5 s while the engine loads fixed it (`dd iflag=nocache count=0` over the files). This must not
  be done for Qwen3.8, which reads its PLE table through the page cache (its `mlock` fails without a higher
  `ulimit -l`).
- `quant_quality.py` with `--gpu-experts` is a good way to check that a GPU expert kernel is neutral. Measure a
  reference rounding change too (another `--gpu-experts` count): on a top-10-of-512 MoE every float change gives KL
  ~0.03, which is the noise floor here.
- The `strata kq sm60` log line said "Qwen3.6" for every model (fixed in the patch).

## What I did not test (for CONTRIBUTING.md)

- Only this one P100 (compute capability 6.0, no `__dp4a`). Nothing on 6.1 (P40, GTX 10), Volta or newer, and not
  on Windows.
- The patched files were built for CUDA sm_60 only, **not for HIP or SYCL**.
- DeepSeek: no KL / quant_quality run for the Q5_K GPU kernel (the user chose to skip it). The IQ1_S CPU kernel is
  bit-identical, so it needs none.
- Qwen3.6: no stock server floor run was recorded, only the warm benchmark.
- The IQ1_S rows handle one token at a time. With several tokens (verify windows, prompts) they repeat per token, so
  they are no faster there than ggml. IQ1_M (15 tensors) and IQ2_XXS at one token still use ggml's dot.
- All numbers are single runs, with a run-to-run noise of about 3-4%.

## Files

`strata-p100-patches.diff` is a unified diff against the 0.2.4.1 sources (as shipped, plus the DeepSeek sm_60 port
described above):

| File | Change |
| --- | --- |
| `src/kernels/cuda/kq_sm60.cuh` (new) | Pascal K-quant expert kernels (Qwen3.6 2048/512, Qwen3.8 2560/640) |
| `src/kernels/cuda/iq_kernels.cu` | the `STRATA_KQ_SM60` hooks in `native_expert_grouped` |
| `src/qwen35/q36_engine.cu` | ATTN_G8, MTP_SAMPLED, PROFILE, SWAPS, the sampler, TAIL_SKIP and MTP_ADAPT (not used) |
| `src/core/native_dense.cpp`, `include/strata/core/native_dense.hpp` | `STRATA_DENSE_ORIG_HOST` |
| `src/dsv41/ds4_q5k_sm60.cuh` (new), `src/dsv41/ds4_iq.cu` | `DS4_Q5K_SM60` |
| `src/kernels/cpu/iq_avx2.cpp`, `src/dsv41/ds4_gg_cpu.cpp` | the IQ1_S rows |
| `src/dsv41/ds4_model.cu` | `DS4_CPU_SMT` on Linux |
| `tools/kq_sm60_check.cu`, `tools/kq_sm60_w_check.cu`, `tools/ds4_q5k_sm60_check.cu` | kernel parity and speed checks |
| `tools/floor.py` | the six-request floor measurement |
