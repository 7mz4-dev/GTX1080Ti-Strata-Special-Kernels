# Strata / PolyStrata on one Tesla P100: settings, kernels and patches

Everything here was measured on one machine:
- **GPU:** Tesla P100-PCIE-16GB (GP100, sm_60: no dp4a, no tensor cores). A GTX 750 Ti in the same box is display only.
- **CPU and RAM:** Xeon E5-2697 v3 (14 cores), 125 GiB RAM.
- **Software:** Ubuntu 24.04, CUDA 12.9.
- **Serving:** the models are served one at a time through llama-swap.

There are two setups:

| Folder | Model | Engine | Speed on this machine |
| --- | --- | --- | --- |
| `inkling2/` | Inkling-2-Mini, ISTA-DASLab GSQ-RCO IQ3_S (+ DFlash 2) | PolyStrata fork + P100 kernels & FP16 prefill | 55–80 tok/s decode, 378–532 tok/s prompt reading (5.6K–90K) |
| `smart-iq3s/` | Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8 (UkisAI GSQ-RCO) & UD-Q5_K_XL | Strata 0.2.11 + sm_60 kernels | ~46–80 tok/s decode (62.3 median across tasks with DFlash 2), ~400 tok/s prompt |

`llama-swap-config.yaml` is the whole llama-swap config both are served from (`smart`, `smart-q5`, `smart-abliterated`, and `inkling`). The API key is not in it: it is read from the environment (`${env.STRATA_KEY}`).

## `inkling2/` - Inkling-2-Mini IQ3_S on the P100

Updated from the earlier UD-Q8_K_XL setup to **ISTA-DASLab GSQ-RCO IQ3_S** with **DFlash 2** speculative decoding, **FP16 split-K prefill (`cublasHgemmStridedBatched`)**, and **long-context `q8_0` decode attention (`inkling_attend_fd_q8_kernel`)**.

- `polystrata-inkling2-p100.patch`: every change to
  [KurrynDev13/PolyStrata-Inkling2](https://github.com/KurrynDev13/PolyStrata-Inkling2) at `fb9880ff` (see `BASE-COMMITS.txt`). Apply it with `git apply` from the repo root. Includes:
  - `src/kernels/cuda/slots_sm60.cuh` and `src/kernels/cuda/kq_dense_sm60.cuh` (Pascal XMAD/shared-memory kernels + column-group fix).
  - `src/poly/hgemm_sm60.{hpp,cu}` (`STRATA_POLY_HGEMM_SM60=1`: FP16 prompt prefill via `cublasHgemmStridedBatched` for batches `>= 896` tokens).
  - `inkling_attend_fd_q8_kernel` (`STRATA_INK_ATTN_FD=1`) and `STRATA_INK_ATTN_ROWS=256` for long-context decode and prompt attention.
  - DFlash 2 drafter support (`STRATA_INK_DF2_FULL=1`, `STRATA_INK_DF2_SPLIT=0`) and Inkling 2 reasoning effort levels (`off`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`).
- `llama.cpp-sm60-xmad-dp4a.patch`: sm_60 `ggml_cuda_dp4a` using PRMT sign-extension + four `XMAD.S16` instructions on the pinned llama.cpp commit (`3cf03257f2`).
- `llama-dflash2-inkling.patch`: llama.cpp DFlash 2 patch for Inkling 2.
- `build-flags.txt`: CMake cache entries (`CMAKE_CUDA_ARCHITECTURES=60`, `STRATA_EXPERIMENTAL_SM60=ON`).
- `run/inkling-iq3s.json`: current served run config (`--max-context 131072 --kv q8_0 --prompt-batch 2048 --window 4` with `inkling2-dflash2-Q8_0.gguf`). `run/inkling-q8.json` is kept from the earlier Q8 setup.
- `bin/inkling-launch`: llama-swap launcher script.
- `llama-swap/inkling-entry.yaml`: the `inkling` model entry.
- `tools/`: `cli.sh`, `forced.sh`, `tok.py`, `topk_compare.py`, `fix_dflash2_vocab.py`, `requant_p100.py`, `gguf_summary.py`, `apply_overlays.sh`, `job-lib.sh`.
- `REPORT.md` and `NOTES-2026-11-29-prefill.md`: full IQ3_S, DFlash 2, and FP16 prefill benchmarks and KL parity measurements.

## `smart-iq3s/` - Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8 & Q5 on Strata 0.2.11

Updated from ISTA-DASLab Qwen3.8-Flash-Next IQ3_S to **UkisAI Swift 1.5 Qwen3.8-Flash-Next IQ3_S_G8** (with linear-attention matrices in `Q8_0` and DFlash 2 drafting at `--draft-conf 0.8`), plus updated P100 optimizations across `smart`, `smart-q5`, and `smart-abliterated`:

- `strata-0.2.11-p100.patch`: full `diff -ruN` against the pristine Strata 0.2.11 release tree. Includes:
  - sm_60 kernels: `iq_gu_sm60.cuh`, `kq_sm60.cuh`, `kq_dense_sm60.cuh` (with column-group fix), `kq_expert_sm60.cuh`, and `ds4_q5k_sm60.cuh`.
  - Prefill & attention updates: `src/prefill/gemm.cu`, `src/prefill/prefill.cpp`, `src/kernels/cuda/qsa_pattn.cu`, `src/kernels/cuda/dflash2.cu`, `src/kernels/cuda/fused_gr.cu`, `src/kernels/cuda/verify_kernels.cu`.
  - Parity & benchmark tools under `tools/` and `serve/` updates.
  - `CHANGED-FILES.txt` lists all added/modified files.
- `build-flags.txt`: CMake cache entries of `build-sm60` (`CMAKE_CUDA_ARCHITECTURES=60`, `STRATA_EXPERIMENTAL_SM60=ON`).
- `run/swift-iq3s-g8.json`: current served `smart` config (Swift 1.5 IQ3_S_G8, `--kv int8 --kv-resident 32768 --spec 6 --draft dflash2 --draft-conf 0.8 --pcie-frac 0.22 --pool-workers 13`, `STRATA_HGEMM_SM60=3`, `STRATA_GR_V3=1`, `STRATA_PATTN_SM60=1`, `STRATA_QFUSE=1`, `STRATA_SELECT_SIMT=2`, etc.).
- `run/smart-q5.json` and `run/smart-q5-abl.json`: updated `UD-Q5_K_XL` configs (`STRATA_KQ_EXPERT_SM60=1`, `STRATA_KQ256=1`, `STRATA_HGEMM_SM60=2`, `--pcie-frac 0.08`, `--pool-workers 13`). `run/smart-iq3s-0211-kvres.json` is kept from the earlier ISTA IQ3_S setup.
- `llama-swap/smart-entry.yaml`: the `smart` model entry.
- `bin/strata-launch-0211` and `bin/strata-p100-os-tune.sh`: launcher and Linux/PCIe/sysctl tuning helper.
- `notes/`: `Swift-1.5-G8-REPORT.md` (quality & speed vs Smart IQ3_S), `Swift-1.5-DFlash2-AB.md` (drafter A/B sweep), plus earlier `Strata-P100-speedups.md` and `Strata-smart-Q4-notes.md`.

Paths in the configs are this machine's (`/home/test/...`, `/mnt/models/...`); change them for yours.
