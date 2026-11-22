# Strata / PolyStrata on one Tesla P100: settings, kernels and patches

Everything here was measured on one machine:
- **GPU:** Tesla P100-PCIE-16GB (GP100, sm_60: no dp4a, no tensor cores). A GTX 750 Ti in the same box is display only.
- **CPU and RAM:** Xeon E5-2697 v3 (14 cores), 125 GiB RAM.
- **Software:** Ubuntu 24.04, CUDA 12.9.
- **Serving:** the models are served one at a time through llama-swap.

There are two setups:

| Folder | Model | Engine | Speed on this machine |
| --- | --- | --- | --- |
| `inkling2/` | Inkling-2-Mini, Unsloth UD-Q8_K_XL | PolyStrata fork + P100 patches | 52 tok/s decode (short prompt), 46-47 tok/s after a 5.7K-token prompt, 364 tok/s prompt reading |
| `smart-iq3s/` | Qwen3.8-Flash-Next IQ3_S (ISTA-DASLab GSQ-RCO) | Strata 0.2.11 + sm_60 kernels | see `smart-iq3s/notes/` |

`llama-swap-config.yaml` is the whole llama-swap config both are served from. The API key is not in it: it is read
from the environment (`${env.STRATA_KEY}`). The folder was checked for the key before it was made.

## inkling2/ - Inkling-2-Mini Q8 on the P100

- `polystrata-inkling2-p100.patch`: every change to
  [KurrynDev13/PolyStrata-Inkling2](https://github.com/KurrynDev13/PolyStrata-Inkling2) at `0336b27`. Apply it with
  `git apply` from the repo root.
- `llama.cpp-sm60-xmad-dp4a.patch`: a change to the llama.cpp copy the fork builds its prompt kernels from (commit in
  `BASE-COMMITS.txt`). On sm_60, `ggml_cuda_dp4a` becomes prmt sign-extension plus four XMAD.S16. The integers are the
  same, and prompt reading went from 323 to 363 tok/s.
- `build-flags.txt`: the CMake cache entries of the build. The flags that matter are `CMAKE_CUDA_ARCHITECTURES=60`
  and `STRATA_EXPERIMENTAL_SM60=ON`.
- `run/inkling-q8.json`: the run config (served by `serve/server.py --engine strata`). Its args are
  `--max-context 32768 --threads 20 --kv q8_0`, and there is no draft model.
- `bin/inkling-launch`: the launcher llama-swap calls. It waits until the GPU and RAM are free, then starts the
  server on the P100 only.
- `llama-swap/inkling-entry.yaml`: the model entry.
- `tools/requant_p100.py SRC DST attn`: makes the model file the setup serves from the original UD-Q8_K_XL. It
  stores the BF16 attention, the output head and the 4 BF16 expert layers as Q8_0.
- `tools/topk_compare.py`: the quality check. It compares teacher-forced top-40 probabilities of two runs.
- `REPORT.md`: what changed, what was measured, what was tried and not kept, and where the time still goes.

Kernel switches, all environment variables:
- `STRATA_P100_GEMV=0`, `STRATA_NVFP4_SM60=0`, `STRATA_P100_Q8R=0`, `STRATA_P100_Q8R2=0`: turn the Pascal GEMVs off.
- `STRATA_INKLING_ATTN_OLD=1`, `STRATA_INKLING_MIX1=1` / `MIX2=1`, `STRATA_INKLING_CPREP1=1`,
  `STRATA_INKLING_QKVR_OLD=1`, `STRATA_INKLING_CONV_STREAM_OLD=1`: go back to the fork's kernels.

Measured slower and left opt-in:
- `STRATA_NVFP4_SM60=2` (VMAD) and `=3` (table).
- `STRATA_Q8_0_SM60=1`.
- `STRATA_INKLING_MIX4=1`.

The kernels that replace the fork's small kernels give bit-for-bit the same output; this was checked on the
original model file. Against the unmodified engine, top-1 agreement is 97-98% and KL is about 0.004. The two runs
already differ that much from each other because of which experts the CPU computes.

## smart-iq3s/ - Qwen3.8-Flash-Next IQ3_S on Strata 0.2.11

- `strata-0.2.11-p100.patch`: every change to the Strata 0.2.11 release tree (`diff -ruN` against the unpacked
  release tarball). It holds:
  - the sm_60 kernels: `iq_gu_sm60.cuh`, `kq_sm60.cuh`, `kq_dense_sm60.cuh` and the DeepSeek `ds4_q5k_sm60.cuh`;
  - the changes in `iq_kernels.cu`, `native_mmvq.cu`, `native_router.cu`, the CPU IQ rows and the Qwen engine;
  - the parity checks under `tools/` and the server changes.

  `CHANGED-FILES.txt` lists the files. Build directories, the venv, logs and the vendored `third_party/llama.cpp`
  are left out; that last one is a plain copy, not a git checkout.
- `build-flags.txt`: the CMake cache entries of `build-sm60`. Again `CMAKE_CUDA_ARCHITECTURES=60` and
  `STRATA_EXPERIMENTAL_SM60=ON`.
- `run/smart-iq3s-0211-kvres.json`: the run config.
  - It turns on these switches: `STRATA_KQ_DENSE_SM60`, `STRATA_IQ_GU_SM60`, `STRATA_IQ_DOWN_SM60`,
    `STRATA_Q2_DOWN_SM60`, `STRATA_CPU_IQ_ALL_EXACT1`, `STRATA_Q2_BITPLANE`.
  - It sets `--kv int8 --kv-resident 32768 --spec 4 --spec-min-p 0.65` and a 20 GiB conversation cache.
- `llama-swap/smart-entry.yaml`: the entry. Its env adds `STRATA_PATTN_SM60=1`, `STRATA_DENSE_F32=1`,
  `STRATA_ADAPT_OVERLAP=1`, `STRATA_ADAPT_OVERLAP_RESIDENT=1` and `STRATA_EXCHANGE_ROTATE=1`.
- `bin/strata-launch-0211`: the launcher llama-swap calls.
- `notes/`: earlier write-ups, including `Strata-P100-speedups.md` (October, Strata 0.2.4.1) with
  `strata-p100-patches.diff`, the patch set that report describes.

Paths in the configs are this machine's (`/home/test/...`, `/mnt/models/...`); change them for yours.
