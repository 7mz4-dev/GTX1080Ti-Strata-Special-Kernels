# Engineering & Benchmark Report: Looped-Qwen3.8-Flash-Next on Tesla P100 (`sm_60`)

Measured on 1× NVIDIA Tesla P100-PCIE-16GB (`sm_60`, 56 SMs, 732 GB/s HBM2, 4 MB L2, clocks locked at 715/1328 MHz) + Intel Xeon E5-2697 v3 (14 cores, AVX2/FMA/F16C, 125 GiB RAM), Ubuntu 24.04, CUDA 12.9, GCC 13.3.0.

Base weights: `ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` + `qwen3.8-flash-next-dflash2.q4_0-selq4.pack` + `alesha-pro/Looped-Qwen3.8-Flash-Next` (`ckpt_final.safetensors`, `T=2`).

---

## 1. Root-Cause Analysis of Stock `loop_adapter.cu` on GP100

Profiling the reference FP32 `loop_adapter.cu` implementation on Tesla P100 revealed three severe hardware mismatches:

1. **8× Uncoalesced Cache-Line Waste in `B`-Projection / Combine Kernels:**
   `mixer_combine_kernel`, `workspace_combine_kernel`, and `lora_proj_b_add_kernel` index `B[out_dim, rank]` with stride `rank` (`512` bytes for `rank=128` mixers, `64` bytes for `rank=16` LoRAs). Adjacent threads in a warp hit disjoint 32-byte L2 sectors.
2. **Per-Token Weight Re-Reading (`NT`× Redundant HBM2 Traffic):**
   All decode kernels (`n_tok = 1..7`) map `t = blockIdx.y`, re-reading every mixer and LoRA weight matrix `NT` times per speculative verification window (~7.9 GB effective HBM2 traffic per 7-token window instead of ~121 MiB).
3. **Low SM Occupancy & Launch Overhead:**
   - Standalone `rank=16` LoRAs launch only `16` blocks (leaving 40 of 56 GP100 SMs idle).
   - `CrossPassMixer` recomputes `grouped_rmsnorm` of `m_prev` 16 separate times per window even though `m_prev` is constant across all 16 core steps.
   - FP32 adapter storage consumes `271.6 MiB` VRAM, evicting ~63–70 MoE experts from P100 HBM2 back to host RAM.

---

## 2. Custom Tesla P100 (`sm_60`) Kernels (`loop_adapter_sm60.cuh`)

1. **Transposed `B_t` (`[rank, out_dim]` row-major) + 4-Warp Split-R Combine:**
   - Each warp (32 threads) loads `half2` (or `float2`) across 64 output columns = **128-byte coalesced warp loads**.
   - Splitting `rank=128` across `W=4` warps per block (`160 blocks × 4 warps = 640 warps` across 56 SMs ≈ 11.4 warps/SM) raised occupancy 4× and cut `mixer_combine` from ~250 µs → **11.8 µs** at `T=7`.
2. **Multi-Token Register-Blocked Split-K `proj_a` (`NT=1..8`, `RPB=2/4`, `SK=1/2/4`):**
   - Loads `x[0..NT-1]` once into registers and multiplies against `RPB` rows of `A`, cutting L2 activation traffic 2×–4×.
   - Writes split-K partials to scratch (`no atomics`, deterministic order); `proj_b` / `combine` sums the `SK` partials inside its existing shared-memory load loop for **zero extra kernel launches**.
   - Cut `CrossPassMixer proj_a` at `T=7` from `34.4 µs` → **19.1 µs**.
3. **Pre-Folded `norm_w` & Cached Unit `m_prev`:**
   - Folds `norm_w` into `mix_a_eff`, `entry_a_eff`, and `bridge_a_eff` at load time, and pre-folds `1 + delta_kappa`.
   - Computes unit-normalized `m_prev` once in `workspace_dual_unit_rmsnorm_f4_kernel` (indexed by group offset `tok_off = tb`) and reuses it across all 16 `CrossPassMixer` calls.
4. **Fused Multi-Target Input LoRAs (Zero Extra VRAM):**
   - Allocates `A` contiguously per shared-input group and fuses `proj_a`:
     - GDN (`QKV+Z+A+B`, rank 64) + single-launch `gdn_ab_lora_epilogue_sk_kernel` (**9 → 4 launches** per GDN layer)
     - QSA (`Q+K+V`, rank 48) — also guards `qsa_side_proj` off when QSA LoRAs are active to eliminate a latent `d_lora_tmp` stream race
     - Shared Expert (`Gate+Up`, rank 32) + single-launch `proj_b_add_pair_sk_kernel` (**4 → 2 launches** on `sh_cs`)
5. **Prescaled FP16 2D Weights (`STRATA_LOOP_FP16=1`, Exact Power-of-2 Scale `64.0f`):**
   - Inspection of `ckpt_final.safetensors` showed all 2D matrices have `max |w| <= 0.17` (`0.17 * 64 = 10.9 << 65504`), while `×64` lifts tiny weights down to `~1e-6` out of FP16 subnormals into full 11-bit mantissa (far tighter than BF16's 7-bit mantissa used in vLLM evals).
   - 1D gate vectors (`g_eff`, `dk1_eff`, `gs_eff`, `gm_eff`, `norm_s_w`) stay in FP32; all dot products accumulate in FP32.
   - Cuts adapter VRAM from **`271.6 MiB` → `148.4 MiB`** (`-123.2 MiB`), returning **+56 expert slots** immediately.
6. **Prefill `cublasGemmEx(16F, 16F → 32F, COMPUTE_32F)` + Direct `m.mixed_h`:**
   - Directly feeds prefill's existing FP16 `m.mixed_h` buffer into `loop_lora_add_f16`, skipping FP32→FP16 staging.
   - Note: on `sm_60`, `cublasGemmEx` with `CUDA_R_32F` output + `f32_to_f16` on tiny `[256, rank]` `tmp` (`93.8 µs` for `rank=16`, `270.5 µs` for `rank=128`) is **1.40×–1.58× faster** than `cublasSgemm` (`131.2 µs` / `430.2 µs`), whereas `CUDA_R_16F` output with `CUBLAS_COMPUTE_32F` falls back to a slow path (`438.3 µs`) and was avoided.

---

## 3. Microbenchmark Results (`tools/loop_adapter_sm60_check.cu`)

| Operation (Tesla P100, `T=7`) | Reference FP32 | `sm60_f16` Winner | Speedup | Parity (`rel_rms`) |
|---|---:|---:|---:|---:|
| `CrossPassMixer` (1 layer, `10240→128→10240`) | `347.2 µs` | **`30.9 µs`** (`19.1 + 11.8`) | **11.2×** | **`6.67e-8`** |
| `CrossPassMixer` ×16 core layers | `5.55 ms` | **`0.49 ms`** | **11.2×** | `6.67e-8` |
| GDN Input LoRAs (`QKV+Z+A+B`, `rank=16×4`) | `60.6 µs` | **`31.7 µs`** | **1.9×** | `2.92e-4` |
| Standalone `rank=16` LoRA (`6144→16→2560`) | `18.6 µs` | **`14.9 µs`** (`r2sk4`) | **1.25×** | — |
| Prefill Mixer GEMM (`T=256`, `10240→128→10240`) | `430.2 µs` (`Sgemm`) | **`270.5 µs`** (`GemmEx C32F`) | **1.59×** | `4.15e-4` |
| Prefill LoRA GEMM (`T=256`, `2560→16→10240`) | `131.2 µs` (`Sgemm`) | **`93.8 µs`** (`GemmEx C32F`) | **1.40×** | — |

---

## 4. Strict End-to-End Parity Verification (`tools/quant_quality.py`)

Reference: `STRATA_LOOP_SM60=0 STRATA_LOOP_FP16=0` (stock FP32 looped implementation).

### Batched Prefill (20 Prompts, Full-Vocabulary KL)

| Variant | Top-1 | Mean KL | Median KL | Max KL |
|---|---:|---:|---:|---:|
| `sm60_fp32` (`SM60=1 FP16=0`) | **100.00%** | `0.00271` | `0.00005` | `0.02384` |
| **`sm60_fp16` (`SM60=1 FP16=1`)** | **100.00%** | **`0.00267`** | **`0.00005`** | **`0.02404`** |

### Decode Window (4,995 Positions Across 5 Domains, Top-64 KL & Perplexity)

| Segment (`sm60_fp16` vs FP32 ref) | Positions | Top-1 | Mean KL | PPL | Ref PPL |
|---|---:|---:|---:|---:|---:|
| `code` | 999 | 98.60% | `0.00348` | `2.083` | `2.071` |
| `docs` | 999 | 95.20% | `0.00936` | `10.150` | `10.189` |
| `english` | 999 | 97.00% | `0.00435` | `4.238` | `4.234` |
| `multilingual` | 999 | 98.00% | `0.00253` | `2.744` | `2.747` |
| `agent` | 999 | 96.60% | `0.01615` | `4.550` | `4.607` |
| **All** | **4,995** | **97.08%** | **`0.00717`** (`p99 0.1098`) | **`4.071`** | **`4.080`** |

On greedy code generation (`merge_intervals`), `sm60_fp16` matched `baseline_fp32` **1006 / 1006 characters identically**.

---

## 5. End-to-End Speed Progression & Ablations (6-Case Floor Suite)

| Run | Floor | Median | Avg | PF 10K | PF 18K | Mean ms/win | VRAM Slots | Draft% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_fp32` (`SM60=0 FP16=0`, reserve 768) | `30.9` | `36.2` | `38.3` | `400.8` | `402.8` | `75.55` | `4,425` | `84.1%` |
| `sm60_fp32` (`SM60=1 FP16=0`, reserve 768) | `31.7` | `38.0` | `39.9` | `401.0` | `401.3` | `75.00` | `4,424` | `83.0%` |
| `sm60_fp16` (`SM60=1 FP16=1`, reserve 768) | `31.9` | `37.3` | `39.6` | `408.8` | `411.5` | `70.89` | `4,480` | `83.7%` |
| `vram448` (`+ --vram-reserve-mib 448`) | `32.4` | `37.5` | `40.0` | `408.5` | `411.3` | — | `4,607` | `83.7%` |
| **`vram448_pw18` (`+ PROFILE_WEIGHT=1.8`, deployed)** | **`33.2`** | **`40.8`** | **`41.6`** | **`409.8`** | **`413.6`** | — | **`4,607`** | **`84.4%`** |

### Per-Case Breakdown (`baseline_fp32` → Deployed `vram448_pw18`)

- `first answer, code`: `44.9` → **`49.5 tok/s`** (`79.5%` hit rate)
- `code`: `48.9` → **`51.5 tok/s`** (`83.8%` hit rate)
- `prose` (floor): `30.9` → **`33.2 tok/s`** (`81.9%` hit rate)
- `thinking on, code`: `35.1` → **`39.6 tok/s`**
- `~10K-token prompt`: decode `32.8` → **`34.2 tok/s`**, prefill `400.8` → **`409.8 tok/s`**
- `~18K-token prompt`: decode `37.2` → **`41.9 tok/s`** (`78.6%` hit rate), prefill `402.8` → **`413.6 tok/s`**
- `greedy_math`: `39.1` → **`41.8 tok/s`**, `greedy_code`: `43.1` → **`45.8 tok/s`**

### Ablations Tested & Left Off

- **`STRATA_LOOP_DFLASH_BRIDGE=1` (off):** Applying the checkpoint's `dflash_bridges.layer_{25,35,45}` hurt DFlash2 acceptance (`39.6 → 35.0` avg tok/s; greedy code `95.3% → 83.4%`), so stock unbridged DFlash2 taps are strictly better.
- **`STRATA_LOOP_COMMIT_BATCH=1` (off):** Marginal regression (`71.56` vs `70.89 ms/win`) because per-layer commits are already inside CUDA graphs.
- **Lower `--draft-conf` (`0.68`, `0.60`, `0.52`, `0.45`):** Consistently reduced average speed (`38.7`, `38.1`, `36.9`, `~35` tok/s vs `39.6+` at `0.80`) because rejected draft tokens increase unique routed experts evaluated by the 13 CPU RAM workers. Keeping `--draft-conf 0.8` stayed fastest.
