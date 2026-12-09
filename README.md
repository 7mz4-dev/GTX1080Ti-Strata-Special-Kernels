# sm_61 Strata Special Kernels

Qwen4-35B-A3B running on a single 11GB GTX 1080 Ti, with 256K context.
A community sm_61 port of the Strata inference engine.

```mermaid
flowchart LR
  GPU["GTX 1080 Ti 11GB<br/>sm_61, 28 SMs"]
  ENG["Strata sm61 port<br/>native dp4a + SIMT"]
  MDL["Qwen4-35B-A3B<br/>19G trunk + 11G table"]
  GPU --> ENG --> MDL
```

## Big thanks

> This project would not exist without
> [u/Relative-Ingenuity15](https://www.reddit.com/user/Relative-Ingenuity15/)
> and his open work at
> [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels).
> His P100 groundwork, published patches, and patient answers made this port possible.

## Compatibility

Works on **all sm_61 cards**: GTX 1060, 1070, 1080, 1080 Ti, Titan Xp.
Same code path everywhere (native `dp4a`, SIMT attention). No Ti-only tricks.

Tuning is for the **1080 Ti 11GB** (28 SMs, 256K context budget).
Smaller cards: use a smaller context (64-128K), lower the resident KV budget,
raise the VRAM reserve. Titan Xp 12GB can keep the defaults.

## Results (measured on GTX 1080 Ti)

No estimates. Same prompts, fixed sampling, every run logged.

| Test | Result |
|---|---|
| Long prompt ingest (91K tokens) | ~745-805 tokens/s (range by page-cache state), zero failures |
| Long-context generation | ~82 tokens/s (2000-token test), ~75% draft acceptance |
| IQ4_XS expert kernels | ~9% faster decode than the previous generic expert path (paired test) |
| Sorted expert streaming + diagnostic-sync removal | ~3-4% faster prompt ingest combined (paired tests) |
| Short decode test | MTP drafting ~8% faster than DFlash2 port |
| Huge prompt (232K tokens) | Completed (~783 tokens/s) |
| Repeated long prompt | Up to ~74x faster (prompt cache reuse) |

Paired decode test at 91K context (2000 tokens): generic expert path 74.9 tok/s → IQ4_XS expert kernels 81.6 tok/s.

### llama.cpp on the same card (GTX 1080 Ti 11GB, same model)

Measured here, same Omako IQ4_XS trunk + IQ4_XS table, auto-fit offload:

| Setup | Decode | Notes |
|---|---|---|
| Strata + MTP drafting, IQ4_XS expert kernels (live) | ~82 tok/s | 2000-token tests, temp 1.0 |
| llama.cpp server (auto-fit, CPU+GPU) | ~31-33 tok/s | 500-token sample, reasoning on |
| llama.cpp server (only 12 layers on GPU) | ~9 tok/s | Same model; offload level decides speed |

So on this card Strata generates about 2.5x faster than llama.cpp in these tests.
llama.cpp used ~10.1GB VRAM (auto-fit) with the rest on CPU/RAM.

### llama.cpp numbers elsewhere (other rigs, for context)

| Rig | Engine | Model | Decode |
|---|---|---|---|
| RTX 5090 32GB + NVMe | llama.cpp | Qwen4-35B-A3B UD-IQ4_NL | 198-239 tok/s |
| 24GB GPUs | llama.cpp | Qwen4-35B-A3B | ~130+ tok/s (with MTP) |
| Mac 64GB (M5 Max) | llama.cpp | table on SSD / in RAM | ~120 / ~141 tok/s |

Our 1080 Ti cannot match big cards. It wins on price: full 35B runs on an 11GB card from 2017.

## Get started

You need: Linux, NVIDIA driver 580, CUDA 12.8 (12.x only — CUDA 13 drops Pascal),
CMake 3.24+, Ninja, Python 3.10+. One server at a time on the GPU.

**1. Check your card (want stock clocks, no overclock):**

```bash
nvidia-smi --query-gpu=name,clocks.mem,power.limit --format=csv
# want: memory 5508 MHz. Overclocks crash long prompts.
```

**2. Get the code and the patch:**

```bash
git clone https://github.com/Niko1221/Strata.git strata-qwen4
git clone https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels.git
cd strata-qwen4
git checkout 781d7d5   # base this port was built on
git apply ../sm_61-Strata-Special-Kernels/sm61/patches/strata-sm61-port.patch
```

**3. Build for sm_61:**

```bash
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm61 --target strata -j
```

**4. Get a model and serve it:**

Use any Qwen4-35B-A3B GGUF plus its lookup table (see `sm61/run/` for a
working example config — edit the paths for your machine):

```bash
python3 terminal/serve/server.py \
  --engine strata \
  --config sm61/run/qwen4-35b-sm61.json \
  --port 8100
```

**5. Check it is alive (wait 1-2 minutes first):**

```bash
curl -s http://127.0.0.1:8100/health
# want: "loaded": true
```

Full checklist with all flags: `sm61/setup-1080ti.sh`.

## What's inside

| Path | What it is |
|---|---|
| `sm61/patches/strata-sm61-port.patch` | The whole code change vs Strata base (80 files) |
| `sm61/COMMITS-sm61.txt` | Commit history of the port |
| `sm61/CHANGED-FILES-sm61.txt` | File-level change list |
| `sm61/run/qwen4-35b-sm61.json` | Working serving config (stock) |
| `sm61/run/qwen4-35b-sm61-uncensored.json` | Same config plus steering flags |
| `sm61/setup-1080ti.sh` | Build and serve checklist |
| `sm61/build-flags-sm61.txt` | Architecture and tuning flags |
| `sm61/docs/SPEED-NOTES.md` | Short benchmark notes |

## Optional: refusal-steered mode

Same model plus a 0.3 MB steering file (control vector, layers 1-39).
Weights are never changed — remove the flags and stock behavior returns.

| Suite (prompts) | Stock refusals | Steered refusals |
|---|---|---|
| Harmful-request set (64) | 62 | 0 (0.0%) |
| Jailbreak set (82) | 67 | 1 (1.2%) |
| Harmless set (32) | 0 | 0 (0.0%) |

## Contributing

Found a faster setting, a bug, or a new trick for sm_61 cards?

- **Report results or problems:** open an [Issue](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues) with your card model, driver, CUDA version, config, and measured numbers (tokens/s, prompt size).
- **Propose code changes:** fork, branch, and open a pull request to `main`. This repo holds the patch pack, not the full Strata source — base your work on Strata commit `781d7d5` plus `sm61/patches/strata-sm61-port.patch`, then regenerate the patch from your tree.
- **Rules that keep results trustworthy:** one change per test, paired before/after on the same prompt, and numbers with the hardware they were measured on. No estimated speeds.

## Credits

- Niko / Strata engine and Qwen4 support.
- `zzzprojectpage` for the original P100 sm_60 groundwork.
- Unsloth, Omako, ISTA-DASLab for open quantizations; `alesha-pro` for the steering weights.
- Qwen team for the base model.

## Safety

Steered setups answer more requests, including ones the stock model refuses.
You are responsible for lawful, non-harmful use.
