# sm_61 Strata Special Kernels

Tuned for the GTX 1080 Ti 11GB. Run Qwen4-35B-A3B with 256K context support.
This is a community sm_61 port of the Strata inference engine: native Pascal
integer math, SIMT attention paths, and 11GB-VRAM tuning, with measured results.

Forked from `zzzprojectpage/P100-Strata-Special-Kernels` (Tesla P100 sm_60 work).
All P100-specific setups were removed. This branch targets sm_61 only.

```mermaid
flowchart LR
  GPU["GTX 1080 Ti 11GB<br/>sm_61, 28 SMs"]
  ENG["Strata sm61 port<br/>native dp4a + SIMT attention"]
  MDL["Qwen4-35B-A3B MoE<br/>quantized trunk + lookup table"]
  GPU --> ENG --> MDL
```

## Big thanks

> This project would not exist without
> [u/Relative-Ingenuity15](https://www.reddit.com/user/Relative-Ingenuity15/)
> and his open work at
> [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels).
> His P100 sm_60 groundwork, published patches, and patient answers made this
> sm_61 port possible. All credit for the original idea goes to him.

## Highlights

- 256K context configured; 232K-token prompts verified in testing.
- Long-context stable: repeated 91K-token runs with zero failures on stock clocks.
- 11GB-friendly: 19GB quantized trunk + 11GB lookup table, streamed (not fully resident).
- Speculative drafting with native MTP; optional DFlash2 port included for experiments.
- Prompt-cache reuse for repeated long prompts.
- Optional refusal-steering mode (control vector, weights untouched, reversible).
- Every claim below was measured on the reference rig. No estimated numbers.

## Requirements

- GPU: GTX 1080 Ti 11GB (sm_61). Stock clocks required (memory 5508 MHz, 250W cap, no overclock).
- CPU/RAM: 8+ cores, 32GB RAM recommended. Fast NVMe SSD (lookup table streams from disk).
- Software: Linux, NVIDIA driver 580, CUDA 12.8 (CUDA 13 drops Pascal support).
- Build: CMake 3.24+, Ninja, Python 3.10+ with `numpy` and `regex`.
- Serve one model at a time on the GPU (port 8100 in the examples).

## Quick start

```bash
# 1. Verify stock clocks (overclocks cause long-prompt failures)
nvidia-smi --query-gpu=name,memory.memoryclock,power.cap --format=csv

# 2. Build for sm_61 (from Strata 0.1.73 + this port)
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-q4lite-sm61 --target strata -j

# 3. Serve (adjust config paths to your machine)
python terminal/serve/server.py \
  --engine strata \
  --config sm61/run/qwen4-35b-sm61.json \
  --port 8100

# 4. Health check (allow 1-2 minutes for first load)
curl -s http://127.0.0.1:8100/health
```

For the refusal-steered variant, use `sm61/run/qwen4-35b-sm61-uncensored.json`
with the 0.3 MB steering file (see "Optional steering mode"). Removing the
three steering flags restores stock behavior.

## Repository layout

| Path | Contents |
|---|---|
| `sm61/patches/strata-sm61-port.patch` | Full code diff against Strata 0.1.73 base commit `781d7d5` |
| `sm61/COMMITS-sm61.txt` | Commit history of the port branch |
| `sm61/CHANGED-FILES-sm61.txt` | File-level change list |
| `sm61/run/qwen4-35b-sm61.json` | Reference serving config (stock behavior) |
| `sm61/run/qwen4-35b-sm61-uncensored.json` | Same config plus steering flags |
| `sm61/setup-1080ti.sh` | Build and serve checklist |
| `sm61/build-flags-sm61.txt` | Architecture flags and tuned environment variables |
| `sm61/docs/SPEED-NOTES.md` | Condensed benchmark notes |

## Performance (measured, reference rig)

Fixed sampling for all runs. Long-context runs used 91K-token prompts;
decode runs used 4K-token prompts.

| Workload | Result |
|---|---|
| Long prompt ingest (91K tokens) | ~805 tokens/s |
| Long-context generation | ~62 tokens/s, ~58% draft acceptance |
| Short decode benchmark | MTP drafting ~8% faster than the DFlash2 port |
| 232K-token prompt | Completed successfully (~783 tokens/s) |
| Repeated long prompt | Up to ~74x faster via prompt-cache reuse |
| Alternative Q8 drafting pack | Faster on short prompts, slower on long ones (higher VRAM use). Not enabled by default. |
| Kernel audit (SASS) | Integer dot-product and logic ops present as expected; remaining headroom is in shapes/occupancy, not instruction selection. |

## Optional steering mode

The uncensored configuration adds a 0.3 MB steering file (control vector) applied
to layers 1-39 in `project` mode at strength 1.0. Model weights are never modified:
removing the flags restores stock refusal behavior.

Independent card measurements on the same architecture:

| Suite (prompts) | Stock refusals | Steered refusals |
|---|---|---|
| Harmful-request set (64) | 62 | 0 (0.0%) |
| Jailbreak set (82) | 67 | 1 (1.2%) |
| Harmless set (32) | 0 | 0 (0.0%) |

Interpretation: near-complete steering coverage with no degradation on harmless
prompts. One jailbreak prompt in 82 still refused.

## Compatibility

The code path runs on **all sm_61 GPUs** (GTX 1060, 1070, 1080, 1080 Ti, Titan Xp):
native `dp4a` integer math with SIMT attention fallback. No Ti-only instructions.

The *sizing* is 1080 Ti-specific (28 SMs, 11GB VRAM, 256K context budget).
Smaller cards should reduce `--max-context` (e.g. 64-128K), lower the resident
KV budget, and/or raise the VRAM reserve. The 12GB Titan Xp can keep or
slightly raise the defaults.

## Credits

- Niko / Strata engine and Qwen4 support.
- `zzzprojectpage` for the original P100 sm_60 groundwork.
- Unsloth, Omako, and ISTA-DASLab for open quantizations; `alesha-pro` for the
  steering-vector weights.
- `Qwen4-35B-A3B` base model by Qwen; `Niko1221/Strata` for the engine.

## Safety and scope

Steered configurations answer more requests, including ones the stock model
refuses. Operators are responsible for lawful, non-harmful use. This repository
provides no harmful prompts and stores no harmful outputs.
