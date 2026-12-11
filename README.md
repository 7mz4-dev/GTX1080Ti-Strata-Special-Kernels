# sm_61 Strata Special Kernels

Qwen4-35B-A3B running on a single 11GB GTX 1080 Ti, with 262144-token max context (232K-token prompt proven).
A community sm_61 port of the Strata inference engine.

```mermaid
flowchart LR
  MDL["Qwen4-35B-A3B<br/>19G trunk + 11G PLE table"]
  ENG["Strata sm61 port<br/>native dp4a + SIMT"]
  GPU["GTX 1080 Ti 11GB<br/>sm_61, 28 SMs"]
  MDL --> ENG --> GPU
```

## Big thanks

> This project would not exist without
> [u/Relative-Ingenuity15](https://www.reddit.com/user/Relative-Ingenuity15/)
> and his open work at
> [zzzprojectpage/P100-Strata-Special-Kernels](https://github.com/zzzprojectpage/P100-Strata-Special-Kernels).
> His P100 groundwork, published patches, and patient answers made this port possible.

## Compatibility

The same sm_61 binary builds for every Pascal gaming card (1060, 1070, 1080,
1080 Ti, Titan Xp), but it is **tested only on the 1080 Ti 11GB**.
(Generation uses native `dp4a` integer math with SIMT attention fallback.)

Tuning is for the **1080 Ti 11GB** (28 SMs, 262144-token context budget).
3GB/6GB GTX 1060 and 8GB 1070/1080 are untested and will be far slower or may
not fit the model files; if you try them, start at 32-64K context and a low
KV resident budget. Titan Xp 12GB can keep the defaults. One community
report on a Tesla P40 24GB also runs the full model with all experts
resident (see Results below).

## Results (measured on GTX 1080 Ti)

No estimates. Same prompts, fixed sampling, every run logged.

| Test | Result |
|---|---|
| Long prompt ingest (91K tokens) | ~736-777 tokens/s on fresh same-day runs at stock clocks; no failures in the Dec 9 stock-clock ingest runs with adopted configs (memory overclock caused crashes earlier) |
| Long-context generation | ~91 tokens/s with MTP drafting (2000-token test at 91K context; paired run 91.0 tok/s, draft acceptance ~76%; same-config runs ranged 81.6-89.4 tok/s, acceptance-driven variance) |
| IQ4_XS expert kernels | ~9% faster decode than the previous generic expert path (paired test) |
| Diagnostic-sync removal + sorted expert streaming | Sync removal ~+1.2% ingest (paired A/B); sorted streaming ~+1-2.5% vs same-day unsorted range (separate tests) |
| Short decode test | MTP drafting (multi-token prediction) ~8% faster than the DFlash2 port (a different drafting method) |
| Huge prompt (232K tokens) | Completed (~783 tokens/s) |
| Repeated prompt (1,766 tokens, prompt cache) | Up to ~74x faster repeat ingest (1,766-token prompt from prompt cache: 2896ms → 39ms, with --prompt-cache-spread) |

Paired decode test at 91K-token context (2000 tokens): generic expert path 74.9 tok/s → IQ4_XS expert kernels 81.6 tok/s → smaller 32768-token draft vocabulary 91.0 tok/s (draft acceptance unchanged at ~76%).

### llama.cpp on the same card (GTX 1080 Ti 11GB, same model)

Measured here, same Omko IQ4_XS trunk + IQ4_XS table, auto-fit offload:

| Setup | Decode | Notes |
|---|---|---|
| Strata + MTP drafting, IQ4_XS expert kernels (live) | ~91 tok/s | 2000-token tests, temperature 1.0 |
| llama.cpp server (auto-fit, CPU+GPU) | ~31-33 tok/s | 500-token sample, reasoning on |
| llama.cpp server (only 12 layers on GPU) | ~9 tok/s | Same model; offload level decides speed |

In these unequal tests (Strata: 2000 tokens at 91K context with MTP; llama.cpp: 500-token sample) Strata decoded about 2.8x faster.
llama.cpp used ~10.1GB VRAM (auto-fit) with the rest on CPU/RAM.

### llama.cpp numbers elsewhere (other rigs, for context)

| Rig | Engine | Model | Decode (reported elsewhere, not measured here) |
|---|---|---|---|
| RTX 5090 32GB + NVMe | llama.cpp | Qwen4-35B-A3B UD-IQ4_NL | 198-239 tok/s |
| 24GB GPUs | llama.cpp | Qwen4-35B-A3B | ~130+ tok/s (with MTP) |
| Mac 64GB (M5 Max) | llama.cpp | table on SSD / in RAM | ~120 / ~141 tok/s |

Our 1080 Ti cannot match big cards. It wins on price: full 35B runs on an 11GB card from 2017.

### Community result: Tesla P40 24GB (not measured here)

Reported in [issue #5](https://github.com/7mz4-dev/sm_61-Strata-Special-Kernels/issues/5)
by VecnyTeoretik: Tesla P40 24GB, Ryzen 7 1700, only 8GB system RAM,
Ubuntu, CUDA 12.9, same Omko IQ4_XS model and reference config.

| Test | Result (Tesla P40 24GB) |
|---|---|
| Long prompt ingest (91K tokens) | 759-761 tokens/s |
| Long-context generation (91K) | 65-68 tokens/s with MTP drafting |
| Huge prompt (250K tokens) | Completed; 775-780 tokens/s prefill, 57-62 tokens/s decode |
| Experts and memory | All 10240 experts GPU-resident (~20.6 GiB VRAM); all runs completed with 8GB system RAM, no OOM |
| Prompt cache (131K tokens) | TTFT 169.4s cold → 3.9s cached |

Their notes: spec 2 was faster at 131K (+11.1%), spec 8 was faster at
232K/250K, and a larger GPU KV window (65536 or 131072 tokens) showed no
consistent improvement over the default 20480.

## Get started

You need: Linux, a driver new enough for CUDA 12.8 (570.26 or newer; tested on 580.178.04),
CUDA 12.8 (12.x only — CUDA 13 drops Pascal), CMake 3.24+, Ninja, Python 3.10+.
Tested with 32GB RAM and a 16-thread CPU; with less RAM the model files stay partly
on disk and ingest is slower. Plan ~35GB free disk for the final files
(trunk 19G + PLE 11G + packs/MTP ~1.3G + build); splitting the 32GB download
needs extra workspace — plan ~65GB peak if you keep both, then delete the
source file. One server at a time on the GPU.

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

Make sure CMake finds CUDA 12.8, e.g. `export PATH=/usr/local/cuda-12.8/bin:$PATH`
(or pass `-DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc`).

```bash
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm61 --target strata -j
```

**4. Get a model and serve it:**

You need these exact files (the tested set): the Omko IQ4_XS trunk GGUF (19G,
used for both `--native` and `--native-dense-gguf`), the matching IQ4_XS PLE
lookup-table GGUF (11G), its `packs/` directory (782M, including
`expert-profile-qwen4-40x256.bin`), the pack's `tokenizer` directory, and the
MTP draft pack (497M) for `--mtp`, and `draft_vocab_32768.bin` (128K) for
`--mtp-draft-vocab` — shipped in this repo at `sm61/run/draft_vocab_32768.bin`;
without it the engine warns and drafts over the full head, and decode drops
back toward the 81.6 tok/s path. Download source for the Omko IQ4_XS build
(trunk + PLE + vision encoder): https://huggingface.co/omko-ai/Qwen4-35B-A3B-llama_cpp-GGUF
— our trunk/PLE/packs split comes from that build via the pack tools in the
patched tree (`terminal/tools/qwen4_split_gguf.py`). "Any GGUF" will not match
the profile/pack files.

The example configs contain absolute paths from the test machine (15-16 per
file: exe, GGUFs, packs, MTP, tokenizer, log, vision, lib_dirs). Before
serving, replace every `/home/hmza` prefix with your own paths, point `exe` at
your `strata-qwen4/build-q4lite-sm61/strata` binary, and point `lib_dirs` at
your CUDA 12.8 `bin`/`lib64`.

Optional images: the config's `vision` block needs a separately built
`strata-vision` binary (`build-vision/bin/strata-vision`) and
`mmproj-F16.gguf`, which step 3 does not build. For text-only serving, delete
the `vision` block from the config:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r terminal/requirements.txt

.venv/bin/python terminal/serve/server.py \
  --engine strata \
  --config ../sm_61-Strata-Special-Kernels/sm61/run/qwen4-35b-sm61.json \
  --port 8100
```

**5. Check it is alive (first load can take several minutes; poll until loaded):**

```bash
curl -s http://127.0.0.1:8100/health
# want: "loaded": true
```

**6. Optional: run it as a systemd service (locks the PLE table in RAM):**

Started from a shell, the engine usually cannot lock the 10.7 GiB PLE table:
the default `RLIMIT_MEMLOCK` is smaller and the log says
`the PLE table (10.7 GiB) was not locked in RAM`. It still works, but decode
is slower. `sm61/run/strata-sm61.service` is an example unit with
`LimitMEMLOCK=infinity` (plus an optional RAM cap and OOM priority); replace
`YOUR_USER` and the paths. With it the log says `PLE table locked in RAM`.
Measured on a 64GB machine: agent decode 83.0 → 87.1 tok/s, chat decode
69.4 → 75.3 tok/s, prompt ingest unchanged (see `sm61/docs/SPEED-NOTES.md`).
Outside systemd, `ulimit -l unlimited` before starting the server does the same.

Build helper (run inside `strata-qwen4` after applying the patch):
`../sm_61-Strata-Special-Kernels/sm61/setup-1080ti.sh` — it reruns the cmake
commands (including the vision binary) and prints the serve/health commands;
it does not clone, apply the patch, or download model files.

## What's inside

| Path | What it is |
|---|---|
| `sm61/patches/strata-sm61-port.patch` | The whole code change vs Strata base (80 files) |
| `sm61/COMMITS-sm61.txt` | Commit history of the port |
| `sm61/CHANGED-FILES-sm61.txt` | File-level change list |
| `sm61/run/qwen4-35b-sm61.json` | Working serving config (stock) |
| `sm61/run/qwen4-35b-sm61-uncensored.json` | Same config plus steering flags |
| `sm61/run/draft_vocab_32768.bin` | Smaller draft vocabulary (32768 ids) used by both configs |
| `sm61/run/strata-sm61.service` | Example systemd unit (locks the PLE table in RAM) |
| `sm61/setup-1080ti.sh` | Build and serve checklist |
| `sm61/build-flags-sm61.txt` | Architecture and tuning flags |
| `sm61/docs/SPEED-NOTES.md` | Short benchmark notes |

## Optional: refusal-steered mode

Same model plus a 0.3 MB steering file (control vector, layers 1-39; file
`qwen4-35b-a3b-cvec-nht.gguf` from the `alesha-pro` model card, referenced by
`--control-vector-scaled` in the uncensored config).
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
- Unsloth, Omko, ISTA-DASLab for open quantizations; `alesha-pro` for the steering weights.
- Qwen team for the base model.

## Safety

Steered setups answer more requests, including ones the stock model refuses.
You are responsible for lawful, non-harmful use.
