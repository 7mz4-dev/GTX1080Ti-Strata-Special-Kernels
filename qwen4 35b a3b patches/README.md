# Qwen4-35B-A3B (`UD-Q4_K_XL`) on Tesla P100 (`sm_60`) — Plug-and-Play Strata Patch Bundle

Custom Tesla P100 (`sm_60`, Pascal GP100) CUDA kernels, bug fixes, pre-trained 40×256 expert routing profile, tuned runtime config, and a one-command plug-and-play installer for running **[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-Q4_K_XL`)** on **[Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.25`, `q4_lite`)** at **full 256K context (`262,144` tokens)** with **MTP speculative decoding** and **CPU vision** — reaching **~103 tok/s average (~105–111 tok/s on code/thinking/long-context, ~87–88 tok/s prose floor)** on a single 16 GB Tesla P100.

> **Credits & Acknowledgments**
>
> - **All core engine architecture, `q4_lite` geometry, KV streaming, MTP runtime, own-tower CPU vision, and Qwen4-35B-A3B support are built by Niko ([Niko1221/Strata](https://github.com/Niko1221/Strata))** — including upstream PRs `#7774`, `#7782`, `#7783`, and `#7786` bundled cleanly here for `v0.2.25`. This repository only adds Pascal `sm_60` hardware-specific XMAD/HFMA2 kernels, a `G=8` fix for `qsa_pattn.cu`, `native_router_topk(256, 8)` wiring, and a tuned P100 serving preset on top of Niko's Strata engine.
> - **Quantized GGUF weights, MTP sidecar, and `mmproj-F16.gguf`:** [Unsloth (`unsloth/Qwen4-35B-A3B-GGUF`)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
> - **Base model:** Qwen Team (`Qwen4-35B-A3B`).

---

## Headline Results (1× Tesla P100-PCIE-16GB + Xeon E5-2697 v3, 256K Context)

Measured on the same 6-case 256K-context suite (`--max-context 262144 --kv int8 --kv-resident 20480`, vision loaded on CPU, `1328/715 MHz` locked clocks):

| Benchmark Case | Stock Strata `q4_lite` (`v0.2.25` + PRs) | **Tuned P100 `sm_60` (this bundle)** | Speedup |
| --- | ---: | ---: | ---: |
| First answer, code (500 tok) | `65.7 tok/s` | **`107.6 – 111.2 tok/s`** | **+69%** |
| Code (500 tok) | `66.0 tok/s` | **`104.5 – 109.2 tok/s`** | **+58 – 65%** |
| Creative prose — floor (500 tok) | `54.9 tok/s` | **`86.5 – 88.0 tok/s`** | **+58 – 60%** |
| Thinking ON, code (700 tok) | `63.2 tok/s` | **`104.9 – 109.5 tok/s`** | **+66 – 73%** |
| ~10K-token prompt (400 tok) | `60.5 tok/s` (`741 tok/s` pp) | **`100.9 – 102.1 tok/s`** (`1,014 tok/s` pp) | **+69% dec / +37% pp** |
| ~18K-token prompt (400 tok) | `64.3 tok/s` (`766 tok/s` pp) | **`103.2 – 103.6 tok/s`** (`1,087 tok/s` pp) | **+61% dec / +42% pp** |
| **6-Case Summary** | **Floor `54.9` / Med `64.3` / Avg `62.4`** | **Floor `86.5–87.6` / Med `104.5–104.9` / Avg `102.3–102.8`** | **+65% avg** |

### Quality & Functional Verification (`quant_quality.py` + Live API)
- **Decode quality (4,995 positions across code/docs/english/multilingual/agent, 1,500 GPU experts):**
  - Tuned P100 vs stock GPU: **top-1 `93.19%`**, **KL `0.04123`** (closer to stock GPU than stock GPU is to stock CPU at `KL 0.04751`), and **perplexity `6.264`** (vs `6.344` stock GPU and `6.374` stock CPU).
  - `STRATA_VERIFY_DEVICE_HITS=1` and all 12 exact decode switches: **`100.00%` top-1**, **`KL 0.00000`** (bit-identical).
- **Batched prompt quality (20 prompts, `HGEMM_SM60=3 + SELECT_SIMT=3 + PATTN_SM60=1`):** **median KL `0.00101`**.
- **Live verified through OpenAI API (`/v1/chat/completions`):**
  - **Text/code:** `108.7 tok/s`
  - **Thinking effort levels (`off`, `low`, `high`, `xhigh`):** `108.3 – 113.0 tok/s`, structured `reasoning_content`
  - **XML tool calling (`tools`):** structured `tool_calls` JSON
  - **CPU Vision (`mmproj-F16.gguf` + own-tower `strata-vision`):** `120.9 tok/s`, 4-quadrant color test passed
  - **39,129-token needle test (beyond 20,480 resident KV window, exercising full 256K RAM KV streaming):** **`1,075.5 tok/s` prefill**, **`94.4 tok/s` decode**, exact passkey retrieved (`PASS`)

---

## Requirements

- **GPU:** 1× NVIDIA Tesla P100 16 GB (`sm_60`, Pascal GP100).
- **CUDA Toolkit:** **CUDA 12.x** (tested on **CUDA 12.9**). **Do NOT use CUDA 13+** — NVIDIA dropped `sm_60` support in CUDA 13.
- **CPU & System RAM:** Any AVX2 (or AVX-512) x86_64 Linux CPU with **>= 64 GiB RAM** recommended (`~44 GiB` RAM used at runtime with PLE in RAM + 256K int8 KV + 16 GiB conversation cache).
- **Disk space:** **~65 GB free** on SSD/NVMe (`~39 GB` downloaded GGUFs + `~25 GB` split trunk + pack + compact MTP runtime; once split & packed you can keep or archive shard 1, while shard 2 is needed live for `--ple-gguf`).
- **OS packages (Ubuntu/Debian):** `git build-essential python3 python3-venv`.

---

## Quickstart: One-Command Plug-and-Play Setup

```bash
git clone https://github.com/zzzprojectpage/P100-Strata-Special-Kernels.git
cd "P100-Strata-Special-Kernels/qwen4 35b a3b patches"

# Run the all-in-one installer (clones Niko1221/Strata v0.2.25, applies patches,
# builds sm_60 strata + strata-vision, downloads Unsloth UD-Q4_K_XL + MTP + mmproj-F16,
# splits/packs weights, installs the trained 40x256 expert profile, and writes a ready-to-run config):
./setup_qwen4_p100.sh \
  --strata-dir "$HOME/Strata-qwen4" \
  --data-dir "/mnt/models/qwen4-35b-q4kxl" \
  --cuda-dir "/usr/local/cuda-12.9"
```

Useful optional flags for `setup_qwen4_p100.sh`:
- `--gpu 0` — GPU index under `CUDA_DEVICE_ORDER=PCI_BUS_ID` (important if you also have a display GPU like a GTX 750 Ti!).
- `--port 8081` — default port written into the generated config and `start_qwen4.sh`.
- `--skip-download` — skip Hugging Face download if you already placed the GGUFs under `<data-dir>/models/`.
- `--no-vision` — skip `mmproj-F16.gguf` and `strata-vision` if you only want text.
- `--with-tests` — also compile all CUDA kernel parity test binaries.

When it finishes, start the server with the generated script:

```bash
/mnt/models/qwen4-35b-q4kxl/start_qwen4.sh
```

And test it:

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4",
    "max_tokens": 256,
    "reasoning_effort": "off",
    "messages": [{"role": "user", "content": "Write a Python binary search function."}]
  }'
```

> **Strongly recommended on Tesla P100:** Lock SM and HBM2 clocks once per boot (or via a systemd service) so the card never downclocks during CPU expert offload:
> ```bash
> sudo nvidia-smi -i 0 -pm 1
> sudo nvidia-smi -i 0 -ac 715,1328
> ```

---

## Manual Step-by-Step Guide (or Applying P100 Kernels to a Newer Strata Version)

If you prefer to run every step yourself — or if a newer `Niko1221/Strata` release already merged PRs `#7774`/`#7782`/`#7783`/`#7786` and you only want the P100 `sm_60` kernels:

### Step 1: Clone & Patch Strata

- **Option A — Starting from `Niko1221/Strata` `v0.2.25` (commit `781d7d5`):**
  ```bash
  git clone --depth 1 --branch v0.2.25 https://github.com/Niko1221/Strata.git Strata-qwen4
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/strata-0.2.25-qwen4-p100-full.patch"
  ```
- **Option B — Starting from a newer `Niko1221/Strata` that already includes Qwen4-35B-A3B (`q4_lite`):**
  Apply ONLY the 14-file P100 kernel patch:
  ```bash
  cd Strata-qwen4
  git apply "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/patches/02-p100-sm60-q4lite-kernels.patch"
  ```

### Step 2: Create Python Venv & Build (`sm_60`, CUDA 12.x)

```bash
cd Strata-qwen4
python3 -m venv .venv
.venv/bin/pip install -r terminal/requirements.txt cmake ninja pyyaml huggingface_hub

export PATH="/path/to/cuda-12.9/bin:$PATH"
.venv/bin/cmake -S engine -B build-q4lite-sm60 -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="/path/to/cuda-12.9/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite
.venv/bin/ninja -C build-q4lite-sm60 strata -j "$(nproc)"

# Own-tower CPU vision encoder (needed for Qwen4's qwen4 pre-tokenizer):
.venv/bin/cmake -S terminal/tools/vision -B build-vision -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_PORTABLE=OFF
.venv/bin/ninja -C build-vision strata-vision -j "$(nproc)"
```

### Step 3: Download & Convert Model Weights

```bash
DATA_DIR="/mnt/models/qwen4-35b-q4kxl"
mkdir -p "$DATA_DIR/models" "$DATA_DIR/packs" "$DATA_DIR/mtp"

# Download UD-Q4_K_XL (2 shards) + MTP sidecar + vision mmproj
.venv/bin/hf download unsloth/Qwen4-35B-A3B-GGUF \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  mmproj-F16.gguf \
  --local-dir "$DATA_DIR/models"

# 1) Split 40-layer trunk view (byte-exact slices, no re-quantization)
.venv/bin/python terminal/tools/qwen4_split_gguf.py \
  --gguf "$DATA_DIR/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" \
  --out  "$DATA_DIR/models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf"

# 2) Pack native weights & tokenizer
.venv/bin/python terminal/tools/iq_pack.py \
  --gguf "$DATA_DIR/models/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf" \
  --out  "$DATA_DIR/packs/ud-q4kxl" --compat-bf16

# 3) Pack compact IQ4_NL MTP drafter (~563 MiB VRAM instead of 1.96 GiB Q8_0)
.venv/bin/python terminal/tools/qwen4_mtp_rt.py \
  --gguf "$DATA_DIR/models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
  --out  "$DATA_DIR/mtp/rt-iq4nl" --experts iq4_nl

# 4) Copy the included pre-trained 40x256 expert routing profile
cp "/path/to/P100-Strata-Special-Kernels/qwen4 35b a3b patches/profiles/expert-profile-qwen4-40x256.bin" \
   "$DATA_DIR/packs/expert-profile-qwen4-40x256.bin"
```

### Step 4: Configure & Serve

Copy `run/qwen4-35b-q4kxl.json` and replace `/path/to/Strata-qwen4`, `/path/to/qwen4-35b-q4kxl`, and `/path/to/cuda-12.9` with your paths.

- **Standalone:**
  ```bash
  CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=/path/to/Strata-qwen4/terminal \
    /path/to/Strata-qwen4/.venv/bin/python /path/to/Strata-qwen4/terminal/serve/server.py \
    --engine strata --config /path/to/qwen4-35b-q4kxl.json --port 8081
  ```
- **Under `llama-swap`:**
  1. Copy `bin/strata-launch-qwen4` and `bin/strata-drop-cache` into `~/.local/bin/` and `chmod +x` them.
  2. Add the `qwen4` block from `llama-swap/qwen4-entry.yaml` into your `~/.config/llama-swap/config.yaml` (updating paths and `STRATA_ALLOWED_HOSTS` if serving on LAN).
  3. Restart `llama-swap`.
- **In OpenCode (`~/.config/opencode/opencode.json`):**
  Merge `opencode/qwen4-opencode-snippet.json` under `provider.strata.models`. It configures **256K context (`262144`)**, text + image input, and Qwen4's native thinking variants (`off`, `low`, `high`, `xhigh`).

---

## What's Inside This Folder

| Path | Description |
| --- | --- |
| `setup_qwen4_p100.sh` | One-command plug-and-play installer (clone, patch, build, download, pack, generate config & start script) |
| `patches/strata-0.2.25-qwen4-p100-full.patch` | Single combined `-p1` patch against pristine `Niko1221/Strata` `v0.2.25` (`781d7d5`) |
| `patches/01-qwen4-upstream-prs-7774-7782-7783-7786.patch` | Upstream Niko Strata Qwen4 PRs (`#7774`, `#7782`, `#7783`, `#7786`) cleanly bundled |
| `patches/02-p100-sm60-q4lite-kernels.patch` | Standalone 14-file Tesla P100 `sm_60` kernel & `q4_lite` optimization patch |
| `src/kq_dense_sm60.cuh`, `src/kq_expert_sm60.cuh` | Standalone readable copies of the new Pascal XMAD dense (`Q8_0`/`Q6_K`/`Q5_K`/`Q4_K`/`Q4_0`/`IQ4_XS`/`IQ4_NL`) and MoE expert (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL`) kernels |
| `profiles/expert-profile-qwen4-40x256.bin` | Pre-trained 40×256 Qwen4 expert routing profile (82 KB) for high first-answer VRAM cache hit rates (~94–95%) |
| `run/qwen4-35b-q4kxl.json` | Tuned 256K-context config template with all 28 P100 switches |
| `bin/strata-launch-qwen4`, `bin/strata-drop-cache` | Portable `llama-swap` launcher (waits for VRAM/RAM release) and rootless page-cache dropper |
| `llama-swap/qwen4-entry.yaml` | Drop-in `llama-swap` model entry (`qwen4`, aliases `q4`, `qwen4-35b`, `qwen4-35b-a3b`) |
| `opencode/qwen4-opencode-snippet.json` | Drop-in OpenCode model entry (256K context, text+image, `off`/`low`/`high`/`xhigh`) |
| `tools/bench_qwen4.py`, `tools/collect_profile.py` | 6-case 256K floor/median/avg benchmark harness & custom expert-profile collector |
| `BASE-COMMIT.txt`, `CHANGED-FILES.txt`, `build-flags.txt` | Exact upstream base commit, file inventory, and CMake/Ninja build flags |
| `REPORT.md` | Full kernel design, ablation progression, KL/PPL parity tables, and live verification logs |

---

## Optional: Verify Kernel Parity & Benchmark on Your Machine

If you built with `--with-tests` (or `-DSTRATA_BUILD_TESTS=ON`):

```bash
cd /path/to/Strata-qwen4
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/path/to/cuda-12.9/lib64:$LD_LIBRARY_PATH"

# 1) All Qwen4 UD-Q4_K_XL + IQ4_NL MTP expert pairs (2048x512): 0 bit diffs vs reference
for pair in q4_K/q5_K q4_K/q6_K q5_K/q5_K q5_K/q6_K iq4_nl/iq4_nl; do
  Q4KQ_PARITY_EMBD=2048 Q4KQ_PARITY_FF=512 STRATA_KQ_EXPERT_SM60=1 \
    ./build-q4lite-sm60/native_expert_parity --synthetic --bench "$pair"
done

# 2) Dense XMAD MMVQ (including Q8_0, Q6_K, Q4_0): 0 failures
STRATA_KQ_DENSE_SM60=1 ./build-q4lite-sm60/native_dense_parity
STRATA_KQ_DENSE_SM60=1 ./build-q4lite-sm60/native_dense_types_parity

# 3) G=8 qsa_pattn fix: 468/468 cases, 0 bit diffs across 19.6M outputs
STRATA_PATTN_SM60=1 ./build-q4lite-sm60/qsa_pattn_parity

# 4) 6-case 256K floor/median/avg benchmark
python3 tools/bench_qwen4.py /path/to/qwen4-35b-q4kxl.json p100-tuned
```
