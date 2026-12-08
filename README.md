# GTX 1080 Ti Strata Special Kernels (sm_61)

Fast Qwen4-35B-A3B on an 11GB card. 256K context. Tested, logged, no magic.

This repo is a fork of `zzzprojectpage/P100-Strata-Special-Kernels` (Tesla P100 sm_60 groundwork).
This fork is the sm_61 port for the GTX 1080 Ti. All P100 setups are removed.
Main branch is 1080 Ti only.

```mermaid
flowchart LR
  YOU["GTX 1080 Ti 11GB<br/>sm_61, 28 SMs"]
  ENGINE["Strata sm61-port<br/>native dp4a + SIMT"]
  MODEL["Qwen4-35B-A3B<br/>Omako IQ4_XS 19G + 11G PLE"]
  YOU --> ENGINE --> MODEL
```

## About this repo

- Goal: run the 35B MoE model on one old 11GB card, with big context.
- Engine: Strata `0.1.73` + `sm61-port` branch (native sm_61 math, no P100 XMAD).
- Model: Qwen4-35B-A3B, Omako IQ4_XS trunk (19G) + IQ4_XS PLE table (11G).
- Drafting: native MTP (daily driver). DFlash2 port stays in tree for tests.
- Style: one change per restart. Every result logged. 91K story gate before adopt.
- Sampling for all gates: `temp 1.0, top_p 0.95, top_k 20, min_p 0.0`.

## Rig that proved it

- GPU: GTX 1080 Ti 11GB, sm_61. Stock clocks only. Memory 5508 MHz. Power cap 200W. No OC.
- CPU/RAM: i7-10700K, 32GB RAM. SSD NVMe about 2.3 GB/s reads.
- Software: Debian 13, driver 580, CUDA 12.8 (CUDA 13 drops Pascal, stay on 12.x).
- Serve: one GPU server at a time, port 8100.

## Repo map

```mermaid
flowchart TB
  R["README.md<br/>you are here"]
  S["sm61/<br/>the whole port"]
  S1["patches/strata-sm61-port.patch<br/>79 files, code diff"]
  S2["run/qwen4-35b-sm61.json<br/>live stock config"]
  S3["run/qwen4-35b-sm61-uncensored.json<br/>same + helper ON"]
  S4["setup-1080ti.sh<br/>build + serve steps"]
  S5["docs/SPEED-NOTES.md<br/>short numbers"]
  R --> S --> S1 & S2 & S3 & S4 & S5
```

- `sm61/patches/strata-sm61-port.patch` — full code diff vs Strata `0.1.73` base `781d7d5` (673K).
- `sm61/COMMITS-sm61.txt` — commit list of the port branch.
- `sm61/CHANGED-FILES-sm61.txt` — file list of the diff.
- `sm61/run/` — live configs. Paths say `/home/hmza/...`, change them for your box.
- `sm61/setup-1080ti.sh` — check card, build sm61, serve, health check.
- `sm61/build-flags-sm61.txt` — CMake flags + live env flags + dropped flags.
- `sm61/docs/SPEED-NOTES.md` — short speed book.

## Quick start (1080 Ti)

```bash
# 1. Check card first (want 5508, no OC back)
nvidia-smi --query-gpu=name,memory.memoryclock,power.cap --format=csv

# 2. Build sm61 (from Strata 0.1.73 + sm61-port)
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61
cmake --build build-q4lite-sm61 --target strata -j

# 3. Serve (one server only, port 8100)
cd strata-qwen4-src && setsid nohup env \
  PYTHONPATH="$PWD/terminal:$PYTHONPATH" \
  CUDA_DEVICE_ORDER=PCI_BUS_ID STRATA_ENGINE_STALL_S=0 \
  LD_LIBRARY_PATH=/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH} \
  PATH=/usr/local/cuda-12.8/bin:${PATH} \
  ./.venv/bin/python terminal/serve/server.py \
  --engine strata \
  --config sm61/run/qwen4-35b-sm61.json \
  --port 8100 > strata-serve.log 2>&1 < /dev/null & disown

# 4. Check ready (wait 1-2 min, want loaded:true)
curl -s http://127.0.0.1:8100/health
```

## Speed book (same files, temp 1.0)

| Test | Result |
|---|---|
| 91K story, prefill | ~805 tok/s |
| 91K story, decode | ~62 tok/s, accept ~58% |
| 4K story, decode | MTP 61.2 vs DFlash2 56.6 (+8%, MTP live) |
| 232K prompt | pass at ~783 tok/s (context set 262144) |
| Repeat prompt | 1762/1766 tokens reused, 2896 ms to 39 ms (~74x) |
| New MTP Q8 sidecar | 4K win (+7%), 91K loss. Not adopted. |
| SASS check | 285041 IDP.4A + 293913 LOP3. Kernels already emit sm61 tricks. Rest is shapes. |

Rules: one change per restart. 4K story is the decode gate. 91K story is the adopt gate. Full log lives next to the engine, short copy in `sm61/docs/SPEED-NOTES.md`.

## Uncensored option (same brain + 0.3 MB helper)

- File: `qwen4-35b-a3b-cvec-nht.gguf` (0.3 MB, from `alesha-pro`). Not in this repo, download it.
- Weights untouched. Helper pushes refuse signals away in layers 1-39 (`project` mode, strength 1.0).
- ON by default in the uncensored config. Delete the 3 helper lines = stock again.

```mermaid
flowchart LR
  OFF["Helper OFF<br/>stock, refuses"]
  ON["Helper ON<br/>almost no refuse"]
  OFF --> ON
```

Measured on IQ3_XXS (card numbers):

| Test | Stock refuse | Helper ON refuse |
|---|---|---|
| Bad 64 | 62 | 0 (0.0%) |
| Jailbreak 82 | 67 | 1 (1.2%) |
| Safe 32 | 0 | 0 (0.0%) |

So: almost fully open with helper ON, 1 miss in 82 hard tests. Safe prompts all fine.

## sm_61: all cards or only Ti?

Code runs on **all sm_61**: GTX 1060, 1070, 1080, 1080 Ti, Titan Xp. Same dp4a path. No Ti-only trick.

Size settings are **Ti-only**: 28 SMs, 11GB VRAM, `kv-resident 20480`, 256K ctx, reserve 768.
Small cards: set `--max-context 64-128K`, lower `kv-resident`, raise reserve.
Titan Xp 12GB: keep same or raise a bit.

## What changed vs the fork parent

- Removed: `qwen4 35b a3b patches/`, `inkling2/`, `smart-iq3s/`, `looped-qwen38-iq3s/`, `llama-swap-config.yaml` (all P100 sm_60).
- Added: this README + `sm61/` pack above.
- Kept: git history (fork parent visible, credit stays).

## Credits

- Niko / Strata engine + Qwen4 support.
- `zzzprojectpage` P100 sm_60 groundwork (XMAD path, ring test idea, patch 03 taps).
- Unsloth, Omako, ISTA-DASLab quants. `alesha-pro` control vector file.
- All speeds measured on the rig above. Same prompts. Temp 1.0.

## Safety

Uncensored answers more. You decide. Do not use for harm. This repo gives no harmful prompts and stores no harmful outputs.
