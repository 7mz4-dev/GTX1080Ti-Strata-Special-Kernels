# GTX 1080 Ti Strata Special Kernels (sm_61)

Fast Qwen4-35B-A3B on an 11GB card. 256K context. Tested, logged, no magic.

Forked from `zzzprojectpage/P100-Strata-Special-Kernels` (Tesla P100 sm_60 groundwork). This fork is the sm_61 port: GTX 1080 Ti, native dp4a, SIMT attention. P100 files are removed in branch `sm61-1080ti`. Main stays untouched until you approve.

```mermaid
flowchart LR
  YOU["GTX 1080 Ti 11GB<br/>sm_61, 28 SMs"]
  ENGINE["Strata sm61-port<br/>native dp4a + SIMT"]
  MODEL["Qwen4-35B-A3B<br/>Omako IQ4_XS 19G + 11G PLE"]
  YOU --> ENGINE --> MODEL
```

## Rig that proved it

- GPU: GTX 1080 Ti 11GB (sm_61). Stock clocks only. Memory 5508 MHz. Power cap 200W. No OC.
- CPU/RAM: i7-10700K, 32GB RAM. SSD NVMe 2.3 GB/s.
- Software: Debian 13, driver 580, CUDA 12.8 (CUDA 13 drops Pascal, stay on 12.x).
- Engine: Strata `0.1.73` + `sm61-port` branch. One GPU server at a time, port 8100.

## What works today

- 256K context set. 232K prompt passed at ~783 tok/s.
- 91K story passed 7 of 7 after memory reset to stock. Zero deaths.
- Live model: Omako IQ4_XS trunk (19G) + IQ4_XS PLE (11G). Old UD pack deleted, 34.5GB freed.
- Drafting: native MTP. 4K gate: MTP 61.2 tok/s beats DFlash2 56.6 tok/s (+8%). DFlash2 port kept in tree for tests, not live.
- Prompt cache reuse: 1762/1766 tokens reused, 2896 ms down to 39 ms (~74x).
- Uncensored option: same brain + 0.3 MB control vector (`project`, layers 1-39). Weights untouched. Switch ON/OFF.

## Quick start (1080 Ti)

```bash
# 1. Check card first (want 5508, no OC back)
nvidia-smi --query-gpu=memory.memoryclock,power.cap --format=csv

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
  --config strata-port/qwen4-35b-sm61.json \
  --port 8100 > strata-port/strata-serve.log 2>&1 < /dev/null & disown

# 4. Check ready (wait 1-2 min, want loaded:true)
curl -s http://127.0.0.1:8100/health
```

Uncensored run: same command, config `qwen4-35b-sm61-uncensored.json` (adds `--control-vector-scaled cvec:1.0 --cvec-mode project --control-vector-layer-range 1 39`). Stock brain + helper file. OFF = normal again.

## Speed book (same files, temp 1.0)

| Test | Result |
|---|---|
| 91K story, prefill | ~805 tok/s (old MTP pack wins long) |
| 91K story, decode | ~62 tok/s, accept ~58% |
| 4K story, decode | MTP 61.2 vs DFlash2 56.6 |
| 232K prompt | pass, ~783 tok/s |
| Repeat prompt | 74x faster (cache) |
| New MTP Q8 sidecar | 4K win (+7%), 91K loss (-11%). Not live. |

Full log: `strata-port/plan-workspace/speed-ledger.md`. Every change logged. One change per restart. 91K gate before adopt.

## sm_61: all cards or only Ti?

Code runs on **all sm_61**: GTX 1060, 1070, 1080, 1080 Ti, Titan Xp. Same dp4a path. No Ti-only trick.

Size settings are **Ti-only**: 28 SMs, 11GB VRAM, `kv-resident 20480`, 256K ctx, reserve 768.
Small cards: lower `kv-resident`, set `--max-context 64-128K`, raise reserve.
Titan Xp 12GB: keep same or raise a bit.

## Folders (after clean)

- `sm61/` - sm61-port patches, build flags, 1080 Ti setup script
- `run/` - live `qwen4-35b-sm61.json` + uncensored variant
- `docs/` - speed ledger notes, 91K gate rules
- Old P100 folders (`qwen4 35b a3b patches/`, `inkling2/`, `smart-iq3s/`, `looped-qwen38-iq3s/`) - deleted in this branch only

## Credits

- Niko / Strata engine + Qwen4 support.
- `zzzprojectpage` P100 sm_60 groundwork (XMAD path, ring test idea, patch 03 taps).
- Unsloth, Omako, ISTA-DASLab quants. `alesha-pro` control vector file.
- All speed claims measured on the rig above. Same prompts. Temp 1.0.

## Safety

Uncensored answers more. You decide. Do not use for harm. I will not post for you. Reddit is read-only here.
