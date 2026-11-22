# Notes: the Smart model before IQ3_S (Qwen3.8-Flash-Next Unsloth UD-Q4_K_XL)

Written 2026-10-25, just before this model was removed to make room for the ISTA-DASLab IQ3_S. Everything needed to
put it back exactly as it was is below.

## What it was

| | |
| --- | --- |
| Model | Qwen3.8-Flash-Next, Unsloth UD-Q4_K_XL (4-bit), 4 GGUF shards, 104 GB + 1.4 GB pack |
| Files | `~/Strata-data/models/unsloth-UD-Q4_K_XL/` and `~/Strata-data/packs/unsloth-ud-q4_k_xl/` |
| Picture reader | `~/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf` (kept: IQ3_S uses the same one) |
| Served as | llama-swap `smart` (alias `q4`), 256K context, pictures on the CPU |
| Engine | the P100 build `~/Strata-q36/build-sm60/strata` (stock engine: `~/Strata/engine-cuda12/strata`) |
| Memory | all 77 GB of experts + the 29 GB n-gram table in RAM (~100 GB), 2,523 expert slots on the GPU |

## What made it faster on the P100

Measured with `~/Strata-q36/tools/floor.py` (6 requests through a fresh server; "floor" = the slowest of the six):

| | Floor | first answer | code | prose | thinking | 10K prompt | 18K prompt |
| --- | --- | --- | --- | --- | --- | --- | --- |
| stock engine | 31.6 | 35.9 | 42.6 | - | 37.2 | 32.2 | 36.0 |
| P100 build, all switches | **36.0** | 40.7 | 50.3 | 36.0 | 37.3 | 36.6 | 38.5 |

(answer speed, tokens/s; a same-settings rerun moves ~4%.) The same-day numbers measured right before removal are at the
end of this file.

The switches (all in the config's `env`, see below):

- `STRATA_Q8_SM60=1`, `STRATA_Q8_SM60_BPS=16`, `STRATA_MMVQ_IL=0`: Pascal kernel for the Q8_0 dense matrices.
- `STRATA_DENSE_ORIG_HOST=1` (new in the Strata-q36 tree): the originals of those matrices live in pinned host RAM, so the
  packed copies do not eat the expert cache. Together with the three above: +11%.
- `STRATA_KQ_SM60=1` (new kernels in the Strata-q36 tree, `kq_sm60.cuh`): Pascal expert kernels for **this file's**
  formats, Q4_K gate/up (2560 wide) and Q5_1 down (640).
- From before: `STRATA_HC_Q8=1`, `STRATA_ROUTE_TAIL_SKIP=0` (setup's), `--kv-grow`, `--mtp-draft-vocab` English,
  `--spec-min-p 0.65`, `--vram-reserve-mib 832`, and the llama-swap env `STRATA_ADAPT_OVERLAP=1`,
  `STRATA_ADAPT_OVERLAP_RESIDENT=1`, `STRATA_EXCHANGE_ROTATE=1`, `STRATA_DENSE_F32=1`.
- Quality check (teacher-forced, 5 x 1,000 tokens): top-1 94.3%, KL 0.032 against stock - the same band as stock against
  itself with a slightly different expert cache (rounding only).

## How to put it back

1. Make room: about 106 GB free on the SSD. Stop the server: `systemctl --user stop strata.service`.
2. Download and set it up again with Strata's setup (pinned, SHA-256 checked; it writes the stock config below):

   ```bash
   cd ~/Strata && PATH=$HOME/cuda-12.9/bin:$PATH STRATA_NVCC=$HOME/cuda-12.9/bin/nvcc ./setup.sh --setup --family unsloth --model UD-Q4_K_XL --context 262144 --vision cpu --vision-tokens 768 --vram-reserve-mib 768 --data-dir /home/test/Strata-data --yes --no-start
   ```
3. Put the P100 config back: save the "P100 config" below as `~/Strata-q36/smart-p100.json`.
4. In `~/.config/llama-swap/config.yaml`, set the `smart` entry back to the "llama-swap entry" below.
5. Start the server: `systemctl --user start strata.service`.

### llama-swap entry

```yaml
  smart:
    name: "Smart: Qwen3.8-Flash-Next UD-Q4_K_XL"
    description: "Best quality (Unsloth 4-bit, 256K context). Uses ~100 GB of RAM."
    # stock engine (revert): cmd: /home/test/.local/bin/strata-launch strata-unsloth-ud-q4_k_xl.json ${PORT}
    cmd: /home/test/.local/bin/strata-launch /home/test/Strata-q36/smart-p100.json ${PORT}
    env:
      - "STRATA_ALLOWED_HOSTS=test.local,test"
      - "STRATA_ADAPT_OVERLAP=1"
      - "STRATA_ADAPT_OVERLAP_RESIDENT=1"
      - "STRATA_EXCHANGE_ROTATE=1"
      - "STRATA_DENSE_F32=1"
    aliases:
      - "q4"
    ttl: 0
```

### P100 config (`~/Strata-q36/smart-p100.json`)

```json
{
 "exe": "/home/test/Strata-q36/build-sm60/strata",
 "args": ["--pack", "/home/test/Strata-data/packs/unsloth-ud-q4_k_xl",
  "--native", "/home/test/Strata-data/models/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
  "--expert-profile", "/home/test/Strata/data/expert-profile.bin", "--expert-cache", "auto", "--prefill", "auto",
  "--spec", "4", "--spec-min-p", "0.65", "--mtp", "/home/test/Strata-data/mtp/rt", "--max-context", "262144",
  "--kv", "int8", "--ple-io", "ram", "--vision", "--vram-reserve-mib", "832", "--kv-grow",
  "--mtp-draft-vocab", "/home/test/Strata/data/draft_vocab_en.bin"],
 "cwd": "/home/test/Strata",
 "tokenizer": "/home/test/Strata-data/packs/unsloth-ud-q4_k_xl/tokenizer",
 "model_name": "qwen3.8-flash-next-unsloth-ud-q4_k_xl",
 "log": "/home/test/Strata-q36/smart-p100.log",
 "lib_dirs": ["/home/test/cuda-12.9/bin", "/home/test/cuda-12.9/lib64"],
 "port": 8080, "cuda": 12,
 "env": {"STRATA_HC_Q8": "1", "STRATA_ROUTE_TAIL_SKIP": "0", "STRATA_Q8_SM60": "1", "STRATA_Q8_SM60_BPS": "16",
         "STRATA_MMVQ_IL": "0", "STRATA_DENSE_ORIG_HOST": "1", "STRATA_KQ_SM60": "1"},
 "gpu": 0, "gpus_asked": true,
 "vision": {"exe": "/home/test/Strata/engine-cuda12/strata-vision",
            "mmproj": "/home/test/Strata-data/models/mmproj-Qwen3.8-Flash-Next-BF16.gguf",
            "model": "/home/test/Strata-data/models/unsloth-UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf",
            "gpu": false, "max_tokens": 768, "threads": 14},
 "user_args": ["--vram-reserve-mib", "832", "--kv-grow", "--mtp-draft-vocab", "/home/test/Strata/data/draft_vocab_en.bin",
               "--spec-min-p", "0.65"],
 "fit_max_tokens": true, "reasoning_close_retry": true, "tool_call_recovery": true
}
```

The stock config (`~/Strata/strata-unsloth-ud-q4_k_xl.json`) is what setup in step 2 writes, plus the extra settings
`fit_max_tokens`, `reasoning_close_retry` and `tool_call_recovery` set to `true` and `--vram-reserve-mib 768`; the P100
config above is all that the `smart` entry needs.

## What replaced it: ISTA-DASLab IQ3_S (2026-10-25)

- Model: Qwen3.8-Flash-Next-GSQ-RCO **IQ3_S** (3.5-bit), `~/Strata-data/models/IQ3_S/` (54.8 + 28.8 GB), pack
  `~/Strata-data/packs/iq3_s`, same picture reader. Setup's stock config: `~/Strata/strata-iq3_s.json`.
- Served as `smart` (aliases `q3`, `iq3`) from `~/Strata-q36/smart-iq3s-p100.json`: the P100 engine build, `--kv-grow`,
  English draft vocabulary, `--spec-min-p 0.65`, `--vram-reserve-mib 832`, **`--prefill auto:32768`** and
  `STRATA_EMB_REUSE_ACCOUNT=1`, 256K context. The old Q4's custom kernels do not apply (IQ3_S uses other formats).
- Measured with `~/Strata-q36/tools/floor.py` (logs in `~/Strata-q36/floor-results/`), tokens/s:

| Variant | answers: code / code / prose / thinking / 10K / 18K | avg | prompt 10K | prompt 18K |
| --- | --- | --- | --- | --- |
| base (carried-over settings) | 47.8 / 51.5 / 38.0 / 43.7 / 41.1 / 44.4 | 44.4 | 322 | 334 |
| + stage tables | 49.5 / 54.0 / 36.1 / 40.9 / 40.2 / 43.8 | 44.1 | 322 | 334 |
| 20 CPU threads | 49.7 / 51.8 / 35.5 / 44.8 / 38.4 / 42.4 | 43.8 | 323 | 335 |
| **+ prefill auto:32768 (kept)** | 45.7 / 54.8 / 36.1 / 41.8 / 40.6 / 46.8 | 44.3 | **352** | **370** |
| + fused prompt kernels | 49.2 / 55.0 / 36.6 / 39.9 / 38.8 / 44.6 | 44.0 | 322 | 334 |
| + 8-bit hyper-connections | 48.9 / 50.9 / 36.1 / 44.0 / 39.4 / 46.0 | 44.2 | 321 | 334 |
| kept settings, 64K context | 49.5 / 53.5 / 35.7 / 44.6 / 41.1 / 43.0 | 44.6 | 351 | 368 |
| kept settings, 128K context | 49.5 / 53.8 / 37.0 / 39.7 / 41.1 / 45.4 | 44.4 | 350 | 368 |

  The old Q4 by the user's numbers: 37-50 tok/s answers, ~350 tok/s prompts. Context size makes no difference until a
  conversation actually grows long (the context memory takes GPU room only as it fills).
- Custom P100 kernels for this file's formats (new in the Strata-q36 tree, all switches in the config's `env`):

| Step | answers: code / code / prose / thinking / 10K / 18K | avg | prompt 10K | prompt 18K |
| --- | --- | --- | --- | --- |
| tuned settings (above) | 45.7 / 54.8 / 36.1 / 41.8 / 40.6 / 46.8 | 44.3 | 352 | 370 |
| + `STRATA_KQ_DENSE_SM60=1`, Q6_K only | 53.4 / 58.4 / 39.4 / 42.2 / 44.4 / 48.7 | 47.8 | 352 | 369 |
| + Q5_K, Q4_K, IQ4_XS too (`kq_dense_sm60.cuh`) | 55.3 / 60.5 / 40.4 / 44.8 / 45.1 / 48.6 | 49.1 | 351 | 369 |
| **+ `STRATA_IQ_GU_SM60=1` + `STRATA_IQ_DOWN_SM60=1` (live)** | 57.0 / 65.6 / 42.7 / 46.4 / 47.3 / 51.3 | **51.7** | 350 | 366 |

  - `STRATA_KQ_DENSE_SM60=1`: the dense matrices (Q6_K, Q5_K, Q4_K, IQ4_XS) and the head on a Pascal kernel; same
    results as the stock kernel up to float rounding (~1e-7).
  - `STRATA_IQ_GU_SM60=1` (`iq_gu_sm60.cuh`): the experts' IQ2_S / IQ3_XXS / IQ3_S gate/up decode each weight once for
    all tokens of a window (1.4-1.9x faster per call). IQ3_S gives the same bits as before; IQ2_S / IQ3_XXS use ggml's
    exact scales instead of the old kernel's rounded ones (outputs differ by 0.03-0.1%).
  - `STRATA_IQ_DOWN_SM60=1`: the IQ4_NL down projection on the engine's other (faster on the P100) kernel, same bits.
  - To turn any of them off: remove it from `env` in `~/Strata-q36/smart-iq3s-p100.json`, then
    `systemctl --user restart strata.service`.
- To go back to the Q4: follow "How to put it back" above (the IQ3_S files can then go to the Trash).
