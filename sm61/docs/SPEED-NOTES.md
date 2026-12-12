# Speed notes (GTX 1080 Ti 11GB, same files, temp 1.0)

Source: speed-ledger.md. One change per restart. 91K gate before adopt.
(91K gate = 91,011-token prompt test; 4K gate = ~6K-token story decode test.)

- 91K story: 7 of 7 pass after mem reset to stock (5508). Zero deaths.
- 232K prompt: pass at ~783 tok/s. Context set 262144.
- Live model: Omako IQ4_XS trunk 19G + PLE 11G. Old UD pack deleted.
- 4K decode gate: native MTP 61.2 tok/s beats DFlash2 port 56.6 tok/s (+8%).
- Prompt cache reuse: 1762/1766 tokens reused, 2896 ms to 39 ms (~74x).
- Official Q8_0 MTP sidecar (new pack built from the April weights; the
  November sidecar update changed only the chat template): 4K win (+7%,
  accept +20pp vs a collapsed baseline run), 91K loss
  (prefill 766 vs 805, decode 56.3 vs 62.3, cache hit 74.6% vs 92.4%).
  Not adopted. Old pack stays live.
- SASS check: IDP.4A.S8.S8 285041 + LOP3 293913. Kernels already emit
  sm61 tricks. Rest is shapes and occupancy only.
- Uncensored: stock IQ4_XS + 0.3 MB cvec (project, layers 1-39).
  Tests (from the steering card's published suites): bad 0/64, jailbreak 1/82,
  safe 0/32 (steered). OFF = stock again.

Sampling for all gates: temp 1.0, top_p 0.95, top_k 20, min_p 0.0
(Strata model-card gate defaults; min_p unset).

## Update: December 9, 2026 (paired same-day tests, one change per restart)

- Diagnostic per-step sync removed from live configs: prompt ingest +1.2%
  (745 -> 754 tokens/s on 91K-token prompts). Adopted.
- Sorted expert streaming on: each chunk's experts are streamed and computed
  busiest-first, using the previous chunk's routing counts. Prompt ingest
  +1-2.5%, table validation clean on a full 91K-token prompt. Adopted.
- IQ4_XS expert kernels added (fused gate/up + SwiGLU, fused down; previously
  the sm60 expert flag did nothing for IQ4_XS and experts ran the generic
  path): decode +9% on a paired 2000-token test at 91K context
  (74.9 -> 81.6 tokens/s). Adopted.
- VRAM reserve 768 -> 384 MiB: expert cache hit rate +2 points
  (89.7% -> 91.8%). Speed effect inside noise. Kept.
- Tested and rejected: larger prefill chunk (planner overrides, tie),
  chunked GDN recurrence (-0.6%), mmap PLE reads (-32% prefill),
  dense DP4A rewrite (parity-exact but -5% decode; the kernel is
  instruction-bound, not math-bound), Q4-MTP pack (official Q8 sidecar
  requantized to IQ4_NL experts; no win on short prompts, draft VRAM
  2140 vs 563 MiB).
- Later Dec 9 tests (from a public RDNA2 tuning post): STRATA_TSUM=1 decode
  -4% (rejected); fixed 8192 prefill chunk -6% (rejected); STRATA_LFUSE
  removed — speed tie on CUDA, kept off (the post reports nondeterminism on HIP); STRATA_CVEC_FUSE=1 crashes
  sm61 prefill (gr_write invalid argument) — never enable on sm61;
  code-corpus draft vocab dead tie on code workloads (rejected).
- Smaller draft vocabulary (32768 ids, top-frequency subset of the English
  vocab): draft head read per step 44.5 -> 36.0 MiB; paired 2000-token decode
  at 91K context 81.6 -> 91.0 tokens/s (+11.5%) with acceptance unchanged
  (~76%). Adopted. Caveat: subset is biased to English+code frequency;
  the full English vocab is safer for multilingual chat.
- Prefill phase breakdown at 91K tokens: expert GEMMs 26%, GDN 20.5%
  (recurrence only 3.4%), attention projections+selection 19%.
  Host staging waits under 0.5% — copy ring depth is not the limit.
- Dec 10 community report (issue #5, not measured here): Tesla P40 24GB,
  Ryzen 7 1700, 8GB system RAM, CUDA 12.9. Same Omko IQ4_XS and reference
  config. 91K ingest 759-761 tokens/s, 91K decode 65-68 tokens/s, 250K
  prompt completed (775-780 prefill, 57-62 decode), all 10240 experts
  resident at ~20.6 GiB VRAM, no OOM on 8GB RAM. Spec 2 won at 131K,
  spec 8 won at 232K/250K; larger GPU KV window gave no consistent gain.
- Dec 12 community follow-ups (not measured here): issue #5 follow-up on
  the P40 with STRATA_KV_MAIN_OFF=1 + STRATA_EMBED_VRAM=1: pinned RAM
  3955 -> 984 MiB, NVMe reads per 250K request 92.2 -> 6.8 GB (-93%),
  91K cold prefill 835 tokens/s (+12%), decode +4-5% long context,
  correctness incl. 250K multi-needle passed; untested on 11GB cards.
  Issue #10: 1080 Ti in Proxmox LXC, CUDA 12.9, median long decode
  86.7 tokens/s (n=3). Issue #6: 1080 Ti under WSL2, short decode
  36-58 tokens/s; WSL memory cap 15GB -> 7.7-10.1 tok/s, 24GB -> 4-5x
  faster; usage-learned expert profile +~10%.
