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

## Community result: RAM settings on a 64GB GTX 1080 Ti machine (Dec 11, 2026)

Hardware: GTX 1080 Ti 11GB (stock clocks, driver 580.196.07, PCIe 3.0 x16),
Intel Core i9-7900X (10 cores / 20 threads), 64GB DDR4 (4x16GB, quad channel,
2133 MT/s), Ubuntu 24.04, CUDA 12.8.93. Same Omko IQ4_XS files and reference
config (text-only, vision block removed). One change per restart, same
`strata_bench.py` suite before and after: chat = 3 prompts x 3 runs x 100
tokens, agent = 15 turns, 4K and 16K = 3 fresh prompts each. Medians, range in
brackets.

- PLE table locked in RAM (`LimitMEMLOCK=infinity` in a systemd unit, see
  `sm61/run/strata-sm61.service`; before it the default 7.8 GiB memlock limit
  left the 10.7 GiB table unlocked). Adopted.

  | Test | Not locked | Locked |
  |---|---|---|
  | Agent decode | 83.0 tok/s (70.0-102.4) | 87.1 tok/s (76.0-99.6) |
  | Chat decode | 69.4 tok/s (63.0-76.9) | 75.3 tok/s (62.6-90.5) |
  | 4K ingest | 803.9 tok/s | 802.3 tok/s |
  | 16K ingest | 906.2 tok/s | 910.0 tok/s |

  The chat ranges overlap; the agent gain matches the engine's own note
  ("up to 6% faster in decode").
- Expert arena on 2 MB hugetlb pages (`vm.nr_hugepages=8400`, log:
  `expert arena: cudaHostRegister PORTABLE ok; hugetlb 2 MB pages`): chat
  71.8 -> 71.5, agent 88.2 -> 85.5, 4K ingest 806 -> 810, 16K ingest
  899 -> 902 tok/s. Tie, and it reserves 16.4 GiB permanently. Rejected.

## Community result: conversation cache size on a 64GB machine (Dec 11, 2026)

Hardware: GTX 1080 Ti 11GB (stock clocks, driver 580.196.07, PCIe 3.0 x16),
Intel Core i9-7900X (10 cores / 20 threads), 64GB DDR4 (4x16GB, quad channel,
2133 MT/s), Ubuntu 24.04, CUDA 12.8.93. Same Omko IQ4_XS files and reference
config; only the two cache flags changed between restarts.

Test: 4 conversations, each opened with a different 4.3K-8.1K-token document,
then 3 rounds of a short follow-up to each in turn (12 follow-ups, round robin).

| Setting | Median prompt time per follow-up | Tokens re-read per follow-up | Evictions |
|---|---|---|---|
| `--conversation-cache-mib 512 --conversation-cache-slots 2` (stock) | 6769 ms | ~5124 | 20 |
| `--conversation-cache-mib 8192 --conversation-cache-slots 16` | 363 ms | ~22 | 0 |

A parked conversation takes ~30 KB per token (8,207 tokens -> 238 MB
snapshot), so 512 MiB holds two of these chats and the round robin evicts each
one before it comes back. With 8 GiB nothing was evicted; restoring a 5K-token
conversation took 35-40 ms. Decode and ingest in the standard suite were
unchanged (agent 87.1 -> 88.2 tok/s, 4K ingest 802 -> 806, 16K ingest
910 -> 899). Adopted on this machine; the stock 512 MiB stays right for
8-16GB RAM.

## Multi-agent setup test on 11GB / 32GB (Dec 12, 2026)

Same-day paired tests on the reference 1080 Ti box (RAM tight that day:
page cache small, load from other apps; absolute rates run below the
usual 736+ prefill / ~91 decode, so only same-day pairs are compared).

Parallel batch slots REJECTED on 11GB: `"parallel": 4` + `--batch-mtp`.
Expert cache fell 3539 -> 1587 slots. Solo 512-token test wall 106.5s
(prefill 232 tok/s) vs 16.3s stock. Four concurrent clients: aggregate
9.1 tok/s. Batch windows averaged 530 ms (CPU experts 414.86 ms/window,
35.3% routed entries on CPU; VRAM hits 64.7%). Slot drafters worked
(84.1% proposals accepted) but cannot fix the shrunken expert cache.
Matches docs/BATCHING.md guidance: setup recommends parallel only where
most experts fit in VRAM.

Conversation cache ADOPTED for agent use: uncensored config with
`--conversation-cache-mib 2048 --conversation-cache-slots 8` (no
parallel). Solo unchanged (prefill 399.7 vs 398.0 tok/s, decode 45.9 vs
46.5 tok/s, same-day pairs). Four-chat round robin: stock 512/2
re-read the whole prompt on every follow-up (0 reused, ~6.5 s read);
2048/8 follow-ups reused 98.9% (2754 of 2784 tokens, 30 read in
~0.47 s), follow-up wall 7.5 s -> 1.6 s. Shipped as
`sm61/run/qwen4-35b-sm61-multiagent.json`.
