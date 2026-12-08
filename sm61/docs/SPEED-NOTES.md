# Speed notes (GTX 1080 Ti 11GB, same files, temp 1.0)

Source: speed-ledger.md. One change per restart. 91K gate before adopt.

- 91K story: 7 of 7 pass after mem reset to stock (5508). Zero deaths.
- 232K prompt: pass at ~783 tok/s. Context set 262144.
- Live model: Omako IQ4_XS trunk 19G + PLE 11G. Old UD pack deleted.
- 4K decode gate: native MTP 61.2 tok/s beats DFlash2 port 56.6 tok/s (+8%).
- Prompt cache reuse: 1762/1766 tokens reused, 2896 ms to 39 ms (~74x).
- New official MTP Q8 sidecar: 4K win (+7%, accept +20pp), 91K loss
  (prefill 766 vs 805, decode 56.3 vs 62.3, cache hit 74.6% vs 92.4%).
  Not adopted. Old pack stays live.
- SASS check: IDP.4A.S8.S8 285041 + LOP3 293913. Kernels already emit
  sm61 tricks. Rest is shapes and occupancy only.
- Uncensored: stock IQ4_XS + 0.3 MB cvec (project, layers 1-39).
  Tests: bad 0/64, jailbreak 1/82, safe 0/32. OFF = stock again.

Sampling for all gates: temp 1.0, top_p 0.95, top_k 20, min_p 0.0.
