#!/usr/bin/env python3
"""Compare loop_bench.py runs (speeds, draft acceptance, hit rates, greedy parity)."""
import json
import os
import statistics
import sys
from pathlib import Path

RUNS = Path(os.environ.get("STRATA_BENCH_OUT", "./runs"))

def load(label):
    return json.loads((RUNS / f"{label}.results.json").read_text())

labels = sys.argv[1:] or sorted(p.name.replace(".results.json", "") for p in RUNS.glob("*.results.json"))
ref = load(labels[0]) if labels else None

print(f"{'Label':24s} | {'Floor':>6s} | {'Med':>6s} | {'Avg':>6s} | {'PF10K':>6s} | {'PF18K':>6s} | {'Slots':>5s} | {'Draft%':>6s} | {'Hit%':>6s}")
print("-" * 102)
for lb in labels:
    d = load(lb)
    fl = [c for c in d["cases"] if not c["greedy"]]
    dec = [c["pred_tps"] for c in fl if c.get("pred_tps")]
    pf10 = next((c["prompt_tps"] for c in fl if "10K" in c["case"]), 0.0) or 0.0
    pf18 = next((c["prompt_tps"] for c in fl if "18K" in c["case"]), 0.0) or 0.0
    dok = sum((c.get("draft_ok") or 0) for c in fl)
    dn = sum((c.get("draft_n") or 0) for c in fl)
    dacc = (100.0 * dok / dn) if dn else 0.0
    hits = d.get("engine", {}).get("hit_rates", [])
    havg = statistics.mean(hits) if hits else 0.0
    slots = d.get("engine", {}).get("cache_slots", "-")
    print(f"{lb:24s} | {min(dec) if dec else 0:6.1f} | {statistics.median(dec) if dec else 0:6.1f} | {statistics.mean(dec) if dec else 0:6.1f} | {pf10:6.1f} | {pf18:6.1f} | {str(slots):>5s} | {dacc:5.1f}% | {havg:5.1f}%")

if len(labels) >= 2:
    print("\nGreedy output parity vs", labels[0])
    ref_g = {c["case"]: (c.get("reasoning", ""), c.get("content", "")) for c in ref["cases"] if c["greedy"]}
    for lb in labels[1:]:
        d = load(lb)
        for c in d["cases"]:
            if not c["greedy"]:
                continue
            r_rea, r_con = ref_g.get(c["case"], ("", ""))
            g_rea, g_con = c.get("reasoning", ""), c.get("content", "")
            p_c = 0
            for a, b in zip(r_con, g_con):
                if a != b:
                    break
                p_c += 1
            print(f"  {lb:22s} {c['case']:14s}: content_exact={r_con == g_con} (prefix {p_c}/{len(r_con)}) reasoning_exact={r_rea == g_rea} | dec={c['pred_tps']:.1f}")
