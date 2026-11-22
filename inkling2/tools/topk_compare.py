#!/usr/bin/env python3
"""topk_compare.py REF.err CAND.err [CAND2.err ...]

Compares strata-poly runs made with the same --tokens and --follow (teacher-forced) and --top-probs N: every "top
id:p id:p ..." line is one position, with the N most likely next tokens and their probabilities (the full softmax).
For each candidate against the reference it prints:
  positions   lines compared
  top-1       the share of positions where both pick the same most likely token
  KL          mean KL(ref || cand) over the reference's top-N tokens (a lower bound of the true KL: the tail is left
              out); a token missing from the candidate's top-N gets the candidate's smallest listed probability
  p99 KL      the 99th percentile of the per-position KL
  max |dp|    mean over positions of the largest probability change among the reference's top tokens
"""
import math
import sys


def read(path):
    rows = []
    with open(path, errors="replace") as f:
        for line in f:
            if not line.startswith("top "):
                continue
            d = {}
            for item in line.split()[1:]:
                i, p = item.split(":")
                d[int(i)] = float(p)
            rows.append(d)
    return rows


def compare(ref, cand):
    n = min(len(ref), len(cand))
    same, kls, dps = 0, [], []
    for a, b in zip(ref[:n], cand[:n]):
        if max(a, key=a.get) == max(b, key=b.get):
            same += 1
        floor = min(b.values()) if b else 1e-12
        kl = 0.0
        dp = 0.0
        for i, p in a.items():
            if p <= 0:
                continue
            q = b.get(i, floor)
            kl += p * math.log(p / max(q, 1e-12))
            dp = max(dp, abs(p - b.get(i, 0.0)))
        kls.append(max(kl, 0.0))
        dps.append(dp)
    if n == 0:
        return None
    s = sorted(kls)
    return {
        "positions": n,
        "top1": same / n,
        "kl": sum(kls) / n,
        "kl_p99": s[min(n - 1, int(0.99 * n))],
        "dp": sum(dps) / n,
    }


def main():
    ref = read(sys.argv[1])
    print(f"reference {sys.argv[1]}: {len(ref)} positions")
    for path in sys.argv[2:]:
        r = compare(ref, read(path))
        if r is None:
            print(f"{path}: no positions")
            continue
        print(f"{path}: positions {r['positions']}  top-1 {100 * r['top1']:.1f}%  KL {r['kl']:.2e}  "
              f"p99 KL {r['kl_p99']:.2e}  mean max|dp| {r['dp']:.3f}")


if __name__ == "__main__":
    main()
