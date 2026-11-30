#!/usr/bin/env python3
"""topk_compare.py REF.err TEST.err: same top-1 share, mean / p99 KL(ref||test) over the top-40 (renormalized, test's
missing ids get the floor of its own list), mean max |dp|."""
import math, sys
def load(p):
    out = []
    for line in open(p):
        if not line.startswith("top "): continue
        d = {}
        for kv in line.split()[1:]:
            i, v = kv.split(":"); d[int(i)] = float(v)
        out.append(d)
    return out
a, b = load(sys.argv[1]), load(sys.argv[2])
n = min(len(a), len(b)); same = 0; kls = []; dps = []
for x, y in zip(a[:n], b[:n]):
    if max(x, key=x.get) == max(y, key=y.get): same += 1
    sx = sum(x.values()); sy = sum(y.values()); floor = min(y.values()) * 0.5
    kl = 0.0
    for i, p in x.items():
        p /= sx; q = y.get(i, floor) / sy
        kl += p * math.log(p / q) if p > 0 else 0
    kls.append(max(kl, 0.0))
    dps.append(max(abs(x.get(i, 0) - y.get(i, 0)) for i in set(x) | set(y)))
kls.sort()
print(f"positions {n}  top-1 {100*same/n:.1f}%  KL {sum(kls)/n:.2e}  p99 KL {kls[int(0.99*(n-1))]:.2e}  mean max|dp| {sum(dps)/n:.3f}")
