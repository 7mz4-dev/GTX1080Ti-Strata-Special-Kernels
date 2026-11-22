#!/usr/bin/env python3
"""Print a GGUF's metadata (short values) and its tensors grouped by layer and type (header only)."""
import collections, pathlib, re, sys
sys.path.insert(0, str(pathlib.Path(sys.argv[2]) / "tools"))   # the fork's tools/gguf_reader.py
from gguf_reader import GGUFFile
g = GGUFFile(pathlib.Path(sys.argv[1]))
print("== metadata")
for k, v in g.metadata.items():
    if isinstance(v, list) and len(v) > 64:
        s = repr(v[:24])[:-1] + f", ... ({len(v)} items)]"
    else:
        s = repr(v)
    if len(s) > 400: s = s[:400] + " ..."
    print(f"{k} = {s}")
print("== tensors:", len(g.tensors))
by = collections.defaultdict(list)
tot = collections.Counter()
for t in g.tensors:
    m = re.match(r"blk\.(\d+)\.(.*)", t.name)
    key = m.group(2) if m else t.name
    layer = int(m.group(1)) if m else -1
    by[key].append((layer, t.type_name, t.shape, t.expected_bytes()))
    tot[t.type_name] += t.expected_bytes() or 0
for key in sorted(by):
    rows = by[key]
    types = collections.OrderedDict()
    for layer, tn, shape, nb in rows:
        types.setdefault((tn, tuple(shape)), []).append(layer)
    for (tn, shape), layers in types.items():
        mb = sum(nb or 0 for l, t2, s, nb in rows if t2 == tn and tuple(s) == shape) / 1e6
        print(f"{key:40s} {tn:6s} {str(list(shape)):24s} layers {layers[0] if len(layers)==1 else str(layers[0])+'..'+str(layers[-1])} (n={len(layers)})  {mb:9.1f} MB")
print("== bytes by type (GB):", {k: round(v / 1e9, 3) for k, v in tot.most_common()})
