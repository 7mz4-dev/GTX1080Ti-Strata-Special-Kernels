#!/usr/bin/env python3
"""tok.py OUT.ids TEXT|@FILE: encode text with the pack tokenizer (specials parsed) to comma-separated ids."""
import sys
sys.path.insert(0, "/home/test/Inkling2-P100/src/polystrata/tools")
import strata_tokenizer as ST
t = ST.Tokenizer.from_dir("/home/test/Inkling2-P100/pack/tokenizer")
txt = sys.argv[2]
if txt.startswith("@"): txt = open(txt[1:]).read()
enc = getattr(t, "encode_special", None) or getattr(t, "encode")
try: ids = t.encode(txt, parse_special=True)
except TypeError: ids = t.encode(txt)
open(sys.argv[1], "w").write(",".join(map(str, ids)))
print(len(ids), "tokens")
