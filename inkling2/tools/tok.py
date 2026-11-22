#!/usr/bin/env python3
"""tok.py PACK_DIR FORK_DIR [--chat] [--file F | --text T] -> comma-separated token ids on stdout.
   tok.py PACK_DIR FORK_DIR --decode IDS -> text."""
import argparse, json, pathlib, sys
ap = argparse.ArgumentParser()
ap.add_argument("pack"); ap.add_argument("fork")
ap.add_argument("--chat", action="store_true"); ap.add_argument("--think", default=None)
ap.add_argument("--file"); ap.add_argument("--text"); ap.add_argument("--decode")
a = ap.parse_args()
sys.path.insert(0, str(pathlib.Path(a.fork) / "tools"))
from strata_tokenizer import Tokenizer
tk = Tokenizer.from_dir(pathlib.Path(a.pack) / "tokenizer")
if a.decode is not None:
    ids = [int(x) for x in a.decode.replace("\n", "").split(",") if x.strip()]
    sys.stdout.write(tk.decode(ids)); sys.exit(0)
text = pathlib.Path(a.file).read_text() if a.file else a.text
if a.chat:
    import jinja2
    tpl = (pathlib.Path(a.pack) / "tokenizer" / "chat_template.jinja").read_text()
    # HF's {% generation %} tag (assistant masks) is not plain Jinja: it only wraps text, so drop the tags
    import re
    tpl = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", tpl)
    env = jinja2.Environment(trim_blocks=True, lstrip_blocks=True)
    env.globals["raise_exception"] = lambda m: (_ for _ in ()).throw(Exception(m))
    kw = {}
    if a.think is not None: kw["reasoning_effort"] = a.think
    text = env.from_string(tpl).render(messages=[{"role": "user", "content": text}], add_generation_prompt=True,
                                       bos_token="", eos_token="", **kw)
ids = tk.encode(text, parse_special=True)
print(",".join(map(str, ids)))
