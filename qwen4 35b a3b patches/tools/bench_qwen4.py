#!/usr/bin/env python3
"""6-case 256K-context floor/median/avg benchmark for Qwen4-35B-A3B on Strata 0.2.25.

Usage:
  python3 bench_qwen4.py CONFIG.json LABEL [--quick] [ENV=VAL ...] [--ARG=VAL ...]

Environment variables:
  BENCH_PORT   Server port (default: 8095)
  FLOOR_DIR    Output directory for logs & results JSON (default: ./bench-out)
  BENCH_DOCS   Optional text file used for the ~10K and ~18K prompt cases
               (defaults to <strata_cwd>/docs/DETAILS.md + docs/TERMINAL.md if present,
               otherwise synthesizes repeatable technical prose).
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

cfg_path = Path(sys.argv[1]).resolve()
label = sys.argv[2]
rest = sys.argv[3:]
quick = "--quick" in rest
rest = [a for a in rest if a != "--quick"]
env_over = dict(a.split("=", 1) for a in rest if not a.startswith("--"))
arg_over = [a[2:].split("=", 1) for a in rest if a.startswith("--")]

cfg = json.loads(cfg_path.read_text())
STRATA = Path(cfg.get("cwd") or os.environ.get("STRATA_DIR", ".")).resolve()
OUT = Path(os.environ.get("FLOOR_DIR", "./bench-out")).resolve()
OUT.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("BENCH_PORT", "8095"))


def load_docs() -> str:
    if os.environ.get("BENCH_DOCS") and Path(os.environ["BENCH_DOCS"]).is_file():
        return Path(os.environ["BENCH_DOCS"]).read_text(errors="replace")
    parts = []
    for name in ("DETAILS.md", "TERMINAL.md", "QWEN4_35B.md"):
        p = STRATA / "docs" / name
        if p.is_file():
            parts.append(p.read_text(errors="replace"))
    if parts:
        text = "\n\n".join(parts)
        while len(text) < 60000:
            text += "\n\n" + text
        return text
    # Fallback synthetic technical specification text
    block = (
        "Section: Stratified MoE Inference Architecture. "
        "Decode speed depends on resident VRAM expert cache hit rate, grouped kernel bandwidth, "
        "speculative draft acceptance, and KV cache streaming efficiency. "
        "Environment variables STRATA_KQ_DENSE_SM60, STRATA_KQ_EXPERT_SM60, STRATA_GR_Q8_SM60, "
        "STRATA_HGEMM_SM60, STRATA_VERIFY_DEVICE_HITS, STRATA_SH_STREAM, and STRATA_SPEC_COST "
        "control Pascal GP100 kernels and scheduling.\n"
    )
    return block * 250


DOCS = load_docs()
CASES = [
    ("first answer, code", "Write a Python module with a class LRUCache (get, put, capacity, O(1) operations) and pytest tests for it.", False, 500),
    ("code", "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>, with error handling and two unit tests.", False, 500),
    ("prose", "Write a 700-word short story about a lighthouse keeper who finds a message in a bottle.", False, 500),
    ("thinking on, code", "Write a Python function that returns the longest palindromic substring, then test it on three inputs.", True, 700),
    ("~10K-token prompt", f"Here is a document:\n\n{DOCS[:30000]}\n\nSummarize what this document says about decode speed, in 8 bullet points.", False, 400),
    ("~18K-token prompt", f"Here is a document:\n\n{DOCS[:56000]}\n\nList every environment variable this document mentions and what each does.", False, 400),
]
if quick:
    CASES = CASES[:3]


def health():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200
    except Exception:
        return False


def ask(text, think, mx):
    body = {
        "model": "qwen4",
        "max_tokens": mx,
        "messages": [{"role": "user", "content": text}],
        "reasoning_effort": "high" if think else "off",
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    d = json.loads(urllib.request.urlopen(req, timeout=1800).read())
    return d.get("timings", {}), d["choices"][0]["message"]


args = list(cfg["args"])
for kv in arg_over:
    k = "--" + kv[0]
    v = kv[1] if len(kv) > 1 else ""
    if v == "__DEL__":
        if k in args:
            i = args.index(k)
            del args[i : i + 2]
    elif k in args and v != "":
        args[args.index(k) + 1] = v
    elif k not in args:
        args += [k] + ([v] if v != "" else [])
cfg["args"] = args
cfg["env"] = {**(cfg.get("env") or {}), **env_over}
for k in list(cfg["env"].keys()):
    if cfg["env"][k] == "__DEL__":
        del cfg["env"][k]
eng_log = OUT / f"{label}.engine.log"
cfg["log"] = str(eng_log)
cp = OUT / f"{label}.json"
cp.write_text(json.dumps(cfg, indent=1))

env = {
    **os.environ,
    "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    "PYTHONPATH": str(STRATA / "terminal"),
    **{k: v for k, v in env_over.items() if v != "__DEL__"},
}
py_bin = STRATA / ".venv/bin/python"
if not py_bin.is_file():
    py_bin = Path(sys.executable)

p = subprocess.Popen(
    [str(py_bin), str(STRATA / "terminal/serve/server.py"),
     "--engine", "strata", "--config", str(cp), "--port", str(PORT)],
    cwd=STRATA,
    stdout=open(OUT / f"{label}.server.log", "w"),
    stderr=subprocess.STDOUT,
    env=env,
)
t0 = time.time()
try:
    while not health():
        if p.poll() is not None:
            print(f"ERROR: {label} server exited with {p.returncode}", flush=True)
            print((OUT / f"{label}.server.log").read_text()[-2000:], flush=True)
            if eng_log.exists():
                print(eng_log.read_text()[-2000:], flush=True)
            raise SystemExit(1)
        if time.time() - t0 > 300:
            raise SystemExit(f"TIMEOUT waiting for {label}")
        time.sleep(1)
    print(f"##### {label}: ready in {time.time() - t0:.1f} s", flush=True)
    speeds = []
    results = []
    for name, text, think, mx in CASES:
        t, _ = ask(text, think, mx)
        sp = float(t.get("predicted_per_second") or 0)
        pps = float(t.get("prompt_per_second") or 0)
        pn = t.get("prompt_n")
        gn = t.get("predicted_n")
        da = t.get("draft_n_accepted")
        dn = t.get("draft_n")
        speeds.append(sp)
        results.append({"case": name, "prompt_n": pn, "prompt_tps": pps, "gen_n": gn, "decode_tps": sp, "draft_acc": da, "draft_n": dn})
        print(f"  {name:20s}: prompt {pn} @ {pps:.1f} tok/s | decode {gn} @ {sp:.1f} tok/s | drafts {da}/{dn}", flush=True)
    avg = sum(speeds) / len(speeds)
    med = sorted(speeds)[len(speeds) // 2]
    print(f"SUMMARY {label}: floor={min(speeds):.1f}  median={med:.1f}  avg={avg:.1f}  max={max(speeds):.1f} tok/s", flush=True)
    (OUT / f"{label}.results.json").write_text(json.dumps({"label": label, "floor": min(speeds), "median": med, "avg": avg, "cases": results}, indent=2))
finally:
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()
