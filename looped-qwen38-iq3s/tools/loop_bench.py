#!/usr/bin/env python3
"""Benchmark and greedy parity harness for Looped Qwen3.8-Flash-Next on Tesla P100.

Usage:
  python3 loop_bench.py <smoke|floor|both> <label> [--stock] [ENV:K=V ...] [ARG:--flag=VAL ...]

Environment overrides:
  STRATA_DIR          Path to Strata 0.2.11 tree (default: /mnt/models/strata/Strata-0.2.11)
  STRATA_BASE_CFG     Base run config JSON (default: ../run/ista-iq3s-looped.json)
  STRATA_LOOP_ADAPTER Path to ckpt_final.safetensors (default: /mnt/models/strata-data/looped-qwen38/ckpt_final.safetensors)
  STRATA_BENCH_OUT    Directory for logs and JSON outputs (default: ./runs)
  STRATA_BENCH_PORT   Local port for temporary server (default: 10095)
  STRATA_GPU_ID       GPU PCI bus ID or index for nvidia-smi idle check (default: 0)
"""
import json
import os
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = Path(os.environ.get("STRATA_DIR", "/mnt/models/strata/Strata-0.2.11"))
BASE_CFG = Path(os.environ.get("STRATA_BASE_CFG", str(HERE.parent / "run" / "ista-iq3s-looped.json")))
ADAPTER = os.environ.get("STRATA_LOOP_ADAPTER", "/mnt/models/strata-data/looped-qwen38/ckpt_final.safetensors")
OUT = Path(os.environ.get("STRATA_BENCH_OUT", "./runs"))
PORT = int(os.environ.get("STRATA_BENCH_PORT", "10095"))
GPU_ID = os.environ.get("STRATA_GPU_ID", "0")

LLAMA_SWAP_ENV = {
    "STRATA_ADAPT_OVERLAP": "1",
    "STRATA_ADAPT_OVERLAP_RESIDENT": "1",
    "STRATA_EXCHANGE_ROTATE": "1",
    "STRATA_DENSE_F32": "1",
    "STRATA_PATTN_SM60": "1",
}
CUDA_ENV = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}

_DOCS_DIR = S / "docs"
_DOCS = "".join((_DOCS_DIR / f).read_text(errors="replace") for f in ("DETAILS.md", "TERMINAL.md") if (_DOCS_DIR / f).exists())
if len(_DOCS) < 56000:
    _DOCS = (_DOCS or "Strata documentation excerpt.\n") * (60000 // max(len(_DOCS), 30) + 1)

GREEDY_CASES = [
    ("greedy_math", "What is the remainder when 7^100 is divided by 13? Solve step by step and end with 'Answer: X'.", True, 512),
    ("greedy_code", "Write a clean Python function `merge_intervals(intervals)` that merges overlapping intervals and include 3 assertions.", False, 300),
]

FLOOR_CASES = [
    ("first answer, code", "Write a Python module with a class LRUCache (get, put, capacity, O(1) operations) and pytest tests for it.", False, 500),
    ("code", "Write a Rust function that parses an INI file into a HashMap<String, HashMap<String, String>>, with error handling and two unit tests.", False, 500),
    ("prose", "Write a 700-word short story about a lighthouse keeper who finds a message in a bottle.", False, 500),
    ("thinking on, code", "Write a Python function that returns the longest palindromic substring, then test it on three inputs.", True, 700),
    ("~10K-token prompt", f"Here is a document:\n\n{_DOCS[:30000]}\n\nSummarize what this document says about decode speed, in 8 bullet points.", False, 400),
    ("~18K-token prompt", f"Here is a document:\n\n{_DOCS[:56000]}\n\nList every environment variable this document mentions and what each does.", False, 400),
]


def gpu_used_mib():
    try:
        r = subprocess.run(
            ["nvidia-smi", f"--id={GPU_ID}", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        )
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return -1


def health():
    try:
        return urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5).status == 200
    except Exception:
        return False


def ask(text, think, mx, greedy=False, timeout=900):
    body = {
        "model": "m",
        "max_tokens": mx,
        "messages": [{"role": "user", "content": text}],
        "chat_template_kwargs": {"enable_thinking": think},
        "seed": 42,
    }
    if greedy:
        body["temperature"] = 0.0
        body["top_p"] = 1.0
    r = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    d = json.loads(urllib.request.urlopen(r, timeout=timeout).read())
    return d.get("timings", {}), d["choices"][0]["message"], d.get("usage", {}), time.time() - t0


def set_flag(args, flag, val):
    if flag in args:
        idx = args.index(flag)
        if val is None:
            del args[idx:idx + 2]
        else:
            args[idx + 1] = str(val)
    elif val is not None:
        args.extend([flag, str(val)])


class Server:
    def __init__(self, label, looped=True, extra_args=None, extra_env=None):
        self.label = label
        self.looped = looped
        self.extra_args = extra_args or {}
        self.extra_env = extra_env or {}

    def __enter__(self):
        cfg = json.loads(BASE_CFG.read_text())
        cfg["env"] = {**(cfg.get("env") or {}), **LLAMA_SWAP_ENV, **self.extra_env}
        for key in ("args", "user_args"):
            a = list(cfg.get(key, []))
            if self.looped:
                set_flag(a, "--loop-adapter", ADAPTER)
                set_flag(a, "--loop-passes", "2")
            else:
                set_flag(a, "--loop-adapter", None)
                set_flag(a, "--loop-passes", None)
            for k, v in self.extra_args.items():
                set_flag(a, k, v)
            cfg[key] = a
        OUT.mkdir(parents=True, exist_ok=True)
        self.eng_log = OUT / f"{self.label}.engine.log"
        self.srv_log = OUT / f"{self.label}.server.log"
        cfg["log"] = str(self.eng_log)
        cfg["port"] = PORT
        cp = OUT / f"{self.label}.json"
        cp.write_text(json.dumps(cfg, indent=1))
        self.slog = open(self.srv_log, "w")
        self.t0 = time.time()
        py = S / ".venv/bin/python"
        self.p = subprocess.Popen(
            [str(py if py.exists() else sys.executable), str(S / "serve/server.py"),
             "--engine", "strata", "--config", str(cp), "--port", str(PORT)],
            cwd=str(S),
            stdout=self.slog,
            stderr=subprocess.STDOUT,
            env={**os.environ, **CUDA_ENV, **cfg["env"]},
            start_new_session=True,
        )
        while time.time() - self.t0 < 300:
            if self.p.poll() is not None:
                self.slog.close()
                raise RuntimeError(f"Server exited early ({self.p.returncode}). Check {self.eng_log} and {self.srv_log}")
            if health():
                self.load_s = time.time() - self.t0
                print(f"[{self.label}] ready in {self.load_s:.1f}s (GPU {gpu_used_mib()} MiB)", flush=True)
                return self
            time.sleep(1)
        raise TimeoutError("Server did not become healthy in 300s")

    def __exit__(self, *exc):
        try:
            os.killpg(os.getpgid(self.p.pid), signal.SIGTERM)
        except Exception:
            pass
        try:
            self.p.wait(timeout=30)
        except Exception:
            try:
                os.killpg(os.getpgid(self.p.pid), signal.SIGKILL)
            except Exception:
                pass
        self.slog.close()


def parse_engine_summary(log_path):
    txt = Path(log_path).read_text(errors="replace") if Path(log_path).exists() else ""
    out = {}
    for pat, key in [
        (r"loop adapter loaded \(([^)]+)\)", "loop_loaded"),
        (r"expert cache (\d+) slots", "cache_slots"),
        (r"capturing the \d+-token window \(([^)]+)\)", "graph_vram"),
    ]:
        m = re.search(pat, txt)
        if m:
            out[key] = m.group(1)
    hits = re.findall(r"decode expert cache hit rate: ([0-9.]+)%", txt)
    if hits:
        out["hit_rates"] = [float(x) for x in hits]
    return out


def main():
    mode = sys.argv[1]
    label = sys.argv[2]
    looped = "--stock" not in sys.argv
    extra_env, extra_args = {}, {}
    for a in sys.argv[3:]:
        if a.startswith("ENV:"):
            k, v = a[4:].split("=", 1)
            extra_env[k] = v
        elif a.startswith("ARG:"):
            k, v = a[4:].split("=", 1)
            extra_args[k] = None if v == "NONE" else v

    results = {"label": label, "looped": looped, "env": extra_env, "args": extra_args, "cases": []}
    with Server(label, looped=looped, extra_args=extra_args, extra_env=extra_env) as srv:
        results["load_s"] = srv.load_s
        if mode in ("smoke", "both"):
            for name, text, think, mx in GREEDY_CASES:
                t, msg, u, w = ask(text, think, mx, greedy=True)
                rec = {
                    "case": name, "greedy": True,
                    "prompt_n": t.get("prompt_n"), "prompt_tps": t.get("prompt_per_second"),
                    "pred_n": t.get("predicted_n"), "pred_tps": t.get("predicted_per_second"),
                    "draft_ok": t.get("draft_n_accepted"), "draft_n": t.get("draft_n"),
                    "wall_s": w, "content": msg.get("content", ""), "reasoning": msg.get("reasoning_content", ""),
                }
                results["cases"].append(rec)
                acc = (100.0 * rec["draft_ok"] / rec["draft_n"]) if rec["draft_n"] else 0.0
                print(f"  {name:20s}: prefill={rec['prompt_tps'] or 0:6.1f} tok/s, decode={rec['pred_tps'] or 0:5.1f} tok/s ({rec['pred_n']} tok), draft={acc:4.1f}% ({rec['draft_ok']}/{rec['draft_n']})", flush=True)
        if mode in ("floor", "both"):
            for name, text, think, mx in FLOOR_CASES:
                t, msg, u, w = ask(text, think, mx, greedy=False)
                rec = {
                    "case": name, "greedy": False,
                    "prompt_n": t.get("prompt_n"), "prompt_tps": t.get("prompt_per_second"),
                    "pred_n": t.get("predicted_n"), "pred_tps": t.get("predicted_per_second"),
                    "draft_ok": t.get("draft_n_accepted"), "draft_n": t.get("draft_n"),
                    "wall_s": w, "content_head": (msg.get("content") or "")[:200],
                }
                results["cases"].append(rec)
                acc = (100.0 * rec["draft_ok"] / rec["draft_n"]) if rec["draft_n"] else 0.0
                print(f"  {name:20s}: prefill={rec['prompt_tps'] or 0:6.1f} tok/s ({rec['prompt_n']}), decode={rec['pred_tps'] or 0:5.1f} tok/s ({rec['pred_n']} tok), draft={acc:4.1f}% ({rec['draft_ok']}/{rec['draft_n']})", flush=True)
        results["engine"] = parse_engine_summary(srv.eng_log)

    out_path = OUT / f"{label}.results.json"
    out_path.write_text(json.dumps(results, indent=2))
    dec = [c["pred_tps"] for c in results["cases"] if not c["greedy"] and c["pred_tps"]]
    if dec:
        print(f"[{label}] FLOOR={min(dec):.1f} MEDIAN={statistics.median(dec):.1f} AVG={statistics.mean(dec):.1f} engine={results['engine']}", flush=True)


if __name__ == "__main__":
    main()
