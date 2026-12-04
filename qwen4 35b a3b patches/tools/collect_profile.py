#!/usr/bin/env python3
"""Collect a custom 40x256 Qwen4-35B-A3B expert routing profile via --expert-profile-save.

Usage:
  python3 collect_profile.py CONFIG.json OUT_PROFILE.bin [PORT]
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

if len(sys.argv) < 3:
    raise SystemExit("Usage: collect_profile.py CONFIG.json OUT_PROFILE.bin [PORT]")

cfg_path = Path(sys.argv[1]).resolve()
prof_out = Path(sys.argv[2]).resolve()
port = int(sys.argv[3]) if len(sys.argv) > 3 else 8096

cfg = json.loads(cfg_path.read_text())
strata_dir = Path(cfg.get("cwd") or ".").resolve()
args = list(cfg["args"])
if "--expert-profile-save" in args:
    args[args.index("--expert-profile-save") + 1] = str(prof_out)
else:
    args.extend(["--expert-profile-save", str(prof_out)])
cfg["args"] = args
cfg["port"] = port
tmp_cfg = prof_out.parent / ".collect-profile-tmp.json"
cfg["log"] = str(prof_out.parent / ".collect-profile-tmp.engine.log")
tmp_cfg.write_text(json.dumps(cfg, indent=1))

PROMPTS = [
    ("Explain how B+ trees differ from LSM trees for write-heavy database workloads, including compaction strategies and read amplification.", False, 600),
    ("Write a complete C++20 lock-free single-producer single-consumer ring buffer template with acquire/release atomics and unit tests.", False, 650),
    ("Write a TypeScript async rate limiter implementing a token bucket with burst support and Express middleware.", False, 600),
    ("Write a vivid 600-word travelogue describing an autumn train journey through the Swiss Alps in the rain.", False, 650),
    ("Write a detective dialogue set in a 1940s jazz club where two characters argue over a missing ledger.", False, 650),
    ("Design a PostgreSQL schema for a multi-tenant SaaS billing system with metered usage, proration, and idempotent webhooks.", False, 600),
    ("Write a Bash script that safely rotates compressed backups with SHA-256 verification, locking via flock, and retention pruning.", False, 550),
    ("Prove that there are infinitely many prime numbers congruent to 3 modulo 4, explaining every step clearly.", True, 700),
    ("Debug a subtle race condition in a Go worker pool where context cancellation leaks goroutines, and provide the corrected implementation.", True, 700),
    ("Write a concise technical RFC proposing an event-sourced audit log architecture with Kafka, schema evolution, and replay tooling.", False, 650),
    ("Explain the physics of orbital rendezvous and phasing maneuvers in low Earth orbit for an undergraduate engineering audience.", False, 600),
    ("Write a Python asyncio CLI tool that queries a REST API with exponential backoff, jitter, and structured JSON logging.", False, 600),
]

py_bin = strata_dir / ".venv/bin/python"
if not py_bin.is_file():
    py_bin = Path(sys.executable)

env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "PYTHONPATH": str(strata_dir / "terminal")}
p = subprocess.Popen(
    [str(py_bin), str(strata_dir / "terminal/serve/server.py"),
     "--engine", "strata", "--config", str(tmp_cfg), "--port", str(port)],
    cwd=strata_dir,
    stdout=open(prof_out.parent / ".collect-profile-tmp.server.log", "w"),
    stderr=subprocess.STDOUT,
    env=env,
)
try:
    t0 = time.time()
    while True:
        try:
            if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5).status == 200:
                break
        except Exception:
            pass
        if p.poll() is not None:
            raise SystemExit(f"server exited {p.returncode}")
        if time.time() - t0 > 240:
            raise SystemExit("timeout waiting for server")
        time.sleep(1)
    print(f"ready in {time.time() - t0:.1f}s", flush=True)
    tot = 0
    for i, (prompt, think, mx) in enumerate(PROMPTS, 1):
        body = {
            "model": "qwen4",
            "max_tokens": mx,
            "messages": [{"role": "user", "content": prompt}],
            "reasoning_effort": "high" if think else "off",
        }
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        d = json.loads(urllib.request.urlopen(req, timeout=600).read())
        tm = d.get("timings", {})
        tot += tm.get("predicted_n", 0)
        print(f"  [{i:2d}/{len(PROMPTS)}] gen={tm.get('predicted_n')} @ {tm.get('predicted_per_second', 0):.1f} tok/s", flush=True)
    print(f"Total generated: {tot} tokens. Stopping cleanly to save profile...", flush=True)
finally:
    p.terminate()
    try:
        p.wait(timeout=60)
    except subprocess.TimeoutExpired:
        p.kill()

if prof_out.exists():
    print(f"SAVED PROFILE: {prof_out} ({prof_out.stat().st_size} bytes)", flush=True)
else:
    raise SystemExit(f"ERROR: profile was not written to {prof_out}")
