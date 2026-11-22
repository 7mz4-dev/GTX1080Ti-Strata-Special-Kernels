#!/usr/bin/env bash
# Helpers for the Inkling2-P100 jobs (sourced by every job).
export BASE="$HOME/Inkling2-P100"
export PATH="$HOME/.local/bin:$HOME/cuda-12.9/bin:/usr/local/bin:/usr/bin:/bin"
export CUDA_HOME="$HOME/cuda-12.9"
export LD_LIBRARY_PATH="$HOME/cuda-12.9/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export MODELS="${MODELS:-/mnt/models/inkling2}"
P100_BUS="00000000:03:00.0"   # the Tesla P100 (the GTX 750 Ti is display only)
export CUDA_VISIBLE_DEVICES="GPU-fd890a3d-38ca-7c4e-7834-c1fe8e1674a5"   # the P100 only: device 0 below

ts() { date '+%F %T'; }
say() { echo "[$(ts)] $*"; }

# The P100 holds one model.  gpu_take stops strata.service (llama-swap: Smart) and waits until the card is free;
# gpu_give (run when the job ends, also on failure) starts it again 120 s later - but only if Smart was on the card
# when the job began (or a job before this one still owed it a restart): if you unloaded Smart, it stays off.
# Back-to-back GPU jobs do not reload Smart in between (the next job cancels the pending restart and inherits it).
gpu_take() {
  SMART_BACK=0
  systemctl --user is-active --quiet inkling-gpu-return.timer && SMART_BACK=1
  systemctl --user stop inkling-gpu-return.timer inkling-gpu-return.service 2>/dev/null
  used=$(nvidia-smi --id=$P100_BUS --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  [ -n "$used" ] && [ "$used" -ge 1000 ] && SMART_BACK=1
  say "P100 memory used at the start: ${used:-?} MiB; Smart restored afterwards: $([ $SMART_BACK = 1 ] && echo yes || echo no)"
  if systemctl --user is-active --quiet strata.service; then say "stopping strata.service (llama-swap) for this GPU job"; systemctl --user stop strata.service; fi
  for i in $(seq 1 180); do
    used=$(nvidia-smi --id=$P100_BUS --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [ -n "$used" ] && [ "$used" -lt 700 ] && break
    sleep 1
  done
  say "P100 memory used now: ${used:-?} MiB"
  trap gpu_give EXIT
}
gpu_give() {
  if [ "${SMART_BACK:-0}" != 1 ]; then
    say "Smart was not loaded when this job began: strata.service stays stopped (systemctl --user start strata.service brings it back)"
    return 0
  fi
  systemctl --user reset-failed inkling-gpu-return 2>/dev/null
  systemd-run --user --unit=inkling-gpu-return --on-active=120 --collect systemctl --user start strata.service >/dev/null 2>&1 \
    && say "strata.service (Smart) will start again in 120 s" \
    || { say "could not schedule; starting strata.service now"; systemctl --user start strata.service; }
}
