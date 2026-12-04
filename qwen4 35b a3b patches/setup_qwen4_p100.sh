#!/usr/bin/env bash
# =============================================================================
# Plug-and-play Tesla P100 (sm_60) installer for Qwen4-35B-A3B UD-Q4_K_XL
# on Niko1221/Strata v0.2.25 (q4_lite) + custom P100 XMAD/HFMA2 kernels.
#
# Credits:
#   - Strata engine & Qwen4 q4_lite support: Niko (https://github.com/Niko1221/Strata)
#   - GGUF quantization & MTP sidecar:       Unsloth (https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)
#   - Base model:                            Qwen Team (Qwen4-35B-A3B)
#
# Usage:
#   ./setup_qwen4_p100.sh [options]
#
# Options:
#   --strata-dir DIR     Where to clone & build Strata (default: ~/Strata-qwen4)
#   --data-dir DIR       Where to store model/pack/MTP/config (default: ~/strata-data/qwen4-35b-q4kxl)
#   --cuda-dir DIR       Path to CUDA 12.x toolkit root (auto-detected if omitted)
#   --gpu INDEX          CUDA GPU index under PCI_BUS_ID order (default: 0)
#   --port PORT          Default server port for generated config (default: 8081)
#   --jobs N             Parallel build jobs (default: nproc)
#   --skip-download      Skip Hugging Face download (use existing files in --data-dir/models)
#   --no-vision          Skip building strata-vision & downloading mmproj-F16.gguf
#   --with-tests         Also build CUDA kernel parity test targets
#   -h, --help           Show this help
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

STRATA_DIR="${STRATA_DIR:-$HOME/Strata-qwen4}"
DATA_DIR="${DATA_DIR:-$HOME/strata-data/qwen4-35b-q4kxl}"
CUDA_DIR="${CUDA_DIR:-}"
GPU_IDX="${GPU_IDX:-0}"
PORT="${PORT:-8081}"
JOBS="${JOBS:-$(nproc)}"
SKIP_DOWNLOAD=0
WITH_VISION=1
WITH_TESTS=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --strata-dir)    STRATA_DIR="$2"; shift 2 ;;
    --data-dir)      DATA_DIR="$2"; shift 2 ;;
    --cuda-dir)      CUDA_DIR="$2"; shift 2 ;;
    --gpu)           GPU_IDX="$2"; shift 2 ;;
    --port)          PORT="$2"; shift 2 ;;
    --jobs)          JOBS="$2"; shift 2 ;;
    --skip-download) SKIP_DOWNLOAD=1; shift ;;
    --no-vision)     WITH_VISION=0; shift ;;
    --with-tests)    WITH_TESTS=1; shift ;;
    -h|--help)
      sed -n '2,28p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

STRATA_DIR="$(realpath -m "$STRATA_DIR")"
DATA_DIR="$(realpath -m "$DATA_DIR")"

echo "==================================================================="
echo " Qwen4-35B-A3B UD-Q4_K_XL on Strata (Tesla P100 sm_60) Setup"
echo "==================================================================="
echo " Patch bundle: $SCRIPT_DIR"
echo " Strata dir:   $STRATA_DIR"
echo " Data dir:     $DATA_DIR"
echo " GPU index:    $GPU_IDX (CUDA_DEVICE_ORDER=PCI_BUS_ID)"
echo " Vision:       $([[ $WITH_VISION -eq 1 ]] && echo enabled || echo disabled)"
echo " Build jobs:   $JOBS"
echo ""

# ---------------------------------------------------------------------------
# 1. Detect CUDA 12.x (CUDA 13+ dropped sm_60!)
# ---------------------------------------------------------------------------
detect_cuda12() {
  local cand nvcc_bin ver major
  local candidates=()
  [[ -n "$CUDA_DIR" ]] && candidates+=("$CUDA_DIR")
  candidates+=(
    "$HOME/cuda-12.9" "$HOME/cuda-12.8" "$HOME/cuda-12.6" "$HOME/cuda-12"
    /usr/local/cuda-12.9 /usr/local/cuda-12.8 /usr/local/cuda-12.6 /usr/local/cuda-12 /usr/local/cuda
  )
  if command -v nvcc >/dev/null 2>&1; then
    candidates+=("$(dirname "$(dirname "$(command -v nvcc)")")")
  fi
  for cand in "${candidates[@]}"; do
    nvcc_bin="$cand/bin/nvcc"
    if [[ -x "$nvcc_bin" ]]; then
      ver="$("$nvcc_bin" --version | sed -n 's/.*release \([0-9]*\)\.\([0-9]*\).*/\1.\2/p' | head -n1)"
      major="${ver%%.*}"
      if [[ "$major" == "12" ]]; then
        CUDA_DIR="$cand"
        echo "[1/7] Found CUDA $ver at $CUDA_DIR"
        return 0
      fi
    fi
  done
  echo "ERROR: Could not find CUDA 12.x (nvcc). Tesla P100 (sm_60) requires CUDA 12.x (CUDA 13 dropped sm_60)." >&2
  echo "Install CUDA 12.6-12.9 and re-run with: --cuda-dir /path/to/cuda-12.9" >&2
  exit 1
}
detect_cuda12
export PATH="$CUDA_DIR/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_DIR/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

for tool in git python3 g++ gcc; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    echo "ERROR: Missing required tool '$tool'. Install build-essential git python3 python3-venv." >&2
    exit 1
  fi
done

# ---------------------------------------------------------------------------
# 2. Clone Niko1221/Strata at v0.2.25 and apply the combined P100 Qwen4 patch
# ---------------------------------------------------------------------------
FULL_PATCH="$SCRIPT_DIR/patches/strata-0.2.25-qwen4-p100-full.patch"
if [[ ! -f "$FULL_PATCH" ]]; then
  echo "ERROR: Patch not found at $FULL_PATCH" >&2
  exit 1
fi

echo "[2/7] Preparing Niko1221/Strata v0.2.25 in $STRATA_DIR ..."
if [[ ! -d "$STRATA_DIR/.git" ]]; then
  git clone --depth 1 --branch v0.2.25 https://github.com/Niko1221/Strata.git "$STRATA_DIR"
fi

cd "$STRATA_DIR"
if [[ -f "engine/src/kernels/cuda/kq_expert_sm60.cuh" ]]; then
  echo "      Patch appears already applied in $STRATA_DIR — skipping git apply."
else
  git checkout -B qwen4-p100
  git apply --whitespace=nowarn "$FULL_PATCH"
  echo "      Applied strata-0.2.25-qwen4-p100-full.patch cleanly."
fi

# ---------------------------------------------------------------------------
# 3. Create Python venv (with cmake, ninja, huggingface_hub, Strata reqs)
# ---------------------------------------------------------------------------
echo "[3/7] Setting up Python virtual environment ($STRATA_DIR/.venv) ..."
if [[ ! -x "$STRATA_DIR/.venv/bin/python" ]]; then
  python3 -m venv "$STRATA_DIR/.venv"
fi
"$STRATA_DIR/.venv/bin/pip" install -q --upgrade pip
"$STRATA_DIR/.venv/bin/pip" install -q -r "$STRATA_DIR/terminal/requirements.txt" cmake ninja pyyaml huggingface_hub

CMAKE="$STRATA_DIR/.venv/bin/cmake"
NINJA="$STRATA_DIR/.venv/bin/ninja"
PY="$STRATA_DIR/.venv/bin/python"

# ---------------------------------------------------------------------------
# 4. Build Strata q4_lite P100 sm_60 engine (+ optional strata-vision)
# ---------------------------------------------------------------------------
echo "[4/7] Building Strata q4_lite engine for Tesla P100 (sm_60) ..."
TEST_FLAG=OFF
[[ $WITH_TESTS -eq 1 ]] && TEST_FLAG=ON

"$CMAKE" -S "$STRATA_DIR/engine" -B "$STRATA_DIR/build-q4lite-sm60" -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$NINJA" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$CUDA_DIR/bin/nvcc" \
  -DCMAKE_CUDA_ARCHITECTURES=60 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_BUILD_TESTS="$TEST_FLAG" \
  -DSTRATA_GEOMETRY=q4_lite
"$NINJA" -C "$STRATA_DIR/build-q4lite-sm60" strata -j "$JOBS"

if [[ $WITH_TESTS -eq 1 ]]; then
  "$NINJA" -C "$STRATA_DIR/build-q4lite-sm60" \
    native_expert_parity native_dense_parity native_dense_types_parity \
    qsa_pattn_parity qsa_select_long_parity qsa_select_bench -j "$JOBS"
fi

if [[ $WITH_VISION -eq 1 ]]; then
  echo "      Building own-tower CPU strata-vision ..."
  "$CMAKE" -S "$STRATA_DIR/terminal/tools/vision" -B "$STRATA_DIR/build-vision" -G Ninja \
    -DCMAKE_MAKE_PROGRAM="$NINJA" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_PORTABLE=OFF
  "$NINJA" -C "$STRATA_DIR/build-vision" strata-vision -j "$JOBS"
fi

# ---------------------------------------------------------------------------
# 5. Download unsloth/Qwen4-35B-A3B-GGUF (UD-Q4_K_XL + MTP + mmproj-F16)
# ---------------------------------------------------------------------------
MODEL_DIR="$DATA_DIR/models"
PACK_DIR="$DATA_DIR/packs/ud-q4kxl"
MTP_DIR="$DATA_DIR/mtp/rt-iq4nl"
PROF_PATH="$DATA_DIR/packs/expert-profile-qwen4-40x256.bin"
TRUNK_GGUF="$MODEL_DIR/qwen4-35b-a3b-ud-q4kxl-trunk40.gguf"
SHARD1="$MODEL_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
SHARD2="$MODEL_DIR/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
MTP_GGUF="$MODEL_DIR/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
MMPROJ="$MODEL_DIR/mmproj-F16.gguf"

mkdir -p "$MODEL_DIR" "$DATA_DIR/packs" "$DATA_DIR/mtp"

if [[ $SKIP_DOWNLOAD -eq 0 ]]; then
  echo "[5/7] Downloading unsloth/Qwen4-35B-A3B-GGUF (~39 GB total) ..."
  HF_FILES=(
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
    "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
    "MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf"
  )
  [[ $WITH_VISION -eq 1 ]] && HF_FILES+=("mmproj-F16.gguf")
  "$PY" - "$MODEL_DIR" "${HF_FILES[@]}" <<'PYEOF'
import sys
from huggingface_hub import hf_hub_download
local_dir = sys.argv[1]
for fname in sys.argv[2:]:
    print(f"  -> downloading {fname} ...", flush=True)
    hf_hub_download(repo_id="unsloth/Qwen4-35B-A3B-GGUF", filename=fname, local_dir=local_dir)
PYEOF
else
  echo "[5/7] Skipping download (--skip-download)."
fi

for req_file in "$SHARD1" "$SHARD2" "$MTP_GGUF"; do
  if [[ ! -f "$req_file" ]]; then
    echo "ERROR: Expected model file missing: $req_file" >&2
    exit 1
  fi
done

# ---------------------------------------------------------------------------
# 6. Split trunk GGUF, build native pack, pack compact IQ4_NL MTP, copy profile
# ---------------------------------------------------------------------------
echo "[6/7] Converting GGUF -> trunk40, native pack, compact IQ4_NL MTP, and 40x256 profile ..."
if [[ ! -f "$TRUNK_GGUF" ]]; then
  "$PY" "$STRATA_DIR/terminal/tools/qwen4_split_gguf.py" \
    --gguf "$SHARD1" --out "$TRUNK_GGUF"
else
  echo "      trunk40 already exists: $TRUNK_GGUF"
fi

if [[ ! -f "$PACK_DIR/dense.bin" ]]; then
  "$PY" "$STRATA_DIR/terminal/tools/iq_pack.py" \
    --gguf "$TRUNK_GGUF" --out "$PACK_DIR" --compat-bf16
else
  echo "      pack already exists: $PACK_DIR"
fi

if [[ ! -f "$MTP_DIR/experts.bin" ]]; then
  "$PY" "$STRATA_DIR/terminal/tools/qwen4_mtp_rt.py" \
    --gguf "$MTP_GGUF" --out "$MTP_DIR" --experts iq4_nl
else
  echo "      MTP runtime already exists: $MTP_DIR"
fi

if [[ ! -f "$PROF_PATH" ]]; then
  cp "$SCRIPT_DIR/profiles/expert-profile-qwen4-40x256.bin" "$PROF_PATH"
  cp "$SCRIPT_DIR/profiles/expert-profile-qwen4-40x256.bin" "${PROF_PATH%.bin}.seed.bin"
  echo "      Installed pre-trained 40x256 expert profile -> $PROF_PATH"
else
  echo "      Expert profile already exists: $PROF_PATH"
fi

# ---------------------------------------------------------------------------
# 7. Render ready-to-run config JSON + launcher script
# ---------------------------------------------------------------------------
CFG_OUT="$DATA_DIR/qwen4-35b-q4kxl.json"
START_SCRIPT="$DATA_DIR/start_qwen4.sh"
PHYS_CORES="$(lscpu -p=CORE,SOCKET 2>/dev/null | grep -v '^#' | sort -u | wc -l || nproc)"
[[ -z "$PHYS_CORES" || "$PHYS_CORES" -lt 1 ]] && PHYS_CORES="$(nproc)"

echo "[7/7] Writing ready-to-run config ($CFG_OUT) and launcher ($START_SCRIPT) ..."
"$PY" - "$SCRIPT_DIR/run/qwen4-35b-q4kxl.json" "$CFG_OUT" \
  "$STRATA_DIR" "$DATA_DIR" "$CUDA_DIR" "$GPU_IDX" "$PORT" "$WITH_VISION" "$PHYS_CORES" <<'PYEOF'
import json, sys
from pathlib import Path

tpl_path, out_path, strata_dir, data_dir, cuda_dir, gpu_idx, port, with_vision, cores = sys.argv[1:10]
cfg = json.loads(Path(tpl_path).read_text())

def sub(s):
    return (s.replace("/path/to/Strata-qwen4", strata_dir)
             .replace("/path/to/qwen4-35b-q4kxl", data_dir)
             .replace("/path/to/cuda-12.9", cuda_dir))

cfg["exe"] = sub(cfg["exe"])
cfg["args"] = [sub(a) for a in cfg["args"]]
cfg["cwd"] = sub(cfg["cwd"])
cfg["tokenizer"] = sub(cfg["tokenizer"])
cfg["log"] = sub(cfg["log"])
cfg["lib_dirs"] = [sub(d) for d in cfg["lib_dirs"]]
cfg["gpu"] = int(gpu_idx)
cfg["port"] = int(port)

if int(with_vision) == 1:
    cfg["vision"]["exe"] = sub(cfg["vision"]["exe"])
    cfg["vision"]["mmproj"] = sub(cfg["vision"]["mmproj"])
    cfg["vision"]["model"] = sub(cfg["vision"]["model"])
    cfg["vision"]["threads"] = int(cores)
else:
    cfg.pop("vision", None)

Path(out_path).write_text(json.dumps(cfg, indent=1) + "\n")
PYEOF

cat > "$START_SCRIPT" <<EOF
#!/usr/bin/env bash
set -euo pipefail
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTHONPATH="$STRATA_DIR/terminal\${PYTHONPATH:+:\$PYTHONPATH}"
cd "$STRATA_DIR"
exec "$STRATA_DIR/.venv/bin/python" "$STRATA_DIR/terminal/serve/server.py" \\
  --engine strata --config "$CFG_OUT" --port "\${1:-$PORT}"
EOF
chmod +x "$START_SCRIPT"

echo ""
echo "==================================================================="
echo " DONE! Qwen4-35B-A3B UD-Q4_K_XL is ready on your Tesla P100."
echo "==================================================================="
echo " Start standalone server:"
echo "   $START_SCRIPT"
echo ""
echo " API endpoint (OpenAI-compatible):"
echo "   http://127.0.0.1:$PORT/v1/chat/completions"
echo ""
echo " Tip: lock P100 clocks for max stable throughput:"
echo "   sudo nvidia-smi -i $GPU_IDX -pm 1 && sudo nvidia-smi -i $GPU_IDX -ac 715,1328"
echo "==================================================================="
