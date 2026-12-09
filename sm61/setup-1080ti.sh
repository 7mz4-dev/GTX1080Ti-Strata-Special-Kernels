#!/bin/bash
# sm61 setup helper. Run from the PATCHED Strata source root (the tree where
# patches/strata-sm61-port.patch was applied), with the sm_61 repo cloned as
# its sibling directory. This script builds; it does not clone, patch, or
# download model files (see notes at the end).
set -e

echo "--- 1. Card check (want 5508 MHz, no overclock) ---"
nvidia-smi --query-gpu=name,clocks.mem,power.limit --format=csv || true

echo "--- 2. Build sm61 engine ---"
export PATH=/usr/local/cuda-12.8/bin:$PATH
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm61 --target strata -j "$(nproc)"

echo "--- 3. Build vision helper (optional, for image input) ---"
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target strata-vision -j "$(nproc)"

echo "--- 4. Python environment (once) ---"
if [ ! -x .venv/bin/python ]; then
  python3 -m venv .venv
  .venv/bin/python -m pip install -r terminal/requirements.txt
fi

echo "--- 5. Serve (edit the /home/hmza paths in the config for your box) ---"
echo ".venv/bin/python terminal/serve/server.py --engine strata --config ../sm_61-Strata-Special-Kernels/sm61/run/qwen4-35b-sm61.json --port 8100"

echo "--- 6. Health (polls up to 5 minutes; want loaded:true) ---"
echo "for i in \$(seq 1 30); do curl -s http://127.0.0.1:8100/health | grep -q '\"loaded\": true' && break; sleep 10; done"

echo "--- Files you must obtain yourself (see README step 4 for sources/sizes) ---"
echo "Omko IQ4_XS trunk GGUF (19G) + PLE GGUF (11G) + packs/ + tokenizer/ + MTP pack (497M) + draft_vocab_32768.bin (in sm61/run/)."
echo "Text-only without vision: delete the vision block from the config."
