#!/bin/bash
# Setup GTX 1080 Ti sm61 Strata Qwen4-35B-A3B. Simple steps. Stop on error.
set -e
echo "--- 1. Card check (want 5508, no OC) ---"
nvidia-smi --query-gpu=name,clocks.mem,power.limit --format=csv
echo "--- 2. Build sm61 ---"
cmake -S engine -B build-q4lite-sm61 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=61 \
  -DSTRATA_EXPERIMENTAL_SM60=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm61 --target strata -j
echo "--- 3. Serve (edit paths for your box) ---"
echo "python3 terminal/serve/server.py --engine strata --config sm61/run/qwen4-35b-sm61.json --port 8100"
echo "Uncensored: use sm61/run/qwen4-35b-sm61-uncensored.json (needs cvec file)"
echo "--- 4. Health ---"
echo "curl -s http://127.0.0.1:8100/health  # want loaded:true"
