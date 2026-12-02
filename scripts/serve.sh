#!/bin/bash
# Launch recipe used for the numbers in ../README.md.
#
#   GPU=6,9 MODEL=/home/ai/models/Inkling-2-Mini ./serve.sh
#
# Two 22 GB cards are the minimum: a 19.5 GB checkpoint plus CUDA graphs
# leaves no KV cache on a single card (TP=1 fails with
# "No available memory for the cache blocks").
set -euo pipefail

VENV=${VENV:-/home/ai/inkling2}
MODEL=${MODEL:?set MODEL to the Inkling-2-Mini folder}
GPU=${GPU:-6,9}
PORT=${PORT:-8002}
LEN=${LEN:-8192}
UTIL=${UTIL:-0.90}
TP=${TP:-2}

export CUDA_VISIBLE_DEVICES="$GPU"

exec "$VENV/bin/vllm" serve "$MODEL" \
  --served-model-name inkling2-mini \
  --tensor-parallel-size "$TP" \
  --max-model-len "$LEN" \
  --gpu-memory-utilization "$UTIL" \
  --dtype half \
  --port "$PORT" \
  --trust-remote-code \
  --limit-mm-per-prompt '{"image": 1}' \
  "$@"

# Notes
# -----
# --dtype half      Turing has no bf16 arithmetic PTX. bf16 *load/store* does
#                   work, so a bf16-storage port is possible if you prefer.
# --limit-mm-per-prompt  needed for the vision tower; drop it (or pass
#                   --language-model-only) for text-only serving.
# Do NOT add --enforce-eager "to be safe": it changes nothing for correctness
#                   and costs throughput.
