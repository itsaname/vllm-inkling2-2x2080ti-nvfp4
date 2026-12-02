#!/bin/bash
# Launch recipe used for the numbers in ../README.md.
#
#   MODEL=/path/to/Inkling-2-Mini ./serve.sh
#   VENV=~/venvs/inkling2 GPU=0,1 MODEL=/path/to/Inkling-2-Mini ./serve.sh
#
# Everything below is a default you can override; nothing is tied to a host.
#   VENV   venv holding vLLM   (default: <repo>/.venv, then `vllm` on PATH)
#   MODEL  the Inkling-2-Mini checkpoint directory   (required)
#   GPU    CUDA_VISIBLE_DEVICES (default: unset -> all visible cards)
#   PORT   HTTP port (default 8002), LEN max-model-len (8192), UTIL (0.90), TP (2)
#
# Two 22 GB cards are the minimum: a 19.5 GB checkpoint plus CUDA graphs
# leaves no KV cache on a single card (TP=1 fails with
# "No available memory for the cache blocks").
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
: "${MODEL:?set MODEL to the Inkling-2-Mini checkpoint directory}"
PORT=${PORT:-8002}
LEN=${LEN:-8192}
UTIL=${UTIL:-0.90}
TP=${TP:-2}

if [ -n "${VENV:-}" ]; then
  VLLM_BIN="$VENV/bin/vllm"
elif [ -x "$REPO/.venv/bin/vllm" ]; then
  VLLM_BIN="$REPO/.venv/bin/vllm"
elif command -v vllm >/dev/null 2>&1; then
  VLLM_BIN=$(command -v vllm)
else
  echo "error: no vllm found -- set VENV=/path/to/venv, or create one with scripts/setup_venv.sh" >&2
  exit 1
fi

# Leave CUDA_VISIBLE_DEVICES alone unless the caller asked for specific cards.
if [ -n "${GPU:-}" ]; then
  export CUDA_VISIBLE_DEVICES="$GPU"
fi

exec "$VLLM_BIN" serve "$MODEL" \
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
