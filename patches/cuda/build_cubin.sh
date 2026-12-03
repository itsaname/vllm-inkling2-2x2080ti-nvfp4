#!/bin/bash
# Build the sm75 rel-attention cubin.
#
#   ./build_cubin.sh                       # -> rel_attn_sm75.cubin (next to this script)
#   OUT=/tmp/my.cubin ./build_cubin.sh     # elsewhere
#   NVCC=/usr/local/cuda-12.9/bin/nvcc ./build_cubin.sh
#
# Requirements: any CUDA >= 12.x with sm_75 support. The kernel does not link
# cudart — it is loaded through the driver API (cuModuleLoadData) so that it
# shares torch's context and stream, which is what makes it CUDA-graph
# capturable.
#
# The shipped binary was built with CUDA 12.9 and reproduces byte for byte:
#   nvcc -arch=sm_75 -O3 -cubin rel_attn_sm75.cu -o rel_attn_sm75.cubin
set -eu

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SRC=${SRC:-$HERE/rel_attn_sm75.cu}
OUT=${OUT:-$HERE/rel_attn_sm75.cubin}
NVCC=${NVCC:-nvcc}

if ! command -v "$NVCC" >/dev/null 2>&1; then
    for c in /usr/local/cuda/bin/nvcc /usr/local/cuda-12.9/bin/nvcc /usr/local/cuda-12.4/bin/nvcc; do
        [ -x "$c" ] && NVCC=$c && break
    done
fi
command -v "$NVCC" >/dev/null 2>&1 || { echo "error: nvcc not found; set NVCC=" >&2; exit 1; }

echo "nvcc: $NVCC"
"$NVCC" --version | tail -1
"$NVCC" -arch=sm_75 -O3 -cubin "$SRC" -o "$OUT"
echo "built: $OUT ($(stat -c %s "$OUT") bytes)"

echo "symbols:"
# nm is installed everywhere binutils is; cuobjdump's column layout differs
# between CUDA versions, so prefer nm and fall back to it.
if command -v nm >/dev/null 2>&1; then
    nm "$OUT" 2>/dev/null | awk '$2 == "T" && $3 ~ /^rel_attn/ {print "  " $3}'
else
    "${CUOBJDUMP:-cuobjdump}" -symbols "$OUT" 2>/dev/null \
        | grep -o 'rel_attn_[a-z_]*kernel' | sort -u | sed 's/^/  /'
fi

cat <<'NOTE'

Install it where the wrapper looks for it (it resolves the cubin relative to
itself), or point the wrapper at this file:

  cp "$OUT" <venv>/lib/python3*/site-packages/vllm/models/inkling2/nvidia/ops/rel_attn_sm75.cubin
  export INKLING_SM75_CUDA_ATTN=1
  # or: export INKLING_SM75_CUDA_ATTN_CUBIN=$(realpath "$OUT")

The kernel is opt-in; without INKLING_SM75_CUDA_ATTN=1 the Triton path runs.
NOTE
