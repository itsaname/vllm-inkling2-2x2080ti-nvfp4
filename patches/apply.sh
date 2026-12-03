#!/bin/bash
# Apply the sm_75 port to an installed vLLM tree, then verify the result.
#
#   VLLM_DIR=/path/to/site-packages/vllm ./apply.sh
#
#   ./apply.sh --diff          # apply patches/sm75.diff with `patch -p1` instead
#   ./apply.sh --check         # verify only, do not write
#
# The expected vLLM version is 0.35.0rc1.dev12+g5605981e2. Any other version will
# apply with fuzz or fail; check the file list in ../FILE-NOTES.md first.
#
# Two files under vllm/models/inkling2/nvidia/ops/ are not plain source:
#   rel_attn_sm75.cubin   the sm75 CUDA kernel binary (a diff cannot carry it)
#   cuda_attn_sm75.py     loads that cubin from its own directory
# Both modes copy the cubin; --diff only patches the .py side.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MODE=files
case "${1:-}" in
  --diff)  MODE=diff ;;
  --check) MODE=check ;;
  "")      ;;
  *)       echo "usage: $0 [--diff|--check]" >&2; exit 2 ;;
esac

VLLM_DIR=${VLLM_DIR:-}
if [ -z "$VLLM_DIR" ]; then
  cat >&2 <<'EOF'
set VLLM_DIR to the installed vllm package directory, e.g.

  VLLM_DIR=$(python -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
  VLLM_DIR="$VLLM_DIR" ./apply.sh
EOF
  exit 2
fi
[ -d "$VLLM_DIR/models/inkling2" ] || {
  echo "$VLLM_DIR does not look like a vLLM tree (no models/inkling2/)" >&2; exit 1; }

copy_binary_assets() {
  local f
  for f in $(cd "$HERE/vllm" && find . -type f ! -name '*.py' | sed 's#^\./##'); do
    echo "copying asset $f"
    mkdir -p "$VLLM_DIR/$(dirname "$f")"
    cp "$HERE/vllm/$f" "$VLLM_DIR/$f"
  done
}

case "$MODE" in
  files)
    echo "copying $(find "$HERE/vllm" -name '*.py' | wc -l) python files into $VLLM_DIR"
    cp -r "$HERE/vllm/." "$VLLM_DIR/"
    ;;
  diff)
    echo "applying sm75.diff with patch -p1 in $VLLM_DIR"
    ( cd "$VLLM_DIR" && patch -p1 --batch --forward < "$HERE/sm75.diff" )
    copy_binary_assets
    ;;
  check) ;;
esac


echo
if ( cd "$VLLM_DIR" && sha256sum --quiet -c "$HERE/SHA256SUMS" ); then
  echo "OK: all $(wc -l < "$HERE/SHA256SUMS") patched files match the tested tree"
else
  echo "FAIL: the tree does not match patches/SHA256SUMS" >&2
  exit 1
fi
