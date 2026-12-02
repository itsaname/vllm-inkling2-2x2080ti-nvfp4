#!/bin/bash
# Build the venv used for this port.
#
#   ./setup_venv.sh                        # auto-detect a python >= 3.10 that has torch
#   BASE_PY=/usr/bin/python3.12 ./setup_venv.sh
#   VENV=~/venvs/inkling2 ./setup_venv.sh
#   ISOLATED=1 ./setup_venv.sh             # install torch/triton/humming inside the venv
#   DRY_RUN=1 ./setup_venv.sh              # print the plan, change nothing
#
# Defaults: VENV=<repo>/.venv; BASE_PY = the first of python3.12 / python3.11 /
# python3 / python that is >= 3.10 and (unless ISOLATED=1) can `import torch`.
#
# Nothing here assumes a host path, a user name or a lib/pythonX.Y layout: the
# interpreter is probed, and site-packages is derived from its version and then
# confirmed from the created venv.
#
# POSIX only (Linux/macOS): the venv layout, Triton and the CUDA runtime here are
# not tested on Windows.
#
# The PyPI wheel already ships sm_75 cubins in
#   vllm/_C_stable_libtorch.abi3.so and vllm/_moe_C_stable_libtorch.abi3.so
# so no source build (and therefore no GCC>=13 / CMake>=3.26 / cutlass
# FetchContent) is required on Turing.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=${VENV:-$REPO/.venv}
VLLM_VER=${VLLM_VER:-0.35.0rc1.dev12+g5605981e2}
INDEX=${INDEX:-https://wheels.vllm.ai/nightly}
DRY_RUN=${DRY_RUN:-0}
ISOLATED=${ISOLATED:-0}

run() { if [ "$DRY_RUN" = "1" ]; then printf '+ %s\n' "$*"; else "$@"; fi; }
die() { echo "error: $*" >&2; exit 1; }

version_ok() { "$1" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' 2>/dev/null; }
has_torch()  { "$1" -c 'import torch' >/dev/null 2>&1; }

pick_python() {
  if [ -n "${BASE_PY:-}" ]; then printf '%s\n' "$BASE_PY"; return 0; fi
  local cand
  for cand in python3.12 python3.11 python3 python; do
    command -v "$cand" >/dev/null 2>&1 || continue
    version_ok "$cand" || continue
    if [ "$ISOLATED" = "1" ] || has_torch "$cand"; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  return 1
}

BASE_PY=$(pick_python) || die "no python >= 3.10 with torch found.
  Set BASE_PY=/path/to/python3.12 (that interpreter must \`import torch\`), or
  set ISOLATED=1 to install torch/triton/humming into the venv instead."

[ -x "$BASE_PY" ] || die "$BASE_PY is not executable"
"$BASE_PY" -c 'import sys' >/dev/null 2>&1 || die "$BASE_PY does not look like a Python interpreter"
version_ok "$BASE_PY" || die "$BASE_PY ($("$BASE_PY" -c 'import sys; print(sys.version.split()[0])' 2>/dev/null)) is older than 3.10; vLLM needs >= 3.10"
if [ "$ISOLATED" != "1" ] && ! has_torch "$BASE_PY"; then
  die "$BASE_PY cannot \`import torch\` -- set BASE_PY to an interpreter that can,
  or run with ISOLATED=1 to install the dependencies into the venv."
fi

PYVER=$("$BASE_PY" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
SITE="$VENV/lib/python$PYVER/site-packages"

echo "base python  : $BASE_PY ($("$BASE_PY" -c 'import sys; print(sys.version.split()[0])'))"
[ "$ISOLATED" = "1" ] || echo "inherited    : torch $("$BASE_PY" -c 'import torch; print(torch.__version__)')"
echo "venv         : $VENV"
echo "site-packages: $SITE"

run "$BASE_PY" -m venv "$VENV"
run "$VENV/bin/pip" install -q --upgrade pip

# Re-resolve from the venv itself: the lib/pythonX.Y guess above only feeds the
# dry-run plan, this is the authoritative answer. The sysconfig key is "purelib".
if [ "$DRY_RUN" != "1" ]; then
  SITE=$("$VENV/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
fi

if [ "$ISOLATED" = "1" ]; then
  # Fully self-contained: ~4 GB of dependencies installed into the venv.
  run "$VENV/bin/pip" install -q \
    "torch==2.14.0" "triton==3.8.0" "humming-kernels==0.1.19" \
    "tokenizers==0.23.3" "flashinfer-python==0.7.2.post1" \
    "xgrammar==0.2.8" "numpy==2.3.5" "safetensors==0.8.0"
else
  # Inherit torch / triton / humming from the base interpreter instead of
  # reinstalling ~4 GB; vLLM is then installed --no-deps against that set.
  #
  # !! This makes the venv non-self-contained. See README "The venv is NOT
  # !! self-contained": every measured number is tied to the base env's
  # !! torch/triton/humming versions. Pass ISOLATED=1 to install them here.
  BASE_SP=$("$BASE_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
  if [ "$DRY_RUN" = "1" ]; then
    printf '+ write %s/_base_deps.pth -> %s\n' "$SITE" "$BASE_SP"
  else
    printf '%s\n' "$BASE_SP" > "$SITE/_base_deps.pth"
  fi
  echo "WARNING: inheriting torch/triton/humming from $BASE_SP"
fi

# Only the index host is trusted, and it follows INDEX if you point elsewhere.
INDEX_HOST=$(printf '%s' "$INDEX" | sed -E 's#^[a-z]+://([^/]+).*#\1#')
run "$VENV/bin/pip" install -q --no-deps --pre \
  --index-url "$INDEX" --trusted-host "$INDEX_HOST" \
  "vllm==${VLLM_VER}"

echo
if [ "$DRY_RUN" = "1" ]; then
  echo "dry run only; nothing was created"
else
  echo "vLLM $("$VENV/bin/python" -c 'import vllm; print(vllm.__version__)') in $VENV"
fi
echo "next: VLLM_DIR=$SITE/vllm $REPO/patches/apply.sh"
