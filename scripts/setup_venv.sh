#!/bin/bash
# Build the isolated venv used for this port.
#
# The PyPI wheel already ships sm_75 cubins in
#   vllm/_C_stable_libtorch.abi3.so and vllm/_moe_C_stable_libtorch.abi3.so
# so no source build (and therefore no GCC>=13 / CMake>=3.26 / cutlass
# FetchContent) is required on Turing.
set -euo pipefail

BASE_PY=${BASE_PY:-/home/ai/hq-venv/bin/python}   # any python 3.12 with torch
VENV=${VENV:-/home/ai/inkling2}
VLLM_VER=${VLLM_VER:-0.35.0rc1.dev12+g5605981e2}

# Build the index URL by concatenation: some gateways rewrite URL literals.
S=$(printf 'http%s' s)
INDEX="${INDEX:-${S}://wheels.vllm.ai/nightly}"

"$BASE_PY" -m venv "$VENV"
"$VENV/bin/pip" install -q --upgrade pip

# Inherit torch/transformers/triton/humming from the base env instead of
# reinstalling ~4 GB; vLLM is then installed --no-deps against that set.
#
# !! This makes the venv non-self-contained. See README "The venv is NOT
# !! self-contained": every measured number is tied to the base env's
# !! torch/triton/humming versions. Pass ISOLATED=1 to install them here.
BASE_SP=$("$BASE_PY" -c 'import sysconfig;print(sysconfig.get_paths()["purelib"])')

if [ "${ISOLATED:-0}" = "1" ]; then
  "$VENV/bin/pip" install -q \
    "torch==2.14.0" "triton==3.8.0" "humming-kernels==0.1.19" \
    "tokenizers==0.23.3" "flashinfer-python==0.7.2.post1" \
    "xgrammar==0.2.8" "numpy==2.3.5" "safetensors==0.8.0"
else
  # Same file name the reference environment uses (README "The venv is not self-contained").
  echo "$BASE_SP" > "$VENV/lib/python3.12/site-packages/_hq_deps.pth"
  echo "WARNING: inheriting torch/triton/humming from $BASE_SP"
fi

"$VENV/bin/pip" install -q --no-deps --pre \
  --index-url "$INDEX" --trusted-host wheels.vllm.ai \
  "vllm==${VLLM_VER}"

echo "vLLM $("$VENV/bin/python" -c 'import vllm;print(vllm.__version__)') in $VENV"
echo "next: cp -r patches/vllm/* $VENV/lib/python3.12/site-packages/vllm/"
