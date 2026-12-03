# Per-file changes

`patches/vllm/` mirrors `site-packages/vllm/` and holds the **complete** tested set: 27 Python files
plus one binary asset (`rel_attn_sm75.cubin`). Baseline is vLLM `0.35.0rc1.dev12+g5605981e2`;
anything else will apply with fuzz or fail.

```bash
VLLM_DIR=$(python -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
VLLM_DIR="$VLLM_DIR" patches/apply.sh
```

`apply.sh` verifies the result against `patches/SHA256SUMS`. `patches/sm75.diff` carries the same
`.py` changes as one diff (`-p1`); pristine + diff round-trips to the same tree. A diff cannot carry
the `.cubin`, so `--diff` mode copies it separately.

Note that `SHA256SUMS` paths are relative to the **vllm package directory** (that is what `apply.sh`
cds into), not to the repository root.

Nothing outside these files is touched. No vLLM recompilation is needed — the wheel ships sm_75
cubins for `_C` and `_moe_C`, `csrc/` is untouched, and the attention cubin is prebuilt. Rebuilding
*that* cubin needs only `nvcc` and the source in `patches/cuda/`.

Three of the files are new rather than modified: `ops/cuda_attn_sm75.py`, `attention.py` (which had
no sm75 changes before the CUDA kernel) and `ops/linear.py`.


---

## Must-apply — correctness

### `models/inkling2/nvidia/ops/activation.py` ★ THE ROOT CAUSE

`_situ` unpacked the interleaved `(gate, up)` halves with a bf16-only bit trick
(`pairs << 16` / `pairs & 0xFFFF0000`, then `bitcast` to `float32`). Under fp16 that yields garbage
for every token of every layer. It now branches on `X.dtype.element_ty` and, for fp16, unpacks each
half as `uint16 -> float16 -> float32`.

Also: the output rounding is `X.dtype.element_ty` instead of a hard-coded `tl.bfloat16`.

This kernel is only reachable through `ops/moe_sm90.py::_swiglu_kernel` on the Humming expert path,
so it had never been exercised by a component test of its own.

### `models/inkling/{nvidia,amd}/sconv_swa_attn.py`

`InklingConvState.__init__` asserted `self._dtype == torch.bfloat16`. That class is imported and
instantiated by the **inkling2** model (`nvidia/model.py:45`, `nvidia/sconv.py:19`), so with
`--dtype half` the assert fires during cache setup. Both copies are relaxed to
`in (torch.bfloat16, torch.float16)`; the `amd/` copy is not exercised on CUDA but is kept so the
tree matches the tested install.

This one is easy to miss: the file lives under the *v1* `inkling` package, which looks unrelated to
`inkling2`.

### `models/inkling2/quant_config.py`

`get_min_capability()` 80 → 75; `get_supported_act_dtypes()` allows `float16`.

### `platforms/cuda.py`

The bf16 device gate `has_device_capability(80)` → `(75)`. Turing has no bf16 *arithmetic* PTX; this
only unblocks the code path, the dtype work is what makes it run.

### `models/inkling2/nvidia/model.py`

Checkpoint-vs-parameter dtype mismatch is cast instead of raising. Required because the checkpoint is
bf16 while the model runs fp16 on Turing. (Upstream `dev17` turns this into a hard `ValueError`,
i.e. fp16 is explicitly not supported there.)

### `models/inkling2/nvidia/ops/moe_sm90.py`

- `_swiglu_kernel` store is `values.to(Out.dtype.element_ty)` (was hard-coded).
- The compute dtype is read from the live model config (`_inkling_compute_dtype()`) instead of a
  hard-coded `bfloat16`, for `param_dtype=` / `torch_dtype=` in `prepare_and_transform_humming_tensors`.
- Optional NaN/absmax probe behind `INKLING_DEBUG_NAN=1` (kept: it is how the expert path was
  cleared). Prints once per tensor name.

### `models/inkling2/nvidia/ops/attention_sm90.py`

Turing has 64 KiB of shared memory instead of 228 KiB. For `capability.major < 8`:
`block_m = min(block_m, 32)`, `num_stages = 1`, and `BLOCK_N = 64`.
Without this the kernel asks for 73,728 B and fails to launch.

Then a pure tuning change: **`num_warps` 4 → 8 on sm75**. This was the single biggest Triton lever
found — prefill +49% at 4K, +75% at 16K, +88% at 28K, +123% at 118K, with identical outputs (needle
4K/8K, vision, zh/en/code). The sweep also has env overrides (`INKLING_SM75_BLOCK_N`,
`_BLOCK_M`, `_STAGES`, `_WARPS`) that default to the tuned values; the file also records that
`BLOCK_N=128` is impossible on Turing (81,920 B > 65,536 B) and that a wider `BLOCK_M` is slower.

---

## The sm75 tensor-core kernels (2026-12-03)

On sm_75, Triton 3.8 emits no `mma.sync` at all — every matmul it generates is `fma.rn.f32`. Profiling
put 44.9% of prefill GPU time in the relative-bias attention kernel and 17.3% in the K-group GEMM,
both on CUDA cores. `nvcc` + `nvcuda::wmma` does emit tensor-core instructions, so those two hot spots
were moved to CUDA.

### `models/inkling2/nvidia/ops/cuda_attn_sm75.py` + `rel_attn_sm75.cubin` (new)

A `ctypes` binding that loads the cubin through the CUDA **driver** API and launches it in the
process's current context. That detail is the whole point: a statically linked `cudart` got its own
context, so torch's stream handle was reported as `invalid device context`. Going through
`cuCtxGetCurrent` + `cuLaunchKernel` keeps the stream, which is also what makes the kernel capturable
by CUDA graphs.

Two entry points, both returning a bool so the caller can fall back:

- `rel_attention_out_lse(...)` — prefill. WMMA tiles over a paged fp16/fp8 KV cache, sheared relative
  logits, writes `out` and `lse`. Requires `max_query_len >= 64` (it has no split-K, so decode stays
  on Triton).
- `rel_attention_decode(...)` — decode. Split-KV kernel plus a combine kernel, writes the gated
  output (`out = (acc/l) * sigmoid(gate) * sigmoid(lse - sink)`) directly in fp16/bf16.

The cubin resolves **relative to the module** (`os.path.dirname(os.path.abspath(__file__))`), with
`INKLING_SM75_CUDA_ATTN_CUBIN` as an override. Nothing is hardcoded.

Rebuild (source is `patches/cuda/rel_attn_sm75.cu`):

```bash
nvcc -arch=sm_75 -O3 -cubin rel_attn_sm75.cu -o rel_attn_sm75.cubin
```

Verified to reproduce the shipped binary **byte for byte** with CUDA 12.9.

### `models/inkling2/nvidia/attention.py` (new — the dispatch)

Two env-gated branches, both inert unless `INKLING_SM75_CUDA_ATTN=1`:

- decode: try `rel_attention_decode`, and if it returns False (wrong dtype, no cubin, no context)
  fall through to the Triton `rel_decode_attention`;
- prefill: try `rel_attention_out_lse`, else fall through to `rel_attention`.

The decode branch wraps the call in `try/except` so a binding failure degrades to Triton rather than
killing the request; the prefill branch lets exceptions surface. Both return early only when the CUDA
kernel actually ran.

### `models/inkling2/nvidia/ops/linear.py` (new)

`k_group_partials` was written for numerical determinism (each 1024-wide K group accumulated in fp32,
partials summed in order), not speed — and it is the hot path for the MoE router, which calls it
directly. On sm75 it now takes a cuBLAS path (`torch.nn.functional.linear`, i.e. tensor cores) and is
**on by default**: prefill +27% at 4K, +20% at 8K, +14% at 28K, decode +17%. `INKLING_SM75_CUBLAS_LKG=0`
reverts to the ordered Triton version if you need bit-identical accumulation order.

`linear_k_groups` gets the same fast path, guarded the same way.

Note the asymmetry that cost a round: patching only `linear_k_groups` changed nothing at 8K/28K,
because the router bypasses it and calls `k_group_partials` directly.

---

## `patches/cuda/rel_attn_sm75.cu`

The kernel source: `rel_attn_kernel` (prefill), `rel_attn_decode_kernel` and
`rel_attn_combine_kernel` (decode). Not installed into the vLLM tree — it is what you rebuild the
cubin from. The algorithm follows omlx's CUDA attention for this model (4 warps × 16 rows, 64-key
tiles, sink seeded into the softmax, log2-domain online softmax, relative bias added by key distance),
re-expressed with `nvcuda::wmma` for sm_75.

Four bugs were found by the numeric harness while writing it, all worth knowing if you edit it:
`store_matrix_sync` must not sit inside a `lane < 16` branch (warp-collective op under divergence
hangs the warp); partial `m`/`l` must use their own strides; the fused path must not reuse column
`d0`'s gate for `d0+1`; and the kernel's V is the same tensor as K, so a reference that scales V
shows a spurious factor-of-two error.

### `models/inkling2/nvidia/ops/vision.py`

- `_bf16()` reimplemented with integer round-to-nearest-even bit ops
  (`(xi + 0x7FFF + ((xi >> 16) & 1)) & 0xFFFF0000`) — the original used bf16 PTX that Turing cannot
  compile. `dev17` replaced it with inline asm `cvt.rn.bf16.f32`, which has the same problem.
- `_sdpa_varlen()` + an sm75 branch in `Inkling2VisionAttention.forward`: FlashAttention 2 does not
  exist below sm_80, so varlen attention goes through
  `torch.nn.functional.scaled_dot_product_attention` per sequence.
- `assert pixels.dtype == torch.bfloat16` relaxed to a cast.

### `models/inkling2/nvidia/vision.py`

The vision tower's projections run in fp16. This is the largest single file change (41 diff lines):
dtype declarations plus the buffer/output dtypes of the patch-embedding and position paths.

---

## Debug switches carried in the patch

All inert unless the variable is set.

| Switch | File | Effect |
|---|---|---|
| `INKLING_SM75_CUDA_ATTN=1` | `nvidia/attention.py` | use the CUDA/WMMA attention kernels; Triton is the default |
| `INKLING_SM75_CUDA_ATTN_CUBIN` | `ops/cuda_attn_sm75.py` | path to a self-built kernel binary |
| `INKLING_SM75_CUBLAS_LKG=0` | `ops/linear.py` | **on by default**; set to 0 for the ordered Triton fp32 K-groups |
| `INKLING_SM75_{BLOCK_N,BLOCK_M,STAGES,WARPS}` | `ops/attention_sm90.py` | attention tile sweep (defaults 64 / 32 / 1 / 8) |
| `INKLING_LAYER_DBG=1` | `nvidia/loop.py` | prints per-visit hidden-state and conv-cache statistics; this is the probe that proved the residual stream evolves normally |
| `INKLING_DEBUG_NAN=1` | `ops/moe_sm90.py` | one-shot NaN/inf/absmax per expert tensor |
| `INKLING_SM75_DEBUG=1` | `ops/attention_sm90.py` | prints the chosen tile shape |
| `INKLING_FORCE_TRITON_MOE=1` | `nvidia/moe.py` | forces the Triton expert path instead of Humming. **Does not work on sm75**: `moe_sm120.py` needs sm_90+ and ptxas fails |

---

## Mechanical — dtype sweep (14 files)

`torch.bfloat16` / `tl.bfloat16` replaced with `float16`. The edits are shallow (asserts, buffer
allocations, kernel output casts) and are **not** reviewed line by line in the same way as the files
above — treat them as "works on sm75" rather than "minimal".

- `models/inkling/amd/sconv_swa_attn.py`
- `models/inkling/nvidia/sconv_swa_attn.py`
- `models/inkling2/nvidia/dspark.py`
- `models/inkling2/nvidia/ops/{allreduce,conv_mix,dspark,ll_gemm_sm120,loop,moe,moe_humming,moe_sm120,seq_parallel,trtllm_bmm}.py`
- `models/inkling2/nvidia/sconv.py`

`ops/conv_mix.py` and `ops/allreduce.py` are in this list only because of their dtype asserts: their
fused CUDA paths are already gated upstream on `device_capability_family in (90, 100)`, so sm75
falls back before reaching them.

---

## Deliberately NOT changed

- `models/inkling/{amd,nvidia}/` model, attention, short-conv and ops files other than
  `sconv_swa_attn.py` — the v1 model is not instantiated for `inkling2_loop`; only its
  `InklingConvState` cache class is shared.
- `csrc/` and the CUDA extensions — no rebuild, the wheel's sm_75 cubins are used as shipped.
- `entrypoints/`, `config/`, `v1/`, the attention backends — no changes were needed once the dtype
  gates were opened.
- `models/inkling2/amd/` does not exist in this build (it exists only for the v1 `inkling` package),
  so the ROCm-reuse route from PR #55078 is not available here.
- `v1/engine/utils.py` — the machine this was ported on also ran a patched vLLM 0.33.0 under
  xinference, which passes a non-class executor and needed a one-line tolerance guard there. That is
  a quirk of that serving wrapper, not of the sm75 port, so it is **not** shipped; the tree here
  differs from the host's by exactly that file.

---

## Verification used

```bash
# every layer component, individually, against a torch reference
#   ops/norm.rms_norm      fp16 maxdiff 1.95e-3 / rel 3.9e-4
#   combine                maxdiff 3.9e-3 / rel 3.4e-4
#   NVFP4 expert GEMM      w13 K=2304 worst rel 7.7e-4; w2 K=1152 worst rel 8.3e-4

# the upstream kernel tests that ship in the vLLM sdist
pytest tests/models/inkling/test_qkvr_prep.py            # 14 passed
pytest tests/models/inkling/test_sconv_metadata.py       #  9 passed
pytest tests/models/inkling/rocm/test_rel_attention.py   #  7 passed, 1 smem-oom

# the sm75 CUDA attention kernels, against a torch reference
#   prefill (2047 tok, window 1024, fp8 paged KV): max|out-ref| 7.8e-4, ref scale 8.95,
#           0 of 3,144,192 elements > 1e-3, lse max diff 5e-6
#   decode  (splits 1/4/8 × window 0/1024):        max 6e-5, bf16 rounding level
#   rebuild of the cubin from patches/cuda/*.cu:   byte-identical

# end to end, against a live server
python scripts/selfcheck.py --port 8002
```

The probe scripts used along the way are not shipped — they were throwaway files on the machine the
port was done on, and the numbers they produced are recorded above rather than the scripts. The
single most valuable thing to add if you re-port: a `_situ` unit test against a torch reference on
**fp16** input. It would have caught the root cause in minutes.
