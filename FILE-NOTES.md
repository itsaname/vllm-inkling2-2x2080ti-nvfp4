# Per-file changes

`patches/vllm/` mirrors `site-packages/vllm/` and holds the **complete** tested set: 24 files.
Baseline is vLLM `0.35.0rc1.dev12+g5605981e2`; anything else will apply with fuzz or fail.

```bash
VLLM_DIR=<venv>/lib/python3.12/site-packages/vllm patches/apply.sh
```

`apply.sh` verifies the result against `patches/SHA256SUMS`. `patches/sm75.diff` carries the same
changes as one diff (`-p1`); pristine + diff round-trips to the same tree.

Note that `SHA256SUMS` paths are relative to the **vllm package directory** (that is what `apply.sh`
cds into), not to the repository root.

Nothing outside these 24 files is touched. No recompilation is needed — the wheel ships sm_75
cubins for `_C` and `_moe_C`, and `csrc/` is untouched.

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

# end to end, against a live server
python scripts/selfcheck.py --port 8002
```

`docs/progress-log.md` records the individual probes (rounds 1–18); the probe scripts themselves are
not shipped — they were throwaway `/home/ai/*.py` files. The single most valuable thing to add if you
re-port: a `_situ` unit test against a torch reference on **fp16** input. It would have caught the
root cause in minutes.
