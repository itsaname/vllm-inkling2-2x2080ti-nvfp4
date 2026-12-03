# The sm75 CUDA attention kernel

Opt-in: everything here is only used when `INKLING_SM75_CUDA_ATTN=1` is set. Without it the Triton
kernels run unchanged.

| File | Role |
|---|---|
| `rel_attn_sm75.cu` | one source, three kernels: `rel_attn_kernel` (prefill, WMMA), `rel_attn_decode_kernel` (split-KV decode), `rel_attn_combine_kernel` (merge partials + gate + sink) |
| `build_cubin.sh` | `nvcc -arch=sm_75 -O3 -cubin`; no cudart, loaded through the driver API |

The runtime wrapper is **not** here — it is part of the vLLM patch set, at
`patches/vllm/models/inkling2/nvidia/ops/cuda_attn_sm75.py`, together with the compiled binary it
loads (`rel_attn_sm75.cubin`, same directory). Two copies would only drift.

## Build and check

```bash
./build_cubin.sh                                    # -> rel_attn_sm75.cubin
nm rel_attn_sm75.cubin | grep ' T rel_attn'         # expect the three kernels
```

A rebuild with CUDA 12.9 reproduces the shipped binary byte for byte (322,336 bytes), so a size
difference means a different `nvcc` — not a broken source.

## Five traps, each of which cost a debugging session

1. **`_split_kv_cache` hands back a transposed view.** Index K/V with the tensor strides that are
   passed to the kernel; never infer the layout from `shape`. A "clean" contiguous copy of the same
   data gives wrong results with no error.
2. **`wmma::store_matrix_sync` is warp-collective.** Inside an `if (lane < 16)` branch it diverges and
   the block deadlocks — the kernel appears to hang, not to fail.
3. **E4M3 `e == 15` is finite** (256–448). Only `m == 7` is NaN. Treating `e == 15` as NaN throws away
   valid fp8 values.
4. **Rows with no visible key must write 0 and `lse = -inf`.** Otherwise `exp2(-inf - -inf)` is NaN,
   and one such row poisons the whole output. This is also why a hand-built test harness with query
   rows outside the KV range produces NaN and looks like a kernel bug.
5. **A `-cudart=static` `.so` cannot accept torch's stream** — it gets its own CUDA runtime context
   and every launch reports `invalid device context`. Launch the cubin through the driver API
   (`cuCtxGetCurrent` + `cuLaunchKernel`) instead; that also keeps the kernel capturable by CUDA
   graphs.

Trap 4 is the one that misleads people writing their own reference check: if you build inputs by hand,
make sure every query row has at least one visible key inside the paged range.

## Not shipped

The standalone validators used during development (`check_decode.py`, the prefill-side check against
the static `.so`) are not included: the kernel's launch signature changed after they were written, and
the `.so` route was abandoned for reason 5. The numerical evidence for the shipped kernel comes from a
real batch through vLLM — see the numbers in `../../README.md` and `../../FILE-NOTES.md`.
