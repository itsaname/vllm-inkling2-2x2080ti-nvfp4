"""sm75 CUDA rel-attention via the CUDA **driver** API.

The kernels ship as a cubin and are launched with cuLaunchKernel inside the
process's current context, so they use the same context and stream as torch.
That is what the statically linked cudart could not do: its context differed
from torch's, so stream handles were invalid ("invalid device context").

Prefill: rel_attn_kernel (WMMA, paged fp8/fp16 KV, shear rel logits, OUT_LSE).
Decode : rel_attn_decode_kernel (split-KV) + rel_attn_combine_kernel, which
         write the gated output (fp16 or bf16) directly.

Enable with INKLING_SM75_CUDA_ATTN=1; the Triton kernel stays the default.

The cubin ships next to this file and is resolved relative to it, so no path is
hardcoded. Override with INKLING_SM75_CUDA_ATTN_CUBIN if you built your own from
patches/cuda/rel_attn_sm75.cu:

    nvcc -arch=sm_75 -O3 -cubin rel_attn_sm75.cu -o rel_attn_sm75.cubin
"""
import ctypes
import os

import torch

_CUBIN = os.environ.get(
    "INKLING_SM75_CUDA_ATTN_CUBIN",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "rel_attn_sm75.cubin"),
)
_missing = None
_libcuda = None
_fns = {}
_announced = False
_dec_announced = False
_why = "not called"
_partials = {}

_CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
_BLK_N, _D, _BLK_M, _NWARP = 64, 128, 48, 3
_DYN = _BLK_N * _D * 2 * 2 + _BLK_M * _D * 2 + _NWARP * 256 * 4 + _NWARP * 256 * 2 \
    + _BLK_M * 4 * 3 + 256 * 2


def _load():
    global _libcuda, _missing
    if _fns or _missing is not None:
        return _libcuda
    try:
        cu = ctypes.CDLL("libcuda.so.1")
        P = ctypes.POINTER(ctypes.c_void_p)
        cu.cuInit.argtypes = [ctypes.c_uint]
        cu.cuInit.restype = ctypes.c_int
        cu.cuCtxGetCurrent.argtypes = [P]
        cu.cuCtxGetCurrent.restype = ctypes.c_int
        cu.cuModuleLoadData.argtypes = [P, ctypes.c_void_p]
        cu.cuModuleLoadData.restype = ctypes.c_int
        cu.cuModuleGetFunction.argtypes = [P, ctypes.c_void_p, ctypes.c_char_p]
        cu.cuModuleGetFunction.restype = ctypes.c_int
        cu.cuFuncSetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        cu.cuFuncSetAttribute.restype = ctypes.c_int
        cu.cuLaunchKernel.argtypes = [
            ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
            ctypes.c_void_p, P, P]
        cu.cuLaunchKernel.restype = ctypes.c_int

        cu.cuInit(0)
        ctx = ctypes.c_void_p()
        if cu.cuCtxGetCurrent(ctypes.byref(ctx)) != 0 or not ctx.value:
            _missing = "no current CUDA context"
            return None
        blob = open(_CUBIN, "rb").read()
        buf = ctypes.create_string_buffer(blob, len(blob))
        mod = ctypes.c_void_p()
        rc = cu.cuModuleLoadData(ctypes.byref(mod), ctypes.cast(buf, ctypes.c_void_p))
        if rc != 0:
            _missing = "cuModuleLoadData rc=%d" % rc
            return None
        for name in (b"rel_attn_kernel", b"rel_attn_decode_kernel",
                     b"rel_attn_combine_kernel"):
            fn = ctypes.c_void_p()
            rc = cu.cuModuleGetFunction(ctypes.byref(fn), mod, name)
            if rc != 0:
                _missing = "cuModuleGetFunction(%s) rc=%d" % (name, rc)
                return None
            cu.cuFuncSetAttribute(fn, _CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                  ctypes.c_int(_DYN + 2048))
            _fns[name] = fn
        _libcuda = cu
        return cu
    except OSError as e:
        _missing = str(e)
        return None


def available() -> bool:
    return _load() is not None


def unavailable_reason():
    return _missing


def why() -> str:
    """Last reason the decode path declined (diagnostic)."""
    return _why


def _launch(fn, grid, block, dyn, vals):
    params = (ctypes.c_void_p * len(vals))(
        *[ctypes.c_void_p(ctypes.addressof(v)) for v in vals])
    stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
    return _libcuda.cuLaunchKernel(fn, grid[0], grid[1], grid[2],
                                   block[0], block[1], block[2],
                                   dyn, stream, params, None)


def _kv(key_cache, value_cache):
    if key_cache.dtype == torch.float8_e4m3fn:
        key_cache = key_cache.view(torch.uint8)
        value_cache = value_cache.view(torch.uint8)
    return key_cache, value_cache


def rel_attention_out_lse(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    softmax_scale: float,
    window: int,
) -> bool:
    """Prefill path (MODE_OUT_LSE): returns True if the CUDA kernel ran."""
    if _load() is None:
        return False
    key_cache, value_cache = _kv(key_cache, value_cache)
    if key_cache.dtype not in (torch.float16, torch.uint8):
        return False
    if q.dtype != torch.float16 or not q.is_contiguous():
        return False
    # prefill only: this kernel has no split-K, short-query batches stay on Triton
    if max_query_len < 64 or q.shape[0] < max_query_len:
        return False
    if block_table.numel() == 0 or cu_seqlens_q.numel() < 2:
        return False

    fp8 = 1 if key_cache.dtype == torch.uint8 else 0
    hq, hkv = q.shape[1], key_cache.shape[2]
    if hq % hkv:
        return False
    g = hq // hkv
    if g * 16 > _BLK_M:
        return False
    extent = rel_logits.shape[2] - 256
    page = key_cache.shape[1]
    num_reqs = block_table.shape[0]

    global _announced
    if not _announced:
        _announced = True
        print("[cuda_attn_sm75] prefill engaged (kv %s strides %s)"
              % (key_cache.dtype, key_cache.stride()), flush=True)

    ptr = ctypes.c_uint64
    vals = [ptr(q.data_ptr()), ptr(key_cache.data_ptr()), ptr(value_cache.data_ptr()),
            ptr(rel_logits.data_ptr()), ptr(out.data_ptr()), ptr(lse.data_ptr()),
            ptr(block_table.data_ptr()), ptr(cache_seqlens.data_ptr()),
            ptr(cu_seqlens_q.data_ptr())]
    vals += [ctypes.c_int(v) for v in (hq, hkv, g, extent, window, page,
                                       block_table.stride(0))]
    vals += [ctypes.c_long(v) for v in (
        q.stride(0), q.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        rel_logits.stride(0), rel_logits.stride(1),
        out.stride(0), out.stride(1), lse.stride(0), lse.stride(1))]
    vals += [ctypes.c_float(softmax_scale), ctypes.c_int(fp8)]
    rc = _launch(_fns[b"rel_attn_kernel"],
                 ((max_query_len + 15) // 16, hkv, num_reqs), (96, 1, 1), _DYN, vals)
    return rc == 0


def rel_attention_decode(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    gate: torch.Tensor,
    sinks: torch.Tensor,
    out: torch.Tensor,
    *,
    block_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_query_len: int,
    num_actual_tokens: int,
    softmax_scale: float,
    window: int,
    num_splits: int,
) -> bool:
    """Split-KV decode: writes the gated `out` (T, H*D) in place."""
    global _why, _dec_announced
    if _load() is None:
        _why = "lib unavailable: %s" % _missing
        return False
    key_cache, value_cache = _kv(key_cache, value_cache)
    if key_cache.dtype not in (torch.float16, torch.uint8):
        _why = "kv dtype %s" % key_cache.dtype
        return False
    if q.dtype != torch.float16 or not q.is_contiguous():
        _why = "q %s contig=%s" % (q.dtype, q.is_contiguous())
        return False
    if out.dtype not in (torch.float16, torch.bfloat16) or not out.is_contiguous():
        _why = "out %s contig=%s" % (out.dtype, out.is_contiguous())
        return False
    hq, hkv = q.shape[1], key_cache.shape[2]
    if hq % hkv:
        _why = "hq %d not divisible by hkv %d" % (hq, hkv)
        return False
    g = hq // hkv
    if max_query_len < 1 or max_query_len > _BLK_M // g:
        _why = "maxq %d vs limit %d" % (max_query_len, _BLK_M // g)
        return False
    if block_table.numel() == 0 or cu_seqlens_q.numel() < 2:
        _why = "empty block_table/cu_seqlens"
        return False

    fp8 = 1 if key_cache.dtype == torch.uint8 else 0
    out_bf = 1 if out.dtype == torch.bfloat16 else 0
    extent = rel_logits.shape[2] - 256
    page = key_cache.shape[1]
    num_reqs = block_table.shape[0]
    num_tokens = q.shape[0]
    splits = max(int(num_splits), 1)
    _ov = os.environ.get("INKLING_SM75_DECODE_SPLITS")
    if _ov:
        splits = max(int(_ov), 1)

    if not _dec_announced:
        _dec_announced = True
        print("[cuda_attn_sm75] decode split-K engaged: splits=%d maxq=%d T=%d "
              "gate=%s out=%s" % (splits, max_query_len, num_tokens,
                                  gate.dtype, out.dtype), flush=True)

    # fp16 gate/sink in place, otherwise convert once (the kernel addresses bytes)
    if gate.dtype == torch.float16 and sinks.dtype == torch.float16 \
            and gate.is_contiguous() and sinks.is_contiguous():
        gate_f, sink_f, gs_half = gate, sinks, 1
    else:
        gs_half = 0
        gate_f = gate if gate.dtype == torch.float32 else gate.float()
        sink_f = sinks if sinks.dtype == torch.float32 else sinks.float()
        if not gate_f.is_contiguous():
            gate_f = gate_f.contiguous()
        if not sink_f.is_contiguous():
            sink_f = sink_f.contiguous()

    ptr = ctypes.c_uint64
    if splits > 1:
        key = (splits, num_tokens, hq, str(q.device))
        bufs = _partials.get(key)
        if bufs is None:
            bufs = (
                torch.empty((splits * num_tokens * hq * _D,), device=q.device,
                            dtype=torch.float32),
                torch.empty((splits * num_tokens * hq,), device=q.device,
                            dtype=torch.float32),
                torch.empty((splits * num_tokens * hq,), device=q.device,
                            dtype=torch.float32),
            )
            _partials[key] = bufs
        pa, pm, pl = bufs
        pa_p, pm_p, pl_p = pa.data_ptr(), pm.data_ptr(), pl.data_ptr()
    else:
        pa_p = pm_p = pl_p = 0

    vals = [ptr(q.data_ptr()), ptr(key_cache.data_ptr()), ptr(value_cache.data_ptr()),
            ptr(rel_logits.data_ptr()),
            ptr(pa_p), ptr(pm_p), ptr(pl_p), ptr(out.data_ptr()),
            ptr(gate_f.data_ptr()), ptr(sink_f.data_ptr()),
            ptr(block_table.data_ptr()), ptr(cache_seqlens.data_ptr()),
            ptr(cu_seqlens_q.data_ptr())]
    vals += [ctypes.c_int(v) for v in (hq, hkv, g, extent, window, page,
                                       block_table.stride(0), splits)]
    vals += [ctypes.c_long(v) for v in (
        q.stride(0), q.stride(1),
        key_cache.stride(0), key_cache.stride(1), key_cache.stride(2),
        rel_logits.stride(0), rel_logits.stride(1),
        num_tokens * hq * _D, hq * _D, _D, num_tokens * hq, hq)]
    vals += [ctypes.c_int(v) for v in (hq * _D, hq)]
    vals += [ctypes.c_float(softmax_scale), ctypes.c_int(fp8),
             ctypes.c_int(out_bf), ctypes.c_int(gs_half)]
    rc = _launch(_fns[b"rel_attn_decode_kernel"],
                 (splits, hkv, num_reqs), (96, 1, 1), _DYN, vals)
    if rc != 0:
        _why = "decode launch rc=%d" % rc
        return False

    if splits > 1:
        cvals = [ptr(pa_p), ptr(pm_p), ptr(pl_p), ptr(out.data_ptr()),
                 ptr(gate_f.data_ptr()), ptr(sink_f.data_ptr())]
        cvals += [ctypes.c_int(v) for v in (num_tokens, hq, splits)]
        cvals += [ctypes.c_long(v) for v in (
            num_tokens * hq * _D, hq * _D, _D, num_tokens * hq, hq)]
        cvals += [ctypes.c_int(v) for v in (hq * _D, hq, out_bf, gs_half)]
        rc = _launch(_fns[b"rel_attn_combine_kernel"],
                     (num_tokens, hq, 1), (128, 1, 1), 0, cvals)
        if rc != 0:
            _why = "combine launch rc=%d" % rc
            return False
    if num_actual_tokens < num_tokens:
        out[num_actual_tokens:].zero_()
    _why = "ok"
    return True
