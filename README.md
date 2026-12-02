# vLLM × Inkling 2 Mini (NVFP4 + MXFP8) on 2× 2080 Ti

Run [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) —
the official **quantized** checkpoint — with **vLLM** on two **RTX 2080 Ti 22 GB** (Turing, sm_75):
**NVFP4** expert weights on 20 of 24 MoE layers, **MXFP8** on the other 4, FP16 activations, TP=2.

Upstream vLLM supports this model on Hopper and newer only. This repository is the sm_75 port:
patches, launch recipe, measurements, and the defect that had to be fixed for correct output.

| | |
|---|---|
| Model | Inkling 2 Mini, `quant_method: modelopt`, `quant_algo: NVFP4` |
| Runs on | 2× RTX 2080 Ti 22 GB, 150 W cap, TP=2, 8,192 context |
| Output | 66.4 tok/s decode, ~1.7k tok/s prefill (see [Results](#results)) |
| Patch size | 24 files, 740 diff lines, no rebuild (wheel ships sm_75 cubins) |

### What precision actually runs

| Component | Precision |
|---|---|
| Expert weights, layers 0–19 (20 of 24 MoE layers) | **NVFP4** — E2M1, block 16, FP8-E4M3 scales |
| Expert weights, layers 20–23 (4 layers) | **MXFP8** — E4M3, block 32, UE8M0 scales |
| Activations, KV cache | **FP16** (`--dtype half`) — Turing has no bf16 arithmetic |
| Attention, norms, dense paths, embeddings, lm_head | BF16 checkpoint tensors, cast at load |
| 154 loop-controller / AttnRes tensors | FP32 by design (published BF16, widened at load) |

So "FP4/FP8 quantized experts, FP16 compute": the 4-bit half is why the expert GEMM has to run
through Humming's NVFP4 kernels rather than a dequantise-to-bf16 path.

> 中文版：**[README.zh-CN.md](README.zh-CN.md)**

---

## Root cause

`vllm/models/inkling2/nvidia/ops/activation.py::_situ` unpacks the interleaved `(gate, up)` halves
with a bf16-specific bit operation:

```python
gate = (pairs << 16).to(tl.float32, bitcast=True)        # bf16 -> fp32
up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
```

This moves 16 bits into the high half and reinterprets the word as float32. It is valid only for
bfloat16 payloads; float16 input produces incorrect values.

The kernel is on the per-token path of the Humming expert branch:

```
moe.py:  self.humming(x, ids, gammas, src2dst, ..., gate_cap, up_cap)
  -> ops/moe_sm90.py::swiglu()
       -> _swiglu_kernel
            -> _situ()
```

### Why it is hard to locate

- The source at that site contains no `tl.bfloat16`, so a global bf16→fp16 replacement misses it.
- Every component passes individually: embeddings, RMSNorm, routing (ids and weights), the NVFP4
  expert GEMM (8.3e-4 vs reference), qkvr prep, relative attention, AttnRes, `combine`.
- Output remains grammatical and on-topic and reproduces the prompt, so it does not present as a
  kernel failure. It is also insensitive to scheduling, CUDA graphs, TP degree, and batch size.

### Fix

```python
if X.dtype.element_ty == tl.bfloat16:
    gate = (pairs << 16).to(tl.float32, bitcast=True)
    up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
else:
    # fp16 (sm75): unpack both halves as fp16
    gate = (pairs & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    up   = ((pairs >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
```

Output rounding uses the input dtype (`...to(X.dtype.element_ty).to(tl.float32)`); the
`_swiglu_kernel` store uses `values.to(Out.dtype.element_ty)`.

---

## Install

The port targets vLLM `0.35.0rc1.dev12+g5605981e2` exactly (see *Platform constraints* for why the
version is pinned).

```bash
# 1. vLLM, into a Python 3.12 env that already has torch / triton / humming-kernels
pip install --no-deps --pre --index-url https://wheels.vllm.ai/nightly \
    "vllm==0.35.0rc1.dev12+g5605981e2"

# 2. the port: 24 complete replacement files
VLLM_DIR=$(python -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
VLLM_DIR="$VLLM_DIR" patches/apply.sh          # or: patches/apply.sh --diff (uses sm75.diff)
```

`apply.sh` ends with a check against `patches/SHA256SUMS`, which pins the exact bytes every number
below was measured on. **Exactly 24 files differ from the pristine wheel**, all of them under
`models/inkling*/` plus the single gate in `platforms/cuda.py`. Nothing else is patched, and no
source build is needed — the wheel ships `sm_75` cubins.

No venv yet? `scripts/setup_venv.sh` builds one and is host-agnostic: it probes for the first
Python ≥ 3.10 that can `import torch` (override with `BASE_PY=...`), creates `<repo>/.venv`
(override with `VENV=...`), and supports `ISOLATED=1` (self-contained install) and `DRY_RUN=1`
(print the plan only).

If `pip` resolves a different vLLM build the patch applies with fuzz or fails outright: `0.34.0`
has no `inkling2` package, and `dev17` hard-codes bf16 further (inline `cvt.rn.bf16.f32` PTX).

---

## Results

### Correctness

```
"What is the capital of France?"
  -> "The user asks a simple factual question: capital of France.
      Need answer accurately. France's capital is ..."

"What is 12+7?"  -> 19

Vision (112×112 solid PNG):
  red   -> "The image appears solid red"
  blue  -> "a solid blue square"
  green -> "a solid green square"
```

### Measurement conditions

| | |
|---|---|
| GPU | 2× 2080 Ti, 22 GB each, sm_75, 150 W power cap |
| Serving | `--tensor-parallel-size 2 --dtype half --max-model-len 8192 --gpu-memory-utilization 0.90` |
| Software | vLLM `0.35.0rc1.dev12+g5605981e2`, torch 2.14.0+cu130, triton 3.8.0, humming-kernels 0.1.19 |
| Decode | 128 completion tokens, `temperature=0`, `ignore_eos=true`, one warm-up discarded |
| Prefill | `max_tokens=1`, same-length warm-up discarded, timed run uses a different random prompt |
| Baseline | production `qwen3.8` TP=2 on the same host |

Each timed request uses a unique random prompt, so prefix caching does not enter the prefill figures.

### Decode

| Run | Tokens | Wall time | tok/s |
|---|---:|---:|---:|
| 1 | 128 | 1.95 s | 65.8 |
| 2 | 128 | 1.91 s | 66.9 |
| 3 | 128 | 1.92 s | 66.6 |
| | | mean | **66.4** |

Baseline 49–56 tok/s; approximately +20 %.

### Prefill

| Prompt tokens | Wall time | tok/s | Baseline (context) |
|---:|---:|---:|---|
| 1,506 | 0.865 s | 1,740 | 1,130 @4k |
| 3,042 | 2.049 s | 1,485 | 1,073 @12k |
| 5,787 | 4.489 s | 1,289 | 1,050 @24k |

### Decode at long context

| Context | Output tokens | Wall time | tok/s |
|---:|---:|---:|---:|
| 5,674 | 128 | 2.21 s | 58.0 |

13 % below the short-context figure (66.4 tok/s), still above the 49–56 tok/s baseline.

### Concurrency

4 parallel requests × 64 tokens, 128-token prompts:

| Concurrent | Aggregate tok/s | Mean per request | Succeeded |
|---:|---:|---:|---:|
| 1 | 59.8 | 1.07 s | 1/1 |
| 4 | 141.3 | 1.80 s | 4/4 |

The KV cache holds 12,828 tokens, so concurrency at 8,192-token context is limited to 1.57×.
DSpark speculative decoding is untested (disabled throughout).

### Reproduce

```bash
VENV=<venv with vLLM> MODEL=<Inkling-2-Mini dir> GPU=<two cards> ./scripts/serve.sh
python scripts/bench.py --port 8002
python scripts/selfcheck.py --port 8002   # correctness + vision + speed gate, exits non-zero on failure
```

Every knob is an environment variable with a portable default (`VENV` falls back to `<repo>/.venv`
then `vllm` on `PATH`; `GPU` unset means "all visible cards"). On the reference host these were
`VENV=/home/ai/inkling2 MODEL=/home/ai/models/Inkling-2-Mini GPU=6,9`.

### Portability

Nothing in `patches/` or `scripts/` hardcodes a host path, a user name, a virtualenv layout or a
Python minor version:

- `patches/apply.sh` takes `VLLM_DIR` and resolves it from `python -c 'import vllm, ...'`;
  `patches/SHA256SUMS` uses paths relative to the package directory.
- `scripts/setup_venv.sh` auto-detects a Python 3.12 that can `import torch` (`python3.12` →
  `python3` → `python`), creates `<repo>/.venv` unless told otherwise, resolves site-packages via
  `sysconfig` instead of assuming `lib/python3.12/`, and supports `ISOLATED=1` / `DRY_RUN=1`.
- `scripts/serve.sh` decides the launcher from `VENV` → `<repo>/.venv` → `PATH`, and only exports
  `CUDA_VISIBLE_DEVICES` when `GPU` is set.
- The `2× 2080 Ti`, `/home/ai/...` and `--dtype half` specifics quoted under *Dependencies and
  constraints* describe the **measured** environment, not a requirement of the patch itself.

---

## Changes

24 files, all under `models/inkling*/` plus `platforms/cuda.py`. Per-file detail and the reasoning
for each is in [FILE-NOTES.md](FILE-NOTES.md); the mechanical ones are marked there.

| Location | Change |
|---|---|
| `models/inkling2/nvidia/ops/activation.py` | **root cause**: `_situ` unpacks fp16 halves correctly; output rounds to the input dtype |
| `models/inkling2/quant_config.py` | `get_min_capability()` 80 → 75; `float16` activations allowed |
| `platforms/cuda.py` | bf16 device gate `has_device_capability(80)` → `(75)` |
| `models/inkling/{nvidia,amd}/sconv_swa_attn.py` | `InklingConvState` dtype assert admits fp16 (this class is imported by `inkling2`, so it is on the live path) |
| `models/inkling2/nvidia/ops/moe_sm90.py` | compute dtype read from the model config; `_swiglu_kernel` store is dtype-driven; `INKLING_DEBUG_NAN` probe |
| `models/inkling2/nvidia/ops/attention_sm90.py` | sm75 tiles: `block_m ≤ 32`, `num_stages = 1`, `BLOCK_N = 64` (64 KiB smem) |
| `models/inkling2/nvidia/model.py` | checkpoint tensors are cast to the parameter dtype instead of raising |
| `models/inkling2/nvidia/ops/vision.py` | `_bf16()` via integer RNE bit ops; SDPA varlen fallback; pixel dtype assert relaxed to a cast |
| `models/inkling2/nvidia/vision.py` | fp16 vision tower |
| `models/inkling2/nvidia/{loop,moe}.py` | debug switches `INKLING_LAYER_DBG`, `INKLING_FORCE_TRITON_MOE` (documented in FILE-NOTES) |
| 14 further files | mechanical `torch.bfloat16` / `tl.bfloat16` → `float16` |

Routing, experts, attention, AttnRes, and short conv required no numerical change.

Three environment variables exist in the patched files — `INKLING_LAYER_DBG=1` (per-visit hidden
state / conv-cache stats), `INKLING_DEBUG_NAN=1` (one-shot expert output probe),
`INKLING_SM75_DEBUG=1` (attention tile choice). They are inert unless set.
`INKLING_FORCE_TRITON_MOE=1` does **not** work on sm75 (`moe_sm120.py` needs sm_90+).

---

## Ruled out

DSpark speculative decoding; CUDA graphs; expert NaN (PR #62751 — under TP=2, `w2` has K=1152,
already a multiple of 128, so no padding occurs); `vocab_parallel_embedding`; `rms_norm`,
`fused_add_rms_norm`, `silu_and_mul`; fp16 overflow (max weight 2688); lm_head initialisation;
attention (disproved by single-token prompts); fp32 loop controllers; chat template; missing sm75
cubins (`CUDA_LAUNCH_BLOCKING=1` clean); expert routing (ids and weights exact); the NVFP4 expert
GEMM (8.3e-4); TP sharding (TP=1 fails identically); custom all-reduce; conv-cache aliasing;
`--language-model-only`; batch and scheduler settings.

fp16 is not the problem: it has 10 mantissa bits against bf16's 7. The problem was code assuming
bf16 layout while the model ran in fp16.

---

## Layout

```
patches/vllm/...        the 24 replaced files, mirroring site-packages/vllm/
patches/sm75.diff       the same changes as one unified diff (-p1)
patches/SHA256SUMS      hashes of the exact files measured below
patches/apply.sh        copy or patch them in, then verify
scripts/setup_venv.sh   build the venv
scripts/serve.sh        launch recipe
scripts/bench.py        decode / prefill / vision / concurrency benchmark
scripts/selfcheck.py    pass/fail gate: correctness, vision, decode floor
docs/progress-log.md    the raw debugging record (rounds 1–18)
FILE-NOTES.md           per-file change list and what was deliberately left alone
```

Both routes produce the same tree:

```bash
VLLM_DIR=<venv>/lib/python3.12/site-packages/vllm patches/apply.sh          # whole files
VLLM_DIR=<venv>/lib/python3.12/site-packages/vllm patches/apply.sh --diff   # unified diff
```

`sm75.diff` was generated against upstream commit `5605981e2` (the `g` suffix of the version
string) and round-trips: pristine + diff reproduces the tested tree byte-for-byte.

### Provenance of the patch set

1. The wheel's own `RECORD` lists a sha256 for all 10,619 installed files. Re-hashing the live tree
   against it gives **exactly 24 mismatches** — the patch set below is that list, not a selection
   made by reading diffs.
2. The pristine side was rebuilt from upstream commit `5605981e2` (nightlies of that date are no
   longer served by `wheels.vllm.ai`), and every one of the 24 files was checked against its
   `RECORD` hash before being used as a diff base.
3. `patches/sm75.diff` was verified by applying it to that baseline with `patch -p1` and comparing
   the result to the live tree: all 24 files identical, 740 diff lines.
4. `patches/SHA256SUMS` pins the tested tree, so `apply.sh` can prove a reinstallation is the same
   build the numbers came from.

---

## Dependencies and constraints

### The venv is not self-contained

The reference environment reuses an existing torch install rather than reinstalling ~4 GB:

```
/home/ai/inkling2/                      <- 16 entries
  vllm 0.35.0rc1.dev12+g5605981e2
  transformers 5.22.2                    (shadows the base env's version)
  pip, pytest
  _hq_deps.pth  ->  /home/ai/hq-venv/lib/python3.12/site-packages
```

Inherited through that `.pth`:

| Package | Version | Source |
|---|---|---|
| torch | 2.14.0 | base env |
| triton | 3.8.0 | base env |
| humming-kernels | 0.1.19 | base env |
| tokenizers | 0.23.3 | base env |
| flashinfer | 0.7.2.post1 | base env |
| xgrammar | 0.2.8 | base env |
| numpy / safetensors | 2.3.5 / 0.8.0 | base env |

Consequences:

1. The figures above are tied to this version set. A base-env upgrade changes behaviour silently;
   re-run the benchmark afterwards.
2. `pip list` does not describe what vLLM imports (`transformers` is shadowed).
3. A venv created on a clean machine needs these packages installed first.

Self-contained installation:

```bash
pip install torch==2.14.0 triton==3.8.0 humming-kernels==0.1.19 tokenizers==0.23.3 \
            flashinfer-python==0.7.2.post1 xgrammar==0.2.8 numpy==2.3.5 safetensors==0.8.0
rm "$VENV/lib/python3.12/site-packages/_hq_deps.pth"
```

The measurements were not taken against an isolated venv; that path is untested.

### Base environment contents

The base environment is shared with another production model. Each inherited package was verified
against its own `RECORD` hashes (`sha256` over every `.py` in the wheel):

| Package | Version | Integrity | Used here |
|---|---|---|---|
| torch | 2.14.0 | clean, 2438 files | yes |
| triton | 3.8.0 | clean, 140 files | yes |
| humming-kernels | 0.1.19 | clean, 77 files | yes |
| flashinfer-python | 0.7.2.post1 | clean, 3240 files | yes |
| xgrammar | 0.2.8 | clean, 34 files | yes |
| tokenizers / numpy / safetensors | 0.23.3 / 2.3.5 / 0.8.0 | clean | yes |
| vllm | 0.33.0 | 66 of 3231 `.py` files modified | no, shadowed |
| tokenspeed-triton | 3.9.10.post20261028 | clean, 138 files | no, separate module |

1. The base environment holds a community-patched vLLM 0.33.0 (the *HyperQwen* patch set, 66 files,
   mostly under `entrypoints/openai/`, `config/speculative.py`, `_custom_ops.py`) for
   `Qwen3.8-27B-FP8`. This port does not use it: `inkling2`'s vLLM dev12 precedes it on `sys.path`
   and `vllm.__version__` reports `0.35.0rc1.dev12`. Removing the local vllm falls back to 0.33.0
   and invalidates every figure above.
2. `tokenspeed-triton` is a vendor Triton release for TokenSpeed
   (upstream [triton-lang/triton](https://github.com/triton-lang/triton/)) installed as the module
   `tokenspeed_triton`; it does not shadow `triton` 3.8.0. Measurements used stock 3.8.0.

All other packages are byte-identical to their published releases, so the numerical behaviour of
this port is attributable to `patches/` alone.

### Platform constraints

- vLLM version is pinned to `0.35.0rc1.dev12+g5605981e2`. `0.34.0` has no `inkling2` model package;
  `dev17` hard-codes bf16 further (inline `cvt.rn.bf16.f32` PTX). Upgrading requires re-porting.
- Turing has no bf16 arithmetic PTX and 64 KiB of shared memory. bf16 load/store works, so a
  bf16-storage / fp32-compute port is possible.
- TP=1 is not viable: a 19.5 GB checkpoint plus CUDA graphs leaves no KV cache on a 22 GB card.
  TP=2 is the minimum.
- FlashAttention 2 and `inkling2_conv_mix` are unavailable below sm_90; vLLM falls back to
  `short_conv` + `attn_res` and plain all-reduce.

---

## Community references

### Reference port

**[snailbrainx/inkling-2-mini-sm80](https://github.com/snailbrainx/inkling-2-mini-sm80)** —
Inkling 2 Mini on Ampere (sm_80), built on `vllm/vllm-openai:inkling-2-mini`.

Established that two GPUs need `--disable-custom-all-reduce`; that the port was validated with
`--language-model-only`; that short-conv state lives in 48 paged caches; that the fused conv/mix
kernels require sm_90+; and provided the `CONV_TAIL` work plus a "tried, no gain" list.

It targets a 64 GB GA100, bf16, and a different vLLM build. No code is copied from it; the
approach retained here is whole-file replacement over a wheel without touching code outside `nvidia`.

### vLLM upstream

| Reference | Content | Applied |
|---|---|---|
| [PR #55078](https://github.com/vllm-project/vllm/pull/55078) — Ampere/Ada via the ROCm kernels | Establishes sm8x feasibility; the Triton path is the portable one | No: this build has no `inkling2/amd/` |
| [PR #69165](https://github.com/vllm-project/vllm/pull/69165) — Inkling 2 on SM80/86/89 | Ampere enablement | Background |
| [PR #70581](https://github.com/vllm-project/vllm/pull/70581) — FP8 KV cache on Ampere/Ada | Below sm_89 Triton lacks native `fp8e4nv`; software encoder required | Confirms the hand-written encoder approach |
| [PR #62751](https://github.com/vllm-project/vllm/pull/62751) — MX group scales produce NaN when K is padded | Primary NaN hypothesis | Ruled out: under TP=2, `w2` has K=1152, a multiple of 128, so no padding. The first probe deduplicated per layer rather than per projection and missed `w2` |
| `vllm.models.inkling2.nvidia.attention` API docs | Below sm_120 the KV-cache dtype gate admits only `auto`/`bfloat16` | Background |

### Model and kernel ecosystem

| Reference | Content | Applied |
|---|---|---|
| [omlx PR #5586](https://github.com/jundot/omlx/pull/5586) | Loop controllers are published in BF16 and widened to FP32 at load; AttnRes computes in fp32 | Yes: confirmed the 154 fp32 tensors are intentional and scoped the dtype-cast patch around them |
| [Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4) | The released NVFP4/MXFP8 experts run natively only on Hopper/Blackwell | Background: ≥8-bit on Turing is a fallback path |
| [humming-kernels (PyPI)](https://pypi.org/project/humming-kernels/) | `humming/tune/sm75.py` indicates SM75 is supported; 0.1.17 fixes SM86 FP32-accum scheduling and an fp16-accum double bias add | Yes: this justified testing the expert GEMM against a reference rather than bypassing it |

### Not covered elsewhere

This failure has no public report. Output is fluent, on-topic, deterministic and wrong while every
kernel passes its own tests; the cause is a bit operation that assumes bf16
(`pairs << 16` reinterpreted as `f32`), at a site where `bfloat16` never appears, so no global dtype
sweep finds it.

For related defects, search for these rather than `bfloat16`:

```
bitcast\s*=.*True      << 16       & 0xFFFF0000      uint32
```

---

## Credits

Thinking Machines (model). The vLLM project. snailbrainx's sm_80 port.

## License

**Apache-2.0** — see [LICENSE](LICENSE) and [NOTICE](NOTICE).

This is the most permissive license available to this repository, not merely a choice: 24 of its
files are modified copies of vLLM (Apache-2.0), and Apache-2.0 §4 requires redistributed
derivatives to keep that license and its notices. The model weights
([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)) are also
Apache-2.0 and are not redistributed here.

Apache-2.0 is permissive, not copyleft: commercial use, modification, redistribution and
sublicensing are all allowed, with a patent grant, on condition of keeping the license text and
stating changes. The changes are documented in [FILE-NOTES.md](FILE-NOTES.md) and
`patches/sm75.diff`; SPDX headers in the vLLM files are retained.
