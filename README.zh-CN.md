# vLLM × Inkling 2 Mini（NVFP4 + MXFP8）在 2× 2080 Ti 上跑通

用 **vLLM** 在两张 **RTX 2080 Ti 22 GB**（Turing，sm_75）上运行
[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) 的
**官方量化权重**：24 个 MoE 层中 **20 层专家为 NVFP4**、**4 层为 MXFP8**，激活与 KV cache 走
FP16，TP=2。

上游 vLLM 仅支持 Hopper 及以上架构。本仓库即 sm_75 移植：补丁、启动配方、实测数据，以及
必须修掉的那个数值缺陷。

| | |
|---|---|
| 模型 | Inkling 2 Mini，`quant_method: modelopt`、`quant_algo: NVFP4` |
| 运行环境 | 2× RTX 2080 Ti 22 GB，150 W 上限，TP=2，8,192 上下文 |
| 性能 | decode 66.4 tok/s，prefill 约 1.7k tok/s（见[实测结果](#实测结果)） |
| 补丁规模 | 24 个文件、740 行 diff，无需重编译（wheel 自带 sm_75 cubin） |

### 实际跑的精度

| 组件 | 精度 |
|---|---|
| 专家权重，第 0–19 层（24 个 MoE 层中的 20 层） | **NVFP4** —— E2M1，block 16，FP8-E4M3 缩放 |
| 专家权重，第 20–23 层（4 层） | **MXFP8** —— E4M3，block 32，UE8M0 缩放 |
| 激活 / KV cache | **FP16**（`--dtype half`）—— Turing 没有 bf16 算术 |
| 注意力、归一化、dense 路径、嵌入、lm_head | checkpoint 中为 BF16，加载时转换 |
| 154 个循环控制器 / AttnRes 张量 | 按设计为 FP32（以 BF16 发布，加载时扩宽） |

即「FP4/FP8 量化专家 + FP16 计算」：4 bit 那一半正是专家 GEMM 必须走 Humming 的 NVFP4
kernel、而不能反量化成 bf16 的原因。

> English version: **[README.md](README.md)**

---

## 根因

`vllm/models/inkling2/nvidia/ops/activation.py` 的 `_situ` 以 bf16 专用位运算解包交错的
`(gate, up)` 两半：

```python
gate = (pairs << 16).to(tl.float32, bitcast=True)        # bf16 -> fp32
up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
```

该运算将 16 位值移至高位，按 float32 位型解释。仅在数据为 bfloat16 时成立；fp16 输入产生错误数值。

此 kernel 位于 Humming 专家分支的每 token 路径：

```
moe.py:  self.humming(x, ids, gammas, src2dst, ..., gate_cap, up_cap)
  -> ops/moe_sm90.py::swiglu()
       -> _swiglu_kernel
            -> _situ()
```

### 难以定位的原因

- 该处源码不含 `tl.bfloat16` 字样，全局 bf16→fp16 替换会遗漏。
- 各组件单独测试均通过：嵌入、RMSNorm、路由（id 与权重）、NVFP4 专家 GEMM（与参考实现误差 8.3e-4）、
  qkvr 前处理、相对注意力、AttnRes、`combine`。
- 输出保持语法与话题，可复述提示词，不呈现典型 kernel 失败特征；且对调度、CUDA graph、
  TP 并行度、batch size 均不敏感。

### 修复

```python
if X.dtype.element_ty == tl.bfloat16:
    gate = (pairs << 16).to(tl.float32, bitcast=True)
    up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
else:
    # fp16（sm75）：两半按 fp16 解包
    gate = (pairs & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    up   = ((pairs >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
```

输出舍入改为输入 dtype（`...to(X.dtype.element_ty).to(tl.float32)`），
`_swiglu_kernel` 写回改为 `values.to(Out.dtype.element_ty)`。

---

## 安装

本移植只针对 vLLM `0.35.0rc1.dev12+g5605981e2`（版本锁定的原因见「平台约束」）。

```bash
# 1. 在已有 torch / triton / humming-kernels 的 Python 3.12 环境里装 vLLM
pip install --no-deps --pre --index-url https://wheels.vllm.ai/nightly \
    "vllm==0.35.0rc1.dev12+g5605981e2"

# 2. 打上移植：24 个整文件替换
VLLM_DIR=$(python -c 'import vllm, os; print(os.path.dirname(vllm.__file__))')
VLLM_DIR="$VLLM_DIR" patches/apply.sh          # 或 patches/apply.sh --diff（用 sm75.diff）
```

`apply.sh` 最后会用 `patches/SHA256SUMS` 校验：这与下文所有数字的实测树逐字节一致。
**与原始 wheel 相比恰好 24 个文件不同**，全部在 `models/inkling*/` 与 `platforms/cuda.py` 内；
其余文件未改动，且无需重新编译（wheel 自带 sm_75 cubin）。

还没有 venv 的话，`scripts/setup_venv.sh` 会建一个，且不绑定主机：自动挑第一个能 `import torch`
的 Python ≥ 3.10（可用 `BASE_PY=...` 指定），默认建在 `<repo>/.venv`（可用 `VENV=...` 指定），
支持 `ISOLATED=1`（完全自包含）与 `DRY_RUN=1`（只打印计划）。

若 `pip` 解析到别的 vLLM 构建，补丁会带 fuzz 应用或直接失败：`0.34.0` 没有 `inkling2` 包，
`dev17` 进一步把 bf16 写死（内联 `cvt.rn.bf16.f32` PTX）。

---

## 实测结果

### 正确性

```
"What is the capital of France?"
  -> "The user asks a simple factual question: capital of France.
      Need answer accurately. France's capital is ..."

"What is 12+7?"  -> 19

视觉（112×112 纯色 PNG）：
  红色 -> "The image appears solid red"
  蓝色 -> "a solid blue square"
  绿色 -> "a solid green square"
```

### 测量条件

| 项 | 值 |
|---|---|
| 显卡 | 2× 2080 Ti，各 22 GB，sm_75，150 W 功耗上限 |
| 服务参数 | `--tensor-parallel-size 2 --dtype half --max-model-len 8192 --gpu-memory-utilization 0.90` |
| 软件 | vLLM `0.35.0rc1.dev12+g5605981e2`、torch 2.14.0+cu130、triton 3.8.0、humming-kernels 0.1.19 |
| Decode | 128 输出 token，`temperature=0`，`ignore_eos=true`，丢弃 1 次预热 |
| Prefill | `max_tokens=1`，同长度预热丢弃，计时请求使用另一段随机提示 |
| 基线 | 同机现网 `qwen3.8` TP=2 |

每次计时请求使用唯一随机提示词，前缀缓存不参与 prefill 计时。

### Decode

| 轮次 | token 数 | 耗时 | tok/s |
|---|---:|---:|---:|
| 1 | 128 | 1.95 s | 65.8 |
| 2 | 128 | 1.91 s | 66.9 |
| 3 | 128 | 1.92 s | 66.6 |
| | | 均值 | **66.4** |

基线 49–56 tok/s，提升约 20%。

### Prefill

| 提示 token 数 | 耗时 | tok/s | 基线（对应上下文） |
|---:|---:|---:|---|
| 1,506 | 0.865 s | 1,740 | 1,130 @4k |
| 3,042 | 2.049 s | 1,485 | 1,073 @12k |
| 5,787 | 4.489 s | 1,289 | 1,050 @24k |

### 长上下文 Decode

| 上下文 | 输出 token | 耗时 | tok/s |
|---:|---:|---:|---:|
| 5,674 | 128 | 2.21 s | 58.0 |

相对短上下文（66.4 tok/s）下降 13%，仍高于基线 49–56 tok/s。

### 并发

4 并发 × 64 token，128 token 提示：

| 并发数 | 聚合 tok/s | 单请求均耗时 | 成功 |
|---:|---:|---:|---:|
| 1 | 59.8 | 1.07 s | 1/1 |
| 4 | 141.3 | 1.80 s | 4/4 |

KV cache 为 12,828 token，8,192 上下文下并发上限 1.57×，因此更长的上下文无法并行。
未测量：DSpark 投机解码（全程关闭）。

### 复现

```bash
VENV=<装了 vLLM 的 venv> MODEL=<Inkling-2-Mini 目录> GPU=<两张卡> ./scripts/serve.sh
python scripts/bench.py --port 8002
python scripts/selfcheck.py --port 8002   # 正确性 + 视觉 + 速度门限，失败返回非零
```

所有参数都是环境变量，默认值可移植（`VENV` 未给时依次回退到 `<repo>/.venv`、`PATH` 上的
`vllm`；`GPU` 未给则不设置 `CUDA_VISIBLE_DEVICES`）。参考主机上用的是
`VENV=/home/ai/inkling2 MODEL=/home/ai/models/Inkling-2-Mini GPU=6,9`。

### 移植性

`patches/` 与 `scripts/` 中没有任何主机路径、用户名、venv 布局或 Python 小版本号的硬编码：

- `patches/apply.sh` 通过 `VLLM_DIR` 接收目标目录，可由 `python -c 'import vllm, ...'` 得出；
  `patches/SHA256SUMS` 里的路径相对于 vllm 包目录，不含绝对路径。
- `scripts/setup_venv.sh` 自动挑一个能 `import torch` 的 Python 3.12（`python3.12` → `python3` →
  `python`），默认在 `<repo>/.venv` 建环境，用 `sysconfig` 解析 site-packages 而不再假定
  `lib/python3.12/`，并支持 `ISOLATED=1`、`DRY_RUN=1`。
- `scripts/serve.sh` 按 `VENV` → `<repo>/.venv` → `PATH` 选择启动器，只有显式给 `GPU` 时才
  export `CUDA_VISIBLE_DEVICES`。
- 「依赖与约束」一节里的 `2× 2080 Ti`、`/home/ai/...`、`--dtype half` 描述的是**实测环境**，
  不是补丁本身的要求。

---

## 改动清单

共 **24 个文件**，全部位于 `models/inkling*/` 与 `platforms/cuda.py`。逐文件说明与取舍见
[FILE-NOTES.md](FILE-NOTES.md)；机械性替换的文件在该文件中单独标注。

| 位置 | 改动 |
|---|---|
| `models/inkling2/nvidia/ops/activation.py` | **根因**：`_situ` 正确解包 fp16 两半；输出按输入 dtype 舍入 |
| `models/inkling2/quant_config.py` | `get_min_capability()` 80 → 75；允许 `float16` 激活 |
| `platforms/cuda.py` | bf16 门控 `has_device_capability(80)` → `(75)` |
| `models/inkling/{nvidia,amd}/sconv_swa_attn.py` | `InklingConvState` 的 dtype 断言接受 fp16（该类被 `inkling2` 导入，属实际路径） |
| `models/inkling2/nvidia/ops/moe_sm90.py` | 计算 dtype 取自模型配置；`_swiglu_kernel` 写回按输出 dtype；`INKLING_DEBUG_NAN` 探针 |
| `models/inkling2/nvidia/ops/attention_sm90.py` | sm75 分块：`block_m ≤ 32`、`num_stages = 1`、`BLOCK_N = 64`（64 KiB 共享内存） |
| `models/inkling2/nvidia/model.py` | checkpoint 与参数 dtype 不一致时转换，而非报错 |
| `models/inkling2/nvidia/ops/vision.py` | `_bf16()` 改用整数 RNE 位运算；SDPA varlen 回退；像素 dtype 断言改为转换 |
| `models/inkling2/nvidia/vision.py` | 视觉塔改用 fp16 |
| `models/inkling2/nvidia/{loop,moe}.py` | 调试开关 `INKLING_LAYER_DBG`、`INKLING_FORCE_TRITON_MOE`（见 FILE-NOTES） |
| 其余 14 个文件 | `torch.bfloat16` / `tl.bfloat16` → `float16` 的机械替换 |

路由、专家、注意力、AttnRes、短卷积无需数值改动。

补丁文件内共有四个环境变量开关，默认全部不起作用：`INKLING_LAYER_DBG=1`（逐访问打印隐状态与
卷积缓存统计）、`INKLING_DEBUG_NAN=1`（专家输出单次探针）、`INKLING_SM75_DEBUG=1`（打印注意
力分块选择）。`INKLING_FORCE_TRITON_MOE=1` 在 sm75 上**不可用**（`moe_sm120.py` 需 sm_90+）。


---

## 已排除项

DSpark 投机解码、CUDA graph、专家 NaN（PR #62751；TP=2 下 `w2` 的 K=1152 已是 128 的倍数，
不触发 padding）、`vocab_parallel_embedding`、`rms_norm` / `fused_add_rms_norm` / `silu_and_mul`、
fp16 溢出（最大权重 2688）、lm_head 初始化、注意力（单 token 提示可证伪）、fp32 循环控制器、
聊天模板、缺失 sm75 kernel（`CUDA_LAUNCH_BLOCKING=1` 无报错）、专家路由（id 与权重一致）、
NVFP4 专家 GEMM（8.3e-4）、TP 切分（TP=1 同样出错）、自定义 all-reduce、卷积缓存混叠、
`--language-model-only`、调度与批处理参数。

fp16 本身不是问题：其尾数为 10 位，bf16 为 7 位。问题在于代码假设了 bf16 的位布局。

---

## 仓库结构

```
patches/vllm/...        被替换的 24 个文件，镜像 site-packages/vllm/
patches/sm75.diff       同一批改动的统一 diff（-p1）
patches/SHA256SUMS      实测环境的文件哈希
patches/apply.sh        拷入或打补丁，并自动校验
scripts/setup_venv.sh   创建 venv
scripts/serve.sh        启动配方
scripts/bench.py        decode / prefill / 视觉 / 并发基准
scripts/selfcheck.py    通过/失败判定：正确性、视觉、decode 下限
docs/progress-log.md    原始调试记录（第 1–18 轮）
FILE-NOTES.md           逐文件改动清单与「刻意不改」清单
```

两条路径结果一致：

```bash
VLLM_DIR=<venv>/lib/python3.12/site-packages/vllm patches/apply.sh          # 整文件替换
VLLM_DIR=<venv>/lib/python3.12/site-packages/vllm patches/apply.sh --diff   # 统一 diff
```

`sm75.diff` 以 upstream 提交 `5605981e2`（即版本号中的 `g` 后缀）为基线生成，且可往返：
原始树 + diff 与实测树逐字节相同。

### 补丁集的来源与校验

1. wheel 自带的 `RECORD` 记录了全部 10,619 个文件的 sha256。对实测树重新计算后，**恰好 24 个
   文件不匹配**——补丁集就是这张表，不是靠读 diff 挑出来的。
2. 原始基线由 upstream 提交 `5605981e2` 重建（该日期的 nightly 已从 `wheels.vllm.ai` 下架），
   24 个文件在作为 diff 基线之前逐一与 `RECORD` 哈希比对通过。
3. `patches/sm75.diff` 已用 `patch -p1` 打到该基线上，再与实测树逐文件 `cmp`：24 个全部一致，
   共 740 行 diff。
4. `patches/SHA256SUMS` 固定实测树，`apply.sh` 可据此证明重装结果与测数字时是同一份代码。

---

## 依赖与约束

### 参考环境非自包含

参考环境复用已有的 torch 安装，未重新安装约 4 GB 依赖：

```
/home/ai/inkling2/                      <- 仅 16 个条目
  vllm 0.35.0rc1.dev12+g5605981e2
  transformers 5.22.2                    （覆盖基础环境的同名包）
  pip、pytest
  _hq_deps.pth  ->  /home/ai/hq-venv/lib/python3.12/site-packages
```

其余依赖经此 `.pth` 继承：

| 包 | 版本 | 来源 |
|---|---|---|
| torch | 2.14.0 | 基础环境 |
| triton | 3.8.0 | 基础环境 |
| humming-kernels | 0.1.19 | 基础环境 |
| tokenizers | 0.23.3 | 基础环境 |
| flashinfer | 0.7.2.post1 | 基础环境 |
| xgrammar | 0.2.8 | 基础环境 |
| numpy / safetensors | 2.3.5 / 0.8.0 | 基础环境 |

后果：

1. 本文性能数字绑定此版本组合。基础环境升级会静默改变行为，改动后需重跑基准。
2. `pip list` 不反映 vLLM 实际导入的包（`transformers` 被覆盖）。
3. 干净机器上新建的 venv 需先安装上述包才能使用。

自包含安装：

```bash
pip install torch==2.14.0 triton==3.8.0 humming-kernels==0.1.19 tokenizers==0.23.3 \
            flashinfer-python==0.7.2.post1 xgrammar==0.2.8 numpy==2.3.5 safetensors==0.8.0
rm "$VENV/lib/python3.12/site-packages/_hq_deps.pth"
```

本次测量未在隔离 venv 下进行，该路径未经实测。

### 基础环境内容

基础环境与另一生产模型共用。对各继承包按其 `RECORD` 哈希（每个 `.py` 的 `sha256`）校验：

| 包 | 版本 | 完整性 | 本移植是否使用 |
|---|---|---|---|
| torch | 2.14.0 | 干净，2438 文件 | 是 |
| triton | 3.8.0 | 干净，140 文件 | 是 |
| humming-kernels | 0.1.19 | 干净，77 文件 | 是 |
| flashinfer-python | 0.7.2.post1 | 干净，3240 文件 | 是 |
| xgrammar | 0.2.8 | 干净，34 文件 | 是 |
| tokenizers / numpy / safetensors | 0.23.3 / 2.3.5 / 0.8.0 | 干净 | 是 |
| vllm | 0.33.0 | 3231 个 `.py` 中 66 个被修改 | 否，被遮蔽 |
| tokenspeed-triton | 3.9.10.post20261028 | 干净，138 文件 | 否，独立模块名 |

1. 基础环境含社区补丁版 vLLM 0.33.0（HyperQwen 补丁集，66 个文件，集中于
   `entrypoints/openai/`、`config/speculative.py`、`_custom_ops.py`），面向 `Qwen3.8-27B-FP8`。
   本移植不使用它：`inkling2` 的 vLLM dev12 在 `sys.path` 中优先，`vllm.__version__` 报告
   `0.35.0rc1.dev12`。删除本地 vllm 会回退至 0.33.0，本文数字随之失效。
2. `tokenspeed-triton` 为 TokenSpeed 的 vendor Triton 发行版
   （上游 [triton-lang/triton](https://github.com/triton-lang/triton/)），模块名为
   `tokenspeed_triton`，不遮蔽 `triton` 3.8.0。测量使用官方 3.8.0。

其余包与官方发行版逐字节一致，移植的数值行为可完全归因于 `patches/` 目录。

### 平台约束

- vLLM 版本锁定 `0.35.0rc1.dev12+g5605981e2`。`0.34.0` 不含 `inkling2` 模型包；
  `dev17` 进一步硬编码 bf16（内联 `cvt.rn.bf16.f32` PTX）。升级需重新移植。
- Turing 无 bf16 算术 PTX，共享内存 64 KiB。bf16 读写可用，可做「bf16 存储 + fp32 计算」移植。
- TP=1 不可行：19.5 GB 权重加 CUDA graph 后，22 GB 卡无 KV cache 可用。TP=2 为最低要求。
- FlashAttention 2 与 `inkling2_conv_mix` 在 sm_90 以下不可用；vLLM 自动回退至
  `short_conv` + `attn_res` 与普通 all-reduce。

---

## 社区参考

### 参考移植

**[snailbrainx/inkling-2-mini-sm80](https://github.com/snailbrainx/inkling-2-mini-sm80)** ——
Ampere（sm_80）上的 Inkling 2 Mini，基于 `vllm/vllm-openai:inkling-2-mini` 镜像。

提供的信息：双卡需 `--disable-custom-all-reduce`；以 `--language-model-only` 验证；
短卷积状态存于 48 个分页缓存；融合 conv/mix kernel 需 sm_90 以上；`CONV_TAIL` 优化及
「试过但无收益」清单。

该移植面向 64 GB GA100 与 bf16，针对另一 vLLM 构建，本仓库未复制其代码；
沿用的思路是在 wheel 之上整文件替换，不改动 `nvidia` 以外的代码。

### vLLM 上游

| 参考 | 内容 | 是否采用 |
|---|---|---|
| [PR #55078](https://github.com/vllm-project/vllm/pull/55078) —— 复用 ROCm kernel 支持 Ampere/Ada | 确认 sm8x 可行，Triton 路径可移植 | 否：本版无 `inkling2/amd/` 包 |
| [PR #69165](https://github.com/vllm-project/vllm/pull/69165) —— Inkling 2 支持 SM80/86/89 | Ampere 启用 PR | 仅作背景 |
| [PR #70581](https://github.com/vllm-project/vllm/pull/70581) —— Ampere/Ada FP8 KV cache | sm_89 以下缺原生 `fp8e4nv`，需软件编码 | 印证自行编写编码器的做法 |
| [PR #62751](https://github.com/vllm-project/vllm/pull/62751) —— MX 分组缩放在 K padding 时产生 NaN | NaN 排查的首要假设 | 已排除。TP=2 下 `w2` 的 K=1152 为 128 倍数，不触发 padding。初次探针按层去重而漏检 `w2`，探针需按投影去重 |
| `vllm.models.inkling2.nvidia.attention` API 文档 | sm_120 以下 KV cache dtype 仅接受 `auto`/`bfloat16` | 背景 |

### 模型与 kernel 生态

| 参考 | 内容 | 是否采用 |
|---|---|---|
| [omlx PR #5586](https://github.com/jundot/omlx/pull/5586) | 循环控制器以 BF16 发布、加载时扩宽至 FP32；AttnRes 在 fp32 计算 | 是。确认 checkpoint 中 154 个 fp32 张量为有意设计，据此收窄 dtype 转换补丁范围 |
| [Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4](https://huggingface.co/Ar4ikov/Inkling-2-Mini-AWQ-W4A16-ASYM-INT4) | 原版 NVFP4/MXFP8 专家仅能在 Hopper/Blackwell 原生运行 | 背景。Turing 上的 ≥8bit 属回退路径 |
| [humming-kernels（PyPI）](https://pypi.org/project/humming-kernels/) | `humming/tune/sm75.py` 表明 SM75 为受支持目标；0.1.17 修复 SM86 的 FP32 累加调度与 fp16 累加偏置重复相加 | 是。据此对专家 GEMM 做参考比对而非绕过 |

### 未覆盖部分

该故障无公开记录。症状为流畅、切题、确定性错误输出，且各 kernel 单独测试通过，
成因是假设 bf16 的位运算（`pairs << 16` 重解释为 `f32`）；源码该处不含 `bfloat16` 字样，
全局 dtype 替换无法定位。

排查同类问题使用以下关键词，而非 `bfloat16`：

```
bitcast\s*=.*True      << 16       & 0xFFFF0000      uint32
```

---

## 致谢

Thinking Machines（模型）。vLLM 项目。snailbrainx 的 sm_80 移植。

## 许可

**Apache-2.0** —— 见 [LICENSE](LICENSE) 与 [NOTICE](NOTICE)。

这是本仓库在法律上可用的**最宽松**协议，而非可选项：其中 24 个文件是 vLLM（Apache-2.0）的修改
副本，Apache-2.0 第 4 条要求再分发衍生作品时保留该协议与声明。模型权重
（[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)）同样
是 Apache-2.0，本仓库不包含权重。

Apache-2.0 属宽松许可、非 copyleft：允许商用、修改、再分发与再许可，并附带专利授权；条件只是
保留协议文本并声明改动。改动清单见 [FILE-NOTES.md](FILE-NOTES.md) 与 `patches/sm75.diff`，
vLLM 文件中的 SPDX 头保留。

