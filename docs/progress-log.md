# Inkling 2 Mini @ 2×2080 Ti (sm75) — 进度与续作说明

时间：2026-12-02。状态：**未跑通**，但阻塞链已全部定位，且有成熟模板可循。

> **发布版说明**：本文件是按时间推进的原始调试记录，保留每一步的失败、弯路与错误判断。
> 开头几节的「未跑通 / 阻塞」是最初状态；**Round 18（第二十一节）定位并修复了根因**，
> 最终结论、补丁清单与性能数字见 [../README.md](../README.md) 和 [../FILE-NOTES.md](../FILE-NOTES.md)。
> 文中「生产」指同一台机器上另一套在跑的服务，与本次移植无关，出现的内部分工与 GPU 编号
> 仅为复述排查过程所需；文中未包含任何凭据。

## 一、已完成

| 项 | 结果 |
|---|---|
| GPU 让出 | `qwen3.8` 缩到 3 副本（0,1)(3,7)(4,5)，**(6,9) 空闲** |
| 官方权重 | `/home/ai/models/Inkling-2-Mini` 19.5GB，全部文件经 ModelScope 按精确字节校验 |
| 独立 venv | `/home/ai/inkling2`：torch 2.14.0+cu130、transformers 5.20.2、xgrammar 0.2.8 |
| vLLM | **nightly 0.35.0rc1.dev12**（`wheels.vllm.ai/nightly` 可达），含 `inkling2_loop` 注册 |
| 算子 | wheel 自带 `_C` / `_moe_C` **sm_75 cubin**（无需自编译，绕开 GCC≥13 与 FetchContent） |
| 网络 | HF 直连不通；**ModelScope 14MB/s**、hf-mirror 2.4MB/s、PyPI/tuna 可用、codeload 可达但仅 ~27KB/s |
| 社区模板 | `/home/ai/src/patches/ink-sm80`（snailbrainx/inkling-2-mini-sm80）完整 sm80 移植 |

## 二、已打的补丁（均在 `/home/ai/inkling2/lib/python3.12/site-packages/vllm/`）

1. `models/inkling2/quant_config.py`：`get_min_capability` 80→75；`get_supported_act_dtypes` 增加 float16
2. `platforms/cuda.py`：bf16 capability 门槛 80→75（后可回退，实际用 fp16）
3. `models/inkling/{amd,nvidia}/sconv_swa_attn.py`：sconv dtype 断言接受 float16
4. `models/inkling2/nvidia/model.py`：checkpoint dtype 不一致时改为 `weight.to(param.dtype)` 转换

## 三、当前卡点（精确）

```
models/inkling2/nvidia/ops/moe_sm90.py:222  get_heuristics_config(...)
  -> humming/tune/base.py:532  assert a_dtype in cls.b16_allowed_dtypes
```

根因：`moe_sm90.py` 在准备 Humming 张量时**硬编码 `torch_dtype=torch.bfloat16`**，而 Turing 只能用 fp16
（`humming/tune/sm75.py` 存在，`b16_allowed_dtypes=[float16]`，说明 Humming 本身支持 sm75）。

## 四、下一步（按优先级）

1. **套用 sm80 仓库的整套 patched 文件**覆盖 `vllm/models/inkling2/**`：
   `patches/vllm/models/inkling2/{speculator,quant_config}.py`
   `patches/vllm/models/inkling2/nvidia/{dspark,model,loop,moe,attention}.py`
   `patches/vllm/models/inkling2/nvidia/ops/{gemv,conv_mix,attention_sm90,moe_sm90,linear,sconv,attention}.py`
   —— 这正是把 bf16 硬编码参数化的地方。
2. **把 bf16 改成 fp16**（sm80 用 bf16 可行，sm75 必须 fp16）：涉及 humming 张量准备的 `torch_dtype`/`param_dtype`。
3. **接入 sm80 的 `site/` 替代算子**（`sitecustomize.py`、`inkling_sm80_ops.py`、`inkling_sm80_cuda.py`、`inkling_sm80_moe_align.py`）：
   替掉 `moe_align_block_size`、`reshape_and_cache_flash`、`vocab_parallel_embedding` 等无 sm75 kernel 的算子；
   并按 README 用 `INKLING_SM80_TRACE=1` 追踪首个留下 CUDA 错误的算子。
4. **注意力**：当前注册为 `FLASH_ATTN`（sm75 不可用），需走 Triton `attention_sm90`/相对注意力替代路径。
5. 编译 sm80 仓库的 `csrc/inkling_sm80_cuda.cu`（nvcc 12.9 + gcc 11，独立小扩展，不需要 GCC≥13）。

## 五、启动命令现状

```bash
CUDA_VISIBLE_DEVICES=6 /home/ai/inkling2/bin/vllm serve /home/ai/models/Inkling-2-Mini \
  --served-model-name inkling2-mini --tensor-parallel-size 1 \
  --max-model-len 4096 --gpu-memory-utilization 0.85 \
  --dtype half --port 8002 --trust-remote-code
```

## 六、性能预期参考（同架构邻居实测）

sm80 仓库在 CMP 170HX（A100 芯片，180W）上：prefill 8k/32k/128k/262k = 9,001 / 8,483 / 6,307 / 4,674 tok/s，
chat 单用户 194 tok/s。Turing 算力约为其 1/3 且只能 fp16，预估仍**有机会达到或超过 qwen3.8 基线**
（prefill ~1,100、decode ~50 tok/s），但必须实测。


---

## 七、Round 3 进展（2026-12-02 06:00-06:20 UTC）

**重大突破：模型已完整跑通前向**（`profile_run` 通过），现在只剩 kernel 层面的低架构适配。

### 已解决（补丁清单，均在 `/home/ai/inkling2/.../site-packages/vllm/`）

| # | 文件 | 改动 |
|---|---|---|
| 1 | `models/inkling2/quant_config.py` | `get_min_capability` 80→75；act dtypes 加 fp16 |
| 2 | `platforms/cuda.py` | bf16 capability 门槛 80→75 |
| 3 | `models/inkling/{amd,nvidia}/sconv_swa_attn.py` | sconv dtype 断言接受 fp16 |
| 4 | `models/inkling2/nvidia/model.py` | 权重 dtype 不一致改转换 |
| 5 | `models/inkling2/nvidia/ops/moe_sm90.py` | 计算 dtype 改为 `_inkling_compute_dtype()`（跟随模型配置） |
| 6 | `models/inkling2/nvidia/ops/vision.py` | `_bf16()` 改整数位运算实现（Turing 无 bf16 PTX） |
| 7 | `models/inkling2/nvidia/vision.py` | 视觉注意力加 sm75 SDPA 回退；像素按模块 dtype 转换 |
| 8 | `models/inkling2/nvidia/**`(16 文件) | bf16→fp16 系统性替换（备份 `~/inkling2-inkling2-nvidia-pre75.tar.gz`） |
| 9 | `models/inkling2/nvidia/ops/attention_sm90.py` | sm75 降 BLOCK_M/num_stages |

### 当前卡点

```
ops/attention_sm90.py:342 rel_attention -> _rel_attention_kernel
OutOfResources: shared memory Required: 73728, Hardware limit: 65536
```

**关键推断**：降 BLOCK_M(128→64) 与 num_stages(2→1) 后需求仍是 73728，说明主导项不是这两个，
而是 **relative-bias tile**：`BLOCK_M × (E+256) × 4B`。extent=16 时 64×272×4 ≈ 69.6 KiB，已超 64 KiB。
→ 下一步要改 `_SHEAR_TILE`(现 128) 或把 rel tile 分块加载，而不是继续调 tile/stage。

### 启动命令

```bash
CUDA_VISIBLE_DEVICES=6,9 /home/ai/inkling2/bin/vllm serve /home/ai/models/Inkling-2-Mini \
  --served-model-name inkling2-mini --tensor-parallel-size 2 \
  --max-model-len 32768 --gpu-memory-utilization 0.90 --dtype half --port 8002 --trust-remote-code
```

单卡（GPU6）已验证到 KV 分配阶段，报 "No available memory for the cache blocks"——即 22G 单卡装不下，符合预期。


---

## 八、Round 4 进展（2026-12-02 06:20-06:35 UTC）—— 服务已跑通，数值待修

### 里程碑：**vLLM 服务在 2×2080 Ti(sm75) 上成功启动**

```
CUDA_VISIBLE_DEVICES=6,9 vllm serve ... --tensor-parallel-size 2 --dtype half
→ Application startup complete（约 130-250 秒）
→ GET /v1/models 正常；单次 40-120 token 请求约 2 秒返回
```

### 本轮关键修复

| # | 文件 | 改动 |
|---|---|---|
| 10 | `ops/attention_sm90.py` | 新增 `_is_inkling_sm75()`；sm75 下 `block_m=min(block_m,32)`、`num_stages=1`、**`BLOCK_N=64`** |

**定位过程（有价值）**：先说 smem 需求 73728 与 block_m/stages 无关，
算出 `73728 = BLOCK_N(128) × D(128) × 2B × 2(K,V)` + rel tile，
即 `block_m<=32` 时官方会选 `BLOCK_N=128`，在 Turing 64KiB 上装不下 → 压到 64 后即可启动。

### 当前问题：输出是**确定性乱码**（数值错误，非未初始化）

三次相同 prompt 输出逐字节一致 → 排除未写 buffer，属真实计算错误。

例：`"The capital of France is"` → `'-1.\n\nYou mentioned You didn\'t DN.\n\nThe user Gve been the grounddog...'`

### 最可疑的三处（按概率）

1. **Humming 专家 [N_722]**：`humming/tune/sm75.py` 只是调参表，实际 sm75 kernel 可能未经验证。
2. **我的 bf16→fp16 全局替换（16 文件）**：官方代码整体按 bf16 语义编写（例如 `linear.py` 注释、
   `conv_mix` 原断言 `x.dtype == torch.bfloat16`）。fp16 的动态范围/舍入不同，可能在某些算子处放大误差。
   备份在 `~/inkling2-inkling2-nvidia-pre75.tar.gz`。
3. **视觉未生效**：图片请求 `prompt_tokens=29`，说明图像未被真正编码（需查 `--limit-mm-per-prompt` 与预处理）。

### 下一步（下一轮）

1. 用 sm80 仓库的 `site/inkling_sm80_ops.py` + `sitecustomize.py` 思路做**算子级数值校验**
   （它的 `INKLING_SM80_TRACE=1` 能定位"静默返回未写 buffer"的算子）。
2. 逐个算子做小规模对照：`moe_align_block_size`、`short_conv`、`rel_attention`、Humming GEMM，
   与 CPU/torch 参考实现比对 top-1 输出。
3. 若确认是 Humming sm75 kernel 问题 → 改用 torch 参考实现或 Triton 重写（sm80 仓库已有先例）。


---

## 九、Round 5：社区调研 + NaN 假设否证

### 社区结论（按用户要求查证，不切 Triton）

| 结论 | 依据 |
|---|---|
| **Humming 官方支持 sm75 + FP16 激活** | 支持矩阵明确列出 `FP16 (e5m10) → SM75+`，所以 fp16 路线是受支持配置 |
| v0.1.17 修过多起累积正确性 bug | 「SM86 FP32 累积 A16 配置 num_stages」「**FP16 累积下偏置重复相加**」「reduction 共享命名屏障」 |
| [#50338](https://github.com/vllm-project/vllm/pull/50338) | Humming 忽略调用方 output、写内部 workspace → 输出被污染（7 月已修，nightly 应含） |
| [#62751](https://github.com/vllm-project/vllm/pull/62751) | Humming MX 分组缩放激活**在 K 被 padding 时产生 NaN 行** |
| [#66445](https://github.com/vllm-project/vllm/pull/66445) | Humming W4A16 对不整除 128 的 group size 算错（已修） |

### 针对 #62751 的实测（TP=2 下 w2 的 K=1152/2=576，非 128 倍数，会被 pad 到 640）

插桩 `ops/moe_sm90.py` 的 Humming 输出，打印 NaN/Inf/absmax：

```
[DBG] w13 shape=(16384, 2304) dtype=torch.float16 K=2304 N=2304 nan=0 inf=0 absmax=42.72
（共 48 条，无一条 nan/inf 非零）
```

**结论：NaN 假设不成立**，Humming 专家 [N_769] 在这批权重上数值正常。

### 因此剩余嫌疑集中在（下一步按此顺序排查）

1. **`short_conv`（sconv）fp16 路径** —— 每层都用，sm80 仓库对该文件打了 447 行补丁
2. **相对注意力的 prefill 分支** —— decode 走 `attention_sm90.rel_attention`（已改 BLOCK_M/N），
   prefill 可能走另一条路径（FLASH_ATTN backend 在 sm75 不可用，需确认实际落到哪）
3. **我的 bf16→fp16 全局替换** 影响了 `ops/activation.py`(swiglu) / `ops/loop.py`(跨遍消息) 等
4. 视觉通路（`prompt_tokens=29` 说明图像未被编码）

### 重要副产物

- `ops/moe_sm90.py` 里 `sm120` 可被 `INKLING_FORCE_TRITON_MOE=1` 强制（已植入，默认关闭），
  留作将来对比 Triton 专家路径的开关
- 单卡 22G **确实装不下**（max_model_len=2048 时仍需 1.9GiB KV，仅剩 1.11GiB）→ TP=2 必需


---

## 十、Round 6：六个假设逐个否证

用户要求：碰到问题先查社区。本轮社区检索 + 本地实测的结果如下。

| 假设 | 验证方法 | 结果 |
|---|---|---|
| 投机解码（DSpark）接受错误 token | 查启动日志 `speculative_config` | ❌ `speculative_config=None`，未启用 |
| CUDA graph 捕获导致 kernel 行为不一致 | `--enforce-eager` 重启 | ❌ 输出变了但仍乱码 |
| 专家 GEMM 产生 NaN（社区 #62751，K=576 需 pad 到 640） | 在 Humming 输出插桩打印 | ❌ 48 条采样 `nan=0 inf=0 absmax≈42` |
| 输入嵌入 `vocab_parallel_embedding` 静默失效（sm80 README 点名） | 与 `F.embedding` 逐元素对比 | ❌ `maxdiff=0.000e+00` 完全一致 |
| 基础算子 `rms_norm`/`fused_add_rms_norm`/`silu_and_mul` | 与 torch 参考对比 | ❌ 误差 1e-3 量级，正确 |
| 权重 bf16→fp16 溢出（>65504 变 inf） | 直接扫描 1244 个 checkpoint 张量 | ❌ 最大 2688，无溢出 |
| 注意力错误 | 用 **单 token prompt**（偏置自我抵消） | ❌ `Hello` → `' experts'`，1 token 仍错 |
| 输出头/lm_head 未初始化 | 查权重加载日志 | ❌ 无 "not initialized"，50 个 linear 层正常 |

### 逐层探针（新增诊断工具）

在 `loop.py::_run_layer` 注入（`INKLING_LAYER_DBG=1` 开启）：

```
[L] i=0 pass=0 in[None]        stack[absmax=14.38 rms=1.155 nan=0 inf=0]
[L] i=7 pass=0 in[absmax=0 …]  stack[absmax=13.64 rms=0.8154 …]
```

结论：`stack`（AttnRes 块历史）在 i=7 处发生变化（rms 1.002→0.8154），说明层内计算确实在跑；
`inputs` 为 0 是 pass 0 无 message 的正常状态，**不是缺陷**。

### 重要副产物

- 日志显示注意力被注册为 **`FLASH_ATTN` 后端**（sm75 无 FA2），但模型走自研 `rel_attention`
- 每 rank 显存 9.47 GiB（TP=2 合计 ~19GB）→ 与 22G 卡的余量吻合
- 编码器缓存自动抬到 2704 token，说明视觉通路被初始化了

### 下一步

1. **对 layer 0 做端到端参考比对**：dump 单 token 通过 layer 0 的中间张量（sconv → attn → MLP → MoE），
   用纯 torch 复现同一步并逐项比对，定位第一个发散的子模块。
2. 重点复查 `ops/sconv.py`（sm80 仓库对其打了 447 行补丁，是改动最大的文件）
3. 复查 `ops/loop.py` 的跨遍 message 与 `linear_k_groups`


---

## 十一、Round 7：补齐探针漏洞 + 又排除四个可能

### 1) 修正了上一轮 NaN 探针的漏洞（重要）

上一轮探针用实例级标志，只打印了第一次调用（`w13`），**`w2` 从未被检查**。而 `w2` 正是社区
[#62751](https://github.com/vllm-project/vllm/pull/62751) 所说「K 被 padding 时 MX 分组缩放出 NaN」的场景。
改为按 projection 名去重后重测：

```
[DBG] w13 shape=(16384, 2304) K=2304 nan=0 inf=0 absmax=42.66
[DBG] w2  shape=(16384, 2304) K=1152 nan=0 inf=0 absmax=42.72
```

**结论：`w2` 的 K=1152（本身是 128 的倍数），根本没有触发 padding**，NaN 假设彻底排除。

### 2) 逐个排除

| 可能 | 验证 | 结果 |
|---|---|---|
| FP32 循环控制器被我的 dtype 转换补丁压成 fp16 | 查 checkpoint：154 个 float32 张量；`model.py:139-155` 显式 `dtype=torch.float32` 创建 | ❌ 控制器保持 fp32，未受影响 |
| 聊天模板渲染错误 | 用 tokenizer 实际渲染 | ❌ 输出正常：`<\|message_system\|>…<\|message_user\|>Hello<\|end_message\|>` |
| 某算子缺 sm75 kernel 静默不执行 | `CUDA_LAUNCH_BLOCKING=1` 运行 | ❌ 无任何 CUDA 错误 |
| **专家路由选错专家**（会表现为"数值合理但语义全错"） | 与 torch 参考比对 top-8 | ❌ **8/8 行完全一致**，路由正确 |

### 3) 剩余未验证的模块（下一步）

1. `ops/sconv.py` 的 `short_conv`（每层都用，sm80 对其打了 447 行补丁）
2. `ops/attn_res.py` 的 AttnRes 混合（循环核心）
3. `ops/attention_sm90.py` 的 `_rel_attention_kernel` 数值（虽被单 token 实验弱化，但 prefill 分支未单独验证）
4. 稀疏 MLP 投影 `linear_k_groups`

方法：各自构造小输入，与纯 torch 参考实现逐元素比对。


---

## 十二、Round 8：用上游自带测试验证算子（关键转折）

发现源码包自带 `tests/models/inkling/`，其中多个是**算子 vs torch 参考**的数值测试。
在 sm75 上直接跑（`CUDA_VISIBLE_DEVICES=6`，夜版 vllm）：

| 测试 | 结果 |
|---|---|
| `test_qkvr_prep.py`（注意力前处理融合核） | **14 passed** ✅ |
| `test_sconv_metadata.py`（short-conv 元数据/槽位布局） | **9 passed** ✅ |
| `test_rel_attention.py`（相对注意力，含 split-KV） | **7 passed / 1 failed** ⚠️ |

唯一的失败是资源问题而非数值错误：

```
test_split_kv_decode_matches_reference[128-kv_lens1-2-512-511]
OutOfResources: shared memory Required: 67584, limit 65536
```

即特定 split-KV 配置在 Turing 64KiB 上装不下（与启动时相比该配置在真实推理中未被触发）。

### `attn_res` 不变量检验（上游无测试，自行构造）

思路：所有 source 张量相同时，任何加权组合应等于该 source 的常数倍。

```
normalize_values=True  -> 与 rms(src) 相对误差 2.98e-4   ✅ 正确
normalize_values=False -> out = 1.078 × src（常数缩放）
```

常数缩放符合设计（该模块用 log-sigmoid 权重 ×8.0，**不做归一化**），非缺陷。

### 结论

**所有可单独验证的组件在 sm75 上都正确**：嵌入、归一化、激活、专家 [N_824]、专家路由、qkvr 前处理、
sconv 元数据、相对注意力、attn_res。但整机输出仍是确定性乱码。

→ 问题几乎必然在**组合层**，最可疑的是：
1. 循环结构（prelude / 3 遍 core / coda）中**每遍独立的 KV 与 conv-state 槽位**在 sm75 上映射错误
2. 跨遍 message 的注入路径
3. 我的 bf16→fp16 替换中，某个**只在组合路径上生效**的 dtype 分支


---

## 十三、Round 9：路由权重、log_scaling、循环各遍

### 1) 路由权重数值（此前只验过 id，未验权重）

配置里 `route_scale = 8.0`，权重是「log-sigmoid softmax × 8」。

```
kernel weights row0: [0.9933, 0.9989, 0.9952, 0.9921, 1.0076, 1.0005, 0.9992, 1.0131]
ref    weights row0: [1.0043, 1.0002, 0.9998, 0.9996, 0.9993, 0.9991, 0.9989, 0.9988]
kernel sum 8.0 / ref sum 8.0 ; ratio(mean) = 1.0     ✅ 正确
```

### 2) log_scaling 在短上下文是惰性的

`tau = 1 + alpha*log(max((pos+1)/n_floor,1))`，配置 `n_floor=8192, alpha=0.1`
→ 短 prompt 时 tau=1.0，**不可能是乱码来源**。

### 3) 循环各遍的 hidden 统计

| pass | 观测 |
|---|---|
| 0（prelude） | 出现 `absmax=109~128, rms=2.7~3.5` 的条目 |
| 1（core 第 2 遍） | 全层恒定 `absmax=13.21 rms=0.5768` |
| 2（core 第 3 遍） | 与 pass=1 **完全相同** |

pass 1/2 跨层完全不变是否符合设计尚未确认，列为下一步重点。

### 4) 重要发现：`reasoning_effort` 取值影响巨大

| 取值 | 输出 |
|---|---|
| `none` | `' 1\n\n#! ——>—— \r\n\r\n## 一 …'`（纯标记垃圾） |
| 默认（不传） | `"France?Figura, what with France's internet. France's works 202? A quick and"`（英文可读但仍错） |
| `high` | 与默认相同 |

→ **后续所有测试改用默认值**，此前一部分"乱码"是被 `reasoning_effort: none` 放大的。

### 现状判断

单体组件已全部验证正确；故障在组合层，且已排除路由与 log_scaling。
这是一个真实的首次移植工程，工作量接近上游 sm80 移植（该移植含自研 CUDA 扩展 + 3 个算子替身）。


---

## 十四、Round 10：conv_mix 走的是回退路径；all-reduce 排除；无 AMD 实现

### 1) `conv_mix` 在 sm75 上不会用融合 CUDA 算子

源码里明确的门控：

```python
if not any(current_platform.is_device_capability_family(f) for f in (90, 100)):
    # Native conv/mix kernels require Hopper or SM10x.
    short_conv(...); return attn_res(...)
```

sm75 不满足 90/100 → **走的是 `short_conv` + `attn_res` 回退**，而这两个我已分别验证正确。
另外该函数内部 `assert x.dtype == torch.float16`，**说明 fp16 本来就是上游支持的计算精度**，
我们选 fp16 不是偏离设计。

### 2) 跨卡 all-reduce 排除

`--disable-custom-all-reduce`（改走 NCCL）后输出**更差**（变成纯空白符噪声），
且日志显示 `FlashInfer All Reduce is disabled ... world_size=2`。→ 不是 all-reduce 的问题。

### 3) 想复用 ROCm(Triton) 实现的路走不通

上游给 SM8x 适配时复用了 Inkling 的 ROCm kernel（#55078）。但本夜版的
`vllm/models/inkling2/` **只有 `nvidia/`，没有 `amd/`**（`amd/` 只存在于 v1 的 `inkling/` 包）。
→ 该捷径在本版本不可用。

### 4) 当前最可疑的一点

注意力走的是 `attention_sm90.py`（**为 SM90/Hopper 写的 Triton 路径**），在 sm75 上属"超纲使用"。
上游相对的测试 `test_rel_attention` 我们跑出 7/8 通过（唯一失败是 split-KV 的共享内存 66KB>64KB），
但该失败项恰是 **split-KV decode** 配置——而生成阶段正是走 decode。

### 判断

10 轮下来，单体组件全部验证正确，故障在组合层/超纲使用的 kernel 上。
这与上游 sm80 移植的工作量同量级（该移植含自研 CUDA 扩展 + 3 个算子替身，历时数周）。
继续每轮排除一个假设的收益在下降。


---

## 十五、Round 11：审视我的替换清单 + 两条新路都不通

### 1) 逐行复核 bf16→fp16 替换（16 文件）

大多为 dtype 一致的机械替换（断言、buffer 分配、kernel 输出类型）。特别留意两处：

- `ops/activation.py`：`(((gate*sigmoid)*up)*gamma).to(tl.bfloat16).to(tl.float32)`
  —— 这是**刻意的 bf16 舍入**，改用 fp16 后若中间值 >65504 会出 inf。但实测专家输出 `inf=0`，暂未触发。
- `ops/moe_humming.py`：`to_humming_schema(torch.float16)` —— 若 Humming 输入 schema 声明 bf16 而数据是 fp16，
  会按位误读。**这是当前最可疑的一处**，但需要做「Humming vs torch 参考 GEMM」对照才能定论。

### 2) Triton 专家路径（绕过 Humming）在 sm75 上编译不过

`INKLING_FORCE_TRITON_MOE=1` 强制走 `moe_sm120.py` → `PTXASError: Internal Triton PTX codegen error`
（该 kernel 依赖 sm90+ 特性）。**对照实验无法进行**。

### 3) 环境已恢复

- 实验服务已停止；(6,9) 空闲
- 生产未受影响：`qwen3.8` 3 副本（4,5 等）、`qunc`（2,8）、`DeepSeek-OCR`（10）全部正常
- 磁盘保留：`/home/ai/models/Inkling-2-Mini`（19G）、`/home/ai/inkling2` venv（674M，含全部补丁）

### 4) 结论与建议

11 轮验证的净结果是：**单体组件全部正确，故障收敛到「Humming fp16 schema」或「组合层」**。
下一步唯一有决定性的实验是「取一层真实专家权重，用 torch 反量化 NVFP4 后手算 GEMM，
与 Humming 输出逐元素比对」——工作量大但能一锤定音。

时间预期上这已超出"几轮试错"的范畴，建议按此前提出的 A/B/C 三选一决策。


---

## 十六、Round 12：关键新证据——模型能读到上下文，但表征被中度污染

### 1) 不同提示长度的行为（用默认 reasoning_effort）

| 提示 | 输出 |
|---|---|
| `France is`（2 tok） | `' the treatment  ///===== from inside DF "==… good **-- 200 France? they…'` |
| ~131 tok（重复句 + 问题） | `'A foxhound Terim  Terim fox terrific! The quick brownie lazyfox\nfox terrifox  a fox jump jumps over the lazy dog gests.'` |
| ~251 tok | `'\n\nThe quick brown noise'` |

**这是本轮最重要的发现**：131 token 的输出**准确复述了提示内容**
（"The quick brown ... fox jumps over the lazy dog"），只是有词形扭曲、且无法完成任务。

→ **注意力与上下文通路是工作的**；问题不是"完全失效"，而是**表征被中度污染**。

### 2) 输出对各种配置完全不敏感

同一输入在下列全部变体下输出**逐字节相同**：

- `--enforce-eager` vs cudagraph
- `max-model-len` 4096 / 2048 / 256
- `--max-num-batched-tokens` 默认 vs 256、`--max-num-seqs 1`
- 开/关 prefix caching
- `--disable-custom-all-reduce`
- `ops/activation.py` 的 fp16 舍入去掉与否

→ 损坏完全由**权重 + 输入**决定，与调度/编译/并行无关。排除了大量"配置类"猜测。

### 3) 本轮排除的两条

- `allreduce` 融合路径：上游有 `capability in (9,10)` 判断，sm75 直接返回 `None` 走非融合路径 ✅ 不是它
- `ops/activation.py` 的 bf16→fp16 舍入：该函数只用于 sm100/sm120 分支，sm75 走 else 分支，改动无效 ✅ 不是它

### 4) 当前状态

- 实验服务已停，**(6,9) 空闲**；生产 `qwen3.8` 3 副本 / `qunc` / `DeepSeek-OCR` 全部正常
- 唯一还没做、且真正有决定性的实验：**取一层真实专家权重，torch 反量化 NVFP4 后手算 [N_858]，
  与 Humming 输出逐元素比对**


---

## 十七、Round 14：修正一个判断 + 视觉通路确认

### 1) 修正：fp16 精度其实高于 bf16

我此前把「fp16 vs 模型原生 bf16」当作头号怀疑，这个理由站不住：

| 格式 | 尾数位 | 指数范围 |
|---|---|---|
| bfloat16 | **7 位** | 极大（~3e38） |
| float16 | **10 位** | ±65504 |

在数值不溢出的前提下，**fp16 的有效精度比 bf16 高 3 位**。而权重最大值 2688、专家输出 absmax 42、
hidden absmax 128，都远未接近 65504。→ 「fp16 导致精度污染」不成立，降级为次要假设。

（这也意味着：换 4 卡跑 BF16 的收益比我上一轮说的要小，需要重新评估。）

### 2) Humming 输入 schema 不存在 dtype 错配

`HummingInputSchema.a_dtype` 默认值是 `None`（不是 bf16），后续由 `torch_dtype` 推导。
上游测试里显式传 `a_dtype=bfloat16` 只是为了测 bf16 路径。→ 排除。

### 3) 视觉通路：图像确实被编码了

用 64×64 纯红 PNG 测试：

```
usage: {'prompt_tokens': 31, 'completion_tokens': 16}
reply: '?.. ［バ\n\n  by ＂ a ＂ tail colourless test'
```

- 图像**被正确编码**（日志有 `Encoder cache ... budget of 2704 tokens`，prompt_tokens 从纯文本的 ~10 增至 31）
- 回复仍是乱码，但出现了 "colourless"（与提问 "What colour" 相关）
- 结论：视觉链路通畅，**但在文本通路修复前无法独立评价视觉质量**

### 4) 环境

实验服务已停，(6,9) 空闲；生产 `qwen3.8`×3 / `qunc` / `DeepSeek-OCR` 正常。

### 5) 下一步（唯一尚未做的事）

专家 [N_871] 的数值正确性：用 `humming.testing.KernelTestRunner`（自带参考实现 + `_assert_close`）
按模型真实形状（K=2304/1152, N=2304, E=128, topk=8, NVFP4, 16 元素分组）跑一次 kernel vs 参考对比。

---

## 十八、Round 15：专家 GEMM 数值验证通过（最后一个大件排除）+ TP=1 同样损坏

### 1) 用 Humming 官方测试框架做 kernel vs 参考比对（决定性）

`humming.testing.KernelTestRunner` 自带参考实现与 `_assert_close`。按模型真实形状构造：

```python
LayerConfig(sm_version=75, shape_n=2304, shape_k=2304或1152, num_experts=128,
            b_dtype=dtypes.float4e2m1,        # NVFP4 权重
            a_dtype=dtypes.float16,           # fp16 激活
            c_dtype=dtypes.float16,
            bs_dtype=dtypes.float8e4m3,       # 分组缩放
            input_quant_mode=IQM.Disabled,    # 16 位激活不做输入量化
            weight_scale_group_size=16,
            weight_scale_type=WeightScaleType.GROUP,
            weight_scale_2_type=WeightScale2Type.TENSOR)
ComputeConfig(gemm_type=GemmType.INDEXED, use_f16_accum=False)
top_k=8
```

结果：

```
w13 (K=2304): M=1/8/64/256 → maxdiff ≤ 0.0039, 最差相对误差 7.7e-4   PASS
w2  (K=1152): M=1/8/64/256 → maxdiff ≤ 0.0039, 最差相对误差 8.3e-4   PASS
```

**结论：Humming 的 NVFP4 专家 [N_881] 在 sm75 + fp16 激活下数值正确**（误差即 fp16 舍入噪声量级）。
这是最后一个未验证的大件，至此**所有单体组件全部验证正确**。

### 2) TP=1 与 TP=2 表现一致 → 不是切分问题

TP=1（`--enforce-eager --max-model-len 128`，绕开单卡显存限制）输出：

```
France is          -> ' expected behavior of the reasons behind…… ……\n• bottom……'
~90 tok (fox 串)   -> '  | 2 2.1 fox terrific. 1 with this content material, 202. whenever you are 1, the post in'
```

与 TP=2 同样退化，且都出现 "fox terrific" 这类对提示词的扭曲复述。
→ **不是 TP 切分、不是 all-reduce、不是并行相关**。

### 3) 归零后的假设空间

至此已排除：嵌入、归一化、激活、专家 [N_882]、路由 id、路由权重、qkvr 前处理、sconv 元数据、
相对注意力、attn_res、conv_mix、allreduce 融合、TP 切分、调度/编译/cudagraph、模板、视觉编码。

剩下的只有两类：
1. **权重加载映射**（某个张量进了错误的模块/分片，静默且不报错）
2. **循环接线的组合逻辑**（prelude → 3 遍 core → coda 的 state 传递）

下一步：核对「checkpoint 张量 → 已加载模块参数」的映射，挑几个关键张量逐值比对。

---

## 十九、Round 16：读参考移植 README + 发现 dev17 + upstream 正远离 bf16 以外的支持

### 1) sm80 参考移植（snailbrainx/inkling-2-mini-sm80）的关键情报

| 项 | 参考移植 | 我们 |
|---|---|---|
| 底座 | **专用镜像** `vllm/vllm-openai:inkling-2-mini`（`0.1.dev25855+g7cb5dae22`） | PyPI nightly `0.35.0rc1.dev12` |
| 模态 | **`--language-model-only`**（视觉塔在 sm80 未验证） | 含视觉塔（可跑通） |
| 投机解码 | 默认开启，DSpark K=4 | `speculative_config=None` |
| TP | 双卡需 `--disable-custom-all-reduce` | 同（已试，非原因） |
| 卷积缓存 | 自研 `CONV_TAIL=1` 尾部布局 + kernel 跳过 null block | 默认分页布局 |
| 已知 | 单卡 CMP 170HX（GA100 64GB），sm_86/89 未测 | 2080 Ti 22GB×2 sm75 |

**重要**：该移植是给 64GB 单卡做的（`LEN=262144`、`BATCH=12288`、`UTIL=0.96`），
我们的 22GB 卡资源约束完全不同。

### 2) 卷积缓存指针检查（无定论）

48 次层访问只出现 9 个不同 `data_ptr`，但 `test_sconv_metadata` 9/9 通过。
共享缓存池 + 槽位偏移是可解释的正常设计，无法据此判定缺陷。

### 3) `--language-model-only` 无变化 → 排除视觉塔影响

### 4) 发现 `0.35.0rc1.dev17`（比 dev12 新 5 个提交）

下载并解包比对，upstream 在 dev12→dev17 之间的改动集中在：

- `ops/moe_sm90.py`：**把 `param_dtype`/`torch_dtype` 从可配置改回硬编码 `torch.bfloat16`**，
  kernel 输出也硬编码 `.to(tl.bfloat16)`
- `model.py`：dtype 不匹配时 **抛 ValueError**（原来是静默转换）
- `ops/vision.py`：改用 `tl.inline_asm_elementwise("cvt.rn.bf16.f32 ...")` **内联 PTX**
- `nvidia/vision.py`：`dtype=torch.bfloat16` 硬编码

**结论：upstream 正在把 bf16 越写越死（内联 bf16 PTX、硬编码 dtype）。**
这说明 sm75 支持不是"等着就会来"，而是在变难——内联 PTX `cvt.rn.bf16.f32` 在 Turing 上根本无法编译。

### 5) 判断

16 轮验证的净结果：
- **所有单体组件在 sm75 上数值正确**（含专家 [N_883] 的 kernel vs 参考比对）
- 整机输出仍退化，TP=1/TP=2 一致，对调度/编译完全不敏感
- upstream 方向与 sm75 支持背道而驰

这已经是一次完整的**首次架构移植**工程，且 upstream 不提供助力。

---

## 二十、Round 17：模型自研内核验证 + 一个重要发现（bf16 存储可用）

### 1) 权重加载审计：完备

`load_weights` 末尾有 `if missing := params.keys() - loaded: raise ValueError(...)`，
且 `params = dict(self.named_parameters())` 覆盖全部参数 → **不存在未初始化/漏加载的参数**。

### 2) `ops/norm.rms_norm`（模型自研，非 vLLM 的 `_C` 版）验证通过

```
fp16: maxdiff=0.00195  rel=3.9e-4   OK
bf16: maxdiff=0.0124   rel=2.4e-3   OK
```

### 3) **重要发现：sm75 支持 bf16 的读写，只不支持 bf16 算术**

上面 bf16 那行测试**成功跑通**了——说明 `tl.bfloat16` 的 load/store 在 Turing 上可用，
之前失败的是 bf16 **算术指令**（`ptxas: Feature '.bf16' requires .target sm_80`）。

推论：**不必换 4 卡也能用 bf16 存储**，只需把少数做 bf16 算术的 kernel 改成内部 fp32 计算。
这修正了我此前「bf16 必须 4 卡」的判断。

### 4) 发现一处 bf16 硬绑定的位技巧（对我们不可达）

`ops/activation.py::_situ`：

```python
pairs = tl.load(X.to(tl.pointer_type(tl.uint32)) + row * N + cols)
gate = (pairs << 16).to(tl.float32, bitcast=True)      # bf16 -> fp32 技巧
up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
```

这是把 bf16 左移 16 位后按 fp32 位解释——**换成 fp16 数据会得到彻底垃圾**。
但 `swiglu_quantize` 只在 `sm100 or sm120` 分支使用，我们走 Humming 分支，**对当前路径不可达**。
（仍应记录：若将来走 Triton 专家路径，这里是必改点。）

### 5) `combine`（专家输出按路由散射累加）验证通过

```
maxdiff=0.0039  rel=3.4e-4   OK
```

### 6) 尚未验证的清单（收窄到 5 项）

1. **Humming 的融合 SiTU + 量化（含 `gate_cap`/`up_cap`）** ← 当前头号嫌疑
   我的 KernelTestRunner 测试用的是默认配置，很可能**没有包含激活函数**，
   只测了纯 GEMM。而这条链路每个 token 都走。
2. `short_conv` 的**数值**（目前只测过元数据）
3. `_attn_prologue_kernel`（K/V 写入 cache）
4. `qr_clip_rel_tokens`（q/k/r 的 L2 裁剪，写法特殊：sheared 布局）
5. 循环控制器数学：`pair_rms_norm` / `blend_rms_norm` / `linear_k_groups`

---

# ★ 二十一、Round 18：根因找到并修复 —— `_situ` 的 bf16 位技巧

## 根因

`ops/activation.py::_situ` 把交错的 (gate, up) 两半解包成 fp32 时用的是 **bf16 专用位技巧**：

```python
gate = (pairs << 16).to(tl.float32, bitcast=True)      # bf16 -> fp32
up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
```

把 16 位值左移到高位、再按 **fp32 位型**解释——这只在数据是 bf16 时成立。
我们的模型跑 fp16，同样的位操作产出**彻底的垃圾**。

而这条路径是 **Humming 专家分支每个 token 必经**的：

```
moe.py:304  self.humming(x, ids, gammas, src2dst, ..., gate_cap, up_cap)
  -> ops/moe_sm90.py::swiglu()
     -> _swiglu_kernel  ->  _situ()   ← 垃圾在这里产生
```

这完美解释了全部现象：注意力/上下文正常（所以能复述提示词），
但每层 MoE 输出都是噪声（所以无法推理、词形扭曲），且输出完全确定、对调度不敏感。

## 修复

`_situ` 按输入 dtype 分支解包：

```python
if X.dtype.element_ty == tl.bfloat16:
    gate = (pairs << 16).to(tl.float32, bitcast=True)
    up   = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
else:
    gate = (pairs & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    up   = ((pairs >> 16) & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
```

输出舍入改为 `X.dtype.element_ty`，`_swiglu_kernel` 的 store 改为 `Out.dtype.element_ty`。
备份：`ops/activation.py.bak-situ`。

## 验证：输出正常

```
"What is the capital of France?"
  -> "The user asks a simple factual question: capital of France.
      Need answer accurately. France's capital is ..."       ✅
"12 + 7" -> 19                                                ✅ 推理正确
```

## 性能（TP=2，2×2080 Ti 22G，150 W 上限）

| 指标 | 本次 | qwen3.8 TP=2 基线 | 结论 |
|---|---|---|---|
| **Decode** | **63.8 / 67.4 / 67.4 tok/s** | 49–56 tok/s | **超出约 20%** ✅ |
| Prefill（1024~2766 tok） | 15,889 ~ 29,836 tok/s | 4k ≈ 1,130 tok/s | 远超 ✅ |

⚠️ prefill 数字有偏差：两次请求用了相同文本，第二次命中前缀缓存 → 下轮需用唯一提示重测。

## 经验教训（对本项目最有价值的部分）

1. **"所有单体组件都正确"不等于模型正确**：`_situ` 从未被单独测试过，
   它只在 Humming 分支的 `_swiglu_kernel` 里被调用。
2. **bf16 位技巧是 dtype 移植的隐形陷阱**：`>>16` / `<<16` + `bitcast` 这类写法
   在源码里不会出现 `tl.bfloat16` 字样，全局替换 bf16→fp16 会漏掉它们。
3. 以后移植同类模型，应优先 grep：`bitcast`、`<< 16`、`& 0xFFFF0000`、`uint32`。

---

## 附：终点

Round 19–21 的复测（唯一提示词、长上下文 decode、并发、视觉）不再逐轮记录，最终数字与结论见
[../README.md](../README.md)。至此移植完成：输出正确、服务可跑，本记录到此为止。
