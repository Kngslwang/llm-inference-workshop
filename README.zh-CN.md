# LLM Inference Workshop

[English](README.md) · [简体中文](README.zh-CN.md)

在本地运行大模型，跟踪一条请求如何从调度进入 Prefill，再逐步生成 token。你可以在 Playground 里逐项切换注意力、KV 缓存、权重量化和解码策略，对比延迟、吞吐和显存。每个选项都有相应的教程和代码入口。

[快速开始](#快速开始) · [第一次实验](#第一次实验) · [支持的配置](#支持的配置) · [实测结果](#实测结果) · [教程索引](#教程索引) · [验证](#验证)

## 快速开始

在仓库根目录运行。新环境可以从 Python 3.12 开始。

```bash
python -m pip install -e '.[inference]'
```

根据设备选择启动命令。

| 设备 | 启动命令 |
| --- | --- |
| CPU | `python -m llm_inference_workshop.web --config configs/qwen3-cpu.xml` |
| Apple Silicon，使用 PyTorch MPS | `python -m llm_inference_workshop.web --config configs/qwen3-mps.xml` |
| NVIDIA GPU，使用支持 CUDA 的 PyTorch | `python -m llm_inference_workshop.web --config configs/qwen3.xml` |

Apple Silicon 也可以用 `python -m pip install -e '.[inference,mlx]'` 安装原生 MLX 后端，再用 `--config configs/qwen3-mlx.xml` 启动。量化、Prefill 压缩和投机解码实验请选择 PyTorch 预设。

打开[本地 Playground](http://127.0.0.1:8765)，输入 `The capital of France is`，点击 **Run inference**。预设使用 `Qwen/Qwen3-0.6B`，初次运行会按需从 Hugging Face 获取权重和 tokenizer。使用本地权重时，在启动命令后加上 `--model /path/to/checkpoint`。

也可以直接用命令行推理。CLI 从 XML 读取模型和生成上限，重复传入 `--prompt` 可以提交一批请求。

```bash
llm-inference-workshop --config configs/qwen3-cpu.xml \
  --prompt "The capital of France is" --out -
```

## 第一次实验

1. 用快速开始中的任一 PyTorch 预设启动 Playground。粘贴 `Repeat exactly: alpha beta gamma delta. alpha beta gamma`，将 **Max tokens per prompt** 设为 32。
2. 用 **Normal greedy** 跑两次，以第二次作为热身后的基线。在 **Decode** 视图把 **Decoding strategy** 切换为 **N-gram lookup**，热身一次后用同一条提示词再运行。
3. 在 **Compare runs** 中对比输出内容及每个输出 token 的耗时（TPOT）。**Acceptance rate** 是草稿 token 的接受比例，**Tokens / step** 将解码 token 数（含停止 token）除以目标模型执行的步数。重复结构越多，N-gram 越容易找到候选。 [N-gram 教程](tutorials/decoding/ngram-speculation.md)

接下来可以换成长提示词，将 **Prefill compression** 从 **Original prefill (full KV)** 切换到 **SnapKV pooling**，比较 KV 保留比例、首 token 延迟（TTFT）和回答内容。压缩会移除部分上下文，建议用自己的任务检查回答质量。若要试 **CUDA Graph**，先安装匹配的 FlashAttention 2，再启动优化后的 Graph 预设，并对每种 batch 形状分别热身。 [SnapKV 教程](tutorials/prefill-compression/snapkv.md) · [CUDA Graph 教程](tutorials/decode/cuda-graph-decoding.md)

## 跟踪一条请求

**调度 → Prefill → Decode → 流式输出**

- 调度器接纳请求、组织输入张量并查找可复用的提示词前缀。 [连续批处理](tutorials/scheduler/continuous-batching.md) · [Radix 前缀复用](tutorials/prefix-reuse/radix-tree.md)
- Prefill 处理提示词，把注意力的键和值写入 KV 缓存。分页分配决定张量放在哪里，Prefill 压缩决定缓存保留哪些提示词位置。 [分块 Prefill](tutorials/prefill/chunked-prefill.md) · [分页 KV 分配](tutorials/kv-cache/paged-allocation.md)
- Decode 读取缓存并生成 token。投机解码先提出候选，再由目标模型验证。CUDA Graph 可重放支持的解码路径。 [贪心解码](tutorials/decode/greedy-decoding.md) · [草稿模型投机解码](tutorials/decoding/draft-model-speculation.md)

CLI 和 Playground 使用同一套可配置引擎。可以用 [bench.py](bench.py) 对比设置，用 [tune.py](tune.py) 搜索本机适用的层组合。对比时固定模型、提示词、生成上限和热身流程。

## 支持的配置

PyTorch 后端支持 Qwen2/2.5、Qwen3、Qwen3 MoE、Llama 3、Mistral、Gemma 2、Gemma 3 文本模型和 Inkling-2-Loop。MLX 后端支持 Qwen2/2.5、Qwen3、Llama 3 和 Mistral 的未量化检查点。可用功能取决于模型架构和引擎配置。

| 功能 | PyTorch CPU / MPS / CUDA | 原生 MLX |
| --- | --- | --- |
| 注意力与 KV 分配 | Standard、SDPA、Paged。Eager FlashAttention 通过 PyTorch 在 CUDA 上运行。Graph 重放还需要 FlashAttention 2。 | Standard、SDPA、连续 KV |
| 调度与前缀复用 | 静态、连续、缓存感知调度。缓存配置允许时可用 Hash APC 和 Radix。 | 支持相同的调度与前缀策略 |
| 运行时量化 | INT8、以 `int4` 启用的 NF4、FP8 权重，可选 INT8 KV。 | 原精度 |
| 预量化检查点 | FP8、FP8 compressed-tensors、AWQ GEMM、GPTQ、ModelOpt FP8/NVFP4/MXFP8。加载时还原浮点权重，可再启用运行时量化。 | 未量化检查点 |
| 解码 | 贪心、N-gram、草稿模型、树形投机、Medusa、EAGLE | 贪心 |
| Prefill 压缩 | Sink + window、SnapKV、FastV | 原始 Prefill |
| 并行 | 单设备。CUDA 也可对兼容模型和配置使用张量、流水线、专家及上下文并行。 | 单设备 |

- 运行时权重量化要求模型层不分片，且 MLP 的 gate/up 投影分开。CUDA Graph 要求受支持的全注意力稠密模型、原精度、连续 KV 和单张 CUDA 显卡。 [权重精度](tutorials/weight-quantization/original-precision.md) · [CUDA Graph 组合约束](tutorials/attention/flash-attention-with-cuda-graphs.md)
- Prefill 压缩要求使用单个 PyTorch 设备并设置 `prefix=none`，可搭配分页 INT8 KV 和支持的投机解码策略。FastV 要求 `1 <= fastv_layer < num_hidden_layers`。Inkling-2-Loop 使用常规解码和原始 Prefill。 [FastV 教程](tutorials/prefill-compression/fastv.md)
- N-gram 无需额外权重。草稿模型需要兼容的 tokenizer，Medusa 和 EAGLE 需要匹配目标模型的 head 权重，可用 `--draft-model` 指定。 [解码教程](#解码与权重存储)

<details>
<summary>全部 15 个 XML 预设</summary>

| 预设文件 | 设备 | Attention | 核心配置 | 用途 |
| --- | --- | --- | --- | --- |
| [`qwen3.xml`](configs/qwen3.xml) | `cuda` | `standard` | `qkv=packed`，其余全密集基线 | CUDA 基线对比预设 |
| [`qwen3-paged.xml`](configs/qwen3-paged.xml) | `cuda` | `paged` | `scheduler=cache-aware`、`kv_cache=paged`、`prefix=radix` | 分页 KV 与前缀复用示例 |
| [`qwen3-speculative-ngram.xml`](configs/qwen3-speculative-ngram.xml) | `auto` | `sdpa` | `decoding=ngram`、`speculative_tokens=4`、`ngram_size=3` | 零额外权重 N-gram 投机解码预设 |
| [`qwen3-prefill-snapkv.xml`](configs/qwen3-prefill-snapkv.xml) | `auto` | `sdpa` | `prefill_compression=snapkv`、`prefill_keep_ratio=0.5`、`prefix=none` | SnapKV Prefill KV 压缩预设 |
| [`qwen3-graph.xml`](configs/qwen3-graph.xml) | `cuda` | `flash-graph` | `input_layout=packed`、`rope=cached` | CUDA Graph 基线预设 |
| [`qwen3-graph-separate-qkv.xml`](configs/qwen3-graph-separate-qkv.xml) | `cuda` | `flash-graph` | `qkv=separate`，开启其余层融合优化 | 独立 QKV 对照实验 |
| [`qwen3-graph-optimized.xml`](configs/qwen3-graph-optimized.xml) | `cuda` | `flash-graph` | `qkv=packed`、`rope=cached-fused`、`rms_norm=compiled`、`residual_norm=fused`、`mlp=packed` | 启用融合算子的单卡 CUDA Graph 预设 |
| [`qwen3-graph-matched.xml`](configs/qwen3-graph-matched.xml) | `cuda` | `flash-graph` | 最大序列 256、4 槽位、64×16 页容量限制 | 跨引擎同容量服务对比 |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) | `mps` | `sdpa` | `qkv=packed`、`rope=cached`、`mlp=packed` | Apple Metal (MPS) 优化预设 |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) | `mlx` | `sdpa` | `qkv=packed`、`rope=standard`、`mlp=packed` | Apple Silicon 原生 MLX 预设 |
| [`qwen3-cpu.xml`](configs/qwen3-cpu.xml) | `cpu` | `sdpa` | `qkv=packed`、`mlp=separate`、上限 32 tokens | 通用 CPU 预设 |
| [`qwen2.5-0.5b.xml`](configs/qwen2.5-0.5b.xml) | `auto` | `sdpa` | `qkv=packed`、`rope=cached`、`mlp=packed` | Qwen2.5（带 QKV Bias）预设 |
| [`mistral-7b.xml`](configs/mistral-7b.xml) | `auto` | `sdpa` | `qkv=packed`、`rope=cached`、滑动窗口 | Mistral 7B 滑动窗口预设 |
| [`gemma3-1b.xml`](configs/gemma3-1b.xml) | `auto` | `sdpa` | `qkv=packed`、全局/局部混合双 RoPE | Gemma 3 1B 纯文本预设 |
| [`inkling2-mini.xml`](configs/inkling2-mini.xml) | `auto` | `standard` | `qkv=separate`、`mlp=separate`、循环层结构 | Inkling-2-Mini NVFP4 MoE 预设 |

</details>

## 实测结果

### 稠密基线（`Qwen/Qwen3-0.6B`）

未量化的 `Qwen/Qwen3-0.6B` 预设（BF16 静态权重约 1.19 GB / 1,136.88 MiB）给出各后端的基础吞吐参考。Apple Silicon 上的 `batch=1` 解码受内存带宽制约，批处理则将一次权重读取分摊给多条序列。下表多请求配置的 `Output tok/s` 为整批汇总吞吐。

#### Apple M4 Max（32 核 GPU，410 GB/s 统一内存带宽）

测试提示词为 `The capital of France is`，批大小与生成上限见下表。在本机对比时请固定相同的 `--output-tokens`。“有效权重带宽”按 `batch=1` 算法口径 `静态权重 GB × Output tok/s` 估算（不含 KV 读写）；`batch=2 / 4` 在多序列间复用同一遍权重读取，CPU 核亦不会打满 410 GB/s 的 GPU 内存总线。

| 预设 / 后端 | 精度 | Batch | 输出 Tokens | TTFT | TPOT | Output tok/s | 有效权重带宽（占 410 GB/s） |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 1 | 64 | 8.04 ms | 4.31 ms | **228.95** | ~273 GB/s (~66%) |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 2 / 4 | 64 | 12.45 / 15.36 ms | — | **426.98 / 794.23** | — |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 1 | 64 | 9.32 ms | 8.19 ms | 121.86 | ~145 GB/s (~35%) |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 2 / 4 | 64 | 17.37 / 22.47 ms | — | 195.42 / 377.34 | — |
| MPS (`standard`, `qkv=packed`) | `bf16` | 1 | 32 | 19.27 ms | 17.92 ms | 55.65 | ~66 GB/s (~16%) |
| CPU (`sdpa`, `qkv=packed`) | `fp32` | 1 | 32 | 65.27 ms | 24.78 ms | 38.39 | — |

#### NVIDIA RTX 6000 Ada（历史 CUDA Graph 基线）

该硬件实测早于本轮量化、Prefill 与投机解码改动。测试使用 PyTorch 2.8 和 BF16，两条提示词分别为 5 和 19 token（`batch=2`），每条生成 32 token，预热 5 次并计时 30 批。`Output tok/s` 为两条提示词的汇总吞吐。

| 优化里程碑配置 | TTFT P50 | TPOT P50 | Output tok/s |
| --- | ---: | ---: | ---: |
| 独立 QKV + `standard` 注意力 | 19.79 ms | 18.50 ms | 107.59 |
| 合并 QKV (`qkv_projection=packed`) | 20.32 ms | 19.05 ms | 104.70 |
| 切换 Eager `flash` 注意力 | 14.01 ms | 13.10 ms | 151.56 |
| Packed 输入 + 缓存 RoPE | 13.38 ms | 12.37 ms | 161.05 |
| 批量 KV + `flash-graph` 图重放 | 14.56 ms | 3.75 ms | 487.09 |
| 编译 RMSNorm/RoPE + 融合残差 + Packed SwiGLU | 15.94 ms | 2.18 ms | **761.21** |

### PyTorch Eager 单请求消融（Apple M4 Max，`batch=1`）

下表在同款 Apple M4 Max（32 核 GPU，410 GB/s）上使用 `Qwen/Qwen3-0.6B` 与 PyTorch 2.9.1，对照各项代码优化前后的单请求耗时与吞吐。MPS 上的运行时权重量化走纯 PyTorch eager 路径，要求 `mlp=separate`，无自定义融合 Metal GEMV 核函数，侧重省显存与代码可读性；MPS 分页注意力同样走 eager 参考实现。

在 28 提示词 token、32 输出 token 的同口径端到端测试中，MPS 稠密 BF16 达到 `86.37 tok/s`（有效权重带宽约 103 GB/s，占 410 GB/s 的 ~25%）。运行时量化路径的有效权重带宽分别约占 410 GB/s 的 ~8%（INT8，`57.11 tok/s`，~34 GB/s）、~1%（NF4，`15.98 tok/s`，~5 GB/s）和 ~2%（FP8，`12.80 tok/s`，~8 GB/s）。macOS `IOAccelerator` 在 28 token 对话提示词上的采样印证了瓶颈来源：原生 MLX 保持约 96% GPU 活跃度（端到端有效权重带宽约 53%）；稠密 MPS 平均 GPU 活跃度约 58%，主要损耗在 Python/MPS eager 调度空隙；INT8 平均约 59%，NF4 与 FP8 虽然 GPU 活跃度达约 89%，但大部分周期消耗在未融合查表与临时解包张量读写上。

| 改动 | 工作负载与指标（`batch=1`） | 优化前 → 优化后 |
| --- | --- | ---: |
| INT8 权重缩放 | MPS，28 个提示词 token，生成 32 个 token，端到端吞吐 | 8.51 → 57.11 tok/s |
| 均匀 INT4 → 每组 64 个权重的 NF4 | 相同 MPS 工作负载，端到端吞吐 | 4.73 → 15.98 tok/s |
| FP8 查表和缩放 | 相同 MPS 工作负载，端到端吞吐 | 5.54 → 12.80 tok/s |
| N-gram 索引查找 | CPU，4,096 token 历史，单次提案耗时 | 0.5829 → 0.0089 ms |
| 共享权重与原位更新草稿缓存 | MPS，同模型作为草稿的 A/B 对照，生成 32 token 的总耗时 | 1,069.8 → 573.6 ms |
| 分块 SnapKV | MPS，256 token、每块 64 token、窗口 128 token，Prefill 耗时 | 508.36 → 111.77 ms |
| 分页注意力 | MPS，256 个提示词 token，页大小 16 token，原精度 KV，TPOT | 175.15 → 19.97 ms |
| 分页注意力与 INT8 KV | 相同 MPS 工作负载，INT8 KV，TPOT | 170.36 → 36.71 ms |

权重量化两轮采用各版本的调优设置。旧版用标准 RoPE、热身一次，优化后 MPS 用缓存 RoPE、热身三次。NF4 将静态权重降至 302.07 MiB（BF16 为 1,136.88 MiB），Prefill logits 与同设备 BF16 基线的余弦相似度从 0.819 提高到 0.948。SnapKV 修正分块保留预算后，KV 保留率从 26.56% 回到 51.56%，该次运行的缓存底层缓冲少占 25% 字节。短上下文分页注意力实测生成的 token ID 与 SDPA 一致。

### CUDA 验证范围

本轮 CUDA 改动覆盖输入校验、量化矩阵乘分派、融合 RMSNorm 和 Graph 配置。验证使用静态检查、CUDA FakeTensor 分派与形状检查，以及 CPU 数值对照。上表消融为 Apple Silicon 实测（历史稠密基线另含 RTX 6000 Ada）。本轮 NVIDIA 核函数、编译产物和 CUDA Graph 重放仍待实卡运行。 [CUDA 等价性测试](tests/test_cuda_optimization_and_parity.py)

## 教程索引

首次阅读可以依次看[分块 Prefill](tutorials/prefill/chunked-prefill.md)、[分页 KV 分配](tutorials/kv-cache/paged-allocation.md) 和[贪心解码](tutorials/decode/greedy-decoding.md)。下表与 Playground 对应，覆盖 21 个主题下的 64 篇英文教程。

### 请求与模型执行

| 阶段 / 模块 | 教程列表 |
| --- | --- |
| **调度器 (Scheduler)** | [Static Batching](tutorials/scheduler/static-batching.md) · [Continuous Batching](tutorials/scheduler/continuous-batching.md) · [Cache-Aware Batching](tutorials/scheduler/cache-aware-batching.md) |
| **前缀复用 (Prefix Reuse)** | [No Reuse](tutorials/prefix-reuse/no-reuse.md) · [Hash-Based APC](tutorials/prefix-reuse/hash-based-apc.md) · [Radix Tree](tutorials/prefix-reuse/radix-tree.md) |
| **输入布局 (Input Layout)** | [Dense Tokens](tutorials/input-layout/dense-tokens.md) · [Packed Tokens](tutorials/input-layout/packed-tokens.md) |
| **并行策略 (Parallelism)** | [Single GPU](tutorials/parallelism/single-gpu.md) · [Tensor Parallel](tutorials/parallelism/tensor-parallel.md) · [Pipeline Parallel](tutorials/parallelism/pipeline-parallel.md) · [Expert Parallel](tutorials/parallelism/expert-parallel.md) · [Context Parallel](tutorials/parallelism/context-parallel.md) |
| **词嵌入与输出头** | [Dense Embedding](tutorials/embedding/dense-embedding.md) · [Vocab Parallel Embedding](tutorials/embedding/vocab-parallel-embedding.md) · [Dense LM Head](tutorials/lm-head/dense-lm-head.md) · [Vocab Parallel LM Head](tutorials/lm-head/vocab-parallel-lm-head.md) |
| **RMSNorm 与残差融合** | [Eager RMSNorm](tutorials/rms-norm/eager-rms-norm.md) · [Compiled RMSNorm](tutorials/rms-norm/compiled-rms-norm.md) · [Separate Add + Norm](tutorials/residual-norm/separate-add-and-norm.md) · [Fused Add + Norm](tutorials/residual-norm/fused-add-and-norm.md) |
| **QKV 与输出投影** | [Separate QKV](tutorials/qkv-projection/separate-qkv.md) · [Packed QKV](tutorials/qkv-projection/packed-qkv.md) · [Tensor Parallel QKV](tutorials/qkv-projection/tensor-parallel-qkv.md) · [Dense Linear](tutorials/output-projection/dense-linear.md) · [Row Parallel Linear](tutorials/output-projection/row-parallel-linear.md) |
| **Q/K Norm 与 RoPE** | [On-Demand RoPE](tutorials/rope/on-demand-rope.md) · [Cached RoPE](tutorials/rope/cached-rope.md) · [Cached Fused RoPE](tutorials/rope/cached-fused-rope.md) · [Cached Fused Q/K Norm + RoPE](tutorials/rope/cached-fused-qk-norm-and-rope.md) |
| **SwiGLU MLP** | [Separate Gate and Up](tutorials/swiglu-mlp/separate-gate-and-up.md) · [Packed Gate and Up](tutorials/swiglu-mlp/packed-gate-and-up.md) · [Tensor Parallel SwiGLU](tutorials/swiglu-mlp/tensor-parallel-swiglu.md) |

### Prefill、注意力与缓存

| 阶段 / 模块 | 教程列表 |
| --- | --- |
| **Prefill 阶段** | [Chunked Prefill](tutorials/prefill/chunked-prefill.md) · [Standard Attention](tutorials/prefill/standard-attention.md) · [FlashAttention](tutorials/prefill/flash-attention.md) · [Paged Attention](tutorials/prefill/paged-attention.md) |
| **注意力后端 (Attention)** | [Standard Attention](tutorials/attention/standard-attention.md) · [PyTorch SDPA Attention](tutorials/attention/sdpa-attention.md) · [FlashAttention](tutorials/attention/flash-attention.md) · [FlashAttention + CUDA Graphs](tutorials/attention/flash-attention-with-cuda-graphs.md) · [Paged Attention](tutorials/attention/paged-attention.md) |
| **KV Cache 与量化** | [Contiguous Allocation](tutorials/kv-cache/contiguous-allocation.md) · [Paged Allocation](tutorials/kv-cache/paged-allocation.md) · [Original Precision](tutorials/kv-cache-quantization/original-precision.md) · [INT8 KV Cache](tutorials/kv-cache-quantization/int8-kv-cache.md) |
| **Prefill 压缩** | [Original Prefill](tutorials/prefill-compression/original-prefill.md) · [Sink + Window](tutorials/prefill-compression/sink-window.md) · [SnapKV Pooling](tutorials/prefill-compression/snapkv.md) · [FastV Token Pruning](tutorials/prefill-compression/fastv.md) |

### 解码与权重存储

| 阶段 / 模块 | 教程列表 |
| --- | --- |
| **Decode 阶段** | [Greedy Decoding](tutorials/decode/greedy-decoding.md) · [CUDA Graph Decoding](tutorials/decode/cuda-graph-decoding.md) |
| **解码策略 (Decoding)** | [Normal Greedy](tutorials/decoding/normal-decoding.md) · [N-gram Lookup](tutorials/decoding/ngram-speculation.md) · [Draft Model](tutorials/decoding/draft-model-speculation.md) · [Tree Speculation](tutorials/decoding/tree-speculation.md) · [Medusa Heads](tutorials/decoding/medusa-heads.md) · [EAGLE Draft Head](tutorials/decoding/eagle-draft-head.md) |
| **CUDA Graph 作用域** | [Decoder Forward](tutorials/cuda-graph-scope/decoder-forward.md) · [Decoder + LM Head + Greedy](tutorials/cuda-graph-scope/decoder-with-lm-head-and-greedy-selection.md) |
| **权重量化 (Weight Quantization)** | [Original Precision](tutorials/weight-quantization/original-precision.md) · [INT8 Weights](tutorials/weight-quantization/int8-weights.md) · [INT4 Weights](tutorials/weight-quantization/int4-weights.md) · [FP8 Weights](tutorials/weight-quantization/fp8-weights.md) |

## 验证

在仓库根目录运行单元和集成测试。Apple Silicon 上安装 `mlx` 扩展后可一并运行原生后端测试。

```bash
python -m unittest discover -s tests -v
```

测试也会核对 64 篇教程与 Playground 链接、打包数据是否一致，并通过 Web 服务逐篇验证渲染。

[MIT 开源协议](LICENSE) · [第三方声明](NOTICE.md)
