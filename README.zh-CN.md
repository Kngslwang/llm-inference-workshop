# LLM Inference Workshop

[English](README.md) · [简体中文](README.zh-CN.md)

## 项目概览

LLM Inference Workshop 是一个面向教学与实验的模块化大模型推理工坊，支持在
**NVIDIA CUDA**、**Apple Silicon（PyTorch MPS 与原生 MLX）** 以及 **CPU** 上运行
`Qwen2 / Qwen2.5`、`Qwen3`、`Qwen3 MoE`、`Mistral`、`Llama 3`、`Gemma 2 / 3` 与
`Inkling-2-Loop` 模型。你可以在可点击的交互式管线界面中追踪请求从
Prefill 到 Decode 的全过程，逐项切换引擎策略、权重量化方式（`int8`、`int4`、`fp8`）或模型算子，
直接点击查看对应原理教程，并实时对比延迟、吞吐与显存变化。

## 核心特性

- **全栈本地化 PyTorch 引擎**：完整自研模型前向传播（`qwen2`、`qwen3`、`qwen3_moe`、`llama`、`mistral`、`gemma2`、`gemma3_text`、`inkling2_loop`）、KV Cache 分配器、前缀复用树、调度器、运行时（`int8`、`int4`、`fp8`）与预量化（`FP8`、`AWQ`、`GPTQ`、`ModelOpt NVFP4 / MXFP8`）权重加载，以及多卡并行策略，并对不兼容组合提供明确校验。
- **FlashAttention + CUDA Graph 批量解码**：结合持久 KV 行缓存、`decode` 批处理图捕获与预分配 pinned `host_metadata`，支持 `decoder` 与 `greedy`（含 LM Head 与 Argmax）两种捕获作用域。
- **Apple Silicon 原生加速**：提供跨平台 PyTorch SDPA（`sdpa`）、MPS BF16 实测探针与原生 `F.rms_norm` 加速，并内置可选 Apple MLX 后端（[mlx_backend.py](llm_inference_workshop/engine/mlx_backend.py)），支持容量倍增 CoW KV 复用与单步 `mx.async_eval` 解码流水线。
- **单模块消融与同容量对比基准**：通过 `bench.py` 和 `tune.py` 逐层隔离测量优化收益，或与 Nano-vLLM、SGLang、vLLM 进行同容量 HTTP 服务对比。

## 交互式管线架构

Web Playground（`llm_inference_workshop.web`）与 `InferenceEngine` 中的每个请求都按以下四个阶段流转：

```text
Prompt / Token IDs
  │
  ▼
[1. 请求接入与调度]              scheduler (static | continuous | cache-aware)
  │                              prefix    (none | apc | radix)
  ▼
[2. 批构建与运行器]              input_layout (dense | packed)
  │                              parallelism  (single-gpu | tensor | pipeline | expert | context)
  │                              weight_quantization (none | int8 | int4 | fp8)
  ▼
[3. 模型执行（Prefill / Decode）]
  │  ├─ embedding (dense | vocab_parallel), graph_scope (decoder | greedy)
  │  └─ Transformer Block × N:
  │       rms_norm ─► qkv_projection ─► rope ─► attention ◄──► KV cache (contiguous | paged, none | int8, sink-window | snapkv | fastv)
  │                                               │
  │                                               ▼
  │                                     output_projection ─► residual_norm ─► mlp
  ▼
[4. Token 采样与流式输出]        final RMSNorm ─► lm_head ─► decoding (normal | ngram | draft | tree-speculation | medusa | eagle) ─► EOS / 长度检查
```

## 快速开始与 XML 预设

需使用 Python 3.9 及以上版本。首次运行若本地 Hugging Face 缓存缺失，会自动拉取
`Qwen/Qwen3-0.6B`（也可通过 `--model /path/to/checkpoint` 指定本地权重目录）。

### NVIDIA CUDA

```bash
python -m pip install -r requirements.txt
python -m llm_inference_workshop.web
```

在单卡环境安装 FlashAttention 2 且不传入 `--config` 启动时，Playground 默认加载优化后的
CUDA Graph 预设（`configs/qwen3-graph-optimized.xml`）；否则自动回退至标准注意力基线。启动后打开
[http://127.0.0.1:8765](http://127.0.0.1:8765)。

### Apple Silicon（MPS 与 MLX）

```bash
python -m pip install -e '.[inference,mlx]'
python -m llm_inference_workshop.web --config configs/qwen3-mlx.xml
# 或使用 PyTorch Metal (MPS) 运行：
python -m llm_inference_workshop.web --config configs/qwen3-mps.xml
```

### CPU

```bash
python -m pip install -e '.[inference]'
python -m llm_inference_workshop.web --config configs/qwen3-cpu.xml
```

### 内置 XML 预设清单

| 预设文件 | 设备 | Attention | 核心配置 | 用途 |
| --- | --- | --- | --- | --- |
| [`qwen3.xml`](configs/qwen3.xml) | `cuda` | `standard` | `qkv=packed`，其余全密集基线 | CUDA 基线对比预设 |
| [`qwen3-paged.xml`](configs/qwen3-paged.xml) | `cuda` | `paged` | `scheduler=cache-aware`、`kv_cache=paged`、`prefix=radix` | 分页 KV 与前缀复用示例 |
| [`qwen3-speculative-ngram.xml`](configs/qwen3-speculative-ngram.xml) | `auto` | `sdpa` | `decoding=ngram`、`speculative_tokens=4`、`ngram_size=3` | 零额外权重 N-gram 投机解码预设 |
| [`qwen3-prefill-snapkv.xml`](configs/qwen3-prefill-snapkv.xml) | `auto` | `sdpa` | `prefill_compression=snapkv`、`keep_ratio=0.5`、`prefix=none` | SnapKV Prefill KV 压缩预设 |
| [`qwen3-graph.xml`](configs/qwen3-graph.xml) | `cuda` | `flash-graph` | `input_layout=packed`、`rope=cached` | CUDA Graph 基线预设 |
| [`qwen3-graph-separate-qkv.xml`](configs/qwen3-graph-separate-qkv.xml) | `cuda` | `flash-graph` | `qkv=separate`，开启其余层融合优化 | 独立 QKV 对照实验 |
| [`qwen3-graph-optimized.xml`](configs/qwen3-graph-optimized.xml) | `cuda` | `flash-graph` | `qkv=packed`、`rope=cached-fused`、`rms_norm=compiled`、`residual_norm=fused`、`mlp=packed` | 单卡 CUDA 最快预设 |
| [`qwen3-graph-matched.xml`](configs/qwen3-graph-matched.xml) | `cuda` | `flash-graph` | 最大序列 256、4 槽位、64×16 页容量限制 | 跨引擎同容量服务对比 |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) | `mps` | `sdpa` | `qkv=packed`、`rope=cached`、`mlp=packed` | Apple Metal (MPS) 优化预设 |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) | `mlx` | `sdpa` | `qkv=packed`、`rope=standard`、`mlp=packed` | Apple Silicon 原生 MLX 预设 |
| [`qwen3-cpu.xml`](configs/qwen3-cpu.xml) | `cpu` | `sdpa` | `qkv=packed`、`mlp=separate`、上限 32 tokens | 通用 CPU 预设 |
| [`qwen2.5-0.5b.xml`](configs/qwen2.5-0.5b.xml) | `auto` | `sdpa` | `qkv=packed`、`rope=cached`、`mlp=packed` | Qwen2.5（带 QKV Bias）预设 |
| [`mistral-7b.xml`](configs/mistral-7b.xml) | `auto` | `sdpa` | `qkv=packed`、`rope=cached`、滑动窗口 | Mistral 7B 滑动窗口预设 |
| [`gemma3-1b.xml`](configs/gemma3-1b.xml) | `auto` | `sdpa` | `qkv=packed`、全局/局部混合双 RoPE | Gemma 3 1B 纯文本预设 |
| [`inkling2-mini.xml`](configs/inkling2-mini.xml) | `auto` | `standard` | `qkv=separate`、`mlp=separate`、循环层结构 | Inkling-2-Mini NVFP4 MoE 预设 |

## 实操实验指南

### 1. NVIDIA CUDA：对比 Eager Attention 与 CUDA Graph 解码

请先安装与 Python、PyTorch、CUDA 版本匹配的 FlashAttention 2 wheel
（[FlashAttention releases](https://github.com/Dao-AILab/flash-attention/releases)），再用基线配置启动 Playground：

```bash
python -m llm_inference_workshop.web --config configs/qwen3.xml
```

1. 输入 `The capital of France is`，点击 **Add prompt** 添加 `The capital of Spain is`，将生成上限设为 **32** 并连续运行两次（第一次包含加载权重，以第二次热启动结果作为标准注意力基线）。
2. 在管线图中点击 **Attention backend** 并切换为 **FlashAttention + CUDA graphs**，将视图切换至 **Decode** 查看 Graph 捕获与重放阶段；先热身运行一次完成捕获，再运行一次测速。
3. 在 **Compare runs** 中重点观察 **TTFT** 与 **TPOT**。CUDA Graph 重放直接作用于每个 Decode 步，因此 TPOT 降幅最显著。源码参考：[Batched KV attention and replay](llm_inference_workshop/engine/decoding/cuda_graph.py#L59)。

以下为单卡 **NVIDIA RTX 6000 Ada** 上 `Qwen/Qwen3-0.6B` 的实测演进数据（PyTorch 2.8，BF16，2 条 Prompt `[5, 19]` tokens，每条固定生成 32 tokens，5 次预热 + 30 次计时）：

| 优化里程碑配置 | TTFT P50 | TPOT P50 | Output tok/s |
| --- | ---: | ---: | ---: |
| 独立 QKV + `standard` 注意力 | 19.79 ms | 18.50 ms | 107.59 |
| 合并 QKV (`qkv_projection=packed`) | 20.32 ms | 19.05 ms | 104.70 |
| 切换 Eager `flash` 注意力 | 14.01 ms | 13.10 ms | 151.56 |
| Packed 输入 + 缓存 RoPE | 13.38 ms | 12.37 ms | 161.05 |
| 批量 KV + `flash-graph` 图重放 | 14.56 ms | 3.75 ms | 487.09 |
| 编译 RMSNorm/RoPE + 融合残差 + Packed SwiGLU | 15.94 ms | 2.18 ms | **761.21** |

### 2. Apple Silicon：对比 CPU、PyTorch MPS SDPA 与原生 MLX

在 Mac 上使用 `bench.py` 直接测试三套预设：

```bash
python bench.py --config configs/qwen3-cpu.xml --prompt "The capital of France is" --output-tokens 32
python bench.py --config configs/qwen3-mps.xml --prompt "The capital of France is" --output-tokens 64
python bench.py --config configs/qwen3-mlx.xml --prompt "The capital of France is" --output-tokens 64
```

以下为 **Apple M4 Max** 上 `Qwen/Qwen3-0.6B`（`"The capital of France is"`）的实测数据：

| 预设 / 后端 | 精度 | Batch | 输出 Tokens | TTFT | TPOT | Output tok/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU (`sdpa`, `qkv=packed`) | `fp32` | 1 | 32 | 65.27 ms | 24.78 ms | 38.39 |
| MPS (`standard`, `qkv=packed`) | `bf16` | 1 | 32 | 19.27 ms | 17.92 ms | 55.65 |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 1 | 64 | 9.32 ms | 8.19 ms | 121.86 |
| [`qwen3-mps.xml`](configs/qwen3-mps.xml) (`sdpa` + `F.rms_norm`) | `bf16` | 2 / 4 | 64 | 17.37 / 22.47 ms | — | 195.42 / 377.34 |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 1 | 64 | 8.04 ms | 4.31 ms | **228.95** |
| [`qwen3-mlx.xml`](configs/qwen3-mlx.xml) (`sdpa` + `async_eval`) | `bf16` | 2 / 4 | 64 | 12.45 / 15.36 ms | — | **426.98 / 794.23** |

### 3. 命令行推理、单模块消融与自动调优

```bash
# 命令行批处理/单条推理（支持 --device、--rope、--graph-scope 覆盖 XML 配置）
llm-inference-workshop --config configs/qwen3.xml --device auto --prompt "The capital of France is" --out -

# 在优化预设基础上对比 packed vs separate QKV 性能差异
python bench.py --compare-serving --launch-defaults --backends workshop \
  --config configs/qwen3-graph-optimized.xml \
  --selection 'separate-qkv:qkv_projection=separate' \
  --prompt "The capital of France is" \
  --extra-prompt "The capital of Spain is" \
  --output-tokens 32 --warmup 3 --runs 10 --detailed

# 在 CUDA 或 MPS 上自动搜索单卡最优层组合
python tune.py --config configs/qwen3-mps.xml --device mps
```

对比结果中的 **TPOT P50** 与 **Output tok/s**，也可替换为 `--selection 'eager-rms:rms_norm=eager'`
独立观察 TorchInductor 编译带来的加速。源码参考：[PackedQKVLinear](llm_inference_workshop/layers/projection.py#L6)、
[RMSNorm](llm_inference_workshop/layers/transformer.py#L22)。

## 硬件与功能支持矩阵

| 功能 / 策略 | NVIDIA CUDA | Apple MPS | Apple MLX | CPU |
| --- | --- | --- | --- | --- |
| Attention (`standard`, `sdpa`, `paged`) | 支持 | 支持 | 仅 `standard`、`sdpa` | 支持 |
| Attention (`flash`, `flash-graph`) | 支持（需 FA2 + CUDA） | 不支持 | 不支持 | 不支持 |
| CUDA Graph Scope (`decoder`, `greedy`) | 支持（`flash-graph`） | 不支持 | 仅 `decoder` | 不支持 |
| KV Cache (`contiguous`, `paged`) | 支持 | 支持 | 仅 `contiguous`（CoW） | 支持 |
| 前缀复用 (`none`, `apc`, `radix`) | 支持 | 支持 | 支持 | 支持 |
| 权重量化 (`int8` / `int4` / `fp8`) 与 INT8 KV Cache | 支持 | 支持 | 不支持 | 支持 |
| 模型家族 (PyTorch) | `qwen2`、`qwen3`、`qwen3_moe`、`llama`、`mistral`、`gemma2`、`gemma3_text`、`inkling2_loop` | 与 CUDA 一致 | `qwen2`、`qwen3`、`llama`、`mistral` | 与 CUDA 一致 |
| RoPE (`standard`, `cached`) | 支持 | 支持 | 支持 | 支持 |
| RoPE (`cached-fused`, `cached-qk-fused`) | 支持 | 回退 Eager | 不支持 | 回退 Eager |
| RMSNorm (`compiled`) / Residual (`fused`) | 支持 | 回退 Eager | 不支持（仅 `eager` / `separate`） | 回退 Eager |
| SwiGLU MLP (`separate`, `packed`) | 支持 | 支持 | 支持 | 支持 |
| 多卡并行 (`tensor`, `pipeline`, `expert`, `context`) | 支持（`torchrun` / 多 GPU） | 仅 `single-gpu` | 仅 `single-gpu` | 仅 `single-gpu` |
| Web 内存遥测 (`Peak` / `Mean MiB`) | 支持（`torch.cuda`） | 支持（`torch.mps` 采样） | 支持（`mx.get_peak_memory`） | 不可用 |

## 教程导航（21 个主题共 64 篇英文交互教程）

Playground 管线图中的每个可点击节点与阶段都会直接跳转到以下对应教程（通过 `/tutorials/<topic>/<guide>.md` 提供渲染页面）：

| 阶段 / 模块 | 教程列表 |
| --- | --- |
| **调度器 (Scheduler)** | [Static Batching](tutorials/scheduler/static-batching.md) · [Continuous Batching](tutorials/scheduler/continuous-batching.md) · [Cache-Aware Batching](tutorials/scheduler/cache-aware-batching.md) |
| **前缀复用 (Prefix Reuse)** | [No Reuse](tutorials/prefix-reuse/no-reuse.md) · [Hash-Based APC](tutorials/prefix-reuse/hash-based-apc.md) · [Radix Tree](tutorials/prefix-reuse/radix-tree.md) |
| **输入布局 (Input Layout)** | [Dense Tokens](tutorials/input-layout/dense-tokens.md) · [Packed Tokens](tutorials/input-layout/packed-tokens.md) |
| **并行策略 (Parallelism)** | [Single GPU](tutorials/parallelism/single-gpu.md) · [Tensor Parallel](tutorials/parallelism/tensor-parallel.md) · [Pipeline Parallel](tutorials/parallelism/pipeline-parallel.md) · [Expert Parallel](tutorials/parallelism/expert-parallel.md) · [Context Parallel](tutorials/parallelism/context-parallel.md) |
| **权重量化 (Weight Quantization)** | [Original Precision](tutorials/weight-quantization/original-precision.md) · [INT8 Weights](tutorials/weight-quantization/int8-weights.md) · [INT4 Weights](tutorials/weight-quantization/int4-weights.md) · [FP8 Weights](tutorials/weight-quantization/fp8-weights.md) |
| **Prefill 阶段** | [Chunked Prefill](tutorials/prefill/chunked-prefill.md) · [Standard Attention](tutorials/prefill/standard-attention.md) · [FlashAttention](tutorials/prefill/flash-attention.md) · [Paged Attention](tutorials/prefill/paged-attention.md) |
| **Prefill 压缩** | [Original Prefill](tutorials/prefill-compression/original-prefill.md) · [Sink + Window](tutorials/prefill-compression/sink-window.md) · [SnapKV Pooling](tutorials/prefill-compression/snapkv.md) · [FastV Token Pruning](tutorials/prefill-compression/fastv.md) |
| **Decode 阶段** | [Greedy Decoding](tutorials/decode/greedy-decoding.md) · [CUDA Graph Decoding](tutorials/decode/cuda-graph-decoding.md) |
| **解码策略 (Decoding)** | [Normal Greedy](tutorials/decoding/normal-decoding.md) · [N-gram Lookup](tutorials/decoding/ngram-speculation.md) · [Draft Model](tutorials/decoding/draft-model-speculation.md) · [Tree Speculation](tutorials/decoding/tree-speculation.md) · [Medusa Heads](tutorials/decoding/medusa-heads.md) · [EAGLE Draft Head](tutorials/decoding/eagle-draft-head.md) |
| **词嵌入与输出头** | [Dense Embedding](tutorials/embedding/dense-embedding.md) · [Vocab Parallel Embedding](tutorials/embedding/vocab-parallel-embedding.md) · [Dense LM Head](tutorials/lm-head/dense-lm-head.md) · [Vocab Parallel LM Head](tutorials/lm-head/vocab-parallel-lm-head.md) |
| **CUDA Graph 作用域** | [Decoder Forward](tutorials/cuda-graph-scope/decoder-forward.md) · [Decoder + LM Head + Greedy](tutorials/cuda-graph-scope/decoder-with-lm-head-and-greedy-selection.md) |
| **RMSNorm 与残差融合** | [Eager RMSNorm](tutorials/rms-norm/eager-rms-norm.md) · [Compiled RMSNorm](tutorials/rms-norm/compiled-rms-norm.md) · [Separate Add + Norm](tutorials/residual-norm/separate-add-and-norm.md) · [Fused Add + Norm](tutorials/residual-norm/fused-add-and-norm.md) |
| **QKV 与输出投影** | [Separate QKV](tutorials/qkv-projection/separate-qkv.md) · [Packed QKV](tutorials/qkv-projection/packed-qkv.md) · [Tensor Parallel QKV](tutorials/qkv-projection/tensor-parallel-qkv.md) · [Dense Linear](tutorials/output-projection/dense-linear.md) · [Row Parallel Linear](tutorials/output-projection/row-parallel-linear.md) |
| **Q/K Norm 与 RoPE** | [On-Demand RoPE](tutorials/rope/on-demand-rope.md) · [Cached RoPE](tutorials/rope/cached-rope.md) · [Cached Fused RoPE](tutorials/rope/cached-fused-rope.md) · [Cached Fused Q/K Norm + RoPE](tutorials/rope/cached-fused-qk-norm-and-rope.md) |
| **注意力后端 (Attention)** | [Standard Attention](tutorials/attention/standard-attention.md) · [PyTorch SDPA Attention](tutorials/attention/sdpa-attention.md) · [FlashAttention](tutorials/attention/flash-attention.md) · [FlashAttention + CUDA Graphs](tutorials/attention/flash-attention-with-cuda-graphs.md) · [Paged Attention](tutorials/attention/paged-attention.md) |
| **KV Cache 与量化** | [Contiguous Allocation](tutorials/kv-cache/contiguous-allocation.md) · [Paged Allocation](tutorials/kv-cache/paged-allocation.md) · [Original Precision](tutorials/kv-cache-quantization/original-precision.md) · [INT8 KV Cache](tutorials/kv-cache-quantization/int8-kv-cache.md) |
| **SwiGLU MLP** | [Separate Gate and Up](tutorials/swiglu-mlp/separate-gate-and-up.md) · [Packed Gate and Up](tutorials/swiglu-mlp/packed-gate-and-up.md) · [Tensor Parallel SwiGLU](tutorials/swiglu-mlp/tensor-parallel-swiglu.md) |

## 测试与开源协议

运行离线合成模型与回归测试套件（未安装 `mlx` 时相关测试会自动跳过）：

```bash
python -m unittest discover -s tests -v
```

[MIT license](LICENSE) · [Third-party notices](NOTICE.md)
