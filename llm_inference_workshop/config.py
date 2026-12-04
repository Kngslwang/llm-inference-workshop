"""User-selected model layers and engine policies."""

from dataclasses import dataclass, field
from typing import Optional

from .engine.attention import AttentionBackend, QKVProjection
from .engine.compression import CompressionConfig, PrefillCompressionStrategy
from .engine.decoding import DecodingStrategy, GraphScope
from .engine.kv_cache import KVCacheAllocation
from .engine.parallelism import ParallelismStrategy
from .engine.prefix import PrefixStrategy
from .engine.scheduler import SchedulerStrategy
from .models import QWEN3_0_6B

LAYER_CHOICES = {
    "input_layout": ("dense", "packed"),
    "embedding": ("dense", "vocab_parallel"),
    "qkv_projection": ("separate", "packed", "tensor_parallel"),
    "rope": ("standard", "cached", "cached-fused", "cached-qk-fused"),
    "output_projection": ("dense", "row_parallel"),
    "rms_norm": ("eager", "compiled"),
    "residual_norm": ("separate", "fused"),
    "mlp": ("separate", "packed", "tensor_parallel"),
    "lm_head": ("dense", "vocab_parallel"),
}

ENGINE_CHOICES = {
    "scheduler": tuple(value.value for value in SchedulerStrategy),
    "kv_cache": tuple(value.value for value in KVCacheAllocation),
    "prefix": tuple(value.value for value in PrefixStrategy),
    "attention": tuple(value.value for value in AttentionBackend),
    "graph_scope": tuple(value.value for value in GraphScope),
    "decoding": (
        DecodingStrategy.NORMAL.value,
        DecodingStrategy.NGRAM.value,
        DecodingStrategy.DRAFT.value,
        DecodingStrategy.TREE_SPECULATION.value,
        DecodingStrategy.MEDUSA.value,
        DecodingStrategy.EAGLE.value,
    ),
    "weight_quantization": ("none", "int8", "int4", "fp8"),
    "kv_cache_quantization": ("none", "int8"),
    "prefill_compression": tuple(value.value for value in PrefillCompressionStrategy),
    "parallelism": tuple(value.value for value in ParallelismStrategy),
}


@dataclass(frozen=True)
class EngineConfig:
    """Describe an engine configuration without initializing GPU resources."""

    model_id: str = QWEN3_0_6B
    device: str = "cuda"
    scheduler: SchedulerStrategy = SchedulerStrategy.STATIC
    kv_cache: KVCacheAllocation = KVCacheAllocation.CONTIGUOUS
    prefix: PrefixStrategy = PrefixStrategy.NONE
    attention: AttentionBackend = AttentionBackend.STANDARD
    decoding: DecodingStrategy = DecodingStrategy.NORMAL
    compression: CompressionConfig = field(default_factory=CompressionConfig)
    parallelism: ParallelismStrategy = ParallelismStrategy.SINGLE_GPU
    qkv_projection: QKVProjection = QKVProjection.PACKED
    input_layout: str = "dense"
    embedding: str = "dense"
    rope: str = "standard"
    output_projection: str = "dense"
    residual_norm: str = "separate"
    mlp: str = "separate"
    lm_head: str = "dense"
    max_batch_size: int = 4
    max_step_tokens: int = 512
    prefill_chunk_size: int = 256
    page_size: int = 16
    max_cache_pages: int = 512
    prefix_cache_entries: int = 16
    rms_norm: str = "eager"
    max_sequence_tokens: Optional[int] = None
    graph_scope: GraphScope = GraphScope.DECODER
    draft_model_id: Optional[str] = None
    speculative_tokens: int = 4
    ngram_size: int = 3
    tree_width: int = 2
    prefill_sink_tokens: int = 4
    prefill_window_tokens: int = 128
    prefill_keep_ratio: float = 0.5
    fastv_layer: int = 2

    def __post_init__(self):
        for name, choices in LAYER_CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of: {', '.join(choices)}")
        PrefillCompressionStrategy(self.compression.prefill_compression or "none")
        if (
            self.compression.weight_quantization not in (None, "int8", "int4", "fp8")
            or self.compression.kv_cache_quantization not in (None, "int8")
        ):
            raise ValueError("compression supports none, int8, int4, and fp8 weights, and none or int8 KV")
        decoding = DecodingStrategy(self.decoding)
        if decoding is DecodingStrategy.DFLASH:
            raise ValueError("decoding=dflash is not supported")
        scope = GraphScope(self.graph_scope)
        if scope is GraphScope.GREEDY and self.attention != AttentionBackend.FLASH_GRAPH:
            raise ValueError("graph_scope=greedy requires attention=flash-graph")
        if decoding is not DecodingStrategy.NORMAL and self.attention == AttentionBackend.FLASH_GRAPH:
            raise ValueError("flash-graph requires decoding=normal")
        if min(
            self.max_batch_size, self.prefill_chunk_size, self.page_size, self.max_cache_pages,
            self.speculative_tokens, self.ngram_size, self.tree_width,
            self.prefill_sink_tokens, self.prefill_window_tokens, self.fastv_layer,
        ) < 1:
            raise ValueError("batch, chunk, cache, speculation, and prefill compression limits must be positive")
        if not 0.0 < float(self.prefill_keep_ratio) <= 1.0:
            raise ValueError("prefill_keep_ratio must be in (0.0, 1.0]")
        if self.max_step_tokens < self.max_batch_size:
            raise ValueError("max_step_tokens must be at least max_batch_size")
        if self.prefix_cache_entries < 0:
            raise ValueError("prefix_cache_entries cannot be negative")
        if self.max_sequence_tokens is not None and self.max_sequence_tokens < 1:
            raise ValueError("max_sequence_tokens must be positive")

    def require_layer_runtime(self):
        """Protect legacy callers that only time or stream model layer choices."""
        defaults = EngineConfig()
        for field_name in (
            "scheduler", "kv_cache", "prefix", "attention", "decoding", "graph_scope", "parallelism", "compression",
            "max_batch_size", "max_step_tokens", "prefill_chunk_size",
            "page_size", "max_cache_pages", "prefix_cache_entries", "max_sequence_tokens",
            "draft_model_id", "speculative_tokens", "ngram_size", "tree_width",
            "prefill_sink_tokens", "prefill_window_tokens", "prefill_keep_ratio", "fastv_layer",
        ):
            if getattr(self, field_name) != getattr(defaults, field_name):
                raise ValueError(f"{field_name} requires the InferenceEngine runner or llm-inference-workshop CLI")
