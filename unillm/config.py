"""User-selected settings for a future inference runtime."""

from dataclasses import dataclass, field

from .engine.attention import AttentionBackend, QKVProjection
from .engine.compression import CompressionConfig
from .engine.decoding import DecodingStrategy
from .engine.kv_cache import KVCacheAllocation
from .engine.parallelism import ParallelismStrategy
from .engine.prefix import PrefixStrategy
from .engine.scheduler import SchedulerStrategy
from .models import QWEN3_0_6B

LAYER_CHOICES = {
    "input_layout": ("dense", "packed"),
    "embedding": ("dense", "vocab_parallel"),
    "qkv_projection": ("separate", "packed", "tensor_parallel"),
    "rope": ("standard", "cached"),
    "output_projection": ("dense", "row_parallel"),
    "residual_norm": ("separate", "fused"),
    "mlp": ("separate", "packed", "tensor_parallel"),
    "lm_head": ("dense", "vocab_parallel"),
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

    def __post_init__(self):
        for name, choices in LAYER_CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of: {', '.join(choices)}")
