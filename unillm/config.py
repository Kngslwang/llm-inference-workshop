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
    qkv_projection: QKVProjection = QKVProjection.SEPARATE
