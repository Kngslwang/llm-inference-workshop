"""Configure model weight, KV cache, and prefill compression independently."""

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class PrefillCompressionStrategy(str, Enum):
    NONE = "none"
    SINK_WINDOW = "sink-window"
    SNAPKV = "snapkv"
    FASTV = "fastv"


@dataclass(frozen=True)
class CompressionConfig:
    """Compression format names, with None preserving original precision and full KV."""

    weight_quantization: Optional[str] = None
    kv_cache_quantization: Optional[str] = None
    prefill_compression: Optional[str] = None
