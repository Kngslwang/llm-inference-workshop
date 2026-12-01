"""Configure model weight and KV cache compression independently."""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class CompressionConfig:
    """Quantization format names, with None preserving original precision."""

    weight_quantization: Optional[str] = None
    kv_cache_quantization: Optional[str] = None
