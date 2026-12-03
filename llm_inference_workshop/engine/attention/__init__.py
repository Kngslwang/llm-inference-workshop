"""Select the attention kernel used during prefill and decode."""

from enum import Enum


class QKVProjection(str, Enum):
    SEPARATE = "separate"
    PACKED = "packed"
    TENSOR_PARALLEL = "tensor_parallel"


class AttentionBackend(str, Enum):
    STANDARD = "standard"
    SDPA = "sdpa"
    FLASH = "flash"
    FLASH_GRAPH = "flash-graph"
    PAGED = "paged"
