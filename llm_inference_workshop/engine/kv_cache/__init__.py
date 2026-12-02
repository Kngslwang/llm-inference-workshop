"""Allocate and track the GPU memory that holds attention keys and values."""

from enum import Enum


class KVCacheAllocation(str, Enum):
    CONTIGUOUS = "contiguous"
    PAGED = "paged"
