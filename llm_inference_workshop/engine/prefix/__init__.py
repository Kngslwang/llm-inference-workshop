"""Find and reuse cached KV states for matching prompt prefixes."""

from enum import Enum


class PrefixStrategy(str, Enum):
    NONE = "none"
    APC = "apc"
    RADIX = "radix"
