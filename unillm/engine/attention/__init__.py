"""Select the attention kernel used during prefill and decode."""

from enum import Enum


class AttentionBackend(str, Enum):
    STANDARD = "standard"
    FLASH = "flash"
    PAGED = "paged"
