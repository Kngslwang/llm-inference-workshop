"""Select how the engine proposes and verifies tokens during decode."""

from enum import Enum


class DecodingStrategy(str, Enum):
    NORMAL = "normal"
    EAGLE = "eagle"
    MEDUSA = "medusa"
    DFLASH = "dflash"
    TREE_SPECULATION = "tree-speculation"


class GraphScope(str, Enum):
    DECODER = "decoder"
    GREEDY = "greedy"
