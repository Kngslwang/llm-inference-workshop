"""Select how the engine proposes and verifies tokens during decode."""

from enum import Enum


class DecodingStrategy(str, Enum):
    NORMAL = "normal"
    NGRAM = "ngram"
    DRAFT = "draft"
    TREE_SPECULATION = "tree-speculation"
    MEDUSA = "medusa"
    EAGLE = "eagle"
    DFLASH = "dflash"


class GraphScope(str, Enum):
    DECODER = "decoder"
    GREEDY = "greedy"
