"""Describe how inference work is distributed across GPUs."""

from enum import Enum


class ParallelismStrategy(str, Enum):
    SINGLE_GPU = "single-gpu"
    TENSOR = "tensor"
    PIPELINE = "pipeline"
    EXPERT = "expert"
    CONTEXT = "context"
