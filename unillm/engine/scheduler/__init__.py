"""Select which requests run together at each inference step."""

from enum import Enum


class SchedulerStrategy(str, Enum):
    STATIC = "static"
    CONTINUOUS = "continuous"
    CACHE_AWARE = "cache-aware"
