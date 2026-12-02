"""Packed, single-device QKV projection."""

from torch import nn


class PackedQKVLinear(nn.Linear):
    def __init__(self, input_width, query_width, kv_width, *, bias):
        super().__init__(input_width, query_width + 2 * kv_width, bias=bias)
        self.widths = (query_width, kv_width, kv_width)

    def forward(self, hidden):
        return super().forward(hidden).split(self.widths, dim=-1)
