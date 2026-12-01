"""Tensor-parallel weights and collectives for replicated request batches."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class TensorParallel:
    def __init__(self):
        if not dist.is_initialized() or dist.get_world_size() < 2:
            raise ValueError("tensor-parallel layers require torchrun with at least two ranks")
        self.rank = dist.get_rank()
        self.size = dist.get_world_size()

    def shard(self, tensor, dim):
        if tensor.size(dim) % self.size:
            raise ValueError(f"dimension {tensor.size(dim)} must divide across {self.size} ranks")
        return tensor.chunk(self.size, dim=dim)[self.rank]

    def sum(self, tensor):
        dist.all_reduce(tensor)
        return tensor

    def gather(self, tensor):
        # Collective output buffers must be writable by the distributed backend.
        with torch.inference_mode(False):
            parts = [torch.empty_like(tensor) for _ in range(self.size)]
        dist.all_gather(parts, tensor.contiguous())
        return torch.cat(parts, dim=-1)


def _parameter(tensor):
    return nn.Parameter(tensor.detach().clone())


class VocabParallelEmbedding(nn.Module):
    def __init__(self, embedding, parallel):
        super().__init__()
        self.parallel = parallel
        self.weight = _parameter(parallel.shard(embedding.weight, 0))
        self.start = parallel.rank * self.weight.size(0)

    def forward(self, input_ids):
        local = input_ids - self.start
        owned = (local >= 0) & (local < self.weight.size(0))
        embedded = F.embedding(local.masked_fill(~owned, 0), self.weight)
        return self.parallel.sum(embedded.masked_fill(~owned.unsqueeze(-1), 0))


class ParallelLMHead(nn.Module):
    def __init__(self, lm_head, parallel):
        super().__init__()
        self.parallel = parallel
        self.weight = _parameter(parallel.shard(lm_head.weight, 0))

    def forward(self, hidden):
        # Each rank samples the same token, using logits in original vocabulary order.
        return self.parallel.gather(F.linear(hidden, self.weight))


class RowParallelLinear(nn.Module):
    def __init__(self, linear, parallel, *, input_is_sharded):
        super().__init__()
        self.parallel = parallel
        self.input_is_sharded = input_is_sharded
        self.weight = _parameter(parallel.shard(linear.weight, 1))
        bias = linear.bias if parallel.rank == 0 else None
        self.bias = _parameter(bias) if bias is not None else None

    def forward(self, hidden):
        local = hidden if self.input_is_sharded else self.parallel.shard(hidden, -1)
        return self.parallel.sum(F.linear(local, self.weight, self.bias))


class GatheredInputLinear(nn.Module):
    def __init__(self, linear, parallel):
        super().__init__()
        self.linear = linear
        self.parallel = parallel

    def forward(self, hidden):
        return self.linear(self.parallel.gather(hidden))


class QKVParallelLinear(nn.Module):
    def __init__(self, packed, parallel, head_dim):
        super().__init__()
        if any(width // head_dim % parallel.size for width in packed.widths):
            raise ValueError("query and KV head counts must divide across tensor-parallel ranks")
        self.widths = tuple(width // parallel.size for width in packed.widths)
        self.weight = _parameter(self._pack_shards(packed.weight, packed.widths, parallel))
        self.bias = (
            _parameter(self._pack_shards(packed.bias, packed.widths, parallel))
            if packed.bias is not None else None
        )

    @staticmethod
    def _pack_shards(tensor, widths, parallel):
        return torch.cat([parallel.shard(part, 0) for part in tensor.split(widths, dim=0)])

    def forward(self, hidden):
        return F.linear(hidden, self.weight, self.bias).split(self.widths, dim=-1)
