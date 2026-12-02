"""Top-k MoE routing with rank-local experts and replicated output."""

import torch
import torch.distributed as dist
from torch import nn


class ExpertParallelMoE(nn.Module):
    """A reference router for MoE checkpoints that supply their own experts."""

    def __init__(self, router, experts, top_k, *, normalize=True, shard=True):
        super().__init__()
        if not 1 <= top_k <= len(experts):
            raise ValueError("expert top_k must be between one and the expert count")
        self.gate = router
        self.top_k = top_k
        self.normalize = normalize
        distributed = shard and dist.is_initialized()
        self.world = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0
        self.indices = tuple(range(rank, len(experts), self.world))
        self.experts = nn.ModuleList(experts[index] for index in self.indices)

    def forward(self, hidden):
        flat = hidden.flatten(0, -2)
        weights, routing = self.gate(flat).float().softmax(-1).topk(self.top_k, dim=-1)
        if self.normalize:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(flat)
        for index, expert in zip(self.indices, self.experts):
            rows, slots = torch.where(routing == index)
            if rows.numel():
                selected = expert(flat.index_select(0, rows))
                output.index_add_(0, rows, selected * weights[rows, slots, None].to(selected.dtype))
        if self.world > 1:
            dist.all_reduce(output)
        return output.reshape_as(hidden)
