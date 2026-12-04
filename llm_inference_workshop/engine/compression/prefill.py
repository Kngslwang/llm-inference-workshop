"""Prefill KV and token compression strategies: Sink-Window, SnapKV, and FastV."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor
from torch.nn import functional as F

from . import PrefillCompressionStrategy


def _repeat_kv_heads(key: Tensor, num_query_heads: int) -> Tensor:
    kv_heads = key.size(1)
    if kv_heads == num_query_heads:
        return key
    if num_query_heads % kv_heads != 0:
        raise ValueError(f"query heads ({num_query_heads}) must be divisible by KV heads ({kv_heads})")
    return key.repeat_interleave(num_query_heads // kv_heads, dim=1)


class SinkWindowCompressor:
    """StreamingLLM-style attention-sink + sliding local window KV cache eviction."""

    @staticmethod
    def compress_cache(cache, num_layers: int, *, sink_tokens: int, window_tokens: int) -> int:
        if sink_tokens < 1 or window_tokens < 1:
            raise ValueError("sink_tokens and window_tokens must be positive")
        evicted = 0
        keep_sink_window = getattr(cache, "keep_sink_window", None)
        if keep_sink_window is not None:
            for layer_idx in range(num_layers):
                evicted += keep_sink_window(layer_idx, sink_tokens, window_tokens)
            return evicted
        limit = sink_tokens + window_tokens
        for layer_idx in range(num_layers):
            seq_len = cache.get_seq_length(layer_idx)
            if seq_len <= limit:
                continue
            kept = [*range(sink_tokens), *range(seq_len - window_tokens, seq_len)]
            evicted += cache.keep_indices(layer_idx, kept)
        return evicted


class SnapKVCompressor:
    """Observation-window attention scoring with 1-D pooling to retain salient prefix KV."""

    @staticmethod
    def score_and_compress_layer(
        query: Tensor,
        cache,
        layer_idx: int,
        *,
        scale: float,
        sink_tokens: int,
        window_tokens: int,
        keep_ratio: float,
        softcap: Optional[float] = None,
        pooling_kernel: int = 5,
    ) -> int:
        if query.size(-2) < 1 or not 0.0 < keep_ratio <= 1.0:
            return 0
        if sink_tokens < 1 or window_tokens < 1:
            raise ValueError("sink_tokens and window_tokens must be positive")
        key_len = cache.get_seq_length(layer_idx)
        if key_len == 0:
            return 0
        logical_len = cache.get_logical_length(layer_idx) if hasattr(cache, "get_logical_length") else key_len
        obs = min(window_tokens, query.size(-2), key_len)
        prefix_len = key_len - obs
        budget = max(sink_tokens + obs, int(round(logical_len * keep_ratio)))
        if prefix_len <= sink_tokens or budget >= key_len:
            return 0

        mid_budget = min(prefix_len - sink_tokens, max(0, budget - sink_tokens - obs))
        if mid_budget == 0:
            keep_sink_window = getattr(cache, "keep_sink_window", None)
            if keep_sink_window is not None:
                return keep_sink_window(layer_idx, sink_tokens, obs)
            return cache.keep_indices(layer_idx, [*range(sink_tokens), *range(prefix_len, key_len)])

        keys = cache.get_keys(layer_idx, dtype=query.dtype)
        if keys is None:
            return 0
        k_prefix = _repeat_kv_heads(keys[..., :prefix_len, :], query.size(1))
        q_obs = query[..., -obs:, :]
        logits = (q_obs @ k_prefix.transpose(-1, -2)) * scale
        if softcap is not None:
            logits = torch.tanh(logits.float() / softcap) * softcap
            importance = torch.softmax(logits, dim=-1).mean(dim=(0, 1, 2))
        else:
            importance = torch.softmax(logits, dim=-1, dtype=torch.float32).mean(dim=(0, 1, 2))
        if pooling_kernel > 1 and prefix_len >= 3:
            k_sz = min(pooling_kernel, prefix_len if prefix_len % 2 == 1 else prefix_len - 1)
            if k_sz >= 3:
                importance = F.max_pool1d(
                    importance.view(1, 1, -1), kernel_size=k_sz, stride=1, padding=k_sz // 2,
                ).view(-1)

        mid_scores = importance[sink_tokens:prefix_len]
        if mid_scores.device.type != "cpu":
            mid_scores = mid_scores.cpu()
        top_mid = (torch.topk(mid_scores, k=mid_budget, sorted=False).indices + sink_tokens).sort().values.tolist()
        kept = [*range(sink_tokens), *top_mid, *range(prefix_len, key_len)]
        return cache.keep_indices(layer_idx, kept)


class FastVTokenPruner:
    """Importance-guided early-layer hidden-state token pruning after ``fastv_layer``."""

    @staticmethod
    def compute_chunk_scores(
        query: Tensor,
        key: Tensor,
        *,
        scale: float,
        obs_tokens: int,
        softcap: Optional[float] = None,
    ) -> Tensor:
        seq_len = query.size(-2)
        obs = max(1, min(obs_tokens, seq_len))
        k_rep = _repeat_kv_heads(key, query.size(1))
        q_obs = query[..., -obs:, :]
        logits = (q_obs.float() @ k_rep.float().transpose(-1, -2)) * scale
        if softcap is not None:
            logits = torch.tanh(logits / softcap) * softcap
        q_pos = torch.arange(seq_len - obs, seq_len, device=query.device)[:, None]
        k_pos = torch.arange(seq_len, device=query.device)[None, :]
        logits = logits.masked_fill(k_pos > q_pos, float("-inf"))
        return torch.softmax(logits, dim=-1).mean(dim=(0, 1, 2))

    @staticmethod
    def select_indices(scores: Tensor, *, sink_tokens: int, keep_ratio: float) -> Tensor:
        seq_len = int(scores.numel())
        if seq_len <= 1 or keep_ratio >= 1.0:
            return torch.arange(seq_len, device=scores.device, dtype=torch.long)
        sink = min(max(0, sink_tokens), seq_len - 1)
        mandatory = [*range(sink), seq_len - 1]
        target_keep = max(len(mandatory), int(round(seq_len * keep_ratio)))
        if target_keep >= seq_len:
            return torch.arange(seq_len, device=scores.device, dtype=torch.long)
        mid_scores = scores[sink:seq_len - 1]
        mid_keep = min(int(mid_scores.numel()), max(0, target_keep - len(mandatory)))
        top_mid = (
            (torch.topk(mid_scores, k=mid_keep).indices + sink).tolist()
            if mid_keep > 0 else []
        )
        kept = sorted([*mandatory, *top_mid])
        return torch.tensor(kept, device=scores.device, dtype=torch.long)


@dataclass
class PrefillCompressionContext:
    """Per-chunk prefill compression metadata threaded through transformer attention and layers."""

    strategy: PrefillCompressionStrategy
    sink_tokens: int
    window_tokens: int
    keep_ratio: float
    prune_after_layer: int
    is_first_chunk: bool = True
    total_prompt_tokens: Optional[int] = None
    chunk_start: int = 0
    chunk_end: Optional[int] = None
    obs_queries: Optional[dict[int, Tensor]] = None
    fastv_scores: Optional[Tensor] = None
    pending_layer_eviction: int = 0
    fastv_kept_positions: Optional[list[int]] = None
    pruned_tokens: int = 0
    evicted_kv_tokens: int = 0

    @torch.no_grad()
    def on_attention(
        self,
        layer_idx: int,
        query: Tensor,
        key: Tensor,
        cache,
        *,
        scale: float,
        softcap: Optional[float] = None,
    ) -> None:
        if self.strategy is PrefillCompressionStrategy.SNAPKV and cache is not None:
            total_tokens = query.size(-2) if self.total_prompt_tokens is None else self.total_prompt_tokens
            chunk_end = query.size(-2) if self.chunk_end is None else self.chunk_end
            obs_target = min(self.window_tokens, total_tokens)
            obs_start = max(0, total_tokens - obs_target)
            if chunk_end <= obs_start:
                return
            if chunk_end < total_tokens:
                if self.obs_queries is not None:
                    overlap = min(query.size(-2), chunk_end - obs_start)
                    if overlap > 0:
                        tail = query[..., -overlap:, :].detach()
                        prev = self.obs_queries.get(layer_idx)
                        self.obs_queries[layer_idx] = tail if prev is None else torch.cat((prev, tail), dim=-2)
                return
            obs_query = query
            if self.obs_queries is not None and layer_idx in self.obs_queries:
                obs_query = torch.cat((self.obs_queries.pop(layer_idx), query), dim=-2)
            if obs_query.size(-2) > obs_target:
                obs_query = obs_query[..., -obs_target:, :]
            self.evicted_kv_tokens += SnapKVCompressor.score_and_compress_layer(
                obs_query,
                cache,
                layer_idx,
                scale=scale,
                sink_tokens=self.sink_tokens,
                window_tokens=self.window_tokens,
                keep_ratio=self.keep_ratio,
                softcap=softcap,
            )
        elif self.strategy is PrefillCompressionStrategy.FASTV:
            if query.size(-2) <= 1:
                return
            if layer_idx == self.prune_after_layer:
                self.fastv_scores = FastVTokenPruner.compute_chunk_scores(
                    query,
                    key,
                    scale=scale,
                    obs_tokens=self.window_tokens,
                    softcap=softcap,
                )
            elif layer_idx > self.prune_after_layer and self.pending_layer_eviction > 0 and cache is not None:
                cache.record_eviction(
                    layer_idx,
                    self.pending_layer_eviction,
                    kept_positions=self.fastv_kept_positions,
                )
                self.evicted_kv_tokens += self.pending_layer_eviction

    def consume_fastv_keep(self, seq_len: int) -> Optional[Tensor]:
        if self.strategy is not PrefillCompressionStrategy.FASTV or self.fastv_scores is None or seq_len <= 1:
            return None
        scores = self.fastv_scores
        self.fastv_scores = None
        keep = FastVTokenPruner.select_indices(
            scores,
            sink_tokens=self.sink_tokens if self.is_first_chunk else 0,
            keep_ratio=self.keep_ratio,
        )
        if keep.numel() >= seq_len:
            self.pending_layer_eviction = 0
            self.fastv_kept_positions = None
            return None
        dropped = seq_len - int(keep.numel())
        self.pending_layer_eviction = dropped
        self.fastv_kept_positions = [self.chunk_start + int(i) for i in keep.tolist()]
        self.pruned_tokens += dropped
        return keep


def maybe_prune_decoder_state(
    metadata: object,
    layer_idx: int,
    hidden: Tensor,
    residual: Optional[Tensor],
    cache_position: Optional[Tensor],
    attention_mask: Optional[Tensor],
    *rotary_pairs,
):
    """Prune sequence positions after ``prune_after_layer`` when FastV metadata triggers."""
    if not isinstance(metadata, PrefillCompressionContext) or metadata.prune_after_layer != layer_idx:
        return hidden, residual, cache_position, attention_mask, rotary_pairs
    keep = metadata.consume_fastv_keep(hidden.size(1))
    if keep is None:
        return hidden, residual, cache_position, attention_mask, rotary_pairs
    old_seq = hidden.size(1)
    keep_dev = keep.to(hidden.device)
    hidden = hidden.index_select(1, keep_dev)
    if residual is not None:
        residual = residual.index_select(1, keep_dev.to(residual.device))
    if cache_position is not None:
        cache_position = cache_position.index_select(-1, keep_dev.to(cache_position.device))
        pos_row = cache_position[0] if cache_position.ndim > 1 else cache_position
        metadata.fastv_kept_positions = [int(p) for p in pos_row.reshape(-1).tolist()]
    if attention_mask is not None:
        mask_idx = keep_dev.to(attention_mask.device)
        if attention_mask.size(-1) == old_seq:
            attention_mask = attention_mask.index_select(-1, mask_idx)
        elif attention_mask.size(-1) > old_seq:
            past_len = attention_mask.size(-1) - old_seq
            prefix_mask = torch.arange(past_len, device=attention_mask.device, dtype=torch.long)
            attention_mask = attention_mask.index_select(-1, torch.cat((prefix_mask, mask_idx + past_len)))
    pruned_rotary = tuple(
        None if pair is None else tuple(emb.index_select(1, keep_dev.to(emb.device)) for emb in pair)
        for pair in rotary_pairs
    )
    return hidden, residual, cache_position, attention_mask, pruned_rotary
