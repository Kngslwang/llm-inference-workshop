"""Lossless speculative decoding proposers, head adapters, and linear/tree verifiers."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Optional

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from ...layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention, RMSNorm, RotaryEmbedding
from ...models.config import ModelConfig
from ..attention import QKVProjection
from ..attention.sdpa import sdpa_attention
from ..attention.standard import standard_attention
from ..kv_cache.contiguous import ContiguousKVCache


@dataclass(frozen=True)
class TreeAttentionMetadata:
    """Carry a boolean ``(query_len, query_len)`` ancestor mask into attention kernels."""

    tree_mask: Tensor


@dataclass(frozen=True)
class DraftTree:
    """Rooted token tree whose node 0 is the uncommitted target token."""

    tokens: list[int]
    parents: list[int]
    depths: list[int]

    def build_mask(self, device: torch.device) -> Tensor:
        size = len(self.tokens)
        mask = torch.zeros((size, size), dtype=torch.bool)
        for node_idx in range(size):
            cursor = node_idx
            while cursor != -1:
                mask[node_idx, cursor] = True
                cursor = self.parents[cursor]
        return mask if device.type == "cpu" else mask.to(device)


@dataclass(frozen=True)
class VerificationResult:
    """Committed greedy tokens and telemetry from one target verification step."""

    emitted_tokens: list[int]
    draft_count: int
    accepted_count: int
    last_hidden: Optional[Tensor] = None
    hidden_sequence: Optional[Tensor] = None
    target_steps: int = 1


def _logical_seq_length(cache, layer_idx: int = 0) -> int:
    if cache is None:
        return 0
    getter = getattr(cache, "get_logical_length", None)
    return getter(layer_idx) if getter is not None else cache.get_seq_length(layer_idx)


def _load_safetensors_dir(directory: Path, default_name: str) -> tuple[dict, dict[str, Tensor]]:
    if not directory.is_dir():
        raise ValueError(f"speculative head checkpoint directory does not exist: {directory}")
    cfg_path = directory / "config.json"
    if not cfg_path.is_file():
        raise ValueError(f"missing speculative head config.json in {directory}")
    head_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(head_cfg, dict):
        raise ValueError(f"{cfg_path}: expected a JSON object")

    index_path = directory / "model.safetensors.index.json"
    tensors: dict[str, Tensor] = {}
    if index_path.is_file():
        weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        shards = sorted(set(weight_map.values()))
    else:
        weight_map = None
        candidate = directory / default_name
        fallback = directory / "model.safetensors"
        if candidate.is_file():
            shards = [candidate.name]
        elif fallback.is_file():
            shards = [fallback.name]
        else:
            raise ValueError(f"missing SafeTensors weights ({default_name} or model.safetensors) in {directory}")

    for shard in shards:
        with safe_open(directory / shard, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key in tensors:
                    raise ValueError(f"duplicate weight {key} in {directory}")
                tensors[key] = f.get_tensor(key)
    if weight_map is not None and set(tensors) != set(weight_map):
        raise ValueError(f"checkpoint shards in {directory} do not match index")
    return head_cfg, tensors


@dataclass
class _NgramState:
    indexed_len: int
    tokens: list[int]
    tables: list[dict]


@dataclass
class _TreeNgramState:
    indexed_len: int
    tokens: list[int]
    top_next: list[dict]


class NgramProposer:
    """Propose candidate continuations by matching recent n-gram suffixes in request history."""

    def __init__(self, ngram_size: int = 3):
        if ngram_size < 1:
            raise ValueError("ngram_size must be positive")
        self.ngram_size = ngram_size
        self._states: dict[int, _NgramState] = {}

    def propose(self, request_id: int, history: list[int], max_draft: int) -> list[int]:
        m = len(history)
        if max_draft <= 0 or m < 2:
            return []
        state = self._states.get(request_id)
        if state is None or m < state.indexed_len or history[:state.indexed_len] != state.tokens:
            state = _NgramState(
                indexed_len=0,
                tokens=[],
                tables=[{} for _ in range(self.ngram_size)],
            )
            self._states[request_id] = state
        if m > state.indexed_len:
            prev_len = state.indexed_len
            state.tokens.extend(history[prev_len:m])
            state.indexed_len = m
            max_n = min(self.ngram_size, m - 1)
            end_stop = m - 1
            for n in range(1, max_n + 1):
                table = state.tables[n - 1]
                start_end = max(n - 1, prev_len - 1)
                if n == 1:
                    for end in range(start_end, end_stop):
                        table[history[end]] = end
                else:
                    for end in range(start_end, end_stop):
                        pos = end - n + 1
                        table[tuple(history[pos:end + 1])] = pos

        max_n = min(self.ngram_size, m - 1)
        for n in range(max_n, 0, -1):
            key = history[-1] if n == 1 else tuple(history[-n:])
            pos = state.tables[n - 1].get(key)
            if pos is not None:
                start = pos + n
                return history[start:min(m, start + max_draft)]
        return []

    def clear_request(self, request_id: int) -> None:
        self._states.pop(request_id, None)

    def close(self) -> None:
        self._states.clear()


class _CachedDraftMixin:
    """Manage read-only CoW-safe draft KV synchronization anchored to committed tokens."""

    def __init__(self, draft_model, device: torch.device, *, attention_kernel=standard_attention):
        self.draft_model = draft_model
        self.device = device
        self.attention_kernel = attention_kernel
        self._caches: dict[int, ContiguousKVCache] = {}
        self._cached_tokens: dict[int, list[int]] = {}

    def _sync_prefix(
        self,
        request_id: int,
        committed_prefix: list[int],
        prefix_len: Optional[int] = None,
    ) -> ContiguousKVCache:
        target_len = len(committed_prefix) if prefix_len is None else prefix_len
        cache = self._caches.get(request_id)
        if cache is None:
            cache = ContiguousKVCache()
            self._caches[request_id] = cache
            cached: list[int] = []
            self._cached_tokens[request_id] = cached
        else:
            cached = self._cached_tokens[request_id]
        common = 0
        limit = min(len(cached), target_len)
        while common < limit and cached[common] == committed_prefix[common]:
            common += 1
        if common < len(cached):
            cache.truncate(common)
            del cached[common:]
        if common < target_len:
            chunk = torch.tensor([committed_prefix[common:target_len]], dtype=torch.long, device=self.device)
            self.draft_model(
                chunk,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
                attention_kernel=self.attention_kernel,
            )
            cached.extend(committed_prefix[common:target_len])
        return cache

    def clear_request(self, request_id: int) -> None:
        cache = self._caches.pop(request_id, None)
        self._cached_tokens.pop(request_id, None)
        if cache is not None:
            cache.close()

    def close(self) -> None:
        for req_id in list(self._caches):
            self.clear_request(req_id)


class DraftModelProposer(_CachedDraftMixin):
    """Propose up to ``max_draft`` linear tokens using an auxiliary smaller decoder model."""

    @torch.inference_mode()
    def propose(self, request_id: int, history: list[int], max_draft: int) -> list[int]:
        if max_draft <= 0 or not history:
            return []
        prefix_len = len(history) - 1
        cache = self._sync_prefix(request_id, history, prefix_len)
        base_len = cache.get_seq_length()
        cached = self._cached_tokens[request_id]
        try:
            current = torch.tensor([[history[-1]]], dtype=torch.long, device=self.device)
            draft_tensors: list[Tensor] = []
            for _ in range(max_draft):
                out = self.draft_model(
                    current,
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                    attention_kernel=self.attention_kernel,
                )
                next_tok = out.logits[:, 0].argmax(dim=-1, keepdim=True)
                draft_tensors.append(next_tok)
                current = next_tok
            drafts = torch.cat(draft_tensors, dim=1)[0].tolist()
            cached.append(history[-1])
            if len(drafts) > 1:
                cached.extend(drafts[:-1])
            return drafts
        except Exception:
            if cache.get_seq_length() > base_len:
                cache.truncate(base_len)
            del cached[base_len:]
            raise


class TreeDraftProposer:
    """Propose multi-branch candidate trees using either a draft model or multi-branch n-grams."""

    def __init__(
        self,
        *,
        tree_width: int = 2,
        ngram_size: int = 3,
        draft_model=None,
        device: Optional[torch.device] = None,
        max_nodes: int = 32,
        attention_kernel=standard_attention,
    ):
        if tree_width < 1 or ngram_size < 1 or max_nodes < 2:
            raise ValueError("tree_width, ngram_size, and max_nodes (>= 2) must be positive")
        self.tree_width = tree_width
        self.ngram_size = ngram_size
        self.max_nodes = max_nodes
        self.attention_kernel = attention_kernel
        self._draft_sync = (
            _CachedDraftMixin(draft_model, device, attention_kernel=attention_kernel)
            if draft_model is not None
            else None
        )
        self._ngram_states: dict[int, _TreeNgramState] = {}
        self._scratch_kv: dict[int, tuple[Tensor, Tensor]] = {}

    def _update_ngram_state(self, request_id: int, history: list[int]) -> _TreeNgramState:
        m = len(history)
        state = self._ngram_states.get(request_id)
        if state is None or m < state.indexed_len or history[:state.indexed_len] != state.tokens:
            state = _TreeNgramState(
                indexed_len=0,
                tokens=[],
                top_next=[{} for _ in range(self.ngram_size)],
            )
            self._ngram_states[request_id] = state
        if m > state.indexed_len:
            prev_len = state.indexed_len
            state.tokens.extend(history[prev_len:m])
            state.indexed_len = m
            max_n = min(self.ngram_size, m - 1)
            end_stop = m - 1
            width = self.tree_width
            for n in range(1, max_n + 1):
                table = state.top_next[n - 1]
                start_end = max(n - 1, prev_len - 1)
                for end in range(start_end, end_stop):
                    nxt = history[end + 1]
                    key = history[end] if n == 1 else tuple(history[end - n + 1:end + 1])
                    lst = table.get(key)
                    if lst is None:
                        table[key] = [nxt]
                    elif lst[0] != nxt:
                        if nxt in lst:
                            lst.remove(nxt)
                            lst.insert(0, nxt)
                        else:
                            lst.insert(0, nxt)
                            if len(lst) > width:
                                lst.pop()
        return state

    def _ngram_candidates_from_state(
        self,
        state: _TreeNgramState,
        history: list[int],
        context_tail: list[int],
    ) -> list[int]:
        if len(history) < 2:
            return []
        probe_len = len(history) + len(context_tail)
        max_n = min(self.ngram_size, probe_len, len(history) - 1)
        tail_len = len(context_tail)
        for n in range(max_n, 0, -1):
            if tail_len == 0:
                key = history[-1] if n == 1 else tuple(history[-n:])
            elif tail_len >= n:
                key = context_tail[-1] if n == 1 else tuple(context_tail[-n:])
            else:
                key = tuple(history[-(n - tail_len):] + context_tail)
            cands = state.top_next[n - 1].get(key)
            if cands:
                return list(cands)
        return []

    def _ngram_candidates(self, history: list[int], context_tail: list[int]) -> list[int]:
        probe = history + context_tail
        seen: set[int] = set()
        candidates: list[int] = []
        for n in range(min(self.ngram_size, len(probe)), 0, -1):
            needle = probe[-n:]
            for pos in range(len(history) - n, -1, -1):
                if pos + n < len(history) and history[pos:pos + n] == needle:
                    tok = history[pos + n]
                    if tok not in seen:
                        seen.add(tok)
                        candidates.append(tok)
                        if len(candidates) >= self.tree_width:
                            return candidates
            if candidates:
                return candidates
        return candidates

    def _propose_tree_batched(
        self,
        prefix_cache: ContiguousKVCache,
        last_token: int,
        max_draft: int,
        node_cap: int,
    ) -> DraftTree:
        tokens = [last_token]
        parents = [-1]
        depths = [0]
        draft_model = self._draft_sync.draft_model
        device = self._draft_sync.device
        prefix_len = prefix_cache.get_seq_length()
        use_standard = self.attention_kernel is standard_attention
        scratch_kv = self._scratch_kv

        anc_mat = torch.zeros((node_cap, node_cap), dtype=torch.bool)
        anc_mat[0, 0] = True
        frontier = [(0, last_token)]
        tree_len = 0
        k_per_node: Optional[int] = None

        for depth in range(1, max_draft + 1):
            if k_per_node is not None:
                remaining = node_cap - len(tokens)
                max_parents = (remaining + k_per_node - 1) // k_per_node
                if max_parents < len(frontier):
                    frontier = frontier[:max_parents]

            b_d = len(frontier)
            query_pos = prefix_len + depth - 1
            total_k = prefix_len + tree_len + b_d

            base_mask = torch.zeros((b_d, total_k), dtype=torch.bool)
            if prefix_len > 0:
                base_mask[:, :prefix_len] = True
            if tree_len > 0:
                base_mask[:, prefix_len:prefix_len + tree_len] = anc_mat[tree_len:tree_len + b_d, :tree_len]
            base_mask[:, prefix_len + tree_len:] = torch.eye(b_d, dtype=torch.bool)
            step_mask = base_mask if device.type == "cpu" else base_mask.to(device)

            key_positions_cache: dict[int, Tensor] = {}

            def attend_frontier(
                query: Tensor,
                key: Tensor,
                value: Tensor,
                *,
                layer_idx: int,
                cache: object,
                cache_position: Tensor,
                attention_mask: Optional[Tensor],
                scale: float,
                metadata: object,
                sliding_window: Optional[int] = None,
                softcap: Optional[float] = None,
            ) -> Tensor:
                buf = scratch_kv.get(layer_idx)
                if (
                    buf is None
                    or buf[0].shape[:-2] != key.shape[:-2]
                    or buf[0].size(-2) < node_cap
                    or buf[0].size(-1) != key.size(-1)
                    or buf[0].dtype != key.dtype
                    or buf[0].device != key.device
                ):
                    buf_shape = (*key.shape[:-2], node_cap, key.size(-1))
                    tk = torch.empty(buf_shape, dtype=key.dtype, device=key.device)
                    tv = torch.empty(buf_shape, dtype=value.dtype, device=value.device)
                    scratch_kv[layer_idx] = (tk, tv)
                else:
                    tk, tv = buf

                tk[:, :, tree_len:tree_len + b_d, :].copy_(key)
                tv[:, :, tree_len:tree_len + b_d, :].copy_(value)
                cur_tk = tk[:, :, :tree_len + b_d, :]
                cur_tv = tv[:, :, :tree_len + b_d, :]
                if prefix_len > 0:
                    pk, pv = prefix_cache._layers[layer_idx]
                    k_all = torch.cat((pk, cur_tk), dim=-2)
                    v_all = torch.cat((pv, cur_tv), dim=-2)
                else:
                    k_all, v_all = cur_tk, cur_tv

                eff_mask = step_mask
                if sliding_window is not None and query_pos >= sliding_window:
                    win_mask = key_positions_cache.get(sliding_window)
                    if win_mask is None:
                        pos_list = list(range(prefix_len))
                        pos_list.extend(prefix_len + d for d in depths[:tree_len])
                        pos_list.extend([query_pos] * b_d)
                        key_pos = torch.tensor(pos_list, dtype=torch.long, device=device)
                        win_mask = (key_pos >= (query_pos - sliding_window + 1)).unsqueeze(0)
                        key_positions_cache[sliding_window] = win_mask
                    eff_mask = step_mask & win_mask

                if use_standard or softcap is not None:
                    groups = query.size(1) // k_all.size(1)
                    k_rep = k_all.repeat_interleave(groups, dim=1)
                    v_rep = v_all.repeat_interleave(groups, dim=1)
                    scores = (query @ k_rep.transpose(-1, -2)) * scale
                    if softcap is not None:
                        scores = torch.tanh(scores.float() / softcap).to(scores.dtype) * softcap
                    scores = scores.masked_fill(~eff_mask, float("-inf"))
                    weights = scores.softmax(dim=-1, dtype=torch.float32).to(query.dtype)
                    return weights.masked_fill(~eff_mask, 0) @ v_rep

                return F.scaled_dot_product_attention(
                    query,
                    k_all,
                    v_all,
                    attn_mask=eff_mask,
                    is_causal=False,
                    scale=scale,
                    enable_gqa=(query.size(1) != k_all.size(1)),
                )

            input_ids = torch.tensor([[tok for _, tok in frontier]], dtype=torch.long, device=device)
            cache_position = torch.full((b_d,), query_pos, dtype=torch.long, device=device)
            position_ids = cache_position.unsqueeze(0)
            decoder_out = draft_model.model(
                input_ids,
                position_ids=position_ids,
                cache_position=cache_position,
                past_key_values=None,
                use_cache=False,
                attention_kernel=attend_frontier,
            )
            logits = draft_model.compute_logits(decoder_out.last_hidden_state)
            k_max = min(self.tree_width, logits.size(-1))
            if k_max <= 0:
                break
            k_per_node = k_max
            top_ids = logits[0].topk(k_max, dim=-1).indices.tolist()

            next_frontier = []
            for (parent_idx, _), row_cands in zip(frontier, top_ids):
                for cand in row_cands:
                    if len(tokens) >= node_cap:
                        break
                    idx = len(tokens)
                    tokens.append(cand)
                    parents.append(parent_idx)
                    depths.append(depth)
                    if depth < max_draft and len(tokens) < node_cap:
                        anc_mat[idx, :idx] = anc_mat[parent_idx, :idx]
                        anc_mat[idx, idx] = True
                        next_frontier.append((idx, cand))
                if len(tokens) >= node_cap:
                    break
            tree_len += b_d
            frontier = next_frontier
            if not frontier or len(tokens) >= node_cap:
                break
        return DraftTree(tokens, parents, depths)

    @torch.inference_mode()
    def propose_tree(self, request_id: int, history: list[int], max_draft: int, *, max_nodes: Optional[int] = None) -> DraftTree:
        if not history:
            raise ValueError("history cannot be empty when proposing a draft tree")
        node_cap = min(self.max_nodes, max_nodes if max_nodes is not None else self.max_nodes)
        if max_draft <= 0 or node_cap <= 1:
            return DraftTree([history[-1]], [-1], [0])

        if self._draft_sync is None:
            tokens = [history[-1]]
            parents = [-1]
            depths = [0]
            state = self._update_ngram_state(request_id, history)
            frontier = [(0, [])]
            for depth in range(1, max_draft + 1):
                next_frontier = []
                for parent_idx, tail in frontier:
                    for cand in self._ngram_candidates_from_state(state, history, tail):
                        if len(tokens) >= node_cap:
                            return DraftTree(tokens, parents, depths)
                        idx = len(tokens)
                        tokens.append(cand)
                        parents.append(parent_idx)
                        depths.append(depth)
                        next_frontier.append((idx, [*tail, cand]))
                if not next_frontier:
                    break
                frontier = next_frontier
            return DraftTree(tokens, parents, depths)

        prefix_cache = self._draft_sync._sync_prefix(request_id, history, len(history) - 1)
        draft_model = self._draft_sync.draft_model
        if (
            hasattr(draft_model, "forward_packed")
            and hasattr(draft_model, "model")
            and hasattr(draft_model, "compute_logits")
        ):
            return self._propose_tree_batched(prefix_cache, history[-1], max_draft, node_cap)

        tokens = [history[-1]]
        parents = [-1]
        depths = [0]
        root_cache = prefix_cache.fork(prefix_cache.get_seq_length())
        frontier = [(0, history[-1], root_cache)]
        created_caches = [root_cache]
        try:
            for depth in range(1, max_draft + 1):
                next_frontier = []
                for parent_idx, tok, parent_cache in frontier:
                    out = draft_model(
                        torch.tensor([[tok]], dtype=torch.long, device=self._draft_sync.device),
                        past_key_values=parent_cache,
                        use_cache=True,
                        logits_to_keep=1,
                        attention_kernel=self.attention_kernel,
                    )
                    k = min(self.tree_width, out.logits.size(-1), node_cap - len(tokens))
                    if k <= 0:
                        break
                    top_ids = out.logits[0, 0].topk(k).indices.tolist()
                    cur_len = parent_cache.get_seq_length()
                    for branch_i, cand in enumerate(top_ids):
                        if len(tokens) >= node_cap:
                            break
                        idx = len(tokens)
                        tokens.append(cand)
                        parents.append(parent_idx)
                        depths.append(depth)
                        if depth < max_draft and len(tokens) < node_cap:
                            if branch_i + 1 == len(top_ids):
                                branch_cache = parent_cache
                            else:
                                branch_cache = parent_cache.fork(cur_len)
                                created_caches.append(branch_cache)
                            next_frontier.append((idx, cand, branch_cache))
                frontier = next_frontier
                if not frontier or len(tokens) >= node_cap:
                    break
        finally:
            for c in created_caches:
                c.close()
        return DraftTree(tokens, parents, depths)

    def clear_request(self, request_id: int) -> None:
        self._ngram_states.pop(request_id, None)
        if self._draft_sync is not None:
            self._draft_sync.clear_request(request_id)

    def close(self) -> None:
        self._ngram_states.clear()
        self._scratch_kv.clear()
        if self._draft_sync is not None:
            self._draft_sync.close()


class _MedusaResidualBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(self, hidden: Tensor) -> Tensor:
        return hidden + F.silu(self.linear(hidden))


class MedusaHeadAdapter(nn.Module):
    """Checkpoint-backed Medusa draft heads predicting offsets ``+1..+H`` from target hidden state."""

    def __init__(self, checkpoint_dir: Path, target_model, device: torch.device, dtype: torch.dtype):
        super().__init__()
        head_cfg, raw = _load_safetensors_dir(checkpoint_dir, "medusa_lm_head.safetensors")
        num_heads = head_cfg.get("medusa_num_heads")
        num_layers = head_cfg.get("medusa_num_layers", 1)
        hidden_size = head_cfg.get("hidden_size", target_model.config.hidden_size)
        vocab_size = head_cfg.get("vocab_size", target_model.config.vocab_size)
        share_lm_head = bool(head_cfg.get("share_lm_head", False))
        if not isinstance(num_heads, int) or num_heads < 1 or not isinstance(num_layers, int) or num_layers < 0:
            raise ValueError(f"invalid Medusa config in {checkpoint_dir}")
        if hidden_size != target_model.config.hidden_size or vocab_size != target_model.config.vocab_size:
            raise ValueError("Medusa head hidden_size/vocab_size does not match target model")

        self.num_heads = num_heads
        self.share_lm_head = share_lm_head
        # Store outside nn.Module._modules so target weights stay decoupled from state_dict().
        self._target_ref = (target_model,)

        heads = []
        for _ in range(num_heads):
            blocks: list[nn.Module] = [_MedusaResidualBlock(hidden_size) for _ in range(num_layers)]
            if not share_lm_head:
                blocks.append(nn.Linear(hidden_size, vocab_size, bias=False))
            heads.append(nn.Sequential(*blocks))
        self.medusa_head = nn.ModuleList(heads).to(dtype=dtype)

        remapped = {}
        for k, v in raw.items():
            clean = k if k.startswith("medusa_head.") else f"medusa_head.{k}"
            remapped[clean] = v
        params = self.state_dict(keep_vars=True)
        if set(remapped) != set(params):
            missing = sorted(params.keys() - remapped.keys())
            extra = sorted(remapped.keys() - params.keys())
            raise ValueError(f"Medusa checkpoint keys mismatch (missing={missing}, unexpected={extra})")
        with torch.no_grad():
            for name, param in params.items():
                if remapped[name].shape != param.shape:
                    raise ValueError(f"Medusa weight shape mismatch for {name}")
                param.copy_(remapped[name].to(param.dtype))
        self.to(device).eval()

    @torch.inference_mode()
    def propose(self, request_id: int, last_hidden: Optional[Tensor], max_draft: int) -> list[int]:
        if max_draft <= 0:
            return []
        if last_hidden is None:
            raise ValueError("Medusa requires target last_hidden_state before proposing")
        count = min(max_draft, self.num_heads)
        if self.share_lm_head:
            features = torch.cat([self.medusa_head[idx](last_hidden) for idx in range(count)], dim=1)
            logits = self._target_ref[0].compute_logits(features)
            return logits[0].argmax(dim=-1).tolist()
        token_ids = [self.medusa_head[idx](last_hidden)[0, 0].argmax(dim=-1) for idx in range(count)]
        return torch.stack(token_ids).tolist()

    def clear_request(self, request_id: int) -> None:
        pass

    def close(self) -> None:
        pass


class _EagleDecoderLayer(DecoderLayer):
    def __init__(self, config: ModelConfig, *, normalize_qk: bool):
        attn = GroupedQueryAttention(config, 0, normalize_qk=normalize_qk, qkv_projection=QKVProjection.SEPARATE)
        super().__init__(config, attn, GatedMLP(config, bias=bool(config.mlp_bias)))


class EagleHeadAdapter(nn.Module):
    """Checkpoint-backed EAGLE autoregressive 1-layer draft head sharing target embeddings and LM head."""

    def __init__(self, checkpoint_dir: Path, target_model, device: torch.device, dtype: torch.dtype):
        super().__init__()
        head_cfg_raw, raw = _load_safetensors_dir(checkpoint_dir, "eagle_head.safetensors")
        target_cfg = target_model.config
        hidden_size = head_cfg_raw.get("hidden_size", target_cfg.hidden_size)
        if hidden_size != target_cfg.hidden_size:
            raise ValueError("EAGLE head hidden_size does not match target model")

        head_cfg = ModelConfig(
            model_type=head_cfg_raw.get("model_type", target_cfg.model_type),
            vocab_size=head_cfg_raw.get("vocab_size", target_cfg.vocab_size),
            hidden_size=hidden_size,
            intermediate_size=head_cfg_raw.get("intermediate_size", target_cfg.intermediate_size),
            num_hidden_layers=1,
            num_attention_heads=head_cfg_raw.get("num_attention_heads", target_cfg.num_attention_heads),
            num_key_value_heads=head_cfg_raw.get("num_key_value_heads", target_cfg.num_key_value_heads),
            head_dim=head_cfg_raw.get("head_dim", target_cfg.head_dim),
            max_position_embeddings=head_cfg_raw.get("max_position_embeddings", target_cfg.max_position_embeddings),
            hidden_act=head_cfg_raw.get("hidden_act", target_cfg.hidden_act),
            rms_norm_eps=head_cfg_raw.get("rms_norm_eps", target_cfg.rms_norm_eps),
            rope_theta=head_cfg_raw.get("rope_theta", target_cfg.rope_theta),
            rope_scaling=head_cfg_raw.get("rope_scaling", target_cfg.rope_scaling),
            attention_bias=head_cfg_raw.get("attention_bias", target_cfg.attention_bias),
            mlp_bias=head_cfg_raw.get("mlp_bias", target_cfg.mlp_bias),
        )
        normalize_qk = bool(head_cfg_raw.get("normalize_qk", target_cfg.model_type in ("qwen3", "qwen3_moe", "gemma3_text")))
        fc_bias = "fc.bias" in raw
        self.fc = nn.Linear(2 * hidden_size, hidden_size, bias=fc_bias)
        self.layer = _EagleDecoderLayer(head_cfg, normalize_qk=normalize_qk)
        self.norm = RMSNorm(hidden_size, head_cfg.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(head_cfg)
        self.to(dtype=dtype)

        remapped = {}
        for k, v in raw.items():
            clean = k.replace("midlayer.", "layer.") if k.startswith("midlayer.") else k
            remapped[clean] = v
        params = self.state_dict(keep_vars=True)
        if set(remapped) != set(params):
            missing = sorted(params.keys() - remapped.keys())
            extra = sorted(remapped.keys() - params.keys())
            raise ValueError(f"EAGLE checkpoint keys mismatch (missing={missing}, unexpected={extra})")
        with torch.no_grad():
            for name, param in params.items():
                if remapped[name].shape != param.shape:
                    raise ValueError(f"EAGLE weight shape mismatch for {name}")
                param.copy_(remapped[name].to(param.dtype))

        self.to(device).eval()
        self._target_ref = (target_model,)
        self._device = device
        self._caches: dict[int, ContiguousKVCache] = {}
        is_gemma = getattr(target_cfg, "model_type", "") in ("gemma2", "gemma3_text")
        self._gemma_emb_scale: Optional[float] = (target_cfg.hidden_size ** 0.5) if is_gemma else None

    def _head_attention_kernel(self, requested_kernel):
        return standard_attention if requested_kernel is standard_attention else sdpa_attention

    def _step_head(
        self,
        token_ids: Tensor,
        prev_hidden: Tensor,
        pos_ids: Tensor,
        cache: ContiguousKVCache,
        *,
        attention_kernel,
        apply_norm: bool = True,
    ) -> tuple[Tensor, Optional[Tensor]]:
        target_model = self._target_ref[0]
        emb_layer = target_model.get_input_embeddings()
        emb = emb_layer(token_ids)
        if self._gemma_emb_scale is not None:
            emb = emb * self._gemma_emb_scale
        fused = self.fc(torch.cat((emb, prev_hidden.to(emb.dtype)), dim=-1))
        pos_emb = self.rotary_emb(fused, pos_ids)
        head_kernel = self._head_attention_kernel(attention_kernel)
        out_hidden = self.layer(
            fused, pos_emb, attention_kernel=head_kernel, cache=cache,
            cache_position=pos_ids.reshape(-1), attention_mask=None, metadata=None,
        )
        return out_hidden, (self.norm(out_hidden) if apply_norm else None)

    @torch.inference_mode()
    def propose(self, request_id: int, last_token: int, last_hidden: Optional[Tensor],
                base_logical: int, max_draft: int, *, attention_kernel) -> list[int]:
        if max_draft <= 0:
            return []
        if last_hidden is None:
            raise ValueError("EAGLE requires target last_hidden_state before proposing")
        cache = self._caches.setdefault(request_id, ContiguousKVCache())
        base_len = cache.get_seq_length()
        cur_tok_t = torch.tensor([[last_token]], dtype=torch.long, device=self._device)
        cur_hidden = last_hidden
        pos_seq = torch.arange(base_logical, base_logical + max_draft, dtype=torch.long, device=self._device).unsqueeze(0)
        draft_tensors: list[Tensor] = []
        try:
            for step in range(max_draft):
                cur_hidden, normed = self._step_head(
                    cur_tok_t,
                    cur_hidden,
                    pos_seq[:, step:step + 1],
                    cache,
                    attention_kernel=attention_kernel,
                    apply_norm=True,
                )
                logits = self._target_ref[0].compute_logits(normed)
                cur_tok_t = logits[:, 0].argmax(dim=-1, keepdim=True)
                draft_tensors.append(cur_tok_t)
        finally:
            cache.truncate(base_len)
        return torch.cat(draft_tensors, dim=1)[0].tolist()

    @torch.inference_mode()
    def commit_steps(
        self, request_id: int, committed_tokens: list[int], prior_hidden: Tensor,
        hidden_sequence: Optional[Tensor], base_logical: int, *, attention_kernel,
    ) -> None:
        """Advance EAGLE's persistent KV cache on the verified/committed prefix tokens."""
        cache = self._caches.setdefault(request_id, ContiguousKVCache())
        if not committed_tokens:
            return
        # First committed step uses prior_hidden paired with committed_tokens[0]; subsequent accepted
        # draft tokens pair hidden_sequence[:, i - 1] with committed_tokens[i].
        m = len(committed_tokens)
        if m == 1 or hidden_sequence is None:
            hs_cat = prior_hidden
        else:
            hs_cat = torch.cat((prior_hidden, hidden_sequence[:, :m - 1, :]), dim=1)
        toks_t = torch.tensor([committed_tokens], dtype=torch.long, device=self._device)
        pos_ids = torch.arange(base_logical, base_logical + m, dtype=torch.long, device=self._device).unsqueeze(0)
        self._step_head(
            toks_t, hs_cat, pos_ids, cache, attention_kernel=attention_kernel, apply_norm=False,
        )

    def clear_request(self, request_id: int) -> None:
        cache = self._caches.pop(request_id, None)
        if cache is not None:
            cache.close()

    def close(self) -> None:
        for req_id in list(self._caches):
            self.clear_request(req_id)


def _verify_sequential(
    target_model,
    cache,
    tokens: list[int],
    children: list[list[int]],
    draft_count: int,
    *,
    attention_kernel,
    device: torch.device,
    return_hidden: bool,
    stop_ids: Optional[set[int]],
) -> VerificationResult:
    # Match greedy's single-token matmul and attention shapes. Only the verified
    # branch writes to the cache, so rejected candidates require no rollback.
    emitted = []
    hidden = []
    node = 0
    accepted = 0
    while True:
        input_ids = torch.tensor([[tokens[node]]], dtype=torch.long, device=device)
        out = target_model(
            input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1,
            attention_kernel=attention_kernel, return_hidden_states=return_hidden,
        )
        pred = int(out.logits[0, 0].argmax().item())
        emitted.append(pred)
        if return_hidden and out.last_hidden_state is not None:
            hidden.append(out.last_hidden_state)
        next_node = next((child for child in children[node] if tokens[child] == pred), None)
        if next_node is None:
            break
        accepted += 1
        if stop_ids and pred in stop_ids:
            break
        node = next_node
    return VerificationResult(
        emitted, draft_count, accepted,
        last_hidden=hidden[-1] if hidden else None,
        hidden_sequence=torch.cat(hidden, dim=1) if hidden else None,
        target_steps=len(emitted),
    )


@torch.inference_mode()
def verify_linear(
    target_model,
    cache,
    last_token: int,
    draft_tokens: list[int],
    *,
    attention_kernel,
    device: torch.device,
    return_hidden: bool = False,
    sequential: bool = False,
    stop_ids: Optional[set[int]] = None,
) -> VerificationResult:
    """Verify a linear draft, using a batched target forward when supported."""
    candidate = [last_token, *draft_tokens]
    if sequential and draft_tokens:
        return _verify_sequential(
            target_model, cache, candidate, [[i] for i in range(1, len(candidate))] + [[]],
            len(draft_tokens), attention_kernel=attention_kernel, device=device,
            return_hidden=return_hidden, stop_ids=stop_ids,
        )
    base_len = cache.get_seq_length()
    input_ids = torch.tensor([candidate], dtype=torch.long, device=device)
    out = target_model(
        input_ids,
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=len(candidate),
        attention_kernel=attention_kernel,
        return_hidden_states=return_hidden,
    )
    preds = out.logits[0].argmax(dim=-1).tolist()

    accepted = 0
    for idx, draft_tok in enumerate(draft_tokens):
        if preds[idx] == draft_tok:
            accepted += 1
        else:
            break

    cache.truncate(base_len + accepted + 1)
    emitted = [*draft_tokens[:accepted], preds[accepted]]
    last_hidden = out.last_hidden_state[:, accepted:accepted + 1, :] if return_hidden and out.last_hidden_state is not None else None
    hidden_seq = out.last_hidden_state[:, :accepted + 1, :] if return_hidden and out.last_hidden_state is not None else None
    return VerificationResult(
        emitted_tokens=emitted,
        draft_count=len(draft_tokens),
        accepted_count=accepted,
        last_hidden=last_hidden,
        hidden_sequence=hidden_seq,
    )


@torch.inference_mode()
def verify_tree(
    target_model,
    cache,
    tree: DraftTree,
    *,
    attention_kernel,
    device: torch.device,
    return_hidden: bool = False,
    sequential: bool = False,
    stop_ids: Optional[set[int]] = None,
) -> VerificationResult:
    """Verify a draft tree, batching its nodes with an ancestor mask when supported."""
    if len(tree.tokens) == 1:
        return verify_linear(
            target_model, cache, tree.tokens[0], [],
            attention_kernel=attention_kernel, device=device, return_hidden=return_hidden,
        )

    children: list[list[int]] = [[] for _ in tree.tokens]
    for node_idx, parent_idx in enumerate(tree.parents):
        if parent_idx >= 0:
            children[parent_idx].append(node_idx)
    if sequential:
        return _verify_sequential(
            target_model, cache, tree.tokens, children, max(tree.depths),
            attention_kernel=attention_kernel, device=device,
            return_hidden=return_hidden, stop_ids=stop_ids,
        )

    base_len = cache.get_seq_length()
    base_logical = _logical_seq_length(cache)
    input_ids = torch.tensor([tree.tokens], dtype=torch.long, device=device)
    cache_position = base_logical + torch.tensor(tree.depths, dtype=torch.long, device=device)
    position_ids = cache_position.unsqueeze(0)
    metadata = TreeAttentionMetadata(tree.build_mask(device))

    out = target_model(
        input_ids,
        position_ids=position_ids,
        cache_position=cache_position,
        past_key_values=cache,
        use_cache=True,
        attention_kernel=attention_kernel,
        attention_metadata=metadata,
        return_hidden_states=return_hidden,
    )
    preds = out.logits[0].argmax(dim=-1).tolist()

    accepted_nodes = [0]
    emitted: list[int] = []
    cur = 0
    while True:
        target_tok = preds[cur]
        emitted.append(target_tok)
        matched_child = next((c for c in children[cur] if tree.tokens[c] == target_tok), None)
        if matched_child is None:
            break
        accepted_nodes.append(matched_child)
        cur = matched_child

    cache.compact_suffix(base_len, accepted_nodes)
    last_hidden = (
        out.last_hidden_state[:, cur:cur + 1, :]
        if return_hidden and out.last_hidden_state is not None
        else None
    )
    hidden_seq = (
        out.last_hidden_state[:, accepted_nodes, :]
        if return_hidden and out.last_hidden_state is not None
        else None
    )
    return VerificationResult(
        emitted_tokens=emitted,
        draft_count=max(tree.depths),
        accepted_count=len(emitted) - 1,
        last_hidden=last_hidden,
        hidden_sequence=hidden_seq,
    )
