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
        mask = torch.zeros((size, size), dtype=torch.bool, device=device)
        for node_idx in range(size):
            cursor = node_idx
            while cursor != -1:
                mask[node_idx, cursor] = True
                cursor = self.parents[cursor]
        return mask


@dataclass(frozen=True)
class VerificationResult:
    """Committed greedy tokens and telemetry from one target verification step."""

    emitted_tokens: list[int]
    draft_count: int
    accepted_count: int
    last_hidden: Optional[Tensor] = None
    hidden_sequence: Optional[Tensor] = None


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


class NgramProposer:
    """Propose candidate continuations by matching recent n-gram suffixes in request history."""

    def __init__(self, ngram_size: int = 3):
        if ngram_size < 1:
            raise ValueError("ngram_size must be positive")
        self.ngram_size = ngram_size

    def propose(self, request_id: int, history: list[int], max_draft: int) -> list[int]:
        if max_draft <= 0 or len(history) < 2:
            return []
        max_n = min(self.ngram_size, len(history) - 1)
        for n in range(max_n, 0, -1):
            needle = history[-n:]
            for pos in range(len(history) - n - 1, -1, -1):
                if history[pos:pos + n] == needle:
                    start = pos + n
                    return history[start:min(len(history), start + max_draft)]
        return []

    def clear_request(self, request_id: int) -> None:
        pass

    def close(self) -> None:
        pass


class _CachedDraftMixin:
    """Manage read-only CoW-safe draft KV synchronization anchored to committed tokens."""

    def __init__(self, draft_model, device: torch.device):
        self.draft_model = draft_model
        self.device = device
        self._caches: dict[int, ContiguousKVCache] = {}
        self._synced: dict[int, int] = {}

    def _sync_prefix(self, request_id: int, committed_prefix: list[int]) -> ContiguousKVCache:
        cache = self._caches.get(request_id)
        if cache is None:
            cache = ContiguousKVCache()
            self._caches[request_id] = cache
            self._synced[request_id] = 0
        synced = self._synced[request_id]
        if synced > len(committed_prefix):
            cache.truncate(len(committed_prefix))
            synced = len(committed_prefix)
            self._synced[request_id] = synced
        if synced < len(committed_prefix):
            chunk = torch.tensor([committed_prefix[synced:]], dtype=torch.long, device=self.device)
            self.draft_model(chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)
            self._synced[request_id] = len(committed_prefix)
        return cache

    def clear_request(self, request_id: int) -> None:
        cache = self._caches.pop(request_id, None)
        self._synced.pop(request_id, None)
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
        prefix_cache = self._sync_prefix(request_id, history[:-1])
        work_cache = prefix_cache.fork(prefix_cache.get_seq_length())
        drafts = []
        try:
            current = torch.tensor([[history[-1]]], dtype=torch.long, device=self.device)
            for _ in range(max_draft):
                out = self.draft_model(current, past_key_values=work_cache, use_cache=True, logits_to_keep=1)
                tok = int(out.logits[0, 0].argmax(-1).item())
                drafts.append(tok)
                current = torch.tensor([[tok]], dtype=torch.long, device=self.device)
        finally:
            work_cache.close()
        return drafts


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
    ):
        if tree_width < 1 or ngram_size < 1 or max_nodes < 2:
            raise ValueError("tree_width, ngram_size, and max_nodes (>= 2) must be positive")
        self.tree_width = tree_width
        self.ngram_size = ngram_size
        self.max_nodes = max_nodes
        self._draft_sync = _CachedDraftMixin(draft_model, device) if draft_model is not None else None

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

    @torch.inference_mode()
    def propose_tree(self, request_id: int, history: list[int], max_draft: int, *, max_nodes: Optional[int] = None) -> DraftTree:
        if not history:
            raise ValueError("history cannot be empty when proposing a draft tree")
        node_cap = min(self.max_nodes, max_nodes if max_nodes is not None else self.max_nodes)
        tokens = [history[-1]]
        parents = [-1]
        depths = [0]
        if max_draft <= 0 or node_cap <= 1:
            return DraftTree(tokens, parents, depths)

        if self._draft_sync is None:
            frontier = [(0, [])]
            for depth in range(1, max_draft + 1):
                next_frontier = []
                for parent_idx, tail in frontier:
                    for cand in self._ngram_candidates(history, tail):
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

        prefix_cache = self._draft_sync._sync_prefix(request_id, history[:-1])
        root_cache = prefix_cache.fork(prefix_cache.get_seq_length())
        frontier = [(0, history[-1], root_cache)]
        created_caches = [root_cache]
        try:
            for depth in range(1, max_draft + 1):
                next_frontier = []
                for parent_idx, tok, parent_cache in frontier:
                    out = self._draft_sync.draft_model(
                        torch.tensor([[tok]], dtype=torch.long, device=self._draft_sync.device),
                        past_key_values=parent_cache,
                        use_cache=True,
                        logits_to_keep=1,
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
        if self._draft_sync is not None:
            self._draft_sync.clear_request(request_id)

    def close(self) -> None:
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
        drafts = []
        for idx in range(count):
            features = self.medusa_head[idx](last_hidden)
            logits = self._target_ref[0].compute_logits(features) if self.share_lm_head else features
            drafts.append(int(logits[0, 0].argmax(-1).item()))
        return drafts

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

    def _head_attention_kernel(self, requested_kernel):
        return standard_attention if requested_kernel is standard_attention else sdpa_attention

    def _step_head(self, token_id: int, prev_hidden: Tensor, pos_idx: int, cache: ContiguousKVCache, *,
                   attention_kernel) -> tuple[Tensor, Tensor]:
        target_model = self._target_ref[0]
        emb_layer = target_model.get_input_embeddings()
        tok = torch.tensor([[token_id]], dtype=torch.long, device=self._device)
        emb = emb_layer(tok)
        if getattr(target_model.config, "model_type", "") in ("gemma2", "gemma3_text"):
            emb = emb * torch.tensor(
                target_model.config.hidden_size ** 0.5, dtype=emb.dtype, device=self._device
            )
        fused = self.fc(torch.cat((emb, prev_hidden.to(emb.dtype)), dim=-1))
        pos_ids = torch.tensor([[pos_idx]], dtype=torch.long, device=self._device)
        pos_emb = self.rotary_emb(fused, pos_ids)
        head_kernel = self._head_attention_kernel(attention_kernel)
        out_hidden = self.layer(
            fused, pos_emb, attention_kernel=head_kernel, cache=cache,
            cache_position=pos_ids.squeeze(0), attention_mask=None, metadata=None,
        )
        return out_hidden, self.norm(out_hidden)

    @torch.inference_mode()
    def propose(self, request_id: int, last_token: int, last_hidden: Optional[Tensor],
                base_logical: int, max_draft: int, *, attention_kernel) -> list[int]:
        if max_draft <= 0:
            return []
        if last_hidden is None:
            raise ValueError("EAGLE requires target last_hidden_state before proposing")
        cache = self._caches.setdefault(request_id, ContiguousKVCache())
        work_cache = cache.fork(cache.get_seq_length())
        drafts = []
        cur_tok = last_token
        cur_hidden = last_hidden
        try:
            for step in range(max_draft):
                cur_hidden, normed = self._step_head(
                    cur_tok, cur_hidden, base_logical + step, work_cache, attention_kernel=attention_kernel,
                )
                logits = self._target_ref[0].compute_logits(normed)
                cur_tok = int(logits[0, 0].argmax(-1).item())
                drafts.append(cur_tok)
        finally:
            work_cache.close()
        return drafts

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
        hiddens = [prior_hidden]
        if hidden_sequence is not None and len(committed_tokens) > 1:
            for idx in range(len(committed_tokens) - 1):
                hiddens.append(hidden_sequence[:, idx:idx + 1, :])
        for offset, (tok, h) in enumerate(zip(committed_tokens, hiddens)):
            self._step_head(
                tok, h, base_logical + offset, cache, attention_kernel=attention_kernel,
            )

    def clear_request(self, request_id: int) -> None:
        cache = self._caches.pop(request_id, None)
        if cache is not None:
            cache.close()

    def close(self) -> None:
        for req_id in list(self._caches):
            self.clear_request(req_id)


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
) -> VerificationResult:
    """Losslessly verify ``[last_token, *draft_tokens]`` in one target forward pass."""
    base_len = cache.get_seq_length()
    candidate = [last_token, *draft_tokens]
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
) -> VerificationResult:
    """Losslessly verify a ``DraftTree`` in one forward pass using 2-D ancestor masking."""
    base_len = cache.get_seq_length()
    base_logical = _logical_seq_length(cache)
    if len(tree.tokens) == 1:
        return verify_linear(
            target_model, cache, tree.tokens[0], [],
            attention_kernel=attention_kernel, device=device, return_hidden=return_hidden,
        )

    children: list[list[int]] = [[] for _ in tree.tokens]
    for node_idx, parent_idx in enumerate(tree.parents):
        if parent_idx >= 0:
            children[parent_idx].append(node_idx)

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
