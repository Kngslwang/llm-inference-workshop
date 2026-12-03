"""Local Gemma 2 and Gemma 3 text models with unit-offset RMSNorm, sandwich norms, softcaps, and hybrid attention."""

from typing import Optional

import torch

from ..engine.attention import QKVProjection
from ..engine.attention.standard import AttentionKernel, standard_attention
from ..engine.compression.prefill import maybe_prune_decoder_state
from ..engine.kv_cache.contiguous import ContiguousKVCache
from ..layers.transformer import DecoderLayer, GatedMLP, GroupedQueryAttention, RMSNorm, RotaryEmbedding
from ._decoder import DecoderForCausalLM, DecoderModel, DecoderOutput, _logical_seq_length

__all__ = [
    "GemmaAttention",
    "GemmaDecoderLayer",
    "Gemma2Model",
    "Gemma2ForCausalLM",
    "Gemma3Model",
    "Gemma3ForCausalLM",
]


def _is_sliding_layer(config, layer_idx: int) -> bool:
    if config.layer_types is not None:
        return config.layer_types[layer_idx] == "sliding_attention"
    if config.model_type == "gemma2":
        return layer_idx % 2 == 0
    pattern = config.sliding_window_pattern or 6
    return bool((layer_idx + 1) % pattern)


class GemmaAttention(GroupedQueryAttention):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        is_gemma3 = config.model_type == "gemma3_text"
        is_sliding = _is_sliding_layer(config, layer_idx)
        head_dim = config.head_dim or (config.hidden_size // config.num_attention_heads)
        scalar = config.query_pre_attn_scalar if config.query_pre_attn_scalar is not None else head_dim
        sliding_window = config.sliding_window if is_sliding else None
        super().__init__(
            config,
            layer_idx,
            normalize_qk=is_gemma3,
            qkv_projection=qkv_projection,
            qkv_bias=False,
            o_proj_bias=False,
            qk_norm_unit_offset=is_gemma3,
            scale=scalar ** -0.5,
            sliding_window=sliding_window,
            attn_logit_softcapping=config.attn_logit_softcapping,
        )
        self.is_sliding = is_sliding


class GemmaDecoderLayer(DecoderLayer):
    def __init__(self, config, layer_idx, *, qkv_projection=QKVProjection.SEPARATE):
        attention = GemmaAttention(config, layer_idx, qkv_projection=qkv_projection)
        self.is_sliding = attention.is_sliding
        super().__init__(
            config,
            attention,
            GatedMLP(config, bias=False),
            norm_unit_offset=True,
            sandwich_norm=True,
        )


class _GemmaBaseModel(DecoderModel):
    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, GemmaDecoderLayer, qkv_projection=qkv_projection)
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps, unit_offset=True)
        if config.model_type == "gemma3_text":
            local_theta = config.rope_local_base_freq if config.rope_local_base_freq is not None else 10000.0
            self.rotary_emb_local = RotaryEmbedding(config, theta=local_theta, rope_scaling={})
        self.apply(self._init_weights)

    def forward(
        self, input_ids, *, attention_mask=None, position_ids=None,
        past_key_values=None, use_cache: Optional[bool] = None, cache_position=None,
        attention_kernel: AttentionKernel = standard_attention, attention_metadata=None,
    ):
        use_cache = self.config.use_cache if use_cache is None else use_cache
        cache = past_key_values
        if use_cache and cache is None:
            cache = ContiguousKVCache()
        if not use_cache and cache is not None:
            raise ValueError("past_key_values requires use_cache=True")

        if cache_position is None:
            offset = _logical_seq_length(cache)
            cache_position = torch.arange(
                offset, offset + input_ids.size(1), device=input_ids.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        hidden = self.embed_tokens(input_ids)
        normalizer = torch.tensor(self.config.hidden_size ** 0.5, dtype=hidden.dtype, device=hidden.device)
        hidden = hidden * normalizer

        pos_global = self.rotary_emb(hidden, position_ids)
        pos_local = self.rotary_emb_local(hidden, position_ids) if hasattr(self, "rotary_emb_local") else None

        attention_kwargs = dict(
            attention_kernel=attention_kernel, cache=cache,
            cache_position=cache_position, attention_mask=attention_mask, metadata=attention_metadata,
        )
        for index, layer in enumerate(self.layers):
            pos = pos_local if (pos_local is not None and layer.is_sliding) else pos_global
            if self.pipeline_devices:
                device = self.pipeline_devices[index]
                if hidden.device != device:
                    transfer = self.pipeline_transfer
                    hidden = transfer(hidden, device)
                    for name in ("cache_position", "attention_mask"):
                        tensor = attention_kwargs[name]
                        if tensor is not None:
                            attention_kwargs[name] = transfer(tensor, device)
                if pos[0].device != hidden.device:
                    pos = tuple(self.pipeline_transfer(embedding, hidden.device) for embedding in pos)
            hidden = layer(hidden, pos, **attention_kwargs)
            (
                hidden,
                _,
                attention_kwargs["cache_position"],
                attention_kwargs["attention_mask"],
                (pos_global, pos_local),
            ) = maybe_prune_decoder_state(
                attention_metadata,
                index,
                hidden,
                None,
                attention_kwargs["cache_position"],
                attention_kwargs["attention_mask"],
                pos_global,
                pos_local,
            )
        hidden = self.norm(hidden)
        return DecoderOutput(last_hidden_state=hidden, past_key_values=cache)


class _GemmaCausalLM(DecoderForCausalLM):
    def compute_logits(self, hidden):
        logits = super().compute_logits(hidden)
        softcap = self.config.final_logit_softcapping
        if softcap is not None:
            logits = torch.tanh(logits.float() / softcap).to(logits.dtype) * softcap
        return logits


class Gemma2Model(_GemmaBaseModel):
    model_type = "gemma2"


class Gemma2ForCausalLM(_GemmaCausalLM):
    model_type = "gemma2"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, Gemma2Model, qkv_projection=qkv_projection)


class Gemma3Model(_GemmaBaseModel):
    model_type = "gemma3_text"


class Gemma3ForCausalLM(_GemmaCausalLM):
    model_type = "gemma3_text"

    def __init__(self, config, *, qkv_projection=QKVProjection.SEPARATE):
        super().__init__(config, Gemma3Model, qkv_projection=qkv_projection)
