"""Shared model and LM-head plumbing for LLM Inference Workshop's decoder families."""

from dataclasses import dataclass
from typing import Optional

import torch
from torch import Tensor, nn

from ..engine.attention import QKVProjection
from ..engine.attention.standard import AttentionKernel, standard_attention
from ..engine.compression.prefill import maybe_prune_decoder_state
from ..engine.kv_cache.contiguous import ContiguousKVCache
from ..layers.transformer import RMSNorm, RotaryEmbedding
from .config import ModelConfig


def _logical_seq_length(cache, layer_idx: int = 0) -> int:
    if cache is None:
        return 0
    getter = getattr(cache, "get_logical_length", None)
    return getter(layer_idx) if getter is not None else cache.get_seq_length(layer_idx)


@dataclass
class DecoderOutput:
    last_hidden_state: Tensor
    past_key_values: object


@dataclass
class CausalLMOutput:
    logits: Tensor
    past_key_values: object
    last_hidden_state: Optional[Tensor] = None


class DecoderModule(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

    @classmethod
    def from_pretrained(
        cls, source, *, config=None, torch_dtype=None, qkv_projection=QKVProjection.SEPARATE
    ):
        from .checkpoint import load_weights, resolve_checkpoint

        directory = resolve_checkpoint(source)
        if config is None:
            config = ModelConfig.from_directory(directory)
        allowed = getattr(cls, "supported_model_types", (cls.model_type,))
        if config.model_type not in allowed:
            raise ValueError(f"{cls.__name__} cannot load a {config.model_type} checkpoint")
        if torch_dtype == "auto":
            dtype = config.torch_dtype
            if isinstance(dtype, str):
                dtype = {"float32": torch.float32, "float16": torch.float16,
                         "bfloat16": torch.bfloat16}.get(dtype)
                if dtype is None:
                    raise ValueError(f"unsupported checkpoint dtype: {config.torch_dtype}")
            torch_dtype = dtype
        model = cls(config, qkv_projection=qkv_projection)
        if torch_dtype is not None:
            model.to(dtype=torch_dtype)
        load_weights(model, directory)
        return model.eval()

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
        if isinstance(module, RMSNorm):
            if module.unit_offset:
                nn.init.zeros_(module.weight)
            else:
                nn.init.ones_(module.weight)


class DecoderModel(DecoderModule):
    def __init__(self, config, layer_class, *, qkv_projection):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            layer_class(config, layer_idx, qkv_projection=qkv_projection)
            for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.fuse_residual_norm = False
        self.pipeline_devices = ()
        self.apply(self._init_weights)

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, embeddings):
        self.embed_tokens = embeddings

    def forward(
        self, input_ids, *, attention_mask=None, position_ids=None,
        past_key_values=None, use_cache: Optional[bool] = None, cache_position=None,
        attention_kernel: AttentionKernel = standard_attention, attention_metadata=None,
    ):
        """Run prefill or decode for a batch of token IDs."""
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
        position_embeddings = self.rotary_emb(hidden, position_ids)
        attention_kwargs = dict(
            attention_kernel=attention_kernel, cache=cache,
            cache_position=cache_position, attention_mask=attention_mask, metadata=attention_metadata,
        )
        residual = None
        for index, layer in enumerate(self.layers):
            if self.pipeline_devices:
                device = self.pipeline_devices[index]
                if hidden.device != device:
                    transfer = self.pipeline_transfer
                    hidden = transfer(hidden, device)
                    if residual is not None:
                        residual = transfer(residual, device)
                    position_embeddings = tuple(transfer(embedding, device) for embedding in position_embeddings)
                    for name in ("cache_position", "attention_mask"):
                        tensor = attention_kwargs[name]
                        if tensor is not None:
                            attention_kwargs[name] = transfer(tensor, device)
            if self.fuse_residual_norm:
                hidden, residual = layer.forward_fused(
                    hidden, residual, position_embeddings, **attention_kwargs
                )
            else:
                hidden = layer(hidden, position_embeddings, **attention_kwargs)
            (
                hidden,
                residual,
                attention_kwargs["cache_position"],
                attention_kwargs["attention_mask"],
                (position_embeddings,),
            ) = maybe_prune_decoder_state(
                attention_metadata,
                index,
                hidden,
                residual,
                attention_kwargs["cache_position"],
                attention_kwargs["attention_mask"],
                position_embeddings,
            )
        if residual is not None:
            hidden, _ = self.norm.add_and_normalize(hidden, residual)
        else:
            hidden = self.norm(hidden)
        return DecoderOutput(last_hidden_state=hidden, past_key_values=cache)


class DecoderForCausalLM(DecoderModule):
    def __init__(self, config, model_class, *, qkv_projection):
        super().__init__(config)
        self.model = model_class(config, qkv_projection=qkv_projection)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight
        else:
            self._init_weights(self.lm_head)

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, embeddings):
        self.model.set_input_embeddings(embeddings)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = embeddings.weight

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, embeddings):
        self.lm_head = embeddings
        if self.config.tie_word_embeddings:
            self.model.embed_tokens.weight = embeddings.weight

    def compute_logits(self, hidden):
        if self.model.pipeline_devices:
            hidden = self.model.pipeline_transfer(hidden, self.model.pipeline_devices[0])
        return self.lm_head(hidden)

    def forward_padded(self, sequences, *, past_key_values, attention_kernel=standard_attention,
                       return_hidden_states: bool = False):
        """Run dense, right-padded projections and attend over each request's valid tokens."""
        lengths = tuple(tokens.numel() for tokens in sequences)
        width = max(lengths)
        device = sequences[0].device
        if width == 1 and min(lengths) == 1:
            input_ids = torch.stack(sequences)
            positions = torch.tensor(
                [_logical_seq_length(cache) for cache in past_key_values], device=device, dtype=torch.long,
            ).unsqueeze(1)

            def attend_decode(query, key, value, *, layer_idx, cache, cache_position, scale, **kwargs):
                extra = {k: kwargs[k] for k in ("sliding_window", "softcap") if kwargs.get(k) is not None}
                return torch.cat([
                    attention_kernel(
                        query[index:index + 1], key[index:index + 1], value[index:index + 1],
                        layer_idx=layer_idx, cache=seq_cache, cache_position=cache_position[index],
                        scale=scale, attention_mask=None, metadata=None, **extra,
                    )
                    for index, seq_cache in enumerate(cache)
                ], dim=0)

            output = self.model(
                input_ids, past_key_values=past_key_values, position_ids=positions,
                cache_position=positions, attention_kernel=attend_decode, use_cache=True,
            )
            hidden = output.last_hidden_state
            return CausalLMOutput(
                self.compute_logits(hidden), past_key_values,
                last_hidden_state=hidden if return_hidden_states else None,
            )

        input_ids = torch.stack([
            torch.nn.functional.pad(tokens, (0, width - length))
            for tokens, length in zip(sequences, lengths)
        ])
        slots = torch.arange(width, device=device)
        starts = torch.tensor([_logical_seq_length(cache) for cache in past_key_values], device=device)
        positions = (starts[:, None] + slots).masked_fill(
            slots >= torch.tensor(lengths, device=device)[:, None], 0
        )

        def attend(query, key, value, *, layer_idx, cache, cache_position, scale, **kwargs):
            extra = {k: kwargs[k] for k in ("sliding_window", "softcap") if kwargs.get(k) is not None}
            rows = []
            for index, (length, seq_cache) in enumerate(zip(lengths, cache)):
                row = slice(index, index + 1)
                output = attention_kernel(
                    query[row, :, :length], key[row, :, :length], value[row, :, :length],
                    layer_idx=layer_idx, cache=seq_cache, cache_position=cache_position[index, :length],
                    scale=scale, attention_mask=None, metadata=None, **extra,
                )
                rows.append(torch.nn.functional.pad(output, (0, 0, 0, width - length)))
            return torch.cat(rows, dim=0)

        output = self.model(
            input_ids, past_key_values=past_key_values, position_ids=positions,
            cache_position=positions, attention_kernel=attend, use_cache=True,
        )
        hidden = output.last_hidden_state
        rows = torch.arange(len(lengths), device=hidden.device)
        last = torch.tensor(lengths, device=hidden.device) - 1
        selected = hidden[rows, last].unsqueeze(1)
        return CausalLMOutput(
            self.compute_logits(selected), past_key_values,
            last_hidden_state=selected if return_hidden_states else None,
        )

    def forward_packed(self, sequences, *, past_key_values=None, attention_kernel=standard_attention,
                       return_hidden_states: bool = False):
        """Return one next-token logit row per unpadded token sequence."""
        lengths = tuple(tokens.numel() for tokens in sequences)
        if not lengths or any(tokens.ndim != 1 or tokens.numel() == 0 for tokens in sequences):
            raise ValueError("packed inputs must contain non-empty 1-D sequences")
        caches = past_key_values
        if caches is None:
            caches = tuple(ContiguousKVCache() for _ in lengths)
        if len(caches) != len(lengths):
            raise ValueError("packed inputs require one KV cache per sequence")

        input_ids = torch.cat(sequences).unsqueeze(0)
        device = input_ids.device
        all_ones = all(length == 1 for length in lengths)
        if all_ones:
            position_ids = torch.tensor(
                [_logical_seq_length(cache) for cache in caches], device=device, dtype=torch.long,
            )
            last_indices = None
        else:
            positions = []
            last_indices = []
            end = 0
            for length, cache in zip(lengths, caches):
                start = _logical_seq_length(cache)
                positions.append(torch.arange(start, start + length, device=device))
                end += length
                last_indices.append(end - 1)
            position_ids = torch.cat(positions)

        split_size = 1 if all_ones else lengths

        def attend(query, key, value, *, layer_idx, cache, cache_position, scale, **kwargs):
            extra = {k: kwargs[k] for k in ("sliding_window", "softcap") if kwargs.get(k) is not None}
            parts = zip(
                query.split(split_size, dim=-2), key.split(split_size, dim=-2),
                value.split(split_size, dim=-2), cache, cache_position.split(split_size),
            )
            return torch.cat([
                attention_kernel(q, k, v, layer_idx=layer_idx, cache=seq_cache,
                                 cache_position=pos, scale=scale,
                                 attention_mask=None, metadata=None, **extra)
                for q, k, v, seq_cache, pos in parts
            ], dim=-2)

        output = self.model(
            input_ids, past_key_values=caches, use_cache=True, cache_position=position_ids,
            attention_kernel=attend,
        )
        if all_ones:
            hidden = output.last_hidden_state[0].unsqueeze(1)
        else:
            indices = torch.tensor(last_indices, device=output.last_hidden_state.device)
            hidden = output.last_hidden_state[0].index_select(0, indices).unsqueeze(1)
        return CausalLMOutput(
            logits=self.compute_logits(hidden), past_key_values=caches,
            last_hidden_state=hidden if return_hidden_states else None,
        )

    def forward(self, input_ids, *, logits_to_keep: int = 0, return_hidden_states: bool = False, **model_kwargs):
        """Return logits for all tokens or just the last requested positions."""
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep cannot be negative")
        output = self.model(input_ids, **model_kwargs)
        hidden = output.last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return CausalLMOutput(
            logits=self.compute_logits(hidden),
            past_key_values=output.past_key_values,
            last_hidden_state=hidden if return_hidden_states else None,
        )
