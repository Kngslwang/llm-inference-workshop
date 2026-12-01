"""Shared model and LM-head plumbing for UniLLM's decoder families."""

from typing import Optional

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.cache_utils import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

from ..engine.attention.standard import AttentionKernel, standard_attention
from ..layers.transformer import RMSNorm, RotaryEmbedding


class DecoderPreTrainedModel(PreTrainedModel):
    base_model_prefix = "model"

    def _init_weights(self, module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=self.config.initializer_range)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)
        if isinstance(module, nn.Embedding) and module.padding_idx is not None:
            with torch.no_grad():
                module.weight[module.padding_idx].zero_()
        if isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)


class DecoderModel(DecoderPreTrainedModel):
    def __init__(self, config, layer_class):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            layer_class(config, layer_idx) for layer_idx in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary_emb = RotaryEmbedding(config)
        self.post_init()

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
            cache = DynamicCache()
        if not use_cache and cache is not None:
            raise ValueError("past_key_values requires use_cache=True")

        if cache_position is None:
            offset = 0 if cache is None else cache.get_seq_length()
            cache_position = torch.arange(
                offset, offset + input_ids.size(1), device=input_ids.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        hidden = self.embed_tokens(input_ids)
        position_embeddings = self.rotary_emb(hidden, position_ids)
        for layer in self.layers:
            hidden = layer(
                hidden, position_embeddings,
                attention_kernel=attention_kernel, cache=cache,
                cache_position=cache_position, attention_mask=attention_mask,
                metadata=attention_metadata,
            )
        return BaseModelOutputWithPast(
            last_hidden_state=self.norm(hidden), past_key_values=cache
        )


class DecoderForCausalLM(DecoderPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config, model_class):
        super().__init__(config)
        self.model = model_class(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, embeddings):
        self.lm_head = embeddings

    def forward(self, input_ids, *, logits_to_keep: int = 0, **model_kwargs):
        """Return logits for all tokens or just the last requested positions."""
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep cannot be negative")
        output = self.model(input_ids, **model_kwargs)
        hidden = output.last_hidden_state
        if logits_to_keep:
            hidden = hidden[:, -logits_to_keep:]
        return CausalLMOutputWithPast(
            logits=self.lm_head(hidden),
            past_key_values=output.past_key_values,
        )
