"""Batched FlashAttention decode with persistent KV slots and CUDA graphs.

The graph-per-batch design follows the Nano-vLLM decode experiment and
PyTorch's capture pattern. https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs
"""

import torch

from . import GraphScope
from ...models.registry import get_model_spec


def load_flash_kv():
    try:
        from flash_attn import flash_attn_with_kvcache
    except (ImportError, OSError) as error:
        raise ValueError("flash-graph requires a FlashAttention 2 build matching PyTorch and CUDA") from error
    return flash_attn_with_kvcache


class DecodeSlot:
    """Request-local view of a reusable row in the batched KV arena."""

    def __init__(self, decoder, row):
        self.decoder = decoder
        self.row = row
        self.lengths = [0] * decoder.model.config.num_hidden_layers

    def get_seq_length(self, layer_idx=0):
        return self.lengths[layer_idx]

    def get_logical_length(self, layer_idx=0):
        return self.lengths[layer_idx]

    def update(self, key, value, layer_idx):
        if key.size(0) != 1:
            raise ValueError("DecodeSlot.update expects batch size 1 tensors")
        start = self.lengths[layer_idx]
        end = start + key.size(-2)
        if end > self.decoder.capacity:
            raise RuntimeError("decode slot exceeded its reserved KV capacity")
        keys, values = self.decoder.storage[:, layer_idx, self.row]
        keys[start:end].copy_(key[0].transpose(0, 1))
        values[start:end].copy_(value[0].transpose(0, 1))
        self.lengths[layer_idx] = end
        return keys[:end].transpose(0, 1).unsqueeze(0), values[:end].transpose(0, 1).unsqueeze(0)

    def advance(self):
        self.lengths[:] = [self.lengths[0] + 1] * len(self.lengths)

    def close(self):
        if self.row is not None:
            self.decoder.free.append(self.row)
            self.row = None


class DecodeGraph:
    def __init__(self, decoder, batch):
        self.decoder = decoder
        self.metadata = torch.empty((3, batch), dtype=torch.int32, device=decoder.device)
        self.host_metadata = torch.empty((3, batch), dtype=torch.int32, pin_memory=True)
        self.graph = None
        self.output = None

    def attend(self, query, key, value, *, layer_idx, scale, **kwargs):
        keys, values = self.decoder.storage[:, layer_idx]
        _, lengths, rows = self.metadata

        def batch_tokens(tensor):
            return tensor[0].transpose(0, 1).unsqueeze(1)

        output = self.decoder.flash_kv(
            batch_tokens(query), keys, values,
            k=batch_tokens(key), v=batch_tokens(value),
            cache_seqlens=lengths, cache_batch_idx=rows, softmax_scale=scale, causal=True,
        )
        return output[:, 0].transpose(0, 1).unsqueeze(0)

    def forward(self):
        tokens, positions, _ = self.metadata
        return self.decoder.model.model(
            tokens.unsqueeze(0), position_ids=positions.unsqueeze(0),
            cache_position=positions, past_key_values=self.decoder, use_cache=True,
            attention_kernel=self.attend,
        ).last_hidden_state[0]

    def select_tokens(self, hidden):
        return self.decoder.model.compute_logits(hidden).argmax(-1)

    def forward_greedy(self):
        return self.select_tokens(self.forward())

    def run(self, requests):
        host = self.host_metadata
        for index, request in enumerate(requests):
            host[0, index] = request.output[-1]
            host[1, index] = request.cache.get_seq_length()
            host[2, index] = request.cache.row
        self.metadata.copy_(host, non_blocking=True)
        capture_greedy = self.decoder.scope is GraphScope.GREEDY
        if self.graph is None:
            # Warm and capture at the same position. Both write the same
            # uncommitted slot, leaving the request's existing prefix intact.
            current = torch.cuda.current_stream(self.decoder.device)
            stream = self.decoder.capture_stream
            stream.wait_stream(current)
            captured_forward = self.forward_greedy if capture_greedy else self.forward
            with torch.cuda.stream(stream):
                captured_forward()
                captured_forward()
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.output = captured_forward()
            self.graph = graph
        self.graph.replay()
        return self.output if capture_greedy else self.select_tokens(self.output)


class GraphDecoder:
    """Own per-layer KV buffers and one graph per encountered batch size."""

    def __init__(self, model, slots, device, *, context_limit=None, scope=GraphScope.DECODER):
        if slots < 1:
            raise ValueError("flash-graph requires at least one decode slot")
        self.model = model
        self.device = device
        self.slots = slots
        self.context_limit = context_limit
        self.scope = GraphScope(scope)
        self.free = list(reversed(range(slots)))
        self.graphs = {}
        self.storage = None
        self.capacity = 0
        config = model.config
        spec = get_model_spec(config.model_type)
        has_sliding_window = (
            (config.use_sliding_window and config.sliding_window is not None)
            or (config.model_type == "mistral" and config.sliding_window is not None)
        )
        layers = getattr(getattr(model, "model", None), "layers", ())
        has_layer_unsupported = any(
            getattr(getattr(layer, "self_attn", None), "sliding_window", None) is not None
            or getattr(getattr(layer, "self_attn", None), "attn_logit_softcapping", None) is not None
            for layer in layers
        )
        if (
            not spec.supports_flash_graph
            or has_sliding_window
            or config.attn_logit_softcapping is not None
            or config.final_logit_softcapping is not None
            or has_layer_unsupported
        ):
            raise ValueError("flash-graph requires a full-attention dense decoder checkpoint")
        self.head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
        emb = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        weight = getattr(emb, "weight", None)
        if not isinstance(weight, torch.Tensor):
            raise ValueError("flash-graph requires floating-point embedding weights")
        self.dtype = weight.dtype
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("flash-graph requires FP16 or BF16 model weights")
        self.flash_kv = load_flash_kv()
        self.capture_stream = torch.cuda.Stream(device=device)

    def reserve(self, length):
        if not self.free:
            raise RuntimeError("flash-graph decode slot pool is exhausted")
        if length > self.capacity:
            config = self.model.config
            capacity = self.context_limit or min(
                config.max_position_embeddings, max(64, 1 << (length - 1).bit_length()),
            )
            storage = torch.empty(
                (2, config.num_hidden_layers, self.slots, capacity, config.num_key_value_heads, self.head_dim),
                dtype=self.dtype, device=self.device,
            )
            if self.storage is not None:
                storage[:, :, :, :self.capacity].copy_(self.storage)
            self.graphs.clear()
            self.storage, self.capacity = storage, capacity
        return DecodeSlot(self, self.free.pop())

    def decode(self, requests):
        if not requests:
            raise ValueError("decode requires at least one request")
        batch = len(requests)
        if batch > self.slots:
            raise ValueError(f"decode batch size {batch} exceeds reserved slots ({self.slots})")
        graph = self.graphs.get(batch)
        if graph is None:
            graph = DecodeGraph(self, batch)
            self.graphs[batch] = graph
        with torch.cuda.device(self.device):
            chosen = graph.run(requests)
        for request in requests:
            request.cache.advance()
        return chosen

    def close(self):
        self.graphs.clear()
        self.storage = None
        self.capacity = 0
