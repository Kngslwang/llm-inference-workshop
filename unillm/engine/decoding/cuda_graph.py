"""Batched FlashAttention decode with persistent KV slots and CUDA graphs."""

import torch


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

    def update(self, key, value, layer_idx):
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
        self.graph = None
        self.hidden = None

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

    def run(self, requests):
        host = torch.tensor([
            [request.output[-1] for request in requests],
            [request.cache.get_seq_length() for request in requests],
            [request.cache.row for request in requests],
        ], dtype=torch.int32, pin_memory=True)
        self.metadata.copy_(host, non_blocking=True)
        if self.graph is None:
            # Warm and capture at the same position. Both write the same
            # uncommitted slot, leaving the request's existing prefix intact.
            current = torch.cuda.current_stream(self.decoder.device)
            stream = self.decoder.capture_stream
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self.forward()
                self.forward()
            current.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.hidden = self.forward()
            self.graph = graph
        self.graph.replay()
        return self.decoder.model.compute_logits(self.hidden).argmax(-1)


class GraphDecoder:
    """Own per-layer KV buffers and one graph per encountered batch size."""

    def __init__(self, model, slots, device, *, context_limit=None):
        self.flash_kv = load_flash_kv()
        self.model = model
        self.device = device
        self.slots = slots
        self.context_limit = context_limit
        self.free = list(reversed(range(slots)))
        self.graphs = {}
        self.storage = None
        self.capacity = 0
        self.capture_stream = torch.cuda.Stream(device=device)
        config = model.config
        if config.model_type == "qwen3_moe":
            raise ValueError("flash-graph requires a dense decoder checkpoint")
        self.head_dim = config.head_dim or config.hidden_size // config.num_attention_heads
        self.dtype = model.get_input_embeddings().weight.dtype
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("flash-graph requires FP16 or BF16 model weights")

    def reserve(self, length):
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
        batch = len(requests)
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
