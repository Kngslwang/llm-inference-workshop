"""Single-request greedy text generation using the standard attention backend."""

import torch

from ...config import EngineConfig
from ...layers.variants import configure_layers


def generation_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set <device>cpu</device> to run on CPU.")
    return device


def load_model(checkpoint, config, device, engine):
    if engine.parallelism == "expert" and config.model_type != "qwen3_moe":
        raise ValueError("expert parallelism requires a MoE checkpoint, such as Qwen3 MoE")
    if config.model_type == "qwen3":
        from ...models.qwen3 import Qwen3ForCausalLM as model_class
    elif config.model_type == "qwen3_moe":
        from ...models.qwen3_moe import Qwen3MoEForCausalLM as model_class

        if engine.mlp != "separate":
            raise ValueError("Qwen3 MoE requires the separate MLP selection")
    elif config.model_type == "llama":
        from ...models.llama3 import LlamaForCausalLM as model_class
    else:
        raise ValueError(f"unsupported model type: {config.model_type}")

    qkv_projection = engine.qkv_projection
    if qkv_projection == "tensor_parallel":
        qkv_projection = "packed"
    model = model_class.from_pretrained(
        checkpoint,
        config=config,
        torch_dtype="auto" if device.type == "cuda" else torch.float32,
        qkv_projection=qkv_projection,
    )
    configure_layers(model, engine)
    if engine.parallelism == "expert":
        from ...models.qwen3_moe import shard_experts

        shard_experts(model)
    quantized = engine.compression.weight_quantization == "int8"
    if quantized:
        from ..compression.weights import quantize_model

        quantize_model(model)
    if engine.parallelism == "pipeline":
        from ..parallelism.pipeline import place_pipeline

        model = place_pipeline(model, device)
    else:
        model = model.to(device)
    if not quantized and config.tie_word_embeddings and engine.embedding == engine.lm_head:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model.eval()


def validate_token_budget(input_ids, max_new_tokens, config):
    if input_ids.size(1) == 0:
        raise ValueError("the prompt did not produce any tokens")
    if input_ids.size(1) + max_new_tokens > config.max_position_embeddings:
        raise ValueError("prompt and requested completion exceed the model context length")


def greedy_tokens(model, input_ids, max_new_tokens, stop_ids=(), *, packed=False):
    current = input_ids
    cache = None
    for _ in range(max_new_tokens):
        if packed:
            result = model.forward_packed(current.unbind(), past_key_values=cache)
        else:
            result = model(current, past_key_values=cache, use_cache=True, logits_to_keep=1)
        current = result.logits.argmax(dim=-1)
        token_id = current.item()
        if token_id in stop_ids:
            break
        cache = result.past_key_values
        yield token_id


def greedy_batch(model, sequences, max_new_tokens, *, packed, pad_id):
    """Generate fixed-length batches with left padding or explicit sequence boundaries."""
    cache = None
    if not packed:
        width = max(tokens.numel() for tokens in sequences)
        current = torch.stack([
            torch.nn.functional.pad(tokens, (width - tokens.numel(), 0), value=pad_id)
            for tokens in sequences
        ])
        lengths = torch.tensor([tokens.numel() for tokens in sequences], device=current.device)
        steps = torch.arange(width, device=current.device)
        mask = steps >= (width - lengths[:, None])
        positions = (mask.long().cumsum(dim=1) - 1).clamp_min(0)
    for _ in range(max_new_tokens):
        if packed:
            result = model.forward_packed(sequences, past_key_values=cache)
        else:
            result = model(
                current, attention_mask=mask, position_ids=positions,
                past_key_values=cache, use_cache=True, logits_to_keep=1,
            )
        cache = result.past_key_values
        current = result.logits.argmax(dim=-1)
        # Synchronize token delivery on CUDA, as the single-request generator does.
        yield current.view(-1).tolist()
        if packed:
            sequences = current.unbind()
        else:
            mask = torch.cat((mask, mask.new_ones((mask.size(0), 1))), dim=1)
            positions = positions[:, -1:] + 1


def complete(engine: EngineConfig, prompt: str, max_new_tokens: int, *, device=None) -> str:
    from ..runner import InferenceEngine

    with InferenceEngine.from_pretrained(engine, device=device) as runner:
        return runner.generate([prompt], max_new_tokens)[0]
