"""Single-request greedy text generation using the standard attention backend."""

import torch

from ...config import EngineConfig
from ...layers.variants import configure_layers
from ...models.checkpoint import resolve_checkpoint
from ...models.config import ModelConfig
from ...utils.tokenizer import load_tokenizer


def generation_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set <device>cpu</device> to run on CPU.")
    return device


def load_model(checkpoint, config, device, engine):
    if config.model_type == "qwen3":
        from ...models.qwen3 import Qwen3ForCausalLM as model_class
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
    model = model.to(device).eval()
    if config.tie_word_embeddings and engine.embedding == engine.lm_head:
        model.lm_head.weight = model.model.embed_tokens.weight
    return model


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
    device = generation_device(engine.device) if device is None else device
    checkpoint = resolve_checkpoint(engine.model_id)
    config = ModelConfig.from_directory(checkpoint)
    tokenizer = load_tokenizer(engine.model_id)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    validate_token_budget(input_ids, max_new_tokens, config)
    model = load_model(checkpoint, config, device, engine)
    eos_ids = config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = set(eos_ids or ())
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)

    with torch.inference_mode():
        generated = list(greedy_tokens(
            model, input_ids.to(device), max_new_tokens, stop_ids,
            packed=engine.input_layout == "packed",
        ))
    return tokenizer.decode(generated, skip_special_tokens=True)
