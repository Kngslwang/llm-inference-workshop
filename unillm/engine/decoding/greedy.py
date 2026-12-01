"""Single-request greedy text generation using the standard attention backend."""

import torch
from transformers import AutoTokenizer

from ...config import EngineConfig
from ...models.checkpoint import resolve_checkpoint
from ...models.config import ModelConfig


def generation_device(name: str) -> torch.device:
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set <device>cpu</device> to run on CPU.")
    return device


def load_model(checkpoint, config, device, qkv_projection):
    if config.model_type == "qwen3":
        from ...models.qwen3 import Qwen3ForCausalLM as model_class
    elif config.model_type == "llama":
        from ...models.llama3 import LlamaForCausalLM as model_class
    else:
        raise ValueError(f"unsupported model type: {config.model_type}")

    return model_class.from_pretrained(
        checkpoint,
        config=config,
        torch_dtype="auto" if device.type == "cuda" else torch.float32,
        qkv_projection=qkv_projection,
    ).to(device).eval()


def validate_token_budget(input_ids, max_new_tokens, config):
    if input_ids.size(1) == 0:
        raise ValueError("the prompt did not produce any tokens")
    if input_ids.size(1) + max_new_tokens > config.max_position_embeddings:
        raise ValueError("prompt and requested completion exceed the model context length")


def greedy_tokens(model, input_ids, max_new_tokens, stop_ids=()):
    current = input_ids
    cache = None
    for _ in range(max_new_tokens):
        result = model(current, past_key_values=cache, use_cache=True, logits_to_keep=1)
        current = result.logits.argmax(dim=-1)
        token_id = current.item()
        if token_id in stop_ids:
            break
        cache = result.past_key_values
        yield token_id


def complete(engine: EngineConfig, prompt: str, max_new_tokens: int) -> str:
    device = generation_device(engine.device)
    checkpoint = resolve_checkpoint(engine.model_id)
    config = ModelConfig.from_directory(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(engine.model_id)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    validate_token_budget(input_ids, max_new_tokens, config)
    model = load_model(checkpoint, config, device, engine.qkv_projection)
    eos_ids = config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = set(eos_ids or ())
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)

    with torch.inference_mode():
        generated = list(greedy_tokens(model, input_ids.to(device), max_new_tokens, stop_ids))
    return tokenizer.decode(generated, skip_special_tokens=True)
