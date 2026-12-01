"""Single-request greedy text generation using the standard attention backend."""

import torch
from transformers import AutoConfig, AutoTokenizer

from ...config import EngineConfig


def complete(engine: EngineConfig, prompt: str, max_new_tokens: int) -> str:
    device = torch.device(engine.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Set <device>cpu</device> to run on CPU.")

    config = AutoConfig.from_pretrained(engine.model_id)
    if config.model_type == "qwen3":
        from ...models.qwen3 import Qwen3ForCausalLM as model_class
    elif config.model_type == "llama":
        from ...models.llama3 import LlamaForCausalLM as model_class
    else:
        raise ValueError(f"unsupported model type: {config.model_type}")

    tokenizer = AutoTokenizer.from_pretrained(engine.model_id)
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    if input_ids.size(1) == 0:
        raise ValueError("the prompt did not produce any tokens")
    if input_ids.size(1) + max_new_tokens > config.max_position_embeddings:
        raise ValueError("prompt and requested completion exceed the model context length")

    model = model_class.from_pretrained(
        engine.model_id,
        config=config,
        torch_dtype="auto" if device.type == "cuda" else torch.float32,
    ).to(device).eval()
    eos_ids = config.eos_token_id
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
    stop_ids = set(eos_ids or ())
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)

    generated = []
    current = input_ids.to(device)
    cache = None
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            result = model(current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            current = result.logits.argmax(dim=-1)
            token_id = current.item()
            if token_id in stop_ids:
                break
            generated.append(token_id)
            cache = result.past_key_values
    return tokenizer.decode(generated, skip_special_tokens=True)
