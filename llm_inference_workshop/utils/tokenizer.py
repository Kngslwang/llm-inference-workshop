"""Load the checkpoint tokenizer with a fallback for older fast parsers."""

from transformers import AutoTokenizer

from ..models.registry import MODEL_REGISTRY


def load_tokenizer(model_id):
    try:
        return AutoTokenizer.from_pretrained(model_id, use_fast=True)
    except Exception as error:
        # Older Rust tokenizers can reject newer tokenizer.json model fields.
        if "untagged enum ModelWrapper" not in str(error):
            raise
        try:
            return AutoTokenizer.from_pretrained(model_id, use_fast=False)
        except Exception as fallback_error:
            raise RuntimeError(
                "The fast tokenizer cannot read this checkpoint and the slow tokenizer "
                "could not load. Install the supported inference dependencies with "
                "python -m pip install -e '.[inference]' in the environment running LLM Inference Workshop."
            ) from fallback_error


def encode_chat_prompt(tokenizer, prompt, model_type):
    if not tokenizer.chat_template:
        return tokenizer(prompt, return_tensors="pt").input_ids
    spec = MODEL_REGISTRY.get(model_type)
    options = dict(spec.chat_template_kwargs) if spec is not None else {}
    # Transformers chat-template API. Nano-vLLM's example uses the same one-turn call.
    # https://huggingface.co/docs/transformers/v4.51.3/chat_templating
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False, add_generation_prompt=True, **options,
    )
    return tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
