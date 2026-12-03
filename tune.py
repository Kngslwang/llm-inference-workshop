"""Tune single-GPU LLM Inference Workshop selections for warm, single-request chat generation."""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
from statistics import median
from time import perf_counter

from llm_inference_workshop.cli import read_config
from llm_inference_workshop.config import LAYER_CHOICES


PROMPTS = (
    "In two sentences, explain what happens during prefill and decoding in a transformer.",
    "Review the following fictional operations note. "
    "The service runs on a GPU. Requests arrive with prompts of different lengths. "
    "Some clients need the first response quickly, while others care about total throughput. "
    "The team can change token batching, caching, and the linear projection layout. "
    "It measures time to first token, time per output token, and request latency. "
    "Describe two experiments that isolate one change at a time and explain what to measure.",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/qwen3.xml"))
    parser.add_argument("--device", help="Override the XML inference device")
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--screen-runs", type=int, default=2)
    parser.add_argument("--final-runs", type=int, default=7)
    args = parser.parse_args()
    if min(args.output_tokens, args.screen_runs, args.final_runs) < 1:
        parser.error("output tokens and run counts must be positive")

    import torch
    from llm_inference_workshop.engine.attention import AttentionBackend
    from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
    from llm_inference_workshop.engine.attention.standard import standard_attention
    from llm_inference_workshop.engine.decoding.greedy import (
        device_name, generation_device, greedy_tokens, load_model, synchronize_device, validate_token_budget,
    )
    from llm_inference_workshop.models.checkpoint import resolve_checkpoint
    from llm_inference_workshop.models.config import ModelConfig
    from llm_inference_workshop.utils.tokenizer import encode_chat_prompt, load_tokenizer

    base = read_config(args.config).engine
    if args.device:
        base = replace(base, device=args.device)
    if base.attention in (AttentionBackend.STANDARD, AttentionBackend.SDPA):
        replace(base, attention=AttentionBackend.STANDARD).require_layer_runtime()
    else:
        base.require_layer_runtime()
    device = generation_device(base.device)
    if device.type not in ("cuda", "mps"):
        parser.error("this sweep is designed for a single CUDA or MPS device")
    path = resolve_checkpoint(base.model_id)
    config = ModelConfig.from_directory(path)
    tokenizer = load_tokenizer(base.model_id)
    prompts = [encode_chat_prompt(tokenizer, prompt, config.model_type).to(device) for prompt in PROMPTS]
    for ids in prompts:
        validate_token_budget(ids, args.output_tokens, config)

    parallel = {"tensor_parallel", "vocab_parallel", "row_parallel"}
    choices = [
        tuple(value for value in values if value not in parallel)
        for values in LAYER_CHOICES.values()
    ]
    baseline = tuple(values[0] for values in choices)
    print(f"{base.model_id} | {device_name(device)} | "
          f"input tokens {[ids.size(1) for ids in prompts]} | {args.output_tokens} output tokens", flush=True)

    attention_kernel = sdpa_attention if base.attention == AttentionBackend.SDPA else standard_attention

    def measure(values, runs):
        tags = dict(zip(LAYER_CHOICES, values))
        options = replace(base, **tags)
        model = load_model(path, config, device, options)

        def generate(ids):
            synchronize_device(device)
            start = perf_counter()
            stream = greedy_tokens(
                model, ids, args.output_tokens,
                packed=options.input_layout == "packed", attention_kernel=attention_kernel,
            )
            next(stream)
            synchronize_device(device)
            first = perf_counter() - start
            for _ in stream:
                pass
            synchronize_device(device)
            return first, perf_counter() - start

        with torch.inference_mode():
            for ids in prompts:
                generate(ids)
            results = [[generate(ids) for _ in range(runs)] for ids in prompts]
        del model
        total = sum(median(elapsed for _, elapsed in group) for group in results)
        first = sum(median(ttft for ttft, _ in group) for group in results) / len(prompts)
        return total / len(prompts) * 1000, first * 1000, len(prompts) * args.output_tokens / total

    def report(label, values, timings):
        selected = ", ".join(f"{key}={value}" for key, value, initial in zip(LAYER_CHOICES, values, baseline)
                             if value != initial) or "dense baseline"
        latency, ttft, rate = timings
        print(f"{label:<8} {latency:>7.2f} ms | TTFT {ttft:>6.2f} ms | {rate:>6.2f} tok/s | {selected}",
              flush=True)

    screened = []
    for values in product(*choices):
        timing = measure(values, args.screen_runs)
        screened.append((timing, values))
        report("screen", values, timing)
    finalists = list(dict.fromkeys([baseline, *(values for _, values in sorted(screened)[:5])]))
    confirmed = []
    for values in finalists:
        timing = measure(values, args.final_runs)
        confirmed.append((timing, values))
        report("final", values, timing)
    timing, winner = min(confirmed)
    report("winner", winner, timing)


if __name__ == "__main__":
    main()
