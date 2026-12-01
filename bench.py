"""Compare QKV choices on the single-request greedy generation path."""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter
from xml.etree import ElementTree

from unillm import EngineConfig
from unillm.cli import read_config
from unillm.engine.attention import QKVProjection


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def time_generation(model, input_ids, output_tokens, greedy_tokens):
    start = perf_counter()
    tokens = greedy_tokens(model, input_ids, output_tokens)
    next(tokens)
    first = perf_counter()
    for _ in tokens:
        pass
    return first - start, perf_counter() - start


def compare(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from unillm.engine.decoding.greedy import (
        generation_device, greedy_tokens, load_model, validate_token_budget,
    )
    from unillm.models.checkpoint import resolve_checkpoint
    from unillm.models.config import ModelConfig

    request = read_config(args.config)
    engine = request.engine
    device = generation_device(engine.device)
    output_tokens = args.output_tokens or request.max_new_tokens
    checkpoint = resolve_checkpoint(engine.model_id)
    config = ModelConfig.from_directory(checkpoint)
    tokenizer = AutoTokenizer.from_pretrained(engine.model_id)
    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    validate_token_budget(input_ids, output_tokens, config)
    input_ids = input_ids.to(device)
    if args.qkv_projection == "both":
        choices = tuple(QKVProjection)
    elif args.qkv_projection:
        choices = (QKVProjection(args.qkv_projection),)
    else:
        choices = (engine.qkv_projection,)

    hardware = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(f"{engine.model_id} on {hardware} | {input_ids.size(1)} input tokens | "
          f"{output_tokens} output tokens | {args.runs} timed runs")
    print(f"{'QKV':<10} {'TTFT (ms)':>11} {'TPOT (ms)':>11} "
          f"{'Total (ms)':>12} {'Output tok/s':>14}")
    for choice in choices:
        model = load_model(checkpoint, config, device, choice)
        with torch.inference_mode():
            for _ in range(args.warmup):
                time_generation(model, input_ids, output_tokens, greedy_tokens)
            samples = [
                time_generation(model, input_ids, output_tokens, greedy_tokens)
                for _ in range(args.runs)
            ]
        del model
        ttft = median(first for first, _ in samples) * 1000
        total = median(elapsed for _, elapsed in samples) * 1000
        throughput = median(output_tokens / elapsed for _, elapsed in samples)
        tpot = "n/a"
        if output_tokens > 1:
            decode_ms = median(elapsed - first for first, elapsed in samples) * 1000
            tpot = f"{decode_ms / (output_tokens - 1):.2f}"
        print(f"{choice.value:<10} {ttft:>11.2f} {tpot:>11} {total:>12.2f} {throughput:>14.2f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="XML config for timed generation")
    parser.add_argument("--prompt", help="Prompt to tokenize and benchmark")
    parser.add_argument("--qkv-projection", choices=["separate", "packed", "both"],
                        help="Override the XML selection or compare both paths")
    parser.add_argument("--warmup", type=positive_int, default=2)
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--output-tokens", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=1, help="Preview batch size")
    parser.add_argument("--input-tokens", type=positive_int, help="Preview prompt length")
    args = parser.parse_args()

    if args.config:
        if not args.prompt or not args.prompt.strip():
            parser.error("--config requires a non-empty --prompt")
        if args.batch_size != 1 or args.input_tokens is not None:
            parser.error("timed runs use one request and measure the tokenized --prompt")
        try:
            compare(args)
        except (ImportError, OSError, ElementTree.ParseError, ValueError, RuntimeError) as error:
            parser.exit(1, f"bench.py: {error}\n")
        return
    if args.prompt is not None or args.qkv_projection is not None:
        parser.error("--prompt and --qkv-projection require --config")
    config = EngineConfig()
    print(f"Benchmark preview for {config.model_id} on {config.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Tokens per request: {args.input_tokens or 128} input, {args.output_tokens or 32} output")
    print("Pass --config and --prompt to run a timed comparison.")


if __name__ == "__main__":
    main()
