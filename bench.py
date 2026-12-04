"""Benchmark LLM Inference Workshop layer choices or compare streaming serving backends."""

import argparse
from dataclasses import replace
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter
from xml.etree import ElementTree

from llm_inference_workshop import EngineConfig
from llm_inference_workshop.cli import read_config
from llm_inference_workshop.config import LAYER_CHOICES
from llm_inference_workshop.engine.attention import AttentionBackend, QKVProjection
from llm_inference_workshop.metrics import generation_metrics, percentile


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def positive_ms(value: str) -> float:
    number = float(value)
    if not isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a positive finite duration in ms")
    return number


def time_generation(generate, device, distributed, torch, input_tokens, *, synchronize=None):
    if distributed:
        torch.distributed.barrier()
    if synchronize is not None:
        synchronize(device)
    start = perf_counter()
    offsets = [(perf_counter() - start) * 1000 for _ in generate()]
    if synchronize is not None:
        synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    if distributed:
        metrics = torch.tensor([elapsed, *offsets], device=device, dtype=torch.float64)
        torch.distributed.all_reduce(metrics, op=torch.distributed.ReduceOp.MAX)
        elapsed, *offsets = metrics.tolist()
    return generation_metrics(elapsed, offsets, input_tokens)


def print_distribution(samples, batch_size, input_tokens, output_tokens, targets):
    for label, values in (
        ("TTFT", [item["ttft_ms"] for item in samples]),
        ("TPOT", [item["tpot_ms"] for item in samples]),
        ("ITL", [gap for item in samples for gap in item["itl_ms"]]),
        ("Server latency", [item["latency_ms"] for item in samples]),
    ):
        times = [value for value in values if value is not None]
        if times:
            stats = "  ".join(
                f"P{p}: {percentile(times, p / 100):.2f}" for p in (50, 90, 95, 99)
            )
            print(f"  {label:<14} {stats} ms  (n={len(times)})")
    duration = sum(item["latency_ms"] for item in samples) / 1000
    requests = len(samples) * batch_size
    totals = len(samples) * (input_tokens + batch_size * output_tokens)
    print(f"  Request throughput: {requests / duration:.2f} req/s  "
          f"Total token throughput: {totals / duration:.2f} tok/s")
    if targets:
        passed_batches = sum(
            all(item[key] is not None and item[key] <= limit for key, limit in targets.items())
            for item in samples
        )
        print(f"  SLO goodput: {passed_batches * batch_size / duration:.2f} req/s  "
              f"({passed_batches}/{len(samples)} trials met all targets)")


def benchmark_cases(args, engine, distributed):
    if args.ablate_layer:
        baseline = EngineConfig(
            model_id=engine.model_id, device=engine.device,
            **{field: values[0] for field, values in LAYER_CHOICES.items()},
        )
        cases = [("baseline", baseline)]
        fields = LAYER_CHOICES if args.ablate_layer == "all" else [args.ablate_layer]
        parallel_values = {"tensor_parallel", "vocab_parallel", "row_parallel"}
        for field in fields:
            for value in LAYER_CHOICES[field][1:]:
                if args.ablate_layer == "all" and not distributed and value in parallel_values:
                    continue
                cases.append((f"{field}={value}", replace(baseline, **{field: value})))
        return cases
    if args.qkv_projection == "both":
        choices = (QKVProjection.SEPARATE, QKVProjection.PACKED)
    elif args.qkv_projection:
        choices = (QKVProjection(args.qkv_projection),)
    else:
        choices = (engine.qkv_projection,)
    return [(QKVProjection(choice).value, replace(engine, qkv_projection=choice)) for choice in choices]


def _compare_mlx(args, request, device) -> None:
    from llm_inference_workshop.engine.mlx_backend import MLXInferenceEngine, validate_mlx_options
    from llm_inference_workshop.engine.parallelism.runtime import device_name, synchronize_device
    from llm_inference_workshop.models.checkpoint import resolve_checkpoint
    from llm_inference_workshop.models.config import ModelConfig
    from llm_inference_workshop.utils.tokenizer import load_tokenizer

    engine = request.engine
    validate_mlx_options(engine)
    output_tokens = args.output_tokens or request.max_new_tokens
    checkpoint = resolve_checkpoint(engine.model_id)
    config = ModelConfig.from_directory(checkpoint)
    tokenizer = load_tokenizer(engine.model_id)
    prompts = [args.prompt, *args.extra_prompt]
    raw_sequences = []
    for prompt in prompts:
        encoded = tokenizer(prompt)
        ids = encoded.input_ids if hasattr(encoded, "input_ids") else encoded["input_ids"]
        if not ids:
            raise ValueError("the prompt did not produce any tokens")
        if len(ids) + output_tokens > config.max_position_embeddings:
            raise ValueError("prompt and requested completion exceed the model context length")
        raw_sequences.append(list(ids))

    cases = benchmark_cases(args, engine, distributed=False)
    for _, options in cases:
        validate_mlx_options(options, model_type=config.model_type)

    input_tokens = sum(len(seq) for seq in raw_sequences)
    targets = {
        key: value for key, value in (
            ("ttft_ms", args.slo_ttft_ms), ("tpot_ms", args.slo_tpot_ms),
            ("latency_ms", args.slo_latency_ms),
        ) if value is not None
    }
    hardware = device_name(device)
    lengths = ", ".join(str(len(seq)) for seq in raw_sequences)
    print(f"{engine.model_id} | 1 × {hardware} | input lengths [{lengths}] | "
          f"{output_tokens} output tokens/request | {args.runs} timed runs", flush=True)
    print(f"{'Selection':<35} {'TTFT (ms)':>11} {'TPOT (ms)':>11} "
          f"{'Total (ms)':>12} {'Output tok/s':>14}", flush=True)

    for name, options in cases:
        with MLXInferenceEngine.from_pretrained(
            options, device=device, checkpoint=checkpoint, config=config, tokenizer=tokenizer,
        ) as runner:
            def run_once():
                req_ids = [
                    runner.submit_tokens(seq, output_tokens, ignore_eos=True)
                    for seq in raw_sequences
                ]
                per_req = {rid: [] for rid in req_ids}
                synchronize_device(device)
                start = perf_counter()
                while runner.has_work:
                    events = runner.step()
                    now = (perf_counter() - start) * 1000
                    for ev in events:
                        if ev.token_id is not None:
                            per_req[ev.request_id].append(now)
                synchronize_device(device)
                elapsed = (perf_counter() - start) * 1000
                offsets = per_req[req_ids[0]]
                return generation_metrics(elapsed, offsets, input_tokens)

            for _ in range(args.warmup):
                run_once()
            samples = [run_once() for _ in range(args.runs)]

        ttft = median(item["ttft_ms"] for item in samples)
        total = median(item["latency_ms"] for item in samples)
        throughput = len(raw_sequences) * median(item["throughput"] for item in samples)
        tpot = "n/a"
        if output_tokens > 1:
            tpot = f"{median(item['tpot_ms'] for item in samples):.2f}"
        print(f"{name:<35} {ttft:>11.2f} {tpot:>11} {total:>12.2f} {throughput:>14.2f}", flush=True)
        if args.detailed or targets:
            print_distribution(samples, len(raw_sequences), input_tokens, output_tokens, targets)


def compare(args, request, device) -> None:
    if getattr(device, "type", None) == "mlx":
        _compare_mlx(args, request, device)
        return

    import torch

    from llm_inference_workshop.engine.attention.sdpa import sdpa_attention
    from llm_inference_workshop.engine.attention.standard import standard_attention
    from llm_inference_workshop.engine.decoding.greedy import (
        greedy_batch, greedy_tokens, load_model, validate_token_budget,
    )
    from llm_inference_workshop.engine.parallelism.runtime import device_name, is_primary, synchronize_device
    from llm_inference_workshop.models.checkpoint import resolve_checkpoint
    from llm_inference_workshop.models.config import ModelConfig
    from llm_inference_workshop.utils.tokenizer import load_tokenizer

    engine = request.engine
    if engine.attention in (AttentionBackend.STANDARD, AttentionBackend.SDPA):
        replace(engine, attention=AttentionBackend.STANDARD).require_layer_runtime()
    else:
        engine.require_layer_runtime()
    output_tokens = args.output_tokens or request.max_new_tokens
    checkpoint = resolve_checkpoint(engine.model_id)
    config = ModelConfig.from_directory(checkpoint)
    tokenizer = load_tokenizer(engine.model_id)
    prompts = [args.prompt, *args.extra_prompt]
    sequences = []
    for prompt in prompts:
        input_ids = tokenizer(prompt, return_tensors="pt").input_ids
        validate_token_budget(input_ids, output_tokens, config)
        sequences.append(input_ids[0].to(device))
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id or 0
    distributed = torch.distributed.is_initialized()
    cases = benchmark_cases(args, engine, distributed)
    input_tokens = sum(tokens.numel() for tokens in sequences)
    targets = {
        key: value for key, value in (
            ("ttft_ms", args.slo_ttft_ms), ("tpot_ms", args.slo_tpot_ms),
            ("latency_ms", args.slo_latency_ms),
        ) if value is not None
    }

    hardware = device_name(device)
    if is_primary():
        world_size = torch.distributed.get_world_size() if distributed else 1
        lengths = ", ".join(str(tokens.numel()) for tokens in sequences)
        print(f"{engine.model_id} | {world_size} × {hardware} | input lengths [{lengths}] | "
              f"{output_tokens} output tokens/request | {args.runs} timed runs", flush=True)
        if args.ablate_layer == "all" and not distributed:
            print("Tensor-parallel rows require a torchrun launch with at least two ranks.")
        print(f"{'Selection':<35} {'TTFT (ms)':>11} {'TPOT (ms)':>11} "
              f"{'Total (ms)':>12} {'Output tok/s':>14}", flush=True)
    for name, options in cases:
        model = load_model(checkpoint, config, device, options)
        attention_kernel = (
            sdpa_attention if options.attention == AttentionBackend.SDPA else standard_attention
        )

        def generate(model=model):
            packed = options.input_layout == "packed"
            if len(sequences) == 1:
                return greedy_tokens(
                    model, sequences[0].unsqueeze(0), output_tokens,
                    packed=packed, attention_kernel=attention_kernel,
                )
            return greedy_batch(
                model, sequences, output_tokens,
                packed=packed, pad_id=pad_id, attention_kernel=attention_kernel,
            )

        with torch.inference_mode():
            for _ in range(args.warmup):
                time_generation(generate, device, distributed, torch, input_tokens, synchronize=synchronize_device)
            samples = [
                time_generation(generate, device, distributed, torch, input_tokens, synchronize=synchronize_device)
                for _ in range(args.runs)
            ]
        del generate, model
        ttft = median(item["ttft_ms"] for item in samples)
        total = median(item["latency_ms"] for item in samples)
        throughput = len(sequences) * median(item["throughput"] for item in samples)
        tpot = "n/a"
        if output_tokens > 1:
            tpot = f"{median(item['tpot_ms'] for item in samples):.2f}"
        if is_primary():
            print(f"{name:<35} {ttft:>11.2f} {tpot:>11} {total:>12.2f} {throughput:>14.2f}",
                  flush=True)
            if args.detailed or targets:
                print_distribution(samples, len(sequences), input_tokens, output_tokens, targets)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="XML config for timed generation")
    parser.add_argument("--device", help="Override the XML inference device")
    parser.add_argument("--prompt", help="Prompt to tokenize and benchmark")
    parser.add_argument("--extra-prompt", action="append", default=[],
                        help="Add a request to the timed batch. Repeat for unequal prompt lengths.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--compare-serving", action="store_true",
                           help="Compare LLM Inference Workshop selections with vLLM, SGLang, and Nano-vLLM over HTTP")
    selection.add_argument("--qkv-projection", choices=[*LAYER_CHOICES["qkv_projection"], "both"],
                           help="Override the XML choice or compare separate and packed")
    selection.add_argument("--ablate-layer", choices=["all", *LAYER_CHOICES],
                           help="Compare the default baseline with one layer changed at a time")
    parser.add_argument("--warmup", type=positive_int, default=2)
    parser.add_argument("--runs", type=positive_int, default=5)
    parser.add_argument("--detailed", action="store_true", help="Print latency distributions and additional throughput metrics")
    parser.add_argument("--slo-ttft-ms", type=positive_ms, help="Maximum TTFT for goodput")
    parser.add_argument("--slo-tpot-ms", type=positive_ms, help="Maximum TPOT for goodput")
    parser.add_argument("--slo-latency-ms", type=positive_ms, help="Maximum request latency for goodput")
    parser.add_argument("--output-tokens", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int, default=1, help="Preview batch size")
    parser.add_argument("--input-tokens", type=positive_int, help="Preview prompt length")
    servers = parser.add_argument_group("serving comparison")
    servers.add_argument("--backends", nargs="+", choices=["workshop", "vllm", "sglang", "nano-vllm"],
                         help="Backends to measure (default: workshop vllm sglang)")
    servers.add_argument("--selection", action="append", default=[],
                         help="Additional LLM Inference Workshop case, NAME:field=value[,field=value]")
    servers.add_argument("--launch-defaults", action="store_true",
                         help="Start servers one at a time on the visible GPU(s)")
    servers.add_argument("--match-capacity", action="store_true",
                         help="Launch all selected servers with the same context, batch and KV capacity")
    servers.add_argument("--vllm-python", help="Python interpreter for the managed vLLM server")
    servers.add_argument("--sglang-python", help="Python interpreter for the managed SGLang server")
    servers.add_argument("--nano-python", help="Python interpreter for the managed Nano-vLLM adapter")
    servers.add_argument("--workshop-url", default="http://127.0.0.1:8765")
    servers.add_argument("--vllm-url", default="http://127.0.0.1:8000")
    servers.add_argument("--sglang-url", default="http://127.0.0.1:30000")
    servers.add_argument("--nano-vllm-url", help="URL of a running Nano-vLLM benchmark adapter")
    servers.add_argument("--served-model", help="OpenAI API model alias, if different from the XML model")
    servers.add_argument("--timeout", type=positive_int, default=120, help="HTTP request timeout in seconds")
    servers.add_argument("--startup-timeout", type=positive_int, default=300)
    servers.add_argument("--json-out", type=Path, help="Save serving comparison metrics as JSON")
    servers.add_argument("--gpu-metrics-device", help="Sample one physical NVIDIA GPU by nvidia-smi index or UUID")
    args = parser.parse_args()

    if args.compare_serving:
        if not args.prompt or any(not prompt.strip() for prompt in [args.prompt, *args.extra_prompt]):
            parser.error("--compare-serving requires a non-empty --prompt")
        if args.batch_size != 1 or args.input_tokens is not None:
            parser.error("serving comparisons use --prompt and --extra-prompt to define the batch")
        python_overrides = (args.vllm_python, args.sglang_python, args.nano_python)
        if any(python_overrides) and not args.launch_defaults:
            parser.error("server Python overrides require --launch-defaults")
        args.backends = args.backends or ["workshop", "vllm", "sglang"]
        if len(args.backends) != len(set(args.backends)):
            parser.error("each backend may be selected once")
        if args.selection and "workshop" not in args.backends:
            parser.error("--selection requires the LLM Inference Workshop backend")
        if "nano-vllm" in args.backends and not (args.launch_defaults or args.nano_vllm_url):
            parser.error("nano-vllm requires --launch-defaults or --nano-vllm-url")
        if args.match_capacity and not args.launch_defaults:
            parser.error("--match-capacity requires --launch-defaults")
        args.config = args.config or Path("configs/qwen3-graph-matched.xml" if args.match_capacity else "configs/qwen3.xml")
        if args.device is not None and not args.launch_defaults:
            parser.error("--device with --compare-serving requires --launch-defaults")
        try:
            from llm_inference_workshop.serving_bench import compare_serving

            request = read_config(args.config)
            if args.device is not None:
                request = replace(request, engine=replace(request.engine, device=args.device))
            compare_serving(args, request)
        except (ImportError, OSError, ElementTree.ParseError, ValueError, RuntimeError) as error:
            parser.exit(1, f"bench.py: {error}\n")
        return

    if any((args.backends, args.selection, args.launch_defaults, args.vllm_python,
            args.sglang_python, args.nano_python, args.nano_vllm_url, args.json_out,
            args.gpu_metrics_device, args.match_capacity)):
        parser.error("serving options require --compare-serving")
    if args.config:
        if not args.prompt or any(not prompt.strip() for prompt in [args.prompt, *args.extra_prompt]):
            parser.error("--config requires a non-empty --prompt")
        if args.batch_size != 1 or args.input_tokens is not None:
            parser.error("timed runs use --prompt and --extra-prompt to define the batch")
        try:
            from llm_inference_workshop.engine.parallelism.runtime import inference_device

            request = read_config(args.config)
            if args.device is not None:
                request = replace(request, engine=replace(request.engine, device=args.device))
            with inference_device(request.engine.device) as device:
                compare(args, request, device)
        except (ImportError, OSError, ElementTree.ParseError, ValueError, RuntimeError) as error:
            parser.exit(1, f"bench.py: {error}\n")
        return
    if (args.prompt is not None or args.extra_prompt or args.qkv_projection or args.ablate_layer
            or args.device is not None or args.detailed or args.slo_ttft_ms or args.slo_tpot_ms or args.slo_latency_ms):
        parser.error("timed benchmark options require --config")
    config = EngineConfig()
    print(f"Benchmark preview for {config.model_id} on {config.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Tokens per request: {args.input_tokens or 128} input, {args.output_tokens or 32} output")
    print("Pass --config and --prompt to run a timed comparison.")


if __name__ == "__main__":
    main()
