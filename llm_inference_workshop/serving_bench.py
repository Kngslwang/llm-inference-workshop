"""Client-side streaming comparison of LLM Inference Workshop and OpenAI-compatible servers."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
import json
import os
import re
import signal
import socket
import subprocess
import sys
from tempfile import TemporaryFile
from statistics import mean, pstdev
from time import monotonic, perf_counter, sleep
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from .config import ENGINE_CHOICES, LAYER_CHOICES
from .metrics import percentile


CHOICES = {**LAYER_CHOICES, **ENGINE_CHOICES}
QUANTIZATION = {"weight_quantization", "kv_cache_quantization"}
ENGINE_LIMITS = (
    "max_batch_size", "max_step_tokens", "prefill_chunk_size",
    "page_size", "max_cache_pages", "prefix_cache_entries", "max_sequence_tokens",
)
NANO_PAGE_TOKENS = 256
VLLM_PAGE_TOKENS = 16


@dataclass
class BatchTiming:
    chunks: list[list[float]]
    elapsed_ms: float = 0
    counts: tuple = ()
    finished_ms: dict = field(default_factory=dict)


def get_json(url, timeout):
    with urlopen(url, timeout=timeout) as response:
        return json.load(response)


def api_root(backend, url):
    base = url.rstrip("/")
    return base if backend == "workshop" or base.endswith("/v1") else base + "/v1"


def post(url, payload, timeout):
    request = Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        return urlopen(request, timeout=timeout)
    except HTTPError as error:
        with error:
            message = error.read(2048).decode(errors="replace")
        raise RuntimeError(f"HTTP {error.code}: {message}") from error


def iter_sse(response):
    data = []
    for raw in response:
        line = raw.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            data.append(line[5:].lstrip())
        elif not line and data:
            message = "\n".join(data)
            if message == "[DONE]":
                return
            yield json.loads(message)
            data.clear()
    raise RuntimeError("OpenAI stream closed before [DONE]")


def ensure_counts(expected, reported, field_name):
    if reported is not None and reported != expected:
        raise RuntimeError(f"expected {expected} {field_name}, received {reported}")


def add_chunk(timing, index, text, started):
    if not 0 <= index < len(timing.chunks):
        raise RuntimeError(f"invalid prompt index {index} from serving endpoint")
    if text:
        timing.chunks[index].append((perf_counter() - started) * 1000)


def sample_batch(backend, base, model, tokens, limit, selections, timeout):
    expected_input = sum(map(len, tokens))
    expected_output = len(tokens) * limit
    timing = BatchTiming([[] for _ in tokens])
    if backend == "workshop":
        url = base + "/api/infer"
        payload = {"prompt_token_ids": tokens, "max_new_tokens": limit,
                   "selections": selections, "ignore_eos": True}
    else:
        url = base + "/completions"
        payload = {
            "model": model, "prompt": tokens[0] if len(tokens) == 1 else tokens,
            "max_tokens": limit, "temperature": 0.0, "ignore_eos": True,
            "stream": True, "stream_options": {"include_usage": True},
        }

    started = perf_counter()
    with post(url, payload, timeout) as response:
        if backend == "workshop":
            for line in response:
                message = json.loads(line)
                if message["type"] == "error":
                    raise RuntimeError(message["message"])
                if message["type"] == "output":
                    add_chunk(timing, message.get("index", 0), message["text"], started)
                if message["type"] == "request_done":
                    timing.finished_ms[message["index"]] = (perf_counter() - started) * 1000
                if message["type"] == "done":
                    timing.elapsed_ms = (perf_counter() - started) * 1000
                    metrics = message["metrics"]
                    ensure_counts(expected_input, metrics["input_tokens"], "input tokens")
                    ensure_counts(expected_output, metrics["output_tokens"], "output tokens")
                    timing.counts = tuple(item["output_tokens"] for item in message["requests"])
                    if timing.counts != (limit,) * len(tokens):
                        raise RuntimeError(f"LLM Inference Workshop did not return {limit} tokens for every prompt")
                    # The server releases its inference lock before closing the response.
                    response.read()
                    return timing
            raise RuntimeError("LLM Inference Workshop stream closed without a result")

        usage = None
        finished = {}
        for event in iter_sse(response):
            if "error" in event:
                raise RuntimeError(str(event["error"]))
            if event.get("usage") is not None:
                usage = event["usage"]
            for choice in event.get("choices", ()):
                index = choice["index"]
                add_chunk(timing, index, choice.get("text"), started)
                if choice.get("finish_reason"):
                    finished[index] = choice["finish_reason"]
                    timing.finished_ms[index] = (perf_counter() - started) * 1000
        timing.elapsed_ms = (perf_counter() - started) * 1000

    if usage is not None:
        ensure_counts(expected_input, usage.get("prompt_tokens"), "input tokens")
        ensure_counts(expected_output, usage.get("completion_tokens"), "output tokens")
    if finished != {index: "length" for index in range(len(tokens))}:
        raise RuntimeError(f"expected every prompt to reach its fixed token limit, got {finished}")
    timing.counts = (limit,) * len(tokens)
    return timing


def selected_cases(engine, variants):
    defaults = {name: getattr(engine, name) for name in CHOICES if name not in QUANTIZATION}
    defaults.update({name: getattr(engine.compression, name) or "none" for name in QUANTIZATION})
    cases = {"LLM Inference Workshop/selected": defaults}
    for variant in variants:
        label, sep, options = variant.partition(":")
        name = f"LLM Inference Workshop/{label.strip()}"
        if not (sep and label.strip() and options) or name in cases:
            raise ValueError("--selection requires a unique NAME:field=value[,field=value]")
        settings = dict(defaults)
        seen = set()
        for option in options.split(","):
            key, sep, value = map(str.strip, option.partition("="))
            if not sep or key in seen or value not in CHOICES.get(key, ()):
                raise ValueError(f"invalid or repeated LLM Inference Workshop selection: {option}")
            seen.add(key)
            settings[key] = value
        cases[name] = settings
    return cases


def readiness(backend, base, engine, served_model, timeout):
    metadata = get_json(base + ("/api/config" if backend == "workshop" else "/models"), timeout)
    if backend == "workshop":
        if metadata["model"] != engine.model_id:
            raise ValueError(f"LLM Inference Workshop serves {metadata['model']}, expected {engine.model_id}")
        if not metadata.get("accepts_token_ids"):
            raise ValueError("restart LLM Inference Workshop with benchmark token-ID support")
        limits = metadata.get("engine_limits", {})
        actual = {key: getattr(engine, key) for key in ENGINE_LIMITS}
        if any(limits.get(key) != value for key, value in actual.items()):
            raise ValueError("LLM Inference Workshop scheduler/cache limits differ. Start the server with the same XML config.")
        return metadata
    if served_model not in {row["id"] for row in metadata["data"]}:
        raise ValueError(f"{backend} does not serve {served_model}. Check its model ID or --served-model.")
    return metadata


def stop_process(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=8)


def matched_capacity(engine):
    context, slots = engine.max_sequence_tokens, engine.max_batch_size
    if not context or context % NANO_PAGE_TOKENS:
        raise ValueError("--match-capacity needs max_sequence_tokens as a multiple of 256")
    kv_tokens = context * slots
    if engine.max_cache_pages * engine.page_size != kv_tokens:
        raise ValueError("--match-capacity needs max_cache_pages × page_size equal to context × batch slots")
    if not context <= engine.prefill_chunk_size <= engine.max_step_tokens:
        raise ValueError("--match-capacity needs prefill_chunk_size to cover a full context")
    if (
        engine.attention != "flash-graph" or engine.kv_cache != "contiguous"
        or engine.parallelism != "single-gpu" or engine.prefix != "none"
        or engine.compression.weight_quantization or engine.compression.kv_cache_quantization
    ):
        raise ValueError("--match-capacity requires the single-GPU flash-graph configuration with uncompressed KV")
    return {"context_tokens": context, "batch_slots": slots, "kv_tokens": kv_tokens,
            "max_step_tokens": engine.max_step_tokens, "prefill_chunk_size": engine.prefill_chunk_size}


def capacity_arguments(backend, capacity):
    context = capacity["context_tokens"]
    slots = str(capacity["batch_slots"])
    tokens = capacity["kv_tokens"]
    step = str(capacity["max_step_tokens"])
    if backend == "vllm":
        # vLLM V1 removes one sentinel block from the usable pool.
        return ["--max-model-len", str(context), "--max-num-seqs", slots,
                "--max-num-batched-tokens", step, "--block-size", str(VLLM_PAGE_TOKENS),
                "--num-gpu-blocks-override", str(tokens // VLLM_PAGE_TOKENS + 1),
                "--no-enable-prefix-caching", "--dtype", "bfloat16"]
    if backend == "sglang":
        # SGLang 0.5.5 reserves two positions before clamping generated length.
        return ["--context-length", str(context + 2), "--max-running-requests", slots,
                "--max-total-tokens", str(tokens), "--max-prefill-tokens", step,
                "--chunked-prefill-size", str(capacity["prefill_chunk_size"]),
                "--cuda-graph-max-bs", slots, "--disable-radix-cache", "--dtype", "bfloat16"]
    if backend == "nano-vllm":
        return ["--max-model-len", str(context), "--max-num-seqs", slots,
                "--max-num-batched-tokens", step, "--kv-cache-tokens", str(tokens), "--greedy"]
    return []


def verify_capacity(backend, base, capacity, metadata, log):
    if backend == "nano-vllm":
        observed = {key: metadata.get(key) for key in ("kv_tokens", "context_tokens", "batch_slots")}
    elif backend == "sglang":
        info = get_json(base.removesuffix("/v1") + "/get_server_info", 10)
        observed = {"kv_tokens": info["max_total_num_tokens"],
                    "context_tokens": info["context_length"] - 2, "batch_slots": info["max_running_requests"]}
    elif backend == "vllm":
        startup = os.pread(log.fileno(), os.fstat(log.fileno()).st_size, 0).decode(errors="replace")
        hits = re.findall(r"GPU KV cache size: ([\d,]+) tokens", startup)
        observed = {"kv_tokens": int(hits[-1].replace(",", "")) - VLLM_PAGE_TOKENS if hits else None}
    else:
        return
    if any(value != capacity[key] for key, value in observed.items()):
        raise RuntimeError(f"{backend} reported unexpected matched-capacity limits: {observed}")
    print(f"  Verified {backend} KV capacity: {observed['kv_tokens']} usable token slots", file=sys.stderr,
          flush=True)


@contextmanager
def launch(backend, args, engine, capacity):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    if backend == "workshop":
        command = [sys.executable, "-m", "llm_inference_workshop.web", "--config", str(args.config)]
        if getattr(args, "device", None):
            command.extend(["--device", args.device])
    elif backend == "vllm":
        command = [args.vllm_python or sys.executable, "-m", "vllm.entrypoints.openai.api_server",
                   "--model", engine.model_id, "--host", "127.0.0.1"]
    elif backend == "sglang":
        command = [args.sglang_python or sys.executable, "-m", "sglang.launch_server",
                   "--model-path", engine.model_id, "--host", "127.0.0.1"]
    else:
        command = [args.nano_python or sys.executable, "-m", "llm_inference_workshop.nano_server",
                   "--model", engine.model_id]
    if backend != "workshop" and args.served_model:
        command.extend(["--served-model-name", args.served_model])
    if capacity:
        command.extend(capacity_arguments(backend, capacity))
    command.extend(["--port", str(port)])
    env = dict(os.environ, VLLM_USE_V1="1") if capacity and backend == "vllm" else None
    with TemporaryFile() as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env,
        )
        try:
            base = api_root(backend, f"http://127.0.0.1:{port}")
            started = monotonic()
            print(f"Starting {backend}…", file=sys.stderr, flush=True)
            last_error = None
            while process.poll() is None and monotonic() - started < args.startup_timeout:
                try:
                    metadata = readiness(backend, base, engine, args.served_model or engine.model_id, 2)
                except OSError as error:
                    last_error = error
                    sleep(0.5)
                else:
                    break
            else:
                log.seek(max(0, os.fstat(log.fileno()).st_size - 4500))
                raise RuntimeError(f"server did not start ({last_error or process.poll()})\n"
                                   + log.read().decode(errors="replace"))
            if capacity:
                verify_capacity(backend, base, capacity, metadata, log)
            yield base
        finally:
            stop_process(process)


def distribution(values):
    return {
        "samples": len(values),
        "mean": mean(values) if values else None,
        "stddev": pstdev(values) if values else None,
        "min": min(values, default=None),
        "max": max(values, default=None),
        **{f"p{cutoff}": percentile(values, cutoff / 100) for cutoff in (50, 90, 95, 99)},
    }


@contextmanager
def sample_gpu(device, result):
    if device is None:
        yield
        return
    with TemporaryFile() as log:
        try:
            process = subprocess.Popen([
                "nvidia-smi", "--id=" + device,
                "--query-gpu=memory.used,utilization.gpu,power.draw",
                "--format=csv,noheader,nounits", "--loop-ms=100",
            ], stdout=log, stderr=subprocess.STDOUT)
        except OSError as error:
            result["gpu_error"] = str(error)
            yield
            return
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            log.seek(0)
            rows = []
            for line in log.read().decode(errors="replace").splitlines():
                fields = [field.strip() for field in line.split(",")]
                if len(fields) == 3:
                    rows.append([float(field) if field.replace(".", "", 1).isdigit() else None
                                 for field in fields])
            if not rows:
                result["gpu_error"] = "nvidia-smi returned no samples. Check the device index or UUID."
            else:
                memory, utilization, power = ([value for value in column if value is not None]
                                              for column in zip(*rows))
                result["gpu"] = {
                    "device": device, "samples": len(rows), "interval_ms": 100,
                    "peak_memory_mib": max(memory, default=None),
                    "mean_memory_mib": mean(memory) if memory else None,
                    "mean_utilization_pct": mean(utilization) if utilization else None,
                    "mean_power_w": mean(power) if power else None,
                }


def summarize(samples, input_tokens, targets):
    ttft, ttst, tpot, gaps, end_to_end, request_end, last_text, per_user = ([] for _ in range(8))
    output_tokens = valid = 0
    for sample in samples:
        end_to_end.append(sample.elapsed_ms)
        for index, (arrivals, count) in enumerate(zip(sample.chunks, sample.counts)):
            first = arrivals[0] if arrivals else None
            per_output = (arrivals[-1] - first) / (count - 1) if len(arrivals) > 1 and count > 1 else None
            finish = sample.finished_ms.get(index)
            if first is not None:
                ttft.append(first)
                last_text.append(arrivals[-1])
            if len(arrivals) > 1:
                ttst.append(arrivals[1])
            if per_output is not None:
                tpot.append(per_output)
            if finish:
                request_end.append(finish)
                per_user.append(count * 1000 / finish)
            gaps.extend(later - earlier for earlier, later in zip(arrivals, arrivals[1:]))
            values = {"ttft_ms": first, "tpot_ms": 0 if count == 1 else per_output, "latency_ms": finish}
            if targets and all(values[key] is not None and values[key] <= limit for key, limit in targets.items()):
                valid += 1
            output_tokens += count

    duration = sum(end_to_end) / 1000
    requests = sum(len(sample.counts) for sample in samples)
    total_input_tokens = input_tokens * len(samples)
    return {
        "requests": requests, "batches": len(samples), "input_tokens": total_input_tokens,
        "output_tokens": output_tokens, "duration_s": duration,
        "request_throughput": requests / duration, "output_throughput": output_tokens / duration,
        "input_throughput": total_input_tokens / duration,
        "total_throughput": (total_input_tokens + output_tokens) / duration,
        "per_request_output_throughput": distribution(per_user),
        "goodput": valid / duration if targets else None,
        "slo_attainment_pct": valid * 100 / requests if targets else None,
        "latency": {
            name: distribution(values) for name, values in (
                ("ttft", ttft), ("ttst", ttst), ("tpot", tpot), ("chunk_gap", gaps),
                ("last_text", last_text), ("request_e2e", request_end), ("e2e", end_to_end),
            )
        },
    }


def format_number(value):
    return "—" if value is None else f"{value:.2f}"


def print_results(results, detailed):
    print(f"{'Backend / selection':<30} {'TTFT P50':>10} {'TTFT P99':>10} {'TPOT P50':>10} "
          f"{'TPOT P99':>10} {'E2E P99':>10} {'Output tok/s':>13} {'Req/s':>8}")
    for name, result in results.items():
        latency = result["latency"]
        cells = [latency[metric][cutoff] for metric, cutoff in (
            ("ttft", "p50"), ("ttft", "p99"), ("tpot", "p50"), ("tpot", "p99"), ("e2e", "p99"),
        )]
        cols = " ".join(f"{format_number(value):>10}" for value in cells)
        print(f"{name:<30} {cols} {result['output_throughput']:>13.2f} {result['request_throughput']:>8.2f}")
        if detailed:
            print(f"  {result['requests']} completed requests, {result['input_tokens']} input tokens, "
                  f"{result['output_tokens']} output tokens")
            for metric, row in latency.items():
                stats = "  ".join(f"{key.upper()}: {format_number(row[key])}"
                                  for key in ("mean", "stddev", "min", "p50", "p90", "p95", "p99", "max"))
                print(f"  {metric:<12} {stats} ms (n={row['samples']})")
            print(f"  Input / total throughput: {result['input_throughput']:.2f} / "
                  f"{result['total_throughput']:.2f} tok/s")
            per_user = result["per_request_output_throughput"]["p50"]
            print(f"  Per-request output throughput P50: {format_number(per_user)} tok/s")
        if "gpu" in result:
            gpu = result["gpu"]
            print(f"  GPU memory peak / mean: {format_number(gpu['peak_memory_mib'])} / "
                  f"{format_number(gpu['mean_memory_mib'])} MiB   "
                  f"GPU utilization mean: {format_number(gpu['mean_utilization_pct'])}%   "
                  f"Power mean: {format_number(gpu['mean_power_w'])} W (n={gpu['samples']})")
        if "gpu_error" in result:
            print(f"  GPU metrics: {result['gpu_error']}")
        if result["goodput"] is not None:
            print(f"  SLO goodput: {result['goodput']:.2f} req/s ({result['slo_attainment_pct']:.1f}% met SLO)")


def compare_serving(args, request):
    from .utils.tokenizer import load_tokenizer

    engine = request.engine
    served_model = args.served_model or engine.model_id
    tokenizer = load_tokenizer(engine.model_id)
    tokens = [tokenizer.encode(prompt, add_special_tokens=False) for prompt in [args.prompt, *args.extra_prompt]]
    if any(not row for row in tokens):
        raise ValueError("a benchmark prompt produced no input tokens")
    limit = args.output_tokens or request.max_new_tokens
    capacity = matched_capacity(engine) if args.match_capacity else None
    if capacity:
        from .models.checkpoint import resolve_checkpoint
        from .models.config import ModelConfig

        checkpoint = ModelConfig.from_directory(resolve_checkpoint(engine.model_id))
        if checkpoint.torch_dtype != "bfloat16":
            raise ValueError("--match-capacity requires a BF16 checkpoint")
        if len(tokens) > capacity["batch_slots"] or max(map(len, tokens)) + limit > capacity["context_tokens"]:
            raise ValueError("benchmark workload exceeds the matched batch or context limit")
        if "nano-vllm" in args.backends and max(map(len, tokens)) > NANO_PAGE_TOKENS:
            raise ValueError("use prompts of at most 256 tokens to avoid Nano-vLLM native prefix reuse")
    input_tokens = sum(map(len, tokens))
    cases = selected_cases(engine, args.selection)
    if capacity:
        fixed_fields = {"attention", "kv_cache", "prefix", "parallelism", *QUANTIZATION}
        defaults = cases["LLM Inference Workshop/selected"]
        for name, selection in cases.items():
            if any(selection[field] != defaults[field] for field in fixed_fields):
                raise ValueError(f"{name} changes an engine setting required for matched capacity")
    targets = {key: value for key, value in (
        ("ttft_ms", args.slo_ttft_ms), ("tpot_ms", args.slo_tpot_ms), ("latency_ms", args.slo_latency_ms),
    ) if value is not None}
    print(f"{engine.model_id} | {list(map(len, tokens))} input tokens | {limit} fixed output tokens/prompt "
          f"| {args.warmup} warmup + {args.runs} timed batches | client latency in ms", flush=True)
    if capacity:
        print(f"Matched BF16 capacity: {capacity['context_tokens']} tokens/request, "
              f"{capacity['batch_slots']} batch slots, {capacity['kv_tokens']} usable KV token slots", flush=True)
    results, failures = {}, {}
    for backend in args.backends:
        url = getattr(args, f"{backend.replace('-', '_')}_url")
        scope = launch(backend, args, engine, capacity) if args.launch_defaults else nullcontext(api_root(backend, url))
        try:
            with scope as base:
                metadata = readiness(backend, base, engine, served_model, args.timeout)
                if backend == "workshop" and (
                    len(tokens) > metadata["max_prompts"]
                    or max(map(len, tokens)) > metadata["max_prompt_tokens"]
                    or limit > metadata["max_new_tokens"]
                ):
                    raise ValueError("benchmark exceeds the LLM Inference Workshop server's prompt or token limits")
                for name, selected in (cases if backend == "workshop" else {backend: None}).items():
                    try:
                        for _ in range(args.warmup):
                            sample_batch(backend, base, served_model, tokens, limit, selected, args.timeout)
                        telemetry = {}
                        with sample_gpu(args.gpu_metrics_device, telemetry):
                            samples = [
                                sample_batch(backend, base, served_model, tokens, limit, selected, args.timeout)
                                for _ in range(args.runs)
                            ]
                        results[name] = {**summarize(samples, input_tokens, targets), **telemetry}
                        if selected is not None:
                            results[name]["selections"] = selected
                    except (OSError, RuntimeError, ValueError, KeyError) as error:
                        failures[name] = str(error)
        except (OSError, RuntimeError, ValueError, KeyError) as error:
            failures[backend] = str(error)

    if results:
        print_results(results, args.detailed)
        if args.runs < 100:
            print("Small sample: interpret batch P99 as exploratory.")
    if args.json_out:
        args.json_out.write_text(json.dumps({
            "model": engine.model_id, "input_lengths": list(map(len, tokens)),
            "output_limit": limit, "warmup": args.warmup, "runs": args.runs,
            "capacity": capacity, "slo_ms": targets, "results": results, "failures": failures,
        }, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise RuntimeError("\n".join(f"{name}: {message}" for name, message in failures.items()))
