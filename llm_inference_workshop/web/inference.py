"""Stream local model output and collect generation metrics."""

from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from statistics import mean
from threading import Event, Thread
from time import perf_counter
from typing import Optional

import torch
import torch.distributed as dist

from ..config import ENGINE_CHOICES, LAYER_CHOICES
from ..engine.attention import AttentionBackend, QKVProjection
from ..engine.decoding.cuda_graph import load_flash_kv
from ..engine.decoding.greedy import (
    device_name,
    load_model,
    mlx_is_available,
    mps_is_available,
    validate_token_budget,
)
from ..engine.runner import InferenceEngine, PARALLEL_LAYER_VALUES
from ..metrics import generation_metrics, percentile
from ..models import QWEN3_0_6B
from ..models.checkpoint import resolve_checkpoint
from ..models.config import ModelConfig
from ..models.registry import MODEL_REGISTRY, SUPPORTED_MODEL_TYPES
from ..utils.tokenizer import encode_chat_prompt, load_tokenizer


SELECTIONS = {**LAYER_CHOICES, **ENGINE_CHOICES}
QUANTIZATION_FIELDS = ("weight_quantization", "kv_cache_quantization", "prefill_compression")
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 256
MAX_PROMPTS = 8


@dataclass
class PromptRun:
    index: int
    input_tokens: int
    output: list = field(default_factory=list)
    times: list = field(default_factory=list)
    text: str = ""
    finished_ms: float = 0
    reused_tokens: int = 0
    prefill_done: bool = False
    draft_tokens: int = 0
    accepted_tokens: int = 0
    decode_steps: int = 0
    decode_emitted_tokens: int = 0
    kv_retained_ratio: Optional[float] = None


class GpuMemory:
    """Measure peak allocated bytes and sample mean allocated bytes over time."""

    def __init__(self, devices):
        self.devices = tuple(
            device for device in dict.fromkeys(devices)
            if getattr(device, "type", "") in ("cuda", "mps", "mlx")
        )
        self.cuda_devices = tuple(device for device in self.devices if device.type == "cuda")
        self.has_mps = any(device.type == "mps" for device in self.devices)
        self.has_mlx = any(device.type == "mlx" for device in self.devices)
        self.samples = []
        self.stop = Event()
        self.thread = None
        self.peak = None
        self.mean = None

    def _allocated_bytes(self):
        total = sum(torch.cuda.memory_allocated(device) for device in self.cuda_devices)
        if self.has_mps:
            total += torch.mps.current_allocated_memory()
        if self.has_mlx:
            import mlx.core as mx

            total += mx.get_active_memory()
        return total

    def sample(self):
        self.samples.append((perf_counter(), self._allocated_bytes()))

    def collect(self):
        while not self.stop.wait(0.02):
            self.sample()

    def __enter__(self):
        if self.devices:
            for device in self.cuda_devices:
                torch.cuda.reset_peak_memory_stats(device)
            if self.has_mlx:
                import mlx.core as mx

                if hasattr(mx, "reset_peak_memory"):
                    mx.reset_peak_memory()
            self.sample()
            self.thread = Thread(target=self.collect, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
            if self.cuda_devices:
                self.peak = sum(torch.cuda.max_memory_allocated(device) for device in self.cuda_devices)
            elif self.has_mps:
                self.peak = max((used for _, used in self.samples), default=0)
            elif self.has_mlx:
                import mlx.core as mx

                if hasattr(mx, "get_peak_memory"):
                    self.peak = mx.get_peak_memory()
                else:
                    self.peak = max((used for _, used in self.samples), default=0)
            start = self.samples[0][0]
            end = perf_counter()
            allocation_time = sum(
                used * (next_time - timestamp)
                for (timestamp, used), next_time in zip(
                    self.samples, [time for time, _ in self.samples[1:]] + [end]
                )
            )
            self.mean = allocation_time / max(end - start, 1e-9)


class InferenceService:
    def __init__(self, engine, device, *, default_max_new_tokens=64, optimized_defaults=False):
        self.device = device
        self.cuda_devices = torch.cuda.device_count() if self.device.type == "cuda" else 0
        self.mps_available = mps_is_available()
        self.mlx_available = mlx_is_available()
        self.hardware = device_name(self.device)
        self.ranks = dist.get_world_size() if dist.is_initialized() else 1
        self.flash_graph_available = False
        if self.device.type == "cuda" and self.ranks == 1:
            try:
                load_flash_kv()
            except ValueError:
                pass
            else:
                self.flash_graph_available = True
        if optimized_defaults and self.flash_graph_available:
            # Match configs/qwen3-graph-optimized.xml for launches without an XML file.
            engine = replace(
                engine,
                input_layout="packed",
                qkv_projection=QKVProjection.PACKED,
                rope="cached-fused",
                rms_norm="compiled",
                residual_norm="fused",
                mlp="packed",
                attention=AttentionBackend.FLASH_GRAPH,
            )
        self.engine = engine
        self.default_max_new_tokens = min(default_max_new_tokens, MAX_NEW_TOKENS)
        # An idle worker waits on the CPU. Use GPU collectives only for inference.
        self.command_group = dist.new_group(backend="gloo") if self.ranks > 1 else None
        self.checkpoint = None
        self.config = None
        self.tokenizer = None
        self.model = None
        self.model_key = None
        self.runner = None

    def describe(self):
        defaults = {name: getattr(self.engine, name) for name in SELECTIONS if name not in QUANTIZATION_FIELDS}
        defaults.update({name: getattr(self.engine.compression, name) or "none" for name in QUANTIZATION_FIELDS})
        spec = MODEL_REGISTRY.get(self.config.model_type) if self.config is not None else None
        return {
            "model": self.engine.model_id,
            "device": self.hardware,
            "device_type": self.device.type,
            "ranks": self.ranks,
            "cuda_devices": self.cuda_devices,
            "mps_available": self.mps_available,
            "mlx_available": self.mlx_available,
            "flash_graph_available": self.flash_graph_available,
            "qk_norm_compatible": (
                spec.supports_qk_norm if spec is not None
                else True if self.engine.model_id == QWEN3_0_6B else None
            ),
            "expert_compatible": (
                spec.supports_expert_parallel if spec is not None
                else False if self.engine.model_id == QWEN3_0_6B else None
            ),
            "model_type": spec.family if spec is not None else None,
            "draft_compatible": bool(self.engine.draft_model_id),
            "draft_model_id": self.engine.draft_model_id,
            "supported_model_types": list(SUPPORTED_MODEL_TYPES),
            "max_new_tokens": MAX_NEW_TOKENS,
            "default_max_new_tokens": self.default_max_new_tokens,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "max_prompts": MAX_PROMPTS,
            "batch_slots": self.engine.max_batch_size,
            "engine_limits": {name: getattr(self.engine, name) for name in (
                "max_batch_size", "max_step_tokens", "prefill_chunk_size",
                "page_size", "max_cache_pages", "prefix_cache_entries", "max_sequence_tokens",
                "speculative_tokens", "ngram_size", "tree_width",
                "prefill_sink_tokens", "prefill_window_tokens", "prefill_keep_ratio", "fastv_layer",
            )},
            "accepts_token_ids": True,
            "options": SELECTIONS,
            "defaults": defaults,
            "parallel_values": sorted(PARALLEL_LAYER_VALUES),
        }

    @staticmethod
    def prompts(job):
        return job.get("prompts", [job.get("prompt")])

    def validate(self, job):
        if not isinstance(job, dict):
            raise ValueError("Expected a JSON object.")
        token_ids = job.get("prompt_token_ids")
        limit = job.get("max_new_tokens")
        selections = job.get("selections")
        if token_ids is not None:
            if "prompt" in job or "prompts" in job:
                raise ValueError("Send text prompts or token IDs.")
            if not isinstance(token_ids, list) or not 1 <= len(token_ids) <= MAX_PROMPTS:
                raise ValueError(f"Send between 1 and {MAX_PROMPTS} token sequences.")
            if any(not isinstance(row, list) or not 1 <= len(row) <= MAX_PROMPT_TOKENS
                   or any(type(token) is not int or not 0 <= token < 2**31 for token in row)
                   for row in token_ids):
                raise ValueError("Each token sequence must contain valid integer input IDs.")
            if type(job.get("ignore_eos", False)) is not bool:
                raise ValueError("ignore_eos must be a boolean.")
        else:
            prompts = self.prompts(job)
            if not isinstance(prompts, list) or not 1 <= len(prompts) <= MAX_PROMPTS:
                raise ValueError(f"Send between 1 and {MAX_PROMPTS} prompts.")
            if any(not isinstance(prompt, str) or not prompt.strip() for prompt in prompts):
                raise ValueError("Each prompt must contain text.")
            if any(len(prompt) > 12000 for prompt in prompts):
                raise ValueError("Each prompt is limited to 12,000 characters.")
            if "ignore_eos" in job:
                raise ValueError("ignore_eos is available for tokenized benchmark requests.")
        if type(limit) is not int or not 1 <= limit <= MAX_NEW_TOKENS:
            raise ValueError(f"Output tokens must be between 1 and {MAX_NEW_TOKENS}.")
        if not isinstance(selections, dict) or selections.keys() - SELECTIONS.keys():
            raise ValueError("Unknown engine or layer selection.")
        settings = dict(selections)
        for name, value in settings.items():
            if not isinstance(value, str) or value not in SELECTIONS[name]:
                raise ValueError(f"{name} must be one of: {', '.join(SELECTIONS[name])}")
        quantization = {name: settings.pop(name) for name in QUANTIZATION_FIELDS if name in settings}
        compression = replace(self.engine.compression, **{
            name: None if value == "none" else value for name, value in quantization.items()
        })
        options = replace(self.engine, compression=compression, **settings)
        InferenceEngine.validate(options, self.device)
        if options.parallelism == "expert" and self.engine.model_id == QWEN3_0_6B:
            raise ValueError("Expert parallelism requires a Qwen3 MoE checkpoint.")
        return InferenceEngine.effective_options(options)

    def device_context(self):
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def prepare(self, job, options, emit, runs):
        if self.checkpoint is None:
            self.checkpoint = resolve_checkpoint(options.model_id)
        if self.config is None:
            self.config = ModelConfig.from_directory(self.checkpoint)
        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(options.model_id)
        token_ids = job.get("prompt_token_ids")
        if token_ids is None:
            token_rows = [encode_chat_prompt(self.tokenizer, prompt, self.config.model_type)
                          for prompt in self.prompts(job)]
        else:
            if any(token >= self.config.vocab_size for row in token_ids for token in row):
                raise ValueError("An input token is outside the checkpoint vocabulary.")
            token_rows = [torch.tensor([row], dtype=torch.long) for row in token_ids]
        for index, ids in enumerate(token_rows, 1):
            if ids.size(1) > MAX_PROMPT_TOKENS:
                raise ValueError(f"Prompt {index} exceeds the {MAX_PROMPT_TOKENS}-token UI limit.")
            validate_token_budget(ids, job["max_new_tokens"], self.config)

        placement = options.parallelism if options.parallelism in ("pipeline", "expert") else None
        key = (placement, options.compression.weight_quantization, *(
            getattr(options, name) for name in LAYER_CHOICES if name != "input_layout"
        ))
        reloaded = key != self.model_key
        if self.runner is not None and (reloaded or self.runner.options != options):
            self.runner.close()
            self.runner = None
        if reloaded:
            emit({"type": "status", "message": "Loading selected layers…"})
            self.model = None
            self.model_key = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            elif self.device.type == "mps":
                torch.mps.empty_cache()
            elif self.device.type == "mlx":
                import mlx.core as mx

                if hasattr(mx, "clear_cache"):
                    mx.clear_cache()
            if self.device.type == "mlx":
                from ..engine.mlx_backend import MLXInferenceEngine

                self.runner = MLXInferenceEngine.from_pretrained(
                    options, device=self.device, checkpoint=self.checkpoint,
                    config=self.config, tokenizer=self.tokenizer,
                )
                self.model = self.runner.model
            else:
                self.model = load_model(self.checkpoint, self.config, self.device, options)
            self.model_key = key
        if self.runner is None:
            if self.device.type == "mlx":
                from ..engine.mlx_backend import MLXInferenceEngine

                self.runner = MLXInferenceEngine(self.model, self.tokenizer, options, self.device)
            else:
                self.runner = InferenceEngine(self.model, self.tokenizer, options, self.device)
        for index, ids in enumerate(token_rows):
            request_id = self.runner.submit_tokens(
                ids, job["max_new_tokens"], ignore_eos=job.get("ignore_eos", False),
            )
            runs[request_id] = PromptRun(index, ids.size(1))
        return reloaded

    def run(self, job, options, emit):
        parallel = InferenceEngine.requires_distributed(options)
        runs = {}
        with self.device_context():
            try:
                failure = None
                reloaded = False
                try:
                    reloaded = self.prepare(job, options, emit, runs)
                except Exception as error:
                    failure = str(error) or type(error).__name__
                if parallel:
                    states = [None] * self.ranks
                    dist.all_gather_object(states, (failure, reloaded), group=self.command_group)
                    failure = next((error for error, _ in states if error is not None), None)
                    reloaded = any(loaded for _, loaded in states)
                if failure is not None:
                    raise RuntimeError(failure)
                self.generate(job["max_new_tokens"], tuple(runs.values()), runs, parallel, reloaded, emit)
            finally:
                for request_id in runs:
                    self.runner.cancel(request_id)

    def generate(self, limit, ordered, runs, parallel, reloaded, emit):
        emit({"type": "status", "message": "Generating…"})
        primary = not parallel or dist.get_rank() == 0
        devices = (
            (self.device,) if self.device.type == "mlx"
            else (getattr(self.model.model, "pipeline_devices", ()) or (self.device,))
        )
        with torch.inference_mode(), GpuMemory(devices) as memory:
            start = perf_counter()
            while self.runner.has_work:
                events = self.runner.step()
                arrived = (perf_counter() - start) * 1000
                for event in events:
                    run = runs[event.request_id]
                    run.reused_tokens = event.reused_tokens
                    if getattr(event, "kv_retained_ratio", None) is not None:
                        run.kv_retained_ratio = event.kv_retained_ratio
                    run.draft_tokens += getattr(event, "draft_tokens", 0)
                    run.accepted_tokens += getattr(event, "accepted_tokens", 0)
                    run.decode_steps += getattr(event, "decode_steps", 0)
                    if not run.prefill_done:
                        run.prefill_done = True
                    else:
                        run.decode_emitted_tokens += 1
                    if event.finished:
                        run.finished_ms = arrived
                    if event.token_id is not None:
                        run.times.append(arrived)
                        run.output.append(event.token_id)
                        if primary:
                            text = self.tokenizer.decode(run.output, skip_special_tokens=True).rstrip("\ufffd")
                            if text != run.text:
                                emit({"type": "output", "text": text, "index": run.index})
                                run.text = text
                    if primary and event.finished:
                        emit({"type": "request_done", "index": run.index})
            elapsed = (perf_counter() - start) * 1000

        peak = mean_memory = None
        if self.device.type in ("cuda", "mps", "mlx"):
            peak, mean_memory = memory.peak, memory.mean
        if parallel:
            values = [elapsed]
            for run in ordered:
                values.extend([run.finished_ms, *run.times, *([0] * (limit - len(run.times)))])
            times = torch.tensor(values, device=self.device, dtype=torch.float64)
            dist.reduce(times, dst=0, op=dist.ReduceOp.MAX)
            elapsed, *timings = times.tolist()
            for run in ordered:
                start = run.index * (limit + 1)
                run.finished_ms = timings[start]
                run.times = timings[start + 1:start + 1 + len(run.times)]
            if peak is not None:
                allocations = torch.tensor([peak, mean_memory], device=self.device, dtype=torch.float64)
                dist.reduce(allocations, dst=0)
                peak, mean_memory = allocations.tolist()
        if primary:
            requests = [generation_metrics(run.finished_ms, run.times, run.input_tokens) for run in ordered]
            for metrics, run in zip(requests, ordered):
                metrics["reused_tokens"] = run.reused_tokens
                metrics["draft_tokens"] = run.draft_tokens
                metrics["accepted_tokens"] = run.accepted_tokens
                metrics["decode_steps"] = run.decode_steps
                metrics["decode_emitted_tokens"] = run.decode_emitted_tokens
                metrics["acceptance_rate"] = (
                    (run.accepted_tokens / run.draft_tokens) if run.draft_tokens > 0 else None
                )
                metrics["tokens_per_step"] = (
                    (run.decode_emitted_tokens / run.decode_steps) if run.decode_steps > 0 else None
                )
                metrics["kv_retained_ratio"] = run.kv_retained_ratio
            texts = [self.tokenizer.decode(run.output, skip_special_tokens=True) for run in ordered]
            metrics = self.batch_metrics(requests, elapsed)
            emit({
                "type": "done",
                "text": texts[0],
                "texts": texts,
                "model_reloaded": reloaded,
                "requests": requests,
                "metrics": {
                    **metrics,
                    "tttf_ms": metrics["ttft_ms"],
                    "peak_memory": peak,
                    "mean_memory": mean_memory,
                },
            })

    @staticmethod
    def batch_metrics(requests, elapsed):
        metrics = {"latency_ms": elapsed}
        for key in ("ttft_ms", "ttst_ms", "tpot_ms"):
            samples = [request[key] for request in requests if request[key] is not None]
            metrics[key] = mean(samples) if samples else None
        for key in (
            "input_tokens", "output_tokens", "reused_tokens",
            "draft_tokens", "accepted_tokens", "decode_steps", "decode_emitted_tokens",
        ):
            metrics[key] = sum(request.get(key, 0) for request in requests)
        metrics["acceptance_rate"] = (
            (metrics["accepted_tokens"] / metrics["draft_tokens"]) if metrics["draft_tokens"] > 0 else None
        )
        metrics["tokens_per_step"] = (
            (metrics["decode_emitted_tokens"] / metrics["decode_steps"]) if metrics["decode_steps"] > 0 else None
        )
        kv_ratios = [request["kv_retained_ratio"] for request in requests if request.get("kv_retained_ratio") is not None]
        metrics["kv_retained_ratio"] = mean(kv_ratios) if kv_ratios else None
        gaps = [gap for request in requests for gap in request["itl_ms"]]
        metrics["itl_ms"] = gaps
        metrics["itl_p99_ms"] = percentile(gaps, 0.99)
        metrics["throughput"] = metrics["output_tokens"] * 1000 / max(elapsed, 1e-6)
        metrics["total_throughput"] = (metrics["input_tokens"] + metrics["output_tokens"]) * 1000 / max(elapsed, 1e-6)
        return metrics

    def dispatch(self, job, options, emit):
        if self.ranks > 1:
            command = job if InferenceEngine.requires_distributed(options) else "clear"
            dist.broadcast_object_list([command], src=0, group=self.command_group)
        self.run(job, options, emit)

    def work(self):
        while True:
            message = [None]
            dist.broadcast_object_list(message, src=0, group=self.command_group)
            job = message[0]
            if job is None:
                return
            if job == "clear":
                # Rank zero is switching runners. Drop stale prefix state on idle ranks too.
                if self.runner is not None:
                    self.runner.close()
                    self.runner = None
                continue
            try:
                self.run(job, self.validate(job), lambda _: None)
            except Exception as error:
                print(f"LLM Inference Workshop worker: {error}", flush=True)

    def stop_workers(self):
        if self.ranks > 1:
            dist.broadcast_object_list([None], src=0, group=self.command_group)

    def close(self):
        if self.runner is not None:
            self.runner.close()
            self.runner = None
        self.model = None
        if self.command_group is not None:
            dist.destroy_process_group(self.command_group)
            self.command_group = None
