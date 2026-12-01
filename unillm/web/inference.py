"""Stream local model output and collect generation metrics."""

from contextlib import nullcontext
from dataclasses import replace
from threading import Event, Thread
from time import perf_counter

import torch
import torch.distributed as dist

from ..config import LAYER_CHOICES
from ..engine.decoding.greedy import greedy_tokens, load_model, validate_token_budget
from ..metrics import generation_metrics
from ..models.checkpoint import resolve_checkpoint
from ..models.config import ModelConfig
from ..utils.tokenizer import encode_chat_prompt, load_tokenizer


PARALLEL_VALUES = {"tensor_parallel", "vocab_parallel", "row_parallel"}
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 256


class GpuMemory:
    """Measure peak allocated bytes and sample mean allocated bytes over time."""

    def __init__(self, device):
        self.device = device
        self.samples = []
        self.stop = Event()
        self.thread = None

    def sample(self):
        self.samples.append((perf_counter(), torch.cuda.memory_allocated(self.device)))

    def collect(self):
        while not self.stop.wait(0.02):
            self.sample()

    def __enter__(self):
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
            self.sample()
            self.thread = Thread(target=self.collect, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *_):
        if self.thread is not None:
            self.stop.set()
            self.thread.join()
            self.peak = torch.cuda.max_memory_allocated(self.device)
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
    def __init__(self, engine, device):
        self.engine = engine
        self.device = device
        self.ranks = dist.get_world_size() if dist.is_initialized() else 1
        # An idle worker waits on the CPU. Use GPU collectives only for inference.
        self.command_group = dist.new_group(backend="gloo") if self.ranks > 1 else None
        self.checkpoint = None
        self.config = None
        self.tokenizer = None
        self.model = None
        self.model_key = None

    def describe(self):
        return {
            "model": self.engine.model_id,
            "device": (torch.cuda.get_device_name(self.device)
                       if self.device.type == "cuda" else "CPU"),
            "ranks": self.ranks,
            "max_new_tokens": MAX_NEW_TOKENS,
            "max_prompt_tokens": MAX_PROMPT_TOKENS,
            "options": LAYER_CHOICES,
            "defaults": {name: getattr(self.engine, name) for name in LAYER_CHOICES},
            "parallel_values": sorted(PARALLEL_VALUES),
        }

    def validate(self, job):
        if not isinstance(job, dict):
            raise ValueError("Expected a JSON object.")
        prompt = job.get("prompt")
        limit = job.get("max_new_tokens")
        selections = job.get("selections")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Enter a prompt to run inference.")
        if len(prompt) > 12000:
            raise ValueError("The prompt is limited to 12,000 characters.")
        if type(limit) is not int or not 1 <= limit <= MAX_NEW_TOKENS:
            raise ValueError(f"Output tokens must be between 1 and {MAX_NEW_TOKENS}.")
        if not isinstance(selections, dict) or selections.keys() - LAYER_CHOICES.keys():
            raise ValueError("Unknown layer selection.")
        options = replace(self.engine, **selections)
        if self.is_parallel(options) and self.ranks < 2:
            raise ValueError("Tensor-parallel options require a multi-GPU torchrun launch.")
        return options

    @staticmethod
    def is_parallel(options):
        return any(getattr(options, name) in PARALLEL_VALUES for name in LAYER_CHOICES)

    def device_context(self):
        return torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext()

    def prepare(self, job, options, emit):
        if self.checkpoint is None:
            self.checkpoint = resolve_checkpoint(options.model_id)
        if self.config is None:
            self.config = ModelConfig.from_directory(self.checkpoint)
        if self.tokenizer is None:
            self.tokenizer = load_tokenizer(options.model_id)
        ids = encode_chat_prompt(self.tokenizer, job["prompt"], self.config.model_type)
        if ids.size(1) > MAX_PROMPT_TOKENS:
            raise ValueError(f"The prompt exceeds the {MAX_PROMPT_TOKENS}-token UI limit.")
        validate_token_budget(ids, job["max_new_tokens"], self.config)
        key = tuple(getattr(options, name) for name in LAYER_CHOICES if name != "input_layout")
        reloaded = key != self.model_key
        if reloaded:
            emit({"type": "status", "message": "Loading selected layers…"})
            self.model = None
            self.model_key = None
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            self.model = load_model(self.checkpoint, self.config, self.device, options)
            self.model_key = key
        return ids.to(self.device), reloaded

    def run(self, job, options, emit):
        parallel = self.is_parallel(options)
        with self.device_context():
            failure = None
            try:
                ids, reloaded = self.prepare(job, options, emit)
            except Exception as error:
                failure = str(error) or type(error).__name__
            if parallel:
                failures = [None] * self.ranks
                dist.all_gather_object(failures, failure, group=self.command_group)
                failure = next((error for error in failures if error is not None), None)
            if failure is not None:
                raise RuntimeError(failure)
            self.generate(job, options, ids, parallel, reloaded, emit)

    def generate(self, job, options, ids, parallel, reloaded, emit):
        eos_ids = self.config.eos_token_id
        stop_ids = {eos_ids} if isinstance(eos_ids, int) else set(eos_ids or ())
        if self.tokenizer.eos_token_id is not None:
            stop_ids.add(self.tokenizer.eos_token_id)

        emit({"type": "status", "message": "Generating…"})
        primary = not parallel or dist.get_rank() == 0
        generated = []
        token_offsets = []
        last_text = ""
        with torch.inference_mode(), GpuMemory(self.device) as memory:
            start = perf_counter()
            for token_id in greedy_tokens(
                self.model, ids, job["max_new_tokens"], packed=options.input_layout == "packed"
            ):
                if token_id in stop_ids:
                    break
                token_offsets.append((perf_counter() - start) * 1000)
                generated.append(token_id)
                if primary:
                    text = self.tokenizer.decode(generated, skip_special_tokens=True).rstrip("\ufffd")
                    if text != last_text:
                        emit({"type": "output", "text": text})
                        last_text = text
            elapsed = (perf_counter() - start) * 1000

        peak = mean = None
        if self.device.type == "cuda":
            peak, mean = memory.peak, memory.mean
        if parallel:
            missing = job["max_new_tokens"] - len(token_offsets)
            times = torch.tensor([elapsed, *token_offsets, *([0] * missing)],
                                 device=self.device, dtype=torch.float64)
            dist.reduce(times, dst=0, op=dist.ReduceOp.MAX)
            elapsed, *token_offsets = times.tolist()[:len(generated) + 1]
            if peak is not None:
                allocations = torch.tensor([peak, mean], device=self.device, dtype=torch.float64)
                dist.reduce(allocations, dst=0)
                peak, mean = allocations.tolist()
        if primary:
            metrics = generation_metrics(elapsed, token_offsets, ids.size(1))
            emit({
                "type": "done",
                "text": self.tokenizer.decode(generated, skip_special_tokens=True),
                "model_reloaded": reloaded,
                "metrics": {
                    **metrics,
                    "tttf_ms": metrics["ttft_ms"],
                    "peak_memory": peak,
                    "mean_memory": mean,
                },
            })

    def dispatch(self, job, options, emit):
        if self.is_parallel(options):
            dist.broadcast_object_list([job], src=0, group=self.command_group)
        self.run(job, options, emit)

    def work(self):
        while True:
            message = [None]
            dist.broadcast_object_list(message, src=0, group=self.command_group)
            job = message[0]
            if job is None:
                return
            try:
                self.run(job, self.validate(job), lambda _: None)
            except Exception as error:
                print(f"UniLLM worker: {error}", flush=True)

    def stop_workers(self):
        if self.ranks > 1:
            dist.broadcast_object_list([None], src=0, group=self.command_group)
