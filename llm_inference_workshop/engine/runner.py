"""A step-driven inference engine for packed prefill and greedy decoding."""

from dataclasses import dataclass, field, replace
from itertools import count
from typing import Optional

import torch
import torch.distributed as dist

from .attention import AttentionBackend
from .attention.flash import flash_attention
from .attention.online import paged_attention
from .attention.sdpa import sdpa_attention
from .attention.standard import standard_attention
from .compression.kv import QuantizedKVCache
from .decoding.cuda_graph import GraphDecoder, load_flash_kv
from .decoding.greedy import load_model, resolve_target_device, validate_token_budget
from .mlx_backend import validate_mlx_options
from .kv_cache import KVCacheAllocation
from .kv_cache.contiguous import ContiguousKVCache
from .kv_cache.paged import PagePool, PagedKVCache
from .parallelism import ParallelismStrategy
from .parallelism.context import ContextKVCache, context_attention
from .prefix import PrefixStrategy
from .prefix.reuse import HashPrefixCache, NoPrefixCache, RadixPrefixCache
from .scheduler.batching import BatchScheduler
from ..models.checkpoint import resolve_checkpoint
from ..models.config import ModelConfig
from ..utils.tokenizer import load_tokenizer

PARALLEL_LAYER_VALUES = {"tensor_parallel", "vocab_parallel", "row_parallel"}
PARALLEL_ENGINE_VALUES = {"tensor", "context", "expert"}


@dataclass
class Request:
    id: int
    prompt: tuple
    tokens: torch.Tensor
    limit: int
    reservation: int
    ignore_eos: bool = False
    cache: object = None
    prefilled: int = 0
    reused: int = 0
    output: list = field(default_factory=list)


@dataclass(frozen=True)
class GenerationEvent:
    request_id: int
    token_id: Optional[int]
    finished: bool
    reused_tokens: int


class InferenceEngine:
    """Own a loaded model, request queue, and prefix cache within one trust domain."""

    def __init__(self, model, tokenizer, options, device):
        self.model = model
        self.tokenizer = tokenizer
        self.options = options
        self.device = torch.device(device)
        self.validate(options, self.device)
        if options.max_sequence_tokens is not None and options.max_sequence_tokens > model.config.max_position_embeddings:
            raise ValueError("max_sequence_tokens exceeds the checkpoint context length")
        self.distributed = self.requires_distributed(options)
        self.ids = count()
        paged = options.kv_cache == KVCacheAllocation.PAGED
        int8 = options.compression.kv_cache_quantization == "int8"
        self.pool = PagePool(options.page_size, options.max_cache_pages, int8=int8) if paged else None
        if options.prefix == PrefixStrategy.APC:
            self.prefix = HashPrefixCache(options.prefix_cache_entries, options.page_size)
        elif options.prefix == PrefixStrategy.RADIX:
            self.prefix = RadixPrefixCache(options.prefix_cache_entries)
        else:
            self.prefix = NoPrefixCache()
        if self.pool is not None:
            self.pool.evict = self.prefix.evict

        self.backends = {
            AttentionBackend.STANDARD: standard_attention,
            AttentionBackend.SDPA: sdpa_attention,
            AttentionBackend.FLASH: flash_attention,
            AttentionBackend.FLASH_GRAPH: flash_attention,
            AttentionBackend.PAGED: paged_attention,
        }
        if options.attention == AttentionBackend.FLASH and getattr(model.config, "model_type", "") in (
            "inkling2_loop", "inkling2_loop_text"
        ):
            raise ValueError("Inkling-2-Loop requires standard, sdpa, or paged attention")
        self.attention = self.backends[options.attention]
        self.graph_decoder = None
        if options.attention == AttentionBackend.FLASH_GRAPH:
            self.graph_decoder = GraphDecoder(
                model, options.max_batch_size, self.device, context_limit=options.max_sequence_tokens,
                scope=options.graph_scope,
            )
        if options.parallelism == ParallelismStrategy.CONTEXT:
            self.make_cache = ContextKVCache
            self.attention = context_attention
        elif paged:
            self.make_cache = lambda: PagedKVCache(self.pool)
        else:
            self.make_cache = QuantizedKVCache if int8 else ContiguousKVCache

        capacity = options.max_cache_pages * (1 if paged else options.page_size)
        self.scheduler = BatchScheduler(options.scheduler, options.max_batch_size, capacity)
        eos = model.config.eos_token_id
        self.stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        if tokenizer.eos_token_id is not None:
            self.stop_ids.add(tokenizer.eos_token_id)

    @staticmethod
    def sharded_layers(options):
        return any(value in PARALLEL_LAYER_VALUES for value in (
            options.qkv_projection, options.embedding, options.output_projection, options.mlp, options.lm_head,
        ))

    @classmethod
    def requires_distributed(cls, options):
        return options.parallelism in PARALLEL_ENGINE_VALUES or cls.sharded_layers(options)

    @staticmethod
    def effective_options(options):
        if options.parallelism == ParallelismStrategy.TENSOR:
            return replace(options, embedding="vocab_parallel", qkv_projection="tensor_parallel",
                           output_projection="row_parallel", mlp="tensor_parallel", lm_head="vocab_parallel")
        return options

    @classmethod
    def validate(cls, options, device):
        device_type = getattr(device, "type", str(device).split(":")[0])
        if device_type == "mlx":
            validate_mlx_options(options)
            return
        parallel = ParallelismStrategy(options.parallelism)
        attention = AttentionBackend(options.attention)
        KVCacheAllocation(options.kv_cache)
        quant = options.compression
        PrefixStrategy(options.prefix)
        if quant.weight_quantization not in (None, "int8", "int4", "fp8") or quant.kv_cache_quantization not in (None, "int8"):
            raise ValueError("compression supports none, int8, int4, and fp8 weights, and none or int8 KV")
        if attention in (AttentionBackend.FLASH, AttentionBackend.FLASH_GRAPH) and device_type != "cuda":
            raise ValueError("FlashAttention requires a CUDA device")
        if attention is AttentionBackend.PAGED and options.kv_cache != KVCacheAllocation.PAGED:
            raise ValueError("paged attention requires paged KV allocation")
        world = dist.get_world_size() if dist.is_initialized() else 1
        if parallel in (ParallelismStrategy.CONTEXT, ParallelismStrategy.TENSOR, ParallelismStrategy.EXPERT):
            if world < 2:
                raise ValueError(f"{parallel.value} parallelism requires at least two torchrun ranks")
        if parallel is ParallelismStrategy.PIPELINE and (
            world > 1 or device_type != "cuda" or torch.cuda.device_count() < 2
        ):
            raise ValueError("pipeline placement requires one process and at least two visible CUDA GPUs")
        shard = cls.sharded_layers(options)
        if attention is AttentionBackend.FLASH_GRAPH:
            if (
                parallel is not ParallelismStrategy.SINGLE_GPU or world != 1 or shard
                or options.kv_cache != KVCacheAllocation.CONTIGUOUS
                or options.prefix != PrefixStrategy.NONE
                or quant.weight_quantization or quant.kv_cache_quantization
            ):
                raise ValueError("flash-graph requires single-device unsharded layers, contiguous KV, "
                                 "no prefix reuse, and uncompressed weights and KV")
            load_flash_kv()
        if shard and parallel in (ParallelismStrategy.CONTEXT, ParallelismStrategy.PIPELINE, ParallelismStrategy.EXPERT):
            raise ValueError(f"{parallel.value} cannot be combined with tensor-sharded layer choices")
        if shard and world < 2:
            raise ValueError("tensor-sharded layer choices require at least two torchrun ranks")
        if parallel is ParallelismStrategy.CONTEXT and (
            attention is not AttentionBackend.STANDARD or options.kv_cache != KVCacheAllocation.CONTIGUOUS
            or quant.kv_cache_quantization
        ):
            raise ValueError("context parallelism requires standard attention and uncompressed contiguous KV")
        if quant.weight_quantization and (shard or parallel in (ParallelismStrategy.TENSOR, ParallelismStrategy.EXPERT)
                                          or options.mlp != "separate"):
            raise ValueError("quantized weights require unsharded layers and a separate gate/up MLP")
        if options.decoding != "normal":
            raise ValueError("the runner supports normal greedy decoding")

    @classmethod
    def from_pretrained(cls, options, *, device=None):
        target = resolve_target_device(options.device if device is None else device)
        if getattr(target, "type", None) == "mlx":
            cls.validate(options, target)
            from .mlx_backend import MLXInferenceEngine

            return MLXInferenceEngine.from_pretrained(options, device=target)
        cls.validate(options, target)
        options = cls.effective_options(options)
        checkpoint = resolve_checkpoint(options.model_id)
        config = ModelConfig.from_directory(checkpoint)
        model = load_model(checkpoint, config, target, options)
        return cls(model, load_tokenizer(options.model_id), options, target)

    def submit(self, prompt, max_new_tokens):
        tokens = self.tokenizer(prompt, return_tensors="pt").input_ids
        return self.submit_tokens(tokens, max_new_tokens)

    def submit_tokens(self, tokens, max_new_tokens, *, ignore_eos=False):
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if tokens.ndim != 2 or tokens.size(0) != 1 or tokens.dtype != torch.long:
            raise ValueError("submit_tokens expects one row of int64 token IDs")
        validate_token_budget(tokens, max_new_tokens, self.model.config)
        length = tokens.size(1) + max_new_tokens
        if self.options.max_sequence_tokens is not None and length > self.options.max_sequence_tokens:
            raise ValueError("prompt and requested completion exceed max_sequence_tokens")
        size = self.options.page_size
        capacity = (length + size - 1) // size if self.pool else length
        request = Request(next(self.ids), tuple(tokens[0].tolist()), tokens[0], max_new_tokens,
                          capacity, ignore_eos=ignore_eos)
        self.scheduler.enqueue(request)
        return request.id

    def cancel(self, request_id):
        request = self.scheduler.remove(request_id)
        if request is None:
            return False
        if request.cache is not None:
            request.cache.close()
        return True

    @property
    def has_work(self):
        return self.scheduler.has_work

    @torch.inference_mode()
    def step(self):
        """Admit waiting requests and execute one token-budgeted model step."""
        try:
            return self._step()
        except Exception:
            # A failed forward may have mutated only some layers of a request's KV.
            for request_id in tuple(self.scheduler.active):
                self.cancel(request_id)
            raise

    def _step(self):
        for request in self.scheduler.admit(self.prefix.hit_length):
            reused, cache = self.prefix.lookup(request.prompt)
            if self.graph_decoder is not None:
                request.cache = self.graph_decoder.reserve(request.reservation)
            else:
                request.cache = cache if cache is not None else self.make_cache()
            request.prefilled = request.reused = reused
            request.tokens = request.tokens.to(self.device)
        if not self.scheduler.active:
            return []
        active = list(self.scheduler.active.values())
        # Decode first, then share the remaining budget across prefill requests.
        decodes = [req for req in active if req.prefilled == len(req.prompt)]
        prefills = [req for req in active if req.prefilled < len(req.prompt)]
        budget = self.options.max_step_tokens - len(decodes)
        if self.graph_decoder is not None or not decodes:
            tasks = [(req, None, 0) for req in decodes]
        else:
            decode_tokens = torch.tensor(
                [req.output[-1] for req in decodes], dtype=torch.long, device=self.device,
            )
            tasks = [(req, decode_tokens[index:index + 1], 0) for index, req in enumerate(decodes)]
        for index, req in enumerate(prefills):
            keep = len(prefills) - index - 1
            count = min(budget - keep, self.options.prefill_chunk_size, len(req.prompt) - req.prefilled)
            tasks.append((req, req.tokens[req.prefilled:req.prefilled + count], count))
            budget -= count

        if self.graph_decoder is not None and decodes:
            chosen = self.graph_decoder.decode(decodes)
            if prefills:
                chosen = torch.cat((chosen, self._forward_tasks(tasks[len(decodes):])))
        else:
            chosen = self._forward_tasks(tasks)
        if self.distributed:
            dist.broadcast(chosen, src=0)
        events = []
        for (req, _, consumed), token in zip(tasks, chosen.tolist()):
            req.prefilled += consumed
            if req.prefilled < len(req.prompt):
                continue
            if consumed:
                self.prefix.remember(req.prompt, req.cache)
            stopped = not req.ignore_eos and token in self.stop_ids
            if not stopped:
                req.output.append(token)
            finished = stopped or len(req.output) == req.limit
            events.append(GenerationEvent(req.id, None if stopped else token, finished, req.reused))
            if finished:
                self.cancel(req.id)
        return events

    def _forward_tasks(self, tasks):
        if len(tasks) == 1 and self.options.input_layout == "dense":
            req, tokens, _ = tasks[0]
            result = self.model(tokens[None], past_key_values=req.cache, use_cache=True,
                                logits_to_keep=1, attention_kernel=self.attention)
        else:
            forward_batch = (self.model.forward_packed if self.options.input_layout == "packed"
                             else self.model.forward_padded)
            result = forward_batch(
                tuple(tokens for _, tokens, _ in tasks),
                past_key_values=tuple(req.cache for req, _, _ in tasks),
                attention_kernel=self.attention,
            )
        return result.logits[:, 0].argmax(-1)

    def generate(self, prompts, max_new_tokens):
        """Return completions in input order. Reuse this engine for prefix-cache hits."""
        if self.has_work:
            raise RuntimeError("generate requires an idle engine; use step for queued work")
        outputs = {}
        try:
            for prompt in prompts:
                outputs[self.submit(prompt, max_new_tokens)] = []
            while self.has_work:
                for event in self.step():
                    if event.token_id is not None:
                        outputs[event.request_id].append(event.token_id)
        except Exception:
            for request_id in outputs:
                self.cancel(request_id)
            raise
        return [self.tokenizer.decode(tokens, skip_special_tokens=True) for tokens in outputs.values()]

    def close(self):
        for request_id in (*self.scheduler.active, *self.scheduler.waiting):
            self.cancel(request_id)
        self.prefix.close()
        if self.pool is not None:
            self.pool.free.clear()
        if self.graph_decoder is not None:
            self.graph_decoder.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
