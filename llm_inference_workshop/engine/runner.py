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
from .compression import PrefillCompressionStrategy
from .compression.kv import QuantizedKVCache
from .compression.prefill import PrefillCompressionContext, SinkWindowCompressor
from .decoding import DecodingStrategy
from .decoding.cuda_graph import GraphDecoder, load_flash_kv
from .decoding.greedy import load_model, preferred_torch_dtype, resolve_target_device, validate_token_budget
from .decoding.speculative import (
    DraftModelProposer,
    EagleHeadAdapter,
    MedusaHeadAdapter,
    NgramProposer,
    TreeDraftProposer,
    verify_linear,
    verify_tree,
)
from .mlx_backend import validate_mlx_options
from .kv_cache import KVCacheAllocation
from .kv_cache.contiguous import ContiguousKVCache
from .kv_cache.paged import PagePool, PagedKVCache
from .parallelism import ParallelismStrategy
from .parallelism.context import ContextKVCache, context_attention
from .prefix import PrefixStrategy
from .prefix.reuse import HashPrefixCache, NoPrefixCache, RadixPrefixCache
from .scheduler.batching import BatchScheduler
from ..config import CompressionConfig
from ..models._decoder import _logical_seq_length
from ..models.checkpoint import resolve_checkpoint
from ..models.config import ModelConfig
from ..models.registry import get_model_spec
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
    draft_tokens: int = 0
    accepted_tokens: int = 0
    decode_steps: int = 0
    last_hidden: Optional[torch.Tensor] = None
    prefill_kv_retained_ratio: Optional[float] = None
    prefill_obs_queries: Optional[dict[int, torch.Tensor]] = field(default=None, repr=False)
    _spec_history: Optional[list] = field(default=None, repr=False)


class _RaggedSpecCacheAdapter:
    """Adapt per-layer ragged KV caches (e.g. FastV) to linear/tree speculative verifiers."""

    def __init__(self, cache):
        self._cache = cache

    def truncate(self, length: int) -> None:
        drop_count = self._cache.get_seq_length(0) - length
        if drop_count < 0:
            raise ValueError("cache length must be within the stored sequence")
        self._cache.truncate_suffix(drop_count)

    def compact_suffix(self, base_len: int, keep_offsets: list[int]) -> None:
        suffix_len = self._cache.get_seq_length(0) - base_len
        if suffix_len < 0:
            raise ValueError("base_len exceeds stored cache length")
        self._cache.compact_suffix_tail(suffix_len, keep_offsets)

    def __getattr__(self, name: str):
        return getattr(self._cache, name)


class _RaggedPagedSpecCacheAdapter(PagedKVCache):
    """PagedKVCache-typed ragged adapter so isinstance(cache, PagedKVCache) holds in paged_attention."""

    def __init__(self, cache: PagedKVCache):
        self._cache = cache

    @property
    def pool(self):
        return self._cache.pool

    @property
    def tables(self):
        return self._cache.tables

    @property
    def lengths(self):
        return self._cache.lengths

    @property
    def _evicted(self):
        return self._cache._evicted

    @property
    def _positions(self):
        return self._cache._positions

    @property
    def _dtype(self):
        return self._cache._dtype

    @_dtype.setter
    def _dtype(self, value):
        self._cache._dtype = value

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._cache.get_seq_length(layer_idx)

    def get_logical_length(self, layer_idx: int = 0) -> int:
        return self._cache.get_logical_length(layer_idx)

    def get_prefix_positions(self, layer_idx: int = 0) -> Optional[list[int]]:
        return self._cache.get_prefix_positions(layer_idx)

    def record_eviction(
        self, layer_idx: int, dropped: int, *, kept_positions: Optional[list[int]] = None,
    ) -> None:
        self._cache.record_eviction(layer_idx, dropped, kept_positions=kept_positions)

    def append(self, key, value, layer_idx):
        self._cache.append(key, value, layer_idx)

    def blocks(self, layer_idx, dtype):
        return self._cache.blocks(layer_idx, dtype)

    def update(self, key, value, layer_idx):
        return self._cache.update(key, value, layer_idx)

    def get_keys(self, layer_idx: int, *, dtype=None):
        return self._cache.get_keys(layer_idx, dtype=dtype)

    def keep_indices(self, layer_idx: int, indices) -> int:
        return self._cache.keep_indices(layer_idx, indices)

    def keep_sink_window(self, layer_idx: int, sink_tokens: int, window_tokens: int) -> int:
        return self._cache.keep_sink_window(layer_idx, sink_tokens, window_tokens)

    def truncate(self, length: int) -> None:
        drop_count = self._cache.get_seq_length(0) - length
        if drop_count < 0:
            raise ValueError("cache length must be within the stored sequence")
        self._cache.truncate_suffix(drop_count)

    def compact_suffix(self, base_len: int, keep_offsets: list[int]) -> None:
        suffix_len = self._cache.get_seq_length(0) - base_len
        if suffix_len < 0:
            raise ValueError("base_len exceeds stored cache length")
        self._cache.compact_suffix_tail(suffix_len, keep_offsets)

    def truncate_suffix(self, drop_count: int) -> None:
        self._cache.truncate_suffix(drop_count)

    def compact_suffix_tail(self, suffix_len: int, keep_offsets: list[int]) -> None:
        self._cache.compact_suffix_tail(suffix_len, keep_offsets)

    def fork(self, length: int):
        return self._cache.fork(length)

    def close(self) -> None:
        self._cache.close()

    def __getattr__(self, name: str):
        return getattr(self._cache, name)


@dataclass(frozen=True)
class GenerationEvent:
    request_id: int
    token_id: Optional[int]
    finished: bool
    reused_tokens: int
    draft_tokens: int = 0
    accepted_tokens: int = 0
    decode_steps: int = 0
    kv_retained_ratio: Optional[float] = None


class InferenceEngine:
    """Own a loaded model, request queue, and prefix cache within one trust domain."""

    def __init__(self, model, tokenizer, options, device, *, draft_model=None):
        self.model = model
        self.tokenizer = tokenizer
        self.options = options
        self.device = torch.device(device)
        self.validate(
            options,
            self.device,
            has_draft_model=draft_model is not None,
            num_hidden_layers=getattr(getattr(model, "config", None), "num_hidden_layers", None),
            model_config=getattr(model, "config", None),
        )
        if options.max_sequence_tokens is not None and options.max_sequence_tokens > model.config.max_position_embeddings:
            raise ValueError("max_sequence_tokens exceeds the checkpoint context length")
        self.decoding = DecodingStrategy(options.decoding)
        self.prefill_compression = PrefillCompressionStrategy(options.compression.prefill_compression or "none")
        if self.decoding is not DecodingStrategy.NORMAL and getattr(model.config, "model_type", "") in (
            "inkling2_loop", "inkling2_loop_text"
        ):
            raise ValueError("speculative decoding does not support Inkling-2-Loop models")
        if self.prefill_compression is not PrefillCompressionStrategy.NONE and getattr(model.config, "model_type", "") in (
            "inkling2_loop", "inkling2_loop_text"
        ):
            raise ValueError("prefill compression does not support Inkling-2-Loop models")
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
        # MPS BF16 SDPA can change an INT8 weight + INT8 KV model's
        # greedy token when the query grows from one token to a draft.
        self._sequential_verification = (
            self.decoding is not DecodingStrategy.NORMAL
            and self.device.type == "mps"
            and self.attention is sdpa_attention
            and options.compression.weight_quantization == "int8"
            and int8
            and not paged
            and self._probe_model_dtype(model, self.device) == torch.bfloat16
        )
        self.graph_decoder = None
        if options.attention == AttentionBackend.FLASH_GRAPH:
            self.graph_decoder = GraphDecoder(
                model, options.max_batch_size, self.device, context_limit=options.max_sequence_tokens,
                scope=options.graph_scope,
            )
        self.proposer = self._build_proposer(options, model, draft_model)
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
    def _probe_model_dtype(model, device: torch.device) -> torch.dtype:
        if hasattr(model, "get_input_embeddings"):
            emb = model.get_input_embeddings()
            if emb is not None:
                emb_dtype = getattr(emb, "dtype", None)
                if isinstance(emb_dtype, torch.dtype) and emb_dtype.is_floating_point:
                    return emb_dtype
                weight = getattr(emb, "weight", None)
                if isinstance(weight, torch.Tensor) and weight.is_floating_point():
                    return weight.dtype
        for param in model.parameters():
            if param.is_floating_point():
                return param.dtype
        pref = preferred_torch_dtype(device, getattr(model, "config", None))
        if isinstance(pref, torch.dtype):
            return pref
        dtype_name = getattr(getattr(model, "config", None), "torch_dtype", None)
        return {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }.get(dtype_name, torch.float32)

    def _build_proposer(self, options, model, draft_model):
        def resolve_draft_decoder():
            if draft_model is not None:
                if draft_model.config.vocab_size != model.config.vocab_size:
                    raise ValueError("draft model vocab_size must match target model")
                return draft_model
            draft_ckpt = resolve_checkpoint(options.draft_model_id)
            if (
                not options.compression.weight_quantization
                and (
                    options.draft_model_id == options.model_id
                    or draft_ckpt == resolve_checkpoint(options.model_id)
                )
            ):
                return model
            draft_cfg = ModelConfig.from_directory(draft_ckpt)
            if draft_cfg.vocab_size != model.config.vocab_size:
                raise ValueError("draft model vocab_size must match target model")
            draft_options = replace(
                options,
                model_id=options.draft_model_id,
                draft_model_id=None,
                decoding="normal",
                prefix="none",
                attention="sdpa",
                kv_cache="contiguous",
                graph_scope="decoder",
                compression=CompressionConfig(),
            )
            return load_model(draft_ckpt, draft_cfg, self.device, draft_options)

        def draft_kernel(draft):
            # Self-draft can share the target's standard math. Independent
            # decoders have a contiguous draft cache and can use SDPA.
            if draft is model and self.attention is standard_attention:
                return standard_attention
            return sdpa_attention

        target_dtype = self._probe_model_dtype(model, self.device)
        if self.decoding is DecodingStrategy.NORMAL:
            return None
        if self.decoding is DecodingStrategy.NGRAM:
            return NgramProposer(ngram_size=options.ngram_size)
        if self.decoding is DecodingStrategy.DRAFT:
            draft = resolve_draft_decoder()
            return DraftModelProposer(draft, self.device, attention_kernel=draft_kernel(draft))
        if self.decoding is DecodingStrategy.TREE_SPECULATION:
            loaded_draft = resolve_draft_decoder() if (draft_model is not None or options.draft_model_id) else None
            return TreeDraftProposer(
                tree_width=options.tree_width,
                ngram_size=options.ngram_size,
                draft_model=loaded_draft,
                device=self.device,
                attention_kernel=draft_kernel(loaded_draft),
            )
        if self.decoding is DecodingStrategy.MEDUSA:
            head_dir = resolve_checkpoint(
                options.draft_model_id, allow_patterns=["config.json", "*.safetensors", "*.index.json"]
            )
            return MedusaHeadAdapter(head_dir, model, self.device, target_dtype)
        if self.decoding is DecodingStrategy.EAGLE:
            head_dir = resolve_checkpoint(
                options.draft_model_id, allow_patterns=["config.json", "*.safetensors", "*.index.json"]
            )
            return EagleHeadAdapter(head_dir, model, self.device, target_dtype)
        raise ValueError(f"unsupported decoding strategy: {self.decoding.value}")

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
    def validate(
        cls,
        options,
        device,
        *,
        has_draft_model=False,
        num_hidden_layers: Optional[int] = None,
        model_config=None,
    ):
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
        prefill_comp = PrefillCompressionStrategy(quant.prefill_compression or "none")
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
            if model_config is not None:
                spec = get_model_spec(model_config.model_type)
                has_sliding_window = (
                    (model_config.use_sliding_window and model_config.sliding_window is not None)
                    or (model_config.model_type == "mistral" and model_config.sliding_window is not None)
                )
                if (
                    not spec.supports_flash_graph
                    or has_sliding_window
                    or model_config.attn_logit_softcapping is not None
                    or model_config.final_logit_softcapping is not None
                ):
                    raise ValueError("flash-graph requires a full-attention dense decoder checkpoint")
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
        if prefill_comp is not PrefillCompressionStrategy.NONE:
            if attention is AttentionBackend.FLASH_GRAPH:
                raise ValueError("flash-graph does not support prefill compression")
            if parallel is not ParallelismStrategy.SINGLE_GPU or world != 1 or shard:
                raise ValueError("prefill compression requires single-device unsharded layers")
            if options.prefix != PrefixStrategy.NONE:
                raise ValueError("prefill compression requires prefix=none")
            if prefill_comp is PrefillCompressionStrategy.FASTV and num_hidden_layers is not None:
                if not 1 <= options.fastv_layer < num_hidden_layers:
                    raise ValueError(
                        f"fastv_layer ({options.fastv_layer}) must be in [1, {num_hidden_layers - 1}] "
                        f"for model with {num_hidden_layers} hidden layers"
                    )
        decoding = DecodingStrategy(options.decoding)
        if decoding is DecodingStrategy.DFLASH:
            raise ValueError("decoding=dflash is not supported")
        if decoding is not DecodingStrategy.NORMAL:
            if attention is AttentionBackend.FLASH_GRAPH:
                raise ValueError("speculative decoding does not support flash-graph")
            if decoding is DecodingStrategy.TREE_SPECULATION and attention is AttentionBackend.FLASH:
                raise ValueError("tree-speculation requires standard, sdpa, or paged attention")
            if parallel is not ParallelismStrategy.SINGLE_GPU or world != 1 or shard:
                raise ValueError("speculative decoding requires single-device unsharded layers")
            if decoding in (DecodingStrategy.DRAFT, DecodingStrategy.MEDUSA, DecodingStrategy.EAGLE) and not (
                getattr(options, "draft_model_id", None) or has_draft_model
            ):
                raise ValueError(f"decoding={decoding.value} requires draft_model_id")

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
        cls.validate(
            options,
            target,
            num_hidden_layers=config.num_hidden_layers,
            model_config=config,
        )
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
        request.prefill_obs_queries = None
        if self.proposer is not None:
            self.proposer.clear_request(request_id)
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
        if self.decoding is not DecodingStrategy.NORMAL:
            return self._step_speculative(decodes, prefills)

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
                req.prefill_obs_queries = None
                req.prefill_kv_retained_ratio = self._compute_kv_retained_ratio(req.cache)
                self.prefix.remember(req.prompt, req.cache)
            stopped = not req.ignore_eos and token in self.stop_ids
            if not stopped:
                req.output.append(token)
            finished = stopped or len(req.output) == req.limit
            events.append(GenerationEvent(
                req.id, None if stopped else token, finished, req.reused,
                decode_steps=1 if consumed == 0 else 0,
                kv_retained_ratio=req.prefill_kv_retained_ratio if consumed > 0 else None,
            ))
            if finished:
                self.cancel(req.id)
        return events

    def _step_speculative(self, decodes, prefills):
        events = []
        if prefills:
            need_hidden = self.decoding in (DecodingStrategy.MEDUSA, DecodingStrategy.EAGLE)
            budget = max(len(prefills), self.options.max_step_tokens - len(decodes))
            prefill_tasks = []
            for index, req in enumerate(prefills):
                keep = len(prefills) - index - 1
                count = min(budget - keep, self.options.prefill_chunk_size, len(req.prompt) - req.prefilled)
                prefill_tasks.append((req, req.tokens[req.prefilled:req.prefilled + count], count))
                budget -= count
            out = self._forward_tasks(prefill_tasks, return_hidden_states=need_hidden)
            chosen, hidden_rows = out if need_hidden else (out, None)
            for idx, ((req, _, consumed), token) in enumerate(zip(prefill_tasks, chosen.tolist())):
                req.prefilled += consumed
                if req.prefilled < len(req.prompt):
                    continue
                req.prefill_obs_queries = None
                if hidden_rows is not None:
                    req.last_hidden = hidden_rows[idx:idx + 1]
                req.prefill_kv_retained_ratio = self._compute_kv_retained_ratio(req.cache)
                self.prefix.remember(req.prompt, req.cache)
                stopped = not req.ignore_eos and token in self.stop_ids
                if not stopped:
                    req.output.append(token)
                finished = stopped or len(req.output) == req.limit
                events.append(GenerationEvent(
                    req.id, None if stopped else token, finished, req.reused,
                    decode_steps=0, kv_retained_ratio=req.prefill_kv_retained_ratio,
                ))
                if finished:
                    self.cancel(req.id)
        for req in decodes:
            events.extend(self._speculative_decode_step(req))
        return events

    def _wrap_spec_cache(self, cache):
        if self.prefill_compression is not PrefillCompressionStrategy.FASTV:
            return cache
        if isinstance(cache, PagedKVCache):
            return _RaggedPagedSpecCacheAdapter(cache)
        return _RaggedSpecCacheAdapter(cache)

    def _speculative_decode_step(self, req):
        remaining = req.limit - len(req.output)
        if remaining <= 0:
            return []
        base_logical = _logical_seq_length(req.cache)
        max_seq = self.options.max_sequence_tokens or self.model.config.max_position_embeddings
        max_draft = min(self.options.speculative_tokens, remaining - 1, max(0, max_seq - (base_logical + 1)))
        if self.pool is not None:
            num_layers = self.model.config.num_hidden_layers
            free_slack = min(
                max(0, self.pool.capacity - self.pool.live.get(layer_idx, 0)) * self.pool.page_size
                + ((-req.cache.get_seq_length(layer_idx)) % self.pool.page_size)
                for layer_idx in range(num_layers)
            )
            max_draft = min(max_draft, max(0, free_slack - 1))
            max_tree_nodes = max(1, min(max_seq - base_logical, free_slack))
        else:
            max_tree_nodes = max(1, max_seq - base_logical)

        last_tok = req.output[-1]
        verify_cache = self._wrap_spec_cache(req.cache)
        verify_options = {
            "attention_kernel": self.attention,
            "device": self.device,
            "sequential": self._sequential_verification,
            "stop_ids": None if req.ignore_eos else self.stop_ids,
        }
        if self.decoding in (DecodingStrategy.NGRAM, DecodingStrategy.DRAFT):
            if req._spec_history is None:
                req._spec_history = [*req.prompt, *req.output]
            drafts = self.proposer.propose(req.id, req._spec_history, max_draft)
            res = verify_linear(self.model, verify_cache, last_tok, drafts, **verify_options)
        elif self.decoding is DecodingStrategy.TREE_SPECULATION:
            if req._spec_history is None:
                req._spec_history = [*req.prompt, *req.output]
            tree = self.proposer.propose_tree(
                req.id, req._spec_history, max_draft, max_nodes=min(self.proposer.max_nodes, max_tree_nodes),
            )
            res = verify_tree(self.model, verify_cache, tree, **verify_options)
        elif self.decoding is DecodingStrategy.MEDUSA:
            drafts = self.proposer.propose(req.id, req.last_hidden, max_draft)
            res = verify_linear(
                self.model, verify_cache, last_tok, drafts, return_hidden=True, **verify_options,
            )
            req.last_hidden = res.last_hidden
        elif self.decoding is DecodingStrategy.EAGLE:
            prior_hidden = req.last_hidden
            drafts = self.proposer.propose(
                req.id, last_tok, prior_hidden, base_logical, max_draft, attention_kernel=self.attention,
            )
            res = verify_linear(
                self.model, verify_cache, last_tok, drafts, return_hidden=True, **verify_options,
            )
            self.proposer.commit_steps(
                req.id, [last_tok, *res.emitted_tokens[:-1]], prior_hidden, res.hidden_sequence,
                base_logical, attention_kernel=self.attention,
            )
            req.last_hidden = res.last_hidden
        else:
            raise ValueError(f"unsupported decoding strategy: {self.decoding.value}")

        req.draft_tokens += res.draft_count
        req.accepted_tokens += res.accepted_count
        req.decode_steps += res.target_steps
        events = []
        for idx, token in enumerate(res.emitted_tokens):
            stopped = not req.ignore_eos and token in self.stop_ids
            if not stopped:
                req.output.append(token)
                if req._spec_history is not None:
                    req._spec_history.append(token)
            finished = stopped or len(req.output) == req.limit
            events.append(GenerationEvent(
                req.id, None if stopped else token, finished, req.reused,
                draft_tokens=res.draft_count if idx == 0 else 0,
                accepted_tokens=res.accepted_count if idx == 0 else 0,
                decode_steps=res.target_steps if idx == 0 else 0,
            ))
            if finished:
                self.cancel(req.id)
                break
        return events

    def _make_prefill_context(self, req, *, chunk_start: int = 0, chunk_end: Optional[int] = None):
        if self.prefill_compression is PrefillCompressionStrategy.NONE:
            return None
        if self.prefill_compression is PrefillCompressionStrategy.SNAPKV and req.prefill_obs_queries is None:
            req.prefill_obs_queries = {}
        prune_after_layer = self.options.fastv_layer - 1
        return PrefillCompressionContext(
            strategy=self.prefill_compression,
            sink_tokens=self.options.prefill_sink_tokens,
            window_tokens=self.options.prefill_window_tokens,
            keep_ratio=self.options.prefill_keep_ratio,
            prune_after_layer=prune_after_layer,
            is_first_chunk=(chunk_start == 0),
            total_prompt_tokens=len(req.prompt),
            chunk_start=chunk_start,
            chunk_end=len(req.prompt) if chunk_end is None else chunk_end,
            obs_queries=req.prefill_obs_queries,
        )

    def _compute_kv_retained_ratio(self, cache):
        if self.prefill_compression is PrefillCompressionStrategy.NONE or cache is None:
            return None
        num_layers = self.model.config.num_hidden_layers
        physical = sum(cache.get_seq_length(layer_idx) for layer_idx in range(num_layers))
        logical = sum(_logical_seq_length(cache, layer_idx) for layer_idx in range(num_layers))
        return (physical / logical) if logical > 0 else 1.0

    def _run_compressed_prefill_chunk(self, req, tokens, *, return_hidden_states=False):
        ctx = self._make_prefill_context(
            req,
            chunk_start=req.prefilled,
            chunk_end=req.prefilled + tokens.numel(),
        )
        hidden_kw = {"return_hidden_states": True} if return_hidden_states else {}
        result = self.model(
            tokens[None],
            past_key_values=req.cache,
            use_cache=True,
            logits_to_keep=1,
            attention_kernel=self.attention,
            attention_metadata=ctx,
            **hidden_kw,
        )
        if self.prefill_compression is PrefillCompressionStrategy.SINK_WINDOW:
            SinkWindowCompressor.compress_cache(
                req.cache,
                self.model.config.num_hidden_layers,
                sink_tokens=self.options.prefill_sink_tokens,
                window_tokens=self.options.prefill_window_tokens,
            )
        chosen = result.logits[:, 0].argmax(-1)
        hidden = result.last_hidden_state[:, 0:1, :] if return_hidden_states else None
        return chosen, hidden

    def _forward_tasks_batch(self, tasks, *, return_hidden_states=False):
        hidden_kw = {"return_hidden_states": True} if return_hidden_states else {}
        if len(tasks) == 1 and self.options.input_layout == "dense":
            req, tokens, _ = tasks[0]
            result = self.model(
                tokens[None], past_key_values=req.cache, use_cache=True,
                logits_to_keep=1, attention_kernel=self.attention,
                **hidden_kw,
            )
        else:
            forward_batch = (self.model.forward_packed if self.options.input_layout == "packed"
                             else self.model.forward_padded)
            result = forward_batch(
                tuple(tokens for _, tokens, _ in tasks),
                past_key_values=tuple(req.cache for req, _, _ in tasks),
                attention_kernel=self.attention,
                **hidden_kw,
            )
        chosen = result.logits[:, 0].argmax(-1)
        if return_hidden_states:
            return chosen, result.last_hidden_state[:, 0:1, :]
        return chosen

    def _forward_tasks(self, tasks, *, return_hidden_states=False):
        if self.prefill_compression is PrefillCompressionStrategy.NONE or not any(c > 0 for _, _, c in tasks):
            return self._forward_tasks_batch(tasks, return_hidden_states=return_hidden_states)

        decode_items = [(idx, task) for idx, task in enumerate(tasks) if task[2] == 0]
        prefill_items = [(idx, task) for idx, task in enumerate(tasks) if task[2] > 0]
        chosen_slots = [None] * len(tasks)
        hidden_slots = [None] * len(tasks) if return_hidden_states else None

        if decode_items:
            dec_out = self._forward_tasks_batch(
                [task for _, task in decode_items], return_hidden_states=return_hidden_states,
            )
            dec_chosen, dec_hidden = dec_out if return_hidden_states else (dec_out, None)
            for pos, (idx, _) in enumerate(decode_items):
                chosen_slots[idx] = dec_chosen[pos:pos + 1]
                if hidden_slots is not None:
                    hidden_slots[idx] = dec_hidden[pos:pos + 1]

        for idx, (req, tokens, _) in prefill_items:
            p_chosen, p_hidden = self._run_compressed_prefill_chunk(
                req, tokens, return_hidden_states=return_hidden_states,
            )
            chosen_slots[idx] = p_chosen
            if hidden_slots is not None:
                hidden_slots[idx] = p_hidden

        chosen = torch.cat(chosen_slots, dim=0)
        if return_hidden_states:
            return chosen, torch.cat(hidden_slots, dim=0)
        return chosen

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
        if self.proposer is not None:
            self.proposer.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
