"""Command-line interface for LLM Inference Workshop request batches."""

import argparse
from dataclasses import dataclass, replace
import json
from pathlib import Path
from xml.etree import ElementTree

from .config import ENGINE_CHOICES, EngineConfig, LAYER_CHOICES
from .engine.attention import AttentionBackend, QKVProjection
from .engine.compression import CompressionConfig
from .engine.decoding import DecodingStrategy, GraphScope
from .engine.kv_cache import KVCacheAllocation
from .engine.parallelism import ParallelismStrategy
from .engine.prefix import PrefixStrategy
from .engine.scheduler import SchedulerStrategy


ENGINE_ENUMS = {
    "scheduler": SchedulerStrategy,
    "kv_cache": KVCacheAllocation,
    "prefix": PrefixStrategy,
    "attention": AttentionBackend,
    "decoding": DecodingStrategy,
    "graph_scope": GraphScope,
    "parallelism": ParallelismStrategy,
}
ENGINE_LIMITS = {
    "max_batch_size", "max_step_tokens", "prefill_chunk_size",
    "page_size", "max_cache_pages", "prefix_cache_entries", "max_sequence_tokens",
    "speculative_tokens", "ngram_size", "tree_width",
    "prefill_sink_tokens", "prefill_window_tokens", "fastv_layer",
}
ENGINE_FLOATS = {"prefill_keep_ratio"}
COMPRESSION_FIELDS = {"weight_quantization", "kv_cache_quantization", "prefill_compression"}


@dataclass(frozen=True)
class GenerationRequest:
    engine: EngineConfig
    max_new_tokens: int


def read_config(path: Path) -> GenerationRequest:
    root = ElementTree.parse(path).getroot()
    if root.tag != "llm-inference-workshop" or root.attrib or (root.text or "").strip():
        raise ValueError("expected a <llm-inference-workshop> root with settings as child elements")

    fields = {"model_id", "draft_model_id", "device", "max_new_tokens", *LAYER_CHOICES,
              *ENGINE_ENUMS, *ENGINE_LIMITS, *ENGINE_FLOATS, *COMPRESSION_FIELDS}
    settings = {}
    for child in root:
        if child.tag not in fields:
            raise ValueError(f"unknown setting: {child.tag}")
        if child.tag in settings:
            raise ValueError(f"duplicate setting: {child.tag}")
        value = (child.text or "").strip()
        if child.attrib or len(child) or not value or (child.tail or "").strip():
            raise ValueError(f"<{child.tag}> must contain a single non-empty value")
        settings[child.tag] = value

    try:
        max_new_tokens = int(settings.pop("max_new_tokens", "64"))
    except ValueError:
        raise ValueError("max_new_tokens must be a positive integer") from None
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be a positive integer")
    if "qkv_projection" in settings:
        value = settings["qkv_projection"]
        if value in LAYER_CHOICES["qkv_projection"]:
            settings["qkv_projection"] = QKVProjection(value)
    for name, enum in ENGINE_ENUMS.items():
        if name in settings:
            try:
                settings[name] = enum(settings[name])
            except ValueError:
                raise ValueError(f"{name} must be one of: {', '.join(item.value for item in enum)}") from None
    for name in ENGINE_LIMITS & settings.keys():
        try:
            settings[name] = int(settings[name])
        except ValueError:
            raise ValueError(f"{name} must be an integer") from None
    for name in ENGINE_FLOATS & settings.keys():
        try:
            settings[name] = float(settings[name])
        except ValueError:
            raise ValueError(f"{name} must be a number") from None
    compression = {}
    for name in COMPRESSION_FIELDS & settings.keys():
        value = settings.pop(name)
        allowed = ENGINE_CHOICES[name]
        if value not in allowed:
            raise ValueError(f"{name} must be one of: {', '.join(allowed)}")
        compression[name] = value if value != "none" else None
    settings["compression"] = CompressionConfig(**compression)
    return GenerationRequest(EngineConfig(**settings), max_new_tokens)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="llm-inference-workshop", description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to an XML config")
    parser.add_argument("--prompt", required=True, action="append", help="Text to complete; repeat to batch")
    parser.add_argument("--device", help="Override the XML inference device")
    parser.add_argument("--out", default="-", help="Output file, or '-' or empty for stdout")
    parser.add_argument("--rope", choices=LAYER_CHOICES["rope"], help="Override the XML RoPE implementation")
    parser.add_argument("--graph-scope", choices=ENGINE_CHOICES["graph_scope"], help="Override the XML CUDA graph scope")
    parser.add_argument("--decoding", choices=ENGINE_CHOICES["decoding"], help="Override the XML decoding strategy")
    parser.add_argument("--draft-model", help="Override the draft model or Medusa/EAGLE head checkpoint")
    parser.add_argument("--speculative-tokens", type=int, help="Override speculative draft token horizon")
    parser.add_argument(
        "--prefill-compression",
        choices=ENGINE_CHOICES["prefill_compression"],
        help="Override the XML prefill KV/token compression strategy",
    )
    parser.add_argument("--prefill-sink-tokens", type=int, help="Initial attention sink tokens to preserve")
    parser.add_argument("--prefill-window-tokens", type=int, help="Recent local window tokens to preserve")
    parser.add_argument("--prefill-keep-ratio", type=float, help="Target keep ratio in (0, 1] for SnapKV/FastV")
    parser.add_argument("--fastv-layer", type=int, help="1-based layer depth after which FastV prunes tokens")
    args = parser.parse_args(argv)

    if any(not prompt.strip() for prompt in args.prompt):
        parser.error("each --prompt must contain text")
    try:
        request = read_config(args.config)
        compression = request.engine.compression
        if args.prefill_compression is not None:
            compression = replace(
                compression,
                prefill_compression=(None if args.prefill_compression == "none" else args.prefill_compression),
            )
        engine = replace(
            request.engine,
            device=args.device or request.engine.device,
            rope=args.rope or request.engine.rope,
            graph_scope=args.graph_scope or request.engine.graph_scope,
            decoding=DecodingStrategy(args.decoding) if args.decoding else request.engine.decoding,
            draft_model_id=args.draft_model or request.engine.draft_model_id,
            speculative_tokens=(
                args.speculative_tokens if args.speculative_tokens is not None else request.engine.speculative_tokens
            ),
            compression=compression,
            prefill_sink_tokens=(
                args.prefill_sink_tokens
                if args.prefill_sink_tokens is not None
                else request.engine.prefill_sink_tokens
            ),
            prefill_window_tokens=(
                args.prefill_window_tokens
                if args.prefill_window_tokens is not None
                else request.engine.prefill_window_tokens
            ),
            prefill_keep_ratio=(
                args.prefill_keep_ratio
                if args.prefill_keep_ratio is not None
                else request.engine.prefill_keep_ratio
            ),
            fastv_layer=(args.fastv_layer if args.fastv_layer is not None else request.engine.fastv_layer),
        )
    except (OSError, ElementTree.ParseError, ValueError) as error:
        parser.error(f"{args.config}: {error}")

    try:
        from .engine.parallelism.runtime import inference_device, is_primary
        from .engine.runner import InferenceEngine
    except ImportError as error:
        parser.exit(
            1, f"llm-inference-workshop: install inference dependencies with pip install '.[inference]' ({error})\n"
        )

    try:
        with inference_device(engine.device) as device:
            with InferenceEngine.from_pretrained(engine, device=device) as runner:
                outputs = runner.generate(args.prompt, request.max_new_tokens)
            output = outputs[0] if len(outputs) == 1 else json.dumps(outputs, ensure_ascii=False)
            if is_primary():
                if args.out in ("", "-"):
                    print(output)
                else:
                    Path(args.out).write_text(output, encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"llm-inference-workshop: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
