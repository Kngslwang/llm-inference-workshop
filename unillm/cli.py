"""Command-line interface for one prompt and one completion."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

from .config import EngineConfig, LAYER_CHOICES
from .engine.attention import QKVProjection


@dataclass(frozen=True)
class GenerationRequest:
    engine: EngineConfig
    max_new_tokens: int


def read_config(path: Path) -> GenerationRequest:
    root = ElementTree.parse(path).getroot()
    if root.tag != "uni-llm" or root.attrib or (root.text or "").strip():
        raise ValueError("expected a <uni-llm> root with settings as child elements")

    fields = {"model_id", "device", "max_new_tokens", *LAYER_CHOICES}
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
    return GenerationRequest(EngineConfig(**settings), max_new_tokens)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="uni-llm", description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Path to an XML config")
    parser.add_argument("--prompt", required=True, help="Text to complete")
    parser.add_argument("--out", default="-", help="Output file, or '-' or empty for stdout")
    args = parser.parse_args(argv)

    if not args.prompt.strip():
        parser.error("--prompt must contain text")
    try:
        request = read_config(args.config)
    except (OSError, ElementTree.ParseError, ValueError) as error:
        parser.error(f"{args.config}: {error}")

    try:
        from .engine.decoding.greedy import complete
        from .engine.parallelism.runtime import inference_device, is_primary
    except ImportError as error:
        parser.exit(
            1, f"uni-llm: install inference dependencies with pip install '.[inference]' ({error})\n"
        )

    try:
        with inference_device(request.engine.device) as device:
            output = complete(request.engine, args.prompt, request.max_new_tokens, device=device)
            if is_primary():
                if args.out in ("", "-"):
                    print(output)
                else:
                    Path(args.out).write_text(output, encoding="utf-8")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"uni-llm: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
