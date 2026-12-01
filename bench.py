"""Preview a benchmark workload for the baseline engine configuration."""

import argparse

from unillm import EngineConfig


def positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=positive_int, default=1)
    parser.add_argument("--input-tokens", type=positive_int, default=128)
    parser.add_argument("--output-tokens", type=positive_int, default=32)
    args = parser.parse_args()

    config = EngineConfig()
    print(f"Benchmark preview for {config.model_id} on {config.device}")
    print(f"Batch size: {args.batch_size}")
    print(f"Tokens per request: {args.input_tokens} input, {args.output_tokens} output")
    print("Timing and throughput measurement are not implemented.")


if __name__ == "__main__":
    main()
