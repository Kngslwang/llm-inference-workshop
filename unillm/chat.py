"""Preview the input and model selection for a future chat request."""

import argparse

from .config import EngineConfig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt", help="User message to preview")
    args = parser.parse_args()

    config = EngineConfig()
    print(f"Chat preview for {config.model_id} on {config.device}")
    print(f"User message: {args.prompt}")
    print("Token generation is not implemented.")


if __name__ == "__main__":
    main()
