"""End-to-end pipeline: preprocess -> train -> generate."""

from __future__ import annotations

import argparse

from src.generate import run_generation
from src.preprocess import run_preprocessing
from src.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(description="MusicAI full pipeline")
    parser.add_argument(
        "stage",
        choices=["preprocess", "train", "generate", "all"],
        help="Pipeline stage to run",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs")
    parser.add_argument("--length", type=int, default=500, help="Notes to generate")
    parser.add_argument("--temperature", type=float, default=1.0, help="Generation temperature")
    args = parser.parse_args()

    if args.stage in ("preprocess", "all"):
        run_preprocessing()

    if args.stage in ("train", "all"):
        run_training()

    if args.stage in ("generate", "all"):
        result = run_generation(num_generate=args.length, temperature=args.temperature)
        print(f"Saved: {result['midi_path']}")


if __name__ == "__main__":
    main()
