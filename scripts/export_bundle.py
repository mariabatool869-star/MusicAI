"""Export a upload-ready MusicAI bundle (.zip) from local training output."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.bundle import export_bundle_zip
from src.utils import load_config, resolve_path


def main() -> None:
    cfg = load_config()
    model_path = resolve_path(cfg["training"]["best_model_path"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    vocab_path = processed_dir / "vocabulary.json"
    sequences_path = processed_dir / "training_sequences.pkl"
    output_path = resolve_path("models/musicai_bundle.zip")

    for path in (model_path, vocab_path, sequences_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required file: {path}")

    export_bundle_zip(model_path, vocab_path, sequences_path, output_path)
    print(f"Bundle ready for upload: {output_path}")
    print("Upload this .zip in the Streamlit app under 'Load Your Model'.")


if __name__ == "__main__":
    main()
