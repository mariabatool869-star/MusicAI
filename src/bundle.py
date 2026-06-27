"""Load and export MusicAI model bundles for upload-based deployment."""

from __future__ import annotations

import io
import json
import pickle
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import torch

from src.model import MusicLSTM, create_network

BUNDLE_FILES = {
    "model": "best_model.pt",
    "vocabulary": "vocabulary.json",
    "sequences": "training_sequences.pkl",
}


@dataclass
class MusicAISession:
    model: MusicLSTM
    pitchnames: list[str]
    note_to_int: dict[str, int]
    n_vocab: int
    network_input: list[list[int]]
    sequence_length: int

    @property
    def summary(self) -> str:
        return (
            f"Vocabulary: {self.n_vocab} tokens | "
            f"Sequence length: {self.sequence_length} | "
            f"Seed patterns: {len(self.network_input)}"
        )


def _build_model_from_checkpoint(checkpoint: dict) -> MusicLSTM:
    model_cfg = checkpoint["model_config"]
    model = create_network(
        input_shape=(checkpoint["sequence_length"], 1),
        n_vocab=checkpoint["n_vocab"],
        lstm_units=model_cfg["lstm_units"],
        dense_units=model_cfg["dense_units"],
        dropout=model_cfg["dropout"],
        bidirectional=model_cfg.get("bidirectional", False),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def load_session_from_paths(
    model_path: Path,
    vocab_path: Path,
    sequences_path: Path,
) -> MusicAISession:
    checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
    with open(vocab_path, encoding="utf-8") as f:
        vocab = json.load(f)
    with open(sequences_path, "rb") as f:
        network_input = pickle.load(f)

    return MusicAISession(
        model=_build_model_from_checkpoint(checkpoint),
        pitchnames=vocab["pitchnames"],
        note_to_int=vocab["note_to_int"],
        n_vocab=vocab["n_vocab"],
        network_input=network_input,
        sequence_length=checkpoint["sequence_length"],
    )


def load_session_from_zip(source: bytes | BinaryIO) -> MusicAISession:
    """Load a MusicAI bundle (.zip) from bytes or a file-like object."""
    if isinstance(source, bytes):
        buffer = io.BytesIO(source)
    else:
        buffer = source

    with zipfile.ZipFile(buffer, "r") as archive:
        names = set(archive.namelist())
        required = set(BUNDLE_FILES.values())
        missing = required - names
        if missing:
            raise ValueError(
                "Invalid bundle. Missing files: "
                + ", ".join(sorted(missing))
                + ". Export a bundle with: python scripts/export_bundle.py"
            )

        checkpoint = torch.load(
            io.BytesIO(archive.read(BUNDLE_FILES["model"])),
            map_location="cpu",
            weights_only=False,
        )
        vocab = json.loads(archive.read(BUNDLE_FILES["vocabulary"]).decode("utf-8"))
        network_input = pickle.loads(archive.read(BUNDLE_FILES["sequences"]))

    return MusicAISession(
        model=_build_model_from_checkpoint(checkpoint),
        pitchnames=vocab["pitchnames"],
        note_to_int=vocab["note_to_int"],
        n_vocab=vocab["n_vocab"],
        network_input=network_input,
        sequence_length=checkpoint["sequence_length"],
    )


def export_bundle_zip(
    model_path: Path,
    vocab_path: Path,
    sequences_path: Path,
    output_path: Path,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(model_path, BUNDLE_FILES["model"])
        archive.write(vocab_path, BUNDLE_FILES["vocabulary"])
        archive.write(sequences_path, BUNDLE_FILES["sequences"])

    return output_path
