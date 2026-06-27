"""MIDI loading, note extraction, and sequence preparation."""

from __future__ import annotations

import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
from music21 import chord, converter, note

from src.utils import load_config, resolve_path, save_vocabulary


def load_midi_files(midi_folder: Path) -> list[str]:
    """Parse all MIDI files in a folder and return pitch/chord tokens."""
    notes: list[str] = []
    midi_paths = sorted(midi_folder.rglob("*.mid")) + sorted(midi_folder.rglob("*.midi"))

    if not midi_paths:
        raise FileNotFoundError(
            f"No MIDI files found in {midi_folder}. "
            "Run scripts/download_datasets.py or scripts/create_sample_midi.py first."
        )

    for file_path in midi_paths:
        try:
            parsed = converter.parse(str(file_path))
            notes_stream = parsed.flatten() if hasattr(parsed, "flatten") else parsed
            for element in notes_stream.recurse().notes:
                if isinstance(element, note.Note):
                    notes.append(str(element.pitch))
                elif isinstance(element, chord.Chord):
                    pitches = sorted(str(p) for p in element.pitches)
                    notes.append(".".join(pitches))
        except Exception as exc:
            print(f"Skipping {file_path.name}: {exc}")

    if not notes:
        raise ValueError("MIDI files parsed but no notes were extracted.")

    return notes


def filter_rare_notes(notes: list[str], min_count: int, min_vocab: int = 12) -> list[str]:
    effective_min = min_count
    counts = Counter(notes)

    while effective_min > 2:
        allowed = {token for token, count in counts.items() if count >= effective_min}
        if len(allowed) >= min_vocab:
            break
        effective_min = max(2, effective_min // 2)

    filtered = [token for token in notes if token in allowed]
    removed = len(set(notes)) - len(allowed)
    print(
        f"Filtered vocabulary (min_count={effective_min}): "
        f"kept {len(allowed)} tokens, removed {removed} rare tokens."
    )
    return filtered


def prepare_sequences(
    notes: list[str],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, int]]:
    pitchnames = sorted(set(notes))
    note_to_int = {name: idx for idx, name in enumerate(pitchnames)}
    n_vocab = len(pitchnames)

    network_input: list[list[int]] = []
    network_output: list[int] = []

    for i in range(0, len(notes) - sequence_length, 1):
        seq_in = notes[i : i + sequence_length]
        seq_out = notes[i + sequence_length]
        network_input.append([note_to_int[n] for n in seq_in])
        network_output.append(note_to_int[seq_out])

    if not network_input:
        raise ValueError(
            f"Not enough notes ({len(notes)}) for sequence length {sequence_length}. "
            "Add more MIDI files or reduce sequence_length in config.yaml."
        )

    x = np.reshape(network_input, (len(network_input), sequence_length, 1))
    x = x / float(n_vocab)

    y = np.zeros((len(network_output), n_vocab), dtype=np.float32)
    for i, token in enumerate(network_output):
        y[i, token] = 1.0

    return x, y, pitchnames, note_to_int


def run_preprocessing(config_path: Path | None = None) -> dict:
    cfg = load_config(config_path)
    data_cfg = cfg["data"]

    midi_dir = resolve_path(data_cfg["midi_dir"])
    processed_dir = resolve_path(data_cfg["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading MIDI from {midi_dir}...")
    notes = load_midi_files(midi_dir)
    print(f"Extracted {len(notes):,} note/chord events.")

    notes = filter_rare_notes(notes, data_cfg["min_note_count"])
    print(f"After filtering: {len(notes):,} events.")

    x, y, pitchnames, note_to_int = prepare_sequences(notes, data_cfg["sequence_length"])
    print(f"Created {len(x):,} training sequences. Vocabulary size: {len(pitchnames)}.")

    np.save(processed_dir / "X.npy", x)
    np.save(processed_dir / "y.npy", y)

    with open(processed_dir / "training_sequences.pkl", "wb") as f:
        pickle.dump([row.reshape(-1).tolist() for row in x * len(pitchnames)], f)

    save_vocabulary(pitchnames, note_to_int, processed_dir / "vocabulary.json")

    metadata = {
        "n_sequences": len(x),
        "n_vocab": len(pitchnames),
        "sequence_length": data_cfg["sequence_length"],
    }
    with open(processed_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Preprocessing complete.")
    return metadata


if __name__ == "__main__":
    run_preprocessing()
