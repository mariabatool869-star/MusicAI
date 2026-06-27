"""Generate new music sequences from a trained model."""

from __future__ import annotations

import pickle
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src.midi_utils import (
    create_midi_from_notes,
    render_audio,
    tokens_to_midi_bytes,
    tokens_to_wav_bytes,
)
from src.bundle import MusicAISession
from src.train import load_trained_model
from src.utils import load_config, load_vocabulary, resolve_path


def sample_with_temperature(logits: np.ndarray, temperature: float) -> int:
    if temperature <= 0:
        return int(np.argmax(logits))

    scaled = logits / temperature
    exp_scaled = np.exp(scaled - np.max(scaled))
    probs = exp_scaled / np.sum(exp_scaled)
    return int(np.random.choice(len(probs), p=probs))


def generate_notes(
    model,
    network_input: list[list[int]],
    pitchnames: list[str],
    n_vocab: int,
    num_generate: int = 500,
    temperature: float = 1.0,
    seed_pattern: list[int] | None = None,
) -> list[str]:
    int_to_note = {idx: name for idx, name in enumerate(pitchnames)}

    if seed_pattern is not None:
        pattern = list(seed_pattern)
    else:
        pattern = list(network_input[random.randint(0, len(network_input) - 1)])

    if len(pattern) != len(network_input[0]):
        raise ValueError("Seed pattern length must match training sequence length.")

    prediction_output: list[str] = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for _ in range(num_generate):
            prediction_input = np.reshape(pattern, (1, len(pattern), 1))
            prediction_input = prediction_input / float(n_vocab)
            tensor_input = torch.from_numpy(prediction_input.astype(np.float32)).to(device)
            logits = model(tensor_input).cpu().numpy()[0]
            index = sample_with_temperature(logits, temperature)
            result = int_to_note[index]
            prediction_output.append(result)
            pattern.append(index)
            pattern = pattern[1:]

    return prediction_output


def compose_with_session(
    session: MusicAISession,
    instrument: str = "Acoustic Grand Piano",
    num_generate: int = 500,
    temperature: float = 1.0,
    seed_pattern: list[int] | None = None,
    note_duration: float = 0.5,
) -> dict:
    """Generate music in memory using a loaded session (for Streamlit upload flow)."""
    tokens = generate_notes(
        model=session.model,
        network_input=session.network_input,
        pitchnames=session.pitchnames,
        n_vocab=session.n_vocab,
        num_generate=num_generate,
        temperature=temperature,
        seed_pattern=seed_pattern,
    )

    midi_bytes = tokens_to_midi_bytes(tokens, instrument_name=instrument, note_duration=note_duration)
    wav_bytes = tokens_to_wav_bytes(tokens, note_duration=note_duration)

    return {
        "tokens": tokens,
        "midi_bytes": midi_bytes,
        "wav_bytes": wav_bytes,
        "num_notes": len(tokens),
        "temperature": temperature,
    }


def run_generation(
    num_generate: int | None = None,
    temperature: float | None = None,
    instrument: str = "Acoustic Grand Piano",
    seed_pattern: list[int] | None = None,
    output_name: str | None = None,
) -> dict:
    cfg = load_config()
    gen_cfg = cfg["generation"]
    data_cfg = cfg["data"]
    processed_dir = resolve_path(data_cfg["processed_dir"])

    num_generate = num_generate or gen_cfg["default_length"]
    temperature = temperature if temperature is not None else gen_cfg["default_temperature"]

    pitchnames, _, n_vocab = load_vocabulary(processed_dir / "vocabulary.json")
    model = load_trained_model()

    with open(processed_dir / "training_sequences.pkl", "rb") as f:
        network_input = pickle.load(f)

    tokens = generate_notes(
        model=model,
        network_input=network_input,
        pitchnames=pitchnames,
        n_vocab=n_vocab,
        num_generate=num_generate,
        temperature=temperature,
        seed_pattern=seed_pattern,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_name = output_name or f"composition_{timestamp}"
    output_dir = resolve_path(gen_cfg["output_dir"])
    midi_path = output_dir / f"{base_name}.mid"
    wav_path = output_dir / f"{base_name}.wav"

    create_midi_from_notes(
        tokens,
        midi_path,
        instrument_name=instrument,
        note_duration=gen_cfg["note_duration"],
    )
    render_audio(tokens, midi_path, wav_path, note_duration=gen_cfg["note_duration"])

    return {
        "tokens": tokens,
        "midi_path": str(midi_path),
        "wav_path": str(wav_path) if wav_path.exists() else None,
        "num_notes": len(tokens),
        "temperature": temperature,
    }


if __name__ == "__main__":
    result = run_generation()
    print(f"Generated {result['num_notes']} notes -> {result['midi_path']}")
