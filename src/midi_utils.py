"""Convert generated note tokens back to MIDI and optional audio."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
from music21 import chord, instrument, note, stream

GM_INSTRUMENTS: dict[str, instrument.Instrument] = {
    "Acoustic Grand Piano": instrument.Piano(),
    "Violin": instrument.Violin(),
    "Trumpet": instrument.Trumpet(),
    "Synth Lead": instrument.Sampler(),
    "Flute": instrument.Flute(),
    "Cello": instrument.Violoncello(),
    "Electric Guitar (clean)": instrument.AcousticGuitar(),
    "Church Organ": instrument.PipeOrgan(),
}


def _parse_token(token: str) -> note.Note | chord.Chord:
    if "." in token:
        return chord.Chord(token.split("."))
    return note.Note(token)


def _frequencies_for_token(token: str) -> list[float]:
    if "." in token:
        return [note.Note(p).pitch.frequency for p in token.split(".")]
    return [note.Note(token).pitch.frequency]


def tokens_to_midi_bytes(
    tokens: list[str],
    instrument_name: str = "Acoustic Grand Piano",
    note_duration: float = 0.5,
) -> bytes:
    """Build MIDI bytes in memory (for Streamlit download without disk writes)."""
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".mid", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        create_midi_from_notes(tokens, tmp_path, instrument_name, note_duration)
        return tmp_path.read_bytes()
    finally:
        tmp_path.unlink(missing_ok=True)


def tokens_to_wav_bytes(
    tokens: list[str],
    note_duration: float = 0.5,
    sample_rate: int = 44100,
) -> bytes:
    """Synthesize WAV bytes in memory."""
    samples_per_note = max(1, int(sample_rate * note_duration))
    t = np.linspace(0, note_duration, samples_per_note, endpoint=False)
    envelope = np.exp(-3 * t / max(note_duration, 0.01))

    chunks: list[np.ndarray] = []
    for token in tokens:
        freqs = _frequencies_for_token(token)
        tone = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
        chunks.append(tone * envelope * 0.25)

    if not chunks:
        raise ValueError("No tokens to render.")

    audio = np.clip(np.concatenate(chunks), -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)

    buffer = io.BytesIO()
    with wave.open(buffer, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return buffer.getvalue()


def create_midi_from_notes(
    tokens: list[str],
    output_path: str | Path,
    instrument_name: str = "Acoustic Grand Piano",
    note_duration: float = 0.5,
) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected = GM_INSTRUMENTS.get(instrument_name, instrument.Piano())
    output_notes = []
    offset = 0.0

    for token in tokens:
        element = _parse_token(token)
        element.offset = offset
        element.duration.quarterLength = note_duration
        element.storedInstrument = selected
        output_notes.append(element)
        offset += note_duration

    midi_stream = stream.Stream(output_notes)
    midi_stream.write("midi", fp=str(output_path))
    return output_path


def render_tokens_to_wav(
    tokens: list[str],
    wav_path: Path,
    note_duration: float = 0.5,
    sample_rate: int = 44100,
) -> Path:
    """Synthesize a simple WAV preview without FluidSynth."""
    wav_path = Path(wav_path)
    wav_path.parent.mkdir(parents=True, exist_ok=True)

    samples_per_note = max(1, int(sample_rate * note_duration))
    t = np.linspace(0, note_duration, samples_per_note, endpoint=False)
    envelope = np.exp(-3 * t / max(note_duration, 0.01))

    chunks: list[np.ndarray] = []
    for token in tokens:
        freqs = _frequencies_for_token(token)
        tone = sum(np.sin(2 * np.pi * f * t) for f in freqs) / len(freqs)
        chunks.append(tone * envelope * 0.25)

    if not chunks:
        raise ValueError("No tokens to render.")

    audio = np.concatenate(chunks)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)

    with wave.open(str(wav_path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())

    return wav_path


def render_midi_to_wav(midi_path: Path, wav_path: Path) -> Path | None:
    """Render MIDI to WAV using FluidSynth when available."""
    try:
        from midi2audio import FluidSynth

        fs = FluidSynth()
        fs.midi_to_audio(str(midi_path), str(wav_path))
        return wav_path
    except Exception:
        return None


def render_audio(
    tokens: list[str],
    midi_path: Path,
    wav_path: Path,
    note_duration: float = 0.5,
) -> Path:
    """Try FluidSynth first, then fall back to built-in synthesis."""
    rendered = render_midi_to_wav(midi_path, wav_path)
    if rendered and rendered.exists():
        return rendered
    return render_tokens_to_wav(tokens, wav_path, note_duration=note_duration)
