"""Create sample MIDI files for quick local testing without large dataset downloads."""

from __future__ import annotations

from pathlib import Path

from music21 import chord, note, stream

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = ROOT / "data" / "midi_files" / "samples"


def _write(stream_obj: stream.Stream, filename: str) -> None:
    stream_obj.write("midi", fp=str(OUTPUT_DIR / filename))


def _make_scale_melody(pitches: list[str], filename: str, repeats: int = 8) -> None:
    s = stream.Stream()
    for _ in range(repeats):
        for i, pitch_name in enumerate(pitches):
            n = note.Note(pitch_name)
            n.quarterLength = 0.5 if i % 2 == 0 else 0.25
            s.append(n)
        for _ in range(4):
            c = chord.Chord(["C4", "E4", "G4"])
            c.quarterLength = 1.0
            s.append(c)
    _write(s, filename)


def _make_arpeggio(filename: str, repeats: int = 32) -> None:
    s = stream.Stream()
    pattern = ["C4", "E4", "G4", "C5", "G4", "E4"]
    for pitch_name in pattern * repeats:
        s.append(note.Note(pitch_name, quarterLength=0.25))
    _write(s, filename)


def _make_jazz_walk(filename: str, repeats: int = 24) -> None:
    s = stream.Stream()
    bass = ["C3", "E3", "G3", "B3", "A3", "F3", "D3", "G3"]
    for pitch_name in bass * repeats:
        s.append(note.Note(pitch_name, quarterLength=0.5))
    _write(s, filename)


def _make_chorale(filename: str, repeats: int = 40) -> None:
    chorale = stream.Stream()
    measures = [
        ["C4", "E4", "G4", "B4"],
        ["F3", "A3", "C4", "F4"],
        ["G3", "B3", "D4", "G4"],
        ["C4", "E4", "G4", "C5"],
    ]
    for _ in range(repeats):
        for pitches in measures:
            ch = chord.Chord(pitches)
            ch.quarterLength = 1.0
            chorale.append(ch)
    _write(chorale, filename)


def _make_counterpoint(filename: str) -> None:
    s = stream.Stream()
    upper = ["E4", "F4", "G4", "A4", "G4", "F4", "E4", "D4"]
    lower = ["C3", "D3", "E3", "F3", "G3", "A3", "G3", "F3"]
    for _ in range(30):
        for u, low in zip(upper, lower):
            s.append(note.Note(u, quarterLength=0.5))
            s.append(note.Note(low, quarterLength=0.5))
    _write(s, filename)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    _make_scale_melody(
        ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"],
        "classical_scale.mid",
        repeats=16,
    )
    _make_arpeggio("classical_arpeggio.mid", repeats=48)
    _make_jazz_walk("jazz_bass_walk.mid", repeats=36)
    _make_chorale("bach_chorale_fragment.mid", repeats=60)
    _make_counterpoint("polyphonic_counterpoint.mid")

    print(f"Created sample MIDI files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
