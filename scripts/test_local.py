"""Local smoke tests for the MusicAI pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.bundle import export_bundle_zip, load_session_from_zip
from src.generate import compose_with_session, run_generation
from src.midi_utils import render_tokens_to_wav
from src.train import load_trained_model
from src.utils import load_config, load_vocabulary, resolve_path


def check(name: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    msg = f"[{status}] {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    if not condition:
        raise SystemExit(1)


def main() -> None:
    cfg = load_config()
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    model_path = resolve_path(cfg["training"]["best_model_path"])

    check("preprocessed data exists", (processed_dir / "X.npy").exists())
    check("vocabulary exists", (processed_dir / "vocabulary.json").exists())
    check("trained model exists", model_path.exists(), str(model_path))

    pitchnames, _, n_vocab = load_vocabulary(processed_dir / "vocabulary.json")
    check("vocabulary loaded", n_vocab > 0, f"{n_vocab} tokens")

    model = load_trained_model()
    check("model loaded", model is not None)

    result = run_generation(num_generate=30, temperature=1.0, output_name="test_run")
    midi_path = Path(result["midi_path"])
    wav_path = Path(result["wav_path"]) if result.get("wav_path") else None

    check("midi created", midi_path.exists() and midi_path.stat().st_size > 0, str(midi_path))
    check("notes generated", result["num_notes"] == 30, str(result["num_notes"]))
    check("wav preview created", wav_path is not None and wav_path.exists(), str(wav_path))

    test_wav = resolve_path("output/test_synth.wav")
    render_tokens_to_wav(["C4", "E4", "G4"], test_wav, note_duration=0.3)
    check("wav synthesis works", test_wav.exists() and test_wav.stat().st_size > 0)

    bundle_path = resolve_path("models/musicai_bundle.zip")
    export_bundle_zip(
        model_path,
        processed_dir / "vocabulary.json",
        processed_dir / "training_sequences.pkl",
        bundle_path,
    )
    check("bundle exported", bundle_path.exists(), str(bundle_path))

    session = load_session_from_zip(bundle_path.read_bytes())
    check("bundle loads", session.n_vocab > 0, session.summary)

    composed = compose_with_session(session, num_generate=20, temperature=1.0)
    check("in-memory compose works", len(composed["midi_bytes"]) > 0)
    check("wav bytes generated", len(composed["wav_bytes"]) > 0)

    print("\nAll local tests passed.")


if __name__ == "__main__":
    main()
