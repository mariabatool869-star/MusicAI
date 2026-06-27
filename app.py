"""Interactive Streamlit interface for AI music generation."""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.generate import generate_notes, run_generation
from src.midi_utils import GM_INSTRUMENTS
from src.train import load_trained_model
from src.utils import load_config, load_vocabulary, resolve_path

st.set_page_config(page_title="MusicAI", page_icon="🎵", layout="wide")

cfg = load_config()
processed_dir = resolve_path(cfg["data"]["processed_dir"])
model_path = resolve_path(cfg["training"]["best_model_path"])
vocab_path = processed_dir / "vocabulary.json"
sequences_path = processed_dir / "training_sequences.pkl"


@st.cache_resource
def get_model():
    return load_trained_model(model_path)


def pipeline_ready() -> bool:
    return model_path.exists() and vocab_path.exists() and sequences_path.exists()


has_data = processed_dir.exists() and (processed_dir / "X.npy").exists()
has_model = model_path.exists()
ready = pipeline_ready()

with st.sidebar:
    st.header("Setup Status")
    st.write("Preprocessed data:", "✅" if has_data else "❌")
    st.write("Trained model:", "✅" if has_model else "❌")

    if not ready:
        st.divider()
        st.markdown(
            """
            **Setup (run in terminal)**
            ```
            python scripts/download_datasets.py --dataset samples
            python -m src.preprocess
            python -m src.train
            ```
            Then refresh this page.
            """
        )
    else:
        st.divider()
        st.success("Ready to compose!")
        st.caption("Use the main panel to generate music.")

st.title("🎵 AI Music Generator")
st.caption("LSTM-powered original composition from your trained MIDI corpus")

if not ready:
    st.warning(
        "Complete setup in the sidebar first, then refresh this page."
    )
    st.stop()

st.success("Model loaded. Adjust the controls below and click **Generate Music**.")

pitchnames, note_to_int, n_vocab = load_vocabulary(vocab_path)
model = get_model()

with open(sequences_path, "rb") as f:
    network_input = pickle.load(f)

st.subheader("Compose")
col1, col2 = st.columns([1, 1])

with col1:
    seed_mode = st.selectbox("Starting Sequence", ["Random", "Custom"])
    temperature = st.slider("Temperature", 0.1, 2.0, cfg["generation"]["default_temperature"], 0.05)
    instrument = st.selectbox("Instrument", list(GM_INSTRUMENTS.keys()))
    length = st.number_input(
        "Output Length (notes)",
        min_value=50,
        max_value=2000,
        value=min(200, cfg["generation"]["default_length"]),
        step=50,
    )

    custom_seed = None
    if seed_mode == "Custom":
        default_seed = " ".join(pitchnames[: min(8, len(pitchnames))])
        seed_text = st.text_input(
            "Custom seed (pitch names, e.g. C4 E4 G4)",
            value=default_seed,
        )
        try:
            tokens = seed_text.split()
            seq_len = cfg["data"]["sequence_length"]
            if len(tokens) < seq_len:
                tokens = (tokens * (seq_len // len(tokens) + 1))[:seq_len]
            else:
                tokens = tokens[:seq_len]
            custom_seed = [note_to_int[t] for t in tokens if t in note_to_int]
            if len(custom_seed) != seq_len:
                st.error(f"Seed must map to {seq_len} known tokens.")
                custom_seed = None
        except Exception as exc:
            st.error(f"Invalid seed: {exc}")

with col2:
    st.markdown(
        """
        **Temperature guide**
        - **0.3–0.7** — predictable, safe melodies
        - **0.8–1.2** — balanced creativity
        - **1.3–2.0** — experimental harmonies

        **Tip:** Start with Random seed, length 200, temperature 1.0.
        """
    )

generate_clicked = st.button("Generate Music", type="primary", use_container_width=True)

if generate_clicked:
    with st.spinner("Composing..."):
        try:
            result = run_generation(
                num_generate=int(length),
                temperature=float(temperature),
                instrument=instrument,
                seed_pattern=custom_seed,
            )
            st.session_state["last_result"] = result
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

if "last_result" in st.session_state:
    result = st.session_state["last_result"]
    st.success(f"Generated {result['num_notes']} notes")

    midi_file = Path(result["midi_path"])
    st.download_button(
        label="Download MIDI",
        data=midi_file.read_bytes(),
        file_name=midi_file.name,
        mime="audio/midi",
        use_container_width=True,
    )

    if result.get("wav_path") and Path(result["wav_path"]).exists():
        st.audio(result["wav_path"])
    else:
        st.info("Audio preview unavailable. Download the MIDI file to listen.")

    with st.expander("Preview generated note sequence"):
        preview = " ".join(result["tokens"][:80])
        st.code(preview + (" ..." if len(result["tokens"]) > 80 else ""))

st.divider()
st.subheader("Quick preview (no file save)")
if st.button("Preview 100 notes"):
    tokens = generate_notes(
        model=model,
        network_input=network_input,
        pitchnames=pitchnames,
        n_vocab=n_vocab,
        num_generate=100,
        temperature=float(temperature),
        seed_pattern=custom_seed if seed_mode == "Custom" else None,
    )
    st.write(" ".join(tokens))
