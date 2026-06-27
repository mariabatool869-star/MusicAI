"""Interactive Streamlit interface — upload your model, then compose."""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bundle import MusicAISession, load_session_from_paths, load_session_from_zip
from src.generate import compose_with_session, generate_notes
from src.midi_utils import GM_INSTRUMENTS
from src.utils import load_config, resolve_path

st.set_page_config(
    page_title="MusicAI",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

cfg = load_config()

st.markdown(
    """
    <style>
    .main-header { font-size: 2.2rem; font-weight: 700; margin-bottom: 0.2rem; }
    .sub-header { color: #666; margin-bottom: 1.5rem; }
    .step-box {
        padding: 1.2rem 1.4rem;
        border-radius: 12px;
        border: 1px solid #e6e6e6;
        background: #fafafa;
        margin-bottom: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown('<p class="main-header">🎵 MusicAI Composer</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Upload your trained model bundle, then generate original AI music in your browser.</p>',
    unsafe_allow_html=True,
)

if "session" not in st.session_state:
    st.session_state.session = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def _try_load_local_demo() -> MusicAISession | None:
    """Optional: auto-offer local demo bundle if present (dev/local only)."""
    model_path = resolve_path(cfg["training"]["best_model_path"])
    processed_dir = resolve_path(cfg["data"]["processed_dir"])
    vocab_path = processed_dir / "vocabulary.json"
    sequences_path = processed_dir / "training_sequences.pkl"
    if model_path.exists() and vocab_path.exists() and sequences_path.exists():
        try:
            return load_session_from_paths(model_path, vocab_path, sequences_path)
        except Exception:
            return None
    return None


# --- Step 1: Load model ---
st.markdown("### Step 1 · Load your AI model")

upload_col, info_col = st.columns([1.2, 1])

with upload_col:
    uploaded = st.file_uploader(
        "Upload your MusicAI bundle (.zip)",
        type=["zip"],
        help="Create this file locally with: python scripts/export_bundle.py",
    )

    if uploaded is not None:
        try:
            st.session_state.session = load_session_from_zip(uploaded.read())
            st.session_state.last_result = None
            st.success("Model loaded successfully!")
        except Exception as exc:
            st.error(f"Could not load bundle: {exc}")

    demo = _try_load_local_demo()
    if demo is not None and st.button("Use local demo model (this machine only)"):
        st.session_state.session = demo
        st.session_state.last_result = None
        st.rerun()

with info_col:
    st.markdown(
        """
        **How to get a bundle file**

        1. Train locally:
           ```
           python -m src.preprocess
           python -m src.train
           ```
        2. Export bundle:
           ```
           python scripts/export_bundle.py
           ```
        3. Upload `models/musicai_bundle.zip` here.

        The bundle contains your `.pt` model, vocabulary, and seed sequences.
        """
    )

session: MusicAISession | None = st.session_state.session

with st.sidebar:
    st.header("Session")
    if session is None:
        st.warning("No model loaded")
        st.caption("Upload a `.zip` bundle to begin.")
    else:
        st.success("Model active")
        st.caption(session.summary)
        if st.button("Clear model"):
            st.session_state.session = None
            st.session_state.last_result = None
            st.rerun()

    st.divider()
    st.markdown(
        """
        **Quick guide**
        1. Upload bundle (.zip)
        2. Set length & temperature
        3. Click **Generate Music**
        4. Download MIDI / listen to preview
        """
    )

if session is None:
    st.info("Upload your model bundle above to unlock the composer.")
    st.stop()

# --- Step 2: Compose ---
st.markdown("### Step 2 · Compose new music")
st.success("Model ready — adjust settings and generate your composition.")

col1, col2 = st.columns([1, 1])

with col1:
    seed_mode = st.selectbox("Starting sequence", ["Random", "Custom"])
    temperature = st.slider(
        "Temperature (creativity)",
        0.1,
        2.0,
        cfg["generation"]["default_temperature"],
        0.05,
    )
    instrument = st.selectbox("Instrument", list(GM_INSTRUMENTS.keys()))
    length = st.slider(
        "Composition length (notes)",
        min_value=50,
        max_value=1000,
        value=min(200, cfg["generation"]["default_length"]),
        step=50,
    )

    custom_seed = None
    if seed_mode == "Custom":
        default_seed = " ".join(session.pitchnames[: min(8, len(session.pitchnames))])
        seed_text = st.text_input("Custom seed (pitch names)", value=default_seed)
        tokens = seed_text.split()
        seq_len = session.sequence_length
        if len(tokens) < seq_len:
            tokens = (tokens * (seq_len // max(len(tokens), 1) + 1))[:seq_len]
        else:
            tokens = tokens[:seq_len]
        custom_seed = [session.note_to_int[t] for t in tokens if t in session.note_to_int]
        if len(custom_seed) != seq_len:
            st.error(f"Seed must use {seq_len} known tokens from your model vocabulary.")
            custom_seed = None

with col2:
    st.markdown(
        """
        **Temperature**
        - **0.5** — safe, predictable
        - **1.0** — balanced (recommended)
        - **1.3+** — experimental

        **Tip:** Start with Random seed, 200 notes, temperature 1.0.
        """
    )

if st.button("🎵 Generate Music", type="primary", use_container_width=True):
    with st.spinner("Composing your piece..."):
        try:
            st.session_state.last_result = compose_with_session(
                session=session,
                instrument=instrument,
                num_generate=int(length),
                temperature=float(temperature),
                seed_pattern=custom_seed if seed_mode == "Custom" else None,
                note_duration=cfg["generation"]["note_duration"],
            )
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

if st.session_state.last_result:
    result = st.session_state.last_result
    st.markdown("### Your composition")
    st.success(f"Generated {result['num_notes']} notes at temperature {result['temperature']:.2f}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dl_col, audio_col = st.columns(2)

    with dl_col:
        st.download_button(
            label="⬇️ Download MIDI",
            data=result["midi_bytes"],
            file_name=f"composition_{timestamp}.mid",
            mime="audio/midi",
            use_container_width=True,
        )

    with audio_col:
        st.audio(result["wav_bytes"], format="audio/wav")

    with st.expander("Preview note sequence"):
        preview = " ".join(result["tokens"][:80])
        st.code(preview + (" ..." if len(result["tokens"]) > 80 else ""))

st.divider()
if st.button("Quick preview (100 notes, no download)"):
    with st.spinner("Previewing..."):
        preview_tokens = generate_notes(
            model=session.model,
            network_input=session.network_input,
            pitchnames=session.pitchnames,
            n_vocab=session.n_vocab,
            num_generate=100,
            temperature=float(temperature),
            seed_pattern=custom_seed if seed_mode == "Custom" else None,
        )
        st.write(" ".join(preview_tokens))
