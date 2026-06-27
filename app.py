"""MusicAI — professional Streamlit composer interface."""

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
    page_title="MusicAI Studio",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="collapsed",
)

cfg = load_config()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 3rem;
    max-width: 1100px;
}

.hero {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 45%, #4c1d95 100%);
    border-radius: 20px;
    padding: 2.4rem 2.6rem;
    margin-bottom: 1.8rem;
    border: 1px solid rgba(139, 92, 246, 0.35);
    box-shadow: 0 20px 60px rgba(76, 29, 149, 0.25);
}

.hero h1 {
    color: #ffffff;
    font-size: 2.4rem;
    font-weight: 700;
    margin: 0 0 0.5rem 0;
    letter-spacing: -0.02em;
}

.hero p {
    color: #c4b5fd;
    font-size: 1.05rem;
    margin: 0;
    line-height: 1.6;
}

.badge {
    display: inline-block;
    background: rgba(255,255,255,0.12);
    color: #e9d5ff;
    padding: 0.25rem 0.75rem;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 0.9rem;
}

.card {
    background: #14141F;
    border: 1px solid #27272a;
    border-radius: 16px;
    padding: 1.5rem 1.6rem;
    margin-bottom: 1rem;
}

.card-title {
    color: #fafafa;
    font-size: 1.05rem;
    font-weight: 600;
    margin-bottom: 0.25rem;
}

.card-sub {
    color: #a1a1aa;
    font-size: 0.875rem;
    margin-bottom: 1rem;
}

.step-row {
    display: flex;
    gap: 0.75rem;
    margin-bottom: 1.5rem;
    flex-wrap: wrap;
}

.step-pill {
    flex: 1;
    min-width: 140px;
    text-align: center;
    padding: 0.65rem 1rem;
    border-radius: 12px;
    font-size: 0.82rem;
    font-weight: 600;
    border: 1px solid #3f3f46;
    color: #a1a1aa;
    background: #18181b;
}

.step-pill.active {
    background: linear-gradient(135deg, #6d28d9, #7c3aed);
    color: white;
    border-color: #8b5cf6;
}

.step-pill.done {
    background: #14532d;
    color: #bbf7d0;
    border-color: #22c55e;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 0.75rem;
    margin: 1rem 0;
}

.metric-box {
    background: #18181b;
    border: 1px solid #27272a;
    border-radius: 12px;
    padding: 0.9rem 1rem;
    text-align: center;
}

.metric-val {
    color: #c4b5fd;
    font-size: 1.4rem;
    font-weight: 700;
}

.metric-lbl {
    color: #71717a;
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-top: 0.2rem;
}

.footer {
    text-align: center;
    color: #52525b;
    font-size: 0.78rem;
    margin-top: 2.5rem;
    padding-top: 1.5rem;
    border-top: 1px solid #27272a;
}

div[data-testid="stFileUploader"] section {
    border: 2px dashed #4c1d95 !important;
    border-radius: 14px !important;
    background: #18181b !important;
    padding: 0.5rem !important;
}

div[data-testid="stFileUploader"] section:hover {
    border-color: #8b5cf6 !important;
}

.stDownloadButton button, div[data-testid="stButton"] button[kind="primary"] {
    border-radius: 10px !important;
    font-weight: 600 !important;
}
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)

if "session" not in st.session_state:
    st.session_state.session = None
if "last_result" not in st.session_state:
    st.session_state.last_result = None


def _try_load_local_demo() -> MusicAISession | None:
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


def _render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
            <div class="badge">CodeAlpha · AI Music Studio</div>
            <h1>MusicAI Composer</h1>
            <p>Upload your trained LSTM model and generate original MIDI compositions
            with full control over creativity, instrument, and length.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_steps(active: int) -> None:
    steps = ["① Upload Model", "② Configure", "③ Compose"]
    pills = []
    for i, label in enumerate(steps, start=1):
        cls = "step-pill"
        if i < active:
            cls += " done"
        elif i == active:
            cls += " active"
        pills.append(f'<div class="{cls}">{label}</div>')
    st.markdown(f'<div class="step-row">{"".join(pills)}</div>', unsafe_allow_html=True)


def _render_metrics(session: MusicAISession) -> None:
    st.markdown(
        f"""
        <div class="metric-grid">
            <div class="metric-box">
                <div class="metric-val">{session.n_vocab}</div>
                <div class="metric-lbl">Vocabulary</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{session.sequence_length}</div>
                <div class="metric-lbl">Seq Length</div>
            </div>
            <div class="metric-box">
                <div class="metric-val">{len(session.network_input):,}</div>
                <div class="metric-lbl">Seed Patterns</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


_render_hero()

with st.sidebar:
    st.markdown("### ⚙️ Studio")
    session_sidebar: MusicAISession | None = st.session_state.session
    if session_sidebar is None:
        st.caption("Status: awaiting model upload")
    else:
        st.success("Model connected")
        st.caption(session_sidebar.summary)
        if st.button("Disconnect model", use_container_width=True):
            st.session_state.session = None
            st.session_state.last_result = None
            st.rerun()

    with st.expander("How it works"):
        st.markdown(
            """
            1. Train your model locally
            2. Run `python scripts/export_bundle.py`
            3. Upload the `.zip` bundle
            4. Generate & download MIDI
            """
        )

    with st.expander("Train locally"):
        st.code(
            "python -m src.preprocess\npython -m src.train\npython scripts/export_bundle.py",
            language="bash",
        )

session: MusicAISession | None = st.session_state.session

# ── Step 1: Upload ──────────────────────────────────────────────
_render_steps(2 if session else 1)

st.markdown(
    '<div class="card"><div class="card-title">Load your AI model</div>'
    '<div class="card-sub">Upload a MusicAI bundle (.zip) exported from your local training pipeline.</div></div>',
    unsafe_allow_html=True,
)

upload_col, _ = st.columns([1.4, 1])

with upload_col:
    uploaded = st.file_uploader(
        "Drop your bundle here",
        type=["zip"],
        label_visibility="collapsed",
    )

    if uploaded is not None:
        try:
            st.session_state.session = load_session_from_zip(uploaded.read())
            st.session_state.last_result = None
            st.toast("Model loaded successfully!", icon="✅")
            st.rerun()
        except Exception as exc:
            st.error(f"Invalid bundle: {exc}")

    demo = _try_load_local_demo()
    if demo is not None:
        if st.button("Load local demo model", use_container_width=True):
            st.session_state.session = demo
            st.session_state.last_result = None
            st.rerun()

session = st.session_state.session

if session is None:
    st.markdown(
        """
        <div class="card" style="text-align:center; padding: 2.5rem;">
            <div style="font-size: 2.5rem; margin-bottom: 0.5rem;">🎹</div>
            <div class="card-title">Studio locked</div>
            <div class="card-sub">Upload your model bundle above to unlock the composer panel.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="footer">© 2026 MusicAI · Proprietary · All Rights Reserved</div>',
        unsafe_allow_html=True,
    )
    st.stop()

# ── Step 2 & 3: Compose ─────────────────────────────────────────
_render_steps(2)
_render_metrics(session)

st.markdown(
    '<div class="card"><div class="card-title">Composition settings</div>'
    '<div class="card-sub">Fine-tune how your AI generates the next piece.</div></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.1, 0.9], gap="large")

with left:
    seed_mode = st.selectbox("Starting sequence", ["Random", "Custom"])
    temperature = st.slider("Creativity (temperature)", 0.1, 2.0, 1.0, 0.05)
    instrument = st.selectbox("Instrument", list(GM_INSTRUMENTS.keys()))
    length = st.slider("Length (notes)", 50, 1000, 200, 50)

    custom_seed = None
    if seed_mode == "Custom":
        default_seed = " ".join(session.pitchnames[: min(8, len(session.pitchnames))])
        seed_text = st.text_input("Seed pitches (space-separated)", value=default_seed)
        tokens = seed_text.split()
        seq_len = session.sequence_length
        if len(tokens) < seq_len:
            tokens = (tokens * (seq_len // max(len(tokens), 1) + 1))[:seq_len]
        else:
            tokens = tokens[:seq_len]
        custom_seed = [session.note_to_int[t] for t in tokens if t in session.note_to_int]
        if len(custom_seed) != seq_len:
            st.warning(f"Seed needs exactly {seq_len} known pitch tokens.")

with right:
    st.info(
        "**Temperature guide**\n\n"
        "• **0.5** — classical, predictable\n\n"
        "• **1.0** — balanced (recommended)\n\n"
        "• **1.5+** — jazz-like, experimental"
    )

_render_steps(3)

if st.button("Generate composition", type="primary", use_container_width=True):
    with st.spinner("Composing…"):
        try:
            st.session_state.last_result = compose_with_session(
                session=session,
                instrument=instrument,
                num_generate=int(length),
                temperature=float(temperature),
                seed_pattern=custom_seed if seed_mode == "Custom" and custom_seed else None,
                note_duration=cfg["generation"]["note_duration"],
            )
        except Exception as exc:
            st.error(f"Generation failed: {exc}")

if st.session_state.last_result:
    result = st.session_state.last_result
    st.markdown(
        '<div class="card"><div class="card-title">Your composition</div>'
        f'<div class="card-sub">{result["num_notes"]} notes · temperature {result["temperature"]:.2f}</div></div>',
        unsafe_allow_html=True,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_col, dl_col = st.columns([1.2, 0.8])

    with audio_col:
        st.audio(result["wav_bytes"], format="audio/wav")

    with dl_col:
        st.download_button(
            label="Download MIDI file",
            data=result["midi_bytes"],
            file_name=f"musicai_{timestamp}.mid",
            mime="audio/midi",
            use_container_width=True,
        )

    with st.expander("View note sequence"):
        st.code(" ".join(result["tokens"][:100]) + (" …" if len(result["tokens"]) > 100 else ""))

st.markdown(
    '<div class="footer">© 2026 MusicAI · Proprietary · All Rights Reserved · '
    'Unauthorized use prohibited</div>',
    unsafe_allow_html=True,
)
