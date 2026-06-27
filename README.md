## 🚀 Live Demo

Try the app here: **[MusicAI Live Demo](https://codealphaaimusicai-c27wpc9tduqgksfmp7tinb.streamlit.app/)**

# MusicAI

An end-to-end **AI music composition system** that learns patterns from MIDI datasets and generates original pieces using a deep **PyTorch LSTM** — with a Streamlit interface for interactive creation.

> **Note:** Uses PyTorch instead of TensorFlow for Python 3.14+ compatibility.

## Features

- **Dataset pipeline** — Maestro v3 download support + built-in sample MIDI for instant demos
- **music21 preprocessing** — note/chord extraction, rare-token filtering, sliding-window sequences
- **3-layer LSTM (PyTorch)** — 512-unit recurrent network with dropout and optional bidirectional layers
- **Temperature sampling** — control creativity vs. coherence at generation time
- **MIDI export** — piano, violin, trumpet, and more via General MIDI instruments
- **Streamlit UI** — random/custom seeds, length, temperature, download & playback

## Quick Start

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add MIDI training data (quick demo set)
python scripts/download_datasets.py --dataset samples

# 4. Preprocess MIDI → numerical sequences
python -m src.preprocess

# 5. Train the LSTM model
python -m src.train

# 6. Generate a composition
python -m src.generate

# 7. Launch the web interface
streamlit run app.py
```

### Streamlit Cloud (upload-your-model flow)

The hosted app does **not** ship a pre-trained model. Users upload a bundle:

```bash
python scripts/export_bundle.py
```

Upload `models/musicai_bundle.zip` in the app → compose → download MIDI.

## Full Maestro Dataset

For production-quality results, download the [Maestro v3.0.0](https://magenta.tensorflow.org/datasets/maestro) dataset (~10 GB):

```bash
python scripts/download_datasets.py --dataset maestro
```

Place additional MIDI collections (jazz, Bach chorales, etc.) under `data/midi_files/` before preprocessing.

## Project Structure

```
MusicAI/
├── app.py                  # Streamlit web interface
├── config.yaml             # Hyperparameters & paths
├── run_pipeline.py         # CLI: preprocess | train | generate | all
├── requirements.txt
├── data/
│   ├── midi_files/         # Raw MIDI input
│   └── processed/          # X.npy, y.npy, vocabulary
├── models/
│   ├── best_model.pt       # Best checkpoint
│   └── checkpoints/        # Per-epoch saves
├── output/                 # Generated MIDI/WAV files
├── scripts/
│   ├── create_sample_midi.py
│   └── download_datasets.py
└── src/
    ├── preprocess.py
    ├── model.py
    ├── train.py
    ├── generate.py
    └── midi_utils.py
```

## Configuration

Edit `config.yaml` to tune:

| Setting | Default | Description |
|---------|---------|-------------|
| `sequence_length` | 100 | Notes per training window |
| `min_note_count` | 100 | Filter rare tokens |
| `lstm_units` | 512 | LSTM hidden size |
| `epochs` | 100 | Max training epochs |
| `batch_size` | 64 | Training batch size |
| `default_temperature` | 1.0 | Generation randomness |

## Architecture

```
Input (100 notes, normalized)
    → LSTM 512 (return sequences)
    → Dropout 0.3
    → LSTM 512 (return sequences)
    → Dropout 0.3
    → LSTM 512
    → Dense 256 + Dropout
    → Softmax (vocabulary size)
```

Set `model.bidirectional: true` in `config.yaml` for bidirectional LSTM.

## Audio Rendering (Optional)

Install [FluidSynth](https://www.fluidsynth.org/) for WAV preview in the app:

```bash
# Windows (with Chocolatey)
choco install fluidsynth

# macOS
brew install fluid-synth
```

## Tips for Better Results

1. **More data = better music** — Maestro + jazz + chorales broaden style
2. **Train longer** — 50–200 epochs; watch validation loss (target ~0.47–0.55)
3. **Temperature** — start at 1.0; lower for classical coherence, higher for jazz improvisation
4. **Seed sequences** — use a motif from your training style as a custom seed in the UI

## License

Copyright (c) 2026 Maria Batool. **All Rights Reserved.**

This project is **proprietary**. You may not use, copy, modify, distribute, or
create derivative works from this code without **explicit written permission**
from the author.

See [LICENSE](LICENSE) for full terms. For licensing requests, open an issue or
contact the repository owner on GitHub.
