"""Shared configuration and path helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or ROOT / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative: str) -> Path:
    return ROOT / relative


def save_vocabulary(pitchnames: list[str], note_to_int: dict[str, int], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pitchnames": pitchnames,
        "note_to_int": note_to_int,
        "n_vocab": len(pitchnames),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_vocabulary(path: Path) -> tuple[list[str], dict[str, int], int]:
    with open(path, encoding="utf-8") as f:
        payload = json.load(f)
    pitchnames = payload["pitchnames"]
    note_to_int = payload["note_to_int"]
    return pitchnames, note_to_int, payload["n_vocab"]
