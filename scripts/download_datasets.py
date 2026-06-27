"""Download recommended MIDI datasets for training."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "midi_files"


def run_cmd(cmd: list[str]) -> None:
    print(f"> {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def download_maestro(version: str = "v3.0.0") -> None:
    """Download Maestro dataset from Google Magenta."""
    target = DATA_DIR / "maestro"
    target.mkdir(parents=True, exist_ok=True)

    archive = target / f"maestro-{version}.zip"
    url = f"https://storage.googleapis.com/magentadata/datasets/maestro/{version}/maestro-{version}.zip"

    if shutil.which("curl"):
        run_cmd(["curl", "-L", url, "-o", str(archive)])
    elif shutil.which("wget"):
        run_cmd(["wget", "-O", str(archive), url])
    else:
        import urllib.request

        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, archive)

    print("Extracting Maestro archive (this may take a while)...")
    with zipfile.ZipFile(archive, "r") as zf:
        zf.extractall(target)

    print(f"Maestro extracted to {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download MIDI training datasets")
    parser.add_argument(
        "--dataset",
        choices=["maestro", "samples"],
        default="samples",
        help="maestro = full Maestro v3 (~120k MIDI files, ~10GB). samples = quick local demo set.",
    )
    args = parser.parse_args()

    if args.dataset == "maestro":
        download_maestro()
    else:
        sample_script = ROOT / "scripts" / "create_sample_midi.py"
        subprocess.run([sys.executable, str(sample_script)], check=True)


if __name__ == "__main__":
    main()
