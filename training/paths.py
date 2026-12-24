"""Where everything lives. Set MICRO_DATA to keep the audio on another disk (about 25 GB)."""

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEIGHTS = REPO / "weights"
DATA = Path(os.environ.get("MICRO_DATA", REPO / "data")).resolve()
PACKED = DATA / "packed"  # speech, noise and rooms as raw 16-bit samples with a JSON index
TRACKS = DATA / "tracks"  # what train.py reads
RUNS = HERE / "runs"
