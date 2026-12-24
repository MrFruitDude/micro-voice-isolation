"""Make a test set of simulated calls: make_calls.py OUT [--speech test] [--calls 800] [--seed 1224]

Each call is 40 s: one nearby caller reading whole sentences, with other people talking, noise, or both around
them. `voices` has one to three other people, `both` adds noise, `crowd` has four to seven people.

OUT/clean  the caller alone, as the microphone heard them
OUT/raw    the whole call
OUT/room   the call after Opus at 48 kbit/s, as a browser would send it. Filters get this one.
OUT/calls.json  what the caller said
"""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.append(str(Path(__file__).resolve().parents[1] / "training"))
import calls as sim  # noqa: E402

RATE = 16000


def opus(source, out):
    """Encode and decode at 48 kHz, then 24 kHz. Same length and alignment as the source."""
    encoded = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(source), "-ar", "48000", "-ac", "1", "-c:a", "libopus", "-b:a", "48k",
         "-application", "voip", "-frame_duration", "20", "-f", "ogg", "-"], capture_output=True, check=True).stdout
    raw = subprocess.run(["ffmpeg", "-v", "error", "-f", "ogg", "-i", "-", "-ar", "24000", "-ac", "1", "-f", "s16le", "-"],
                         input=encoded, capture_output=True, check=True).stdout
    n = round(sf.info(source).duration * 24000)
    y = np.frombuffer(raw, "<i2")
    sf.write(out, np.pad(y, (0, max(0, n - len(y))))[:n], 24000, subtype="PCM_16")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--speech", default="test", help="packed voices, from training/prepare.py")
    p.add_argument("--bank", default="dev", help="packed noise and rooms: dev is not used in training")
    p.add_argument("--calls", type=int, default=800)
    p.add_argument("--seed", type=int, default=1224)
    p.add_argument("--kinds", default="voices,both,crowd", help="also quiet and noise")
    a = p.parse_args()
    for k in ("raw", "clean", "room"):
        (a.out / k).mkdir(parents=True, exist_ok=True)
    model, rows, kinds = sim.Calls(sim.Corpus(a.speech, a.bank)), [], a.kinds.split(",")
    for i in range(a.calls):
        kind = kinds[i % len(kinds)]
        rng = np.random.default_rng([a.seed, i])
        while True:
            texts = []
            caller, rest = model.call(rng, 40 * RATE, kind, texts)
            if len(texts) >= 2:
                break
        key = f"{kind}-{i:03d}"
        mix = caller + rest
        peak = max(1.0, np.abs(mix).max() / 0.97)
        sf.write(a.out / "raw" / f"{key}.wav", mix / peak, RATE, subtype="PCM_16")
        sf.write(a.out / "clean" / f"{key}.wav", caller / peak, RATE, subtype="PCM_16")
        rows.append(dict(key=key, kind=kind, text=" ".join(texts), group=key))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda r: opus(a.out / "raw" / f"{r['key']}.wav", a.out / "room" / f"{r['key']}.wav"), rows))
    (a.out / "calls.json").write_text(json.dumps(rows, indent=1))
    print(len(rows), "calls", sum(len(r["text"].split()) for r in rows), "words")


if __name__ == "__main__":
    main()
