r"""Score Micro weights on development calls or real meetings with cached Parakeet TDT 0.6B v2.

    python benchmark/littlebit_score.py data/devset results.csv --raw --per-kind 4 \
        --model original=weights/micro-128.nfw --model decoded=build/decoded.nfw

Requires parakeet-mlx on Apple silicon. Set HF_HOME to the populated Hugging Face cache.
DEVSET contains calls.json (id, kind, text) and raw/ID.wav. Only counts are written.
With --meetings use calls.json (key, kind, group, text) and room16/KEY.pcm (mono PCM16, 16 kHz).
Use a fresh CSV for each run. Read it with python benchmark/score.py table results.csv.
"""

import argparse
import csv
import json
import os
import re
import subprocess
import time
import wave
from collections import Counter
from pathlib import Path

import numpy as np
from score import FIELDS


def audio(path, command):
    if path.suffix == ".pcm":
        pcm = path.read_bytes()
        frames = len(pcm) // 2
    else:
        with wave.open(str(path), "rb") as f:
            if (f.getframerate(), f.getnchannels(), f.getsampwidth()) != (16000, 1, 2):
                raise ValueError(f"{path}: expected mono 16 kHz PCM16")
            frames = f.getnframes()
            pcm = f.readframes(frames)
    if not frames or len(pcm) != 2 * frames:
        raise ValueError(f"{path}: empty or truncated audio")
    if command:
        pcm = subprocess.run(command, input=pcm, stdout=subprocess.PIPE, check=True).stdout
        if len(pcm) != 2 * frames:
            raise ValueError(f"{path}: filter changed sample count")
    return np.frombuffer(pcm, "<i2").astype("float32") / 32768


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("devset", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--per-kind", type=int, help="first N calls by ID in each kind (default all)")
    p.add_argument("--binary", type=Path, default=Path("build/micro"))
    p.add_argument("--model", action="append", default=[], metavar="LABEL=FILE.nfw")
    p.add_argument("--meetings", action="store_true", help="use the post-Opus room16 PCM and speaker groups")
    p.add_argument("--raw", action="store_true", help="also score the unfiltered calls as 'none'")
    a = p.parse_args()
    if a.per_kind is not None and a.per_kind < 1:
        p.error("--per-kind must be positive")
    if a.out.resolve().is_relative_to(a.devset.resolve()) or a.out.exists():
        p.error("choose a new output CSV outside DEVSET")
    models = {"none": None} if a.raw else {}
    for spec in a.model:
        name, _, path = spec.partition("=")
        if not name or name == "none" or name in models or not Path(path).is_file():
            p.error(f"expected a unique label and existing weights: {spec}")
        models[name] = [a.binary.resolve(), path]
    if not models or (a.model and not (a.binary.is_file() and os.access(a.binary, os.X_OK))):
        p.error("provide --raw or at least one --model and an executable --binary")

    calls, counts = [], Counter()
    field = "key" if a.meetings else "id"
    for c in sorted(json.loads((a.devset / "calls.json").read_text()), key=lambda c: c[field]):
        if a.per_kind is None or counts[c["kind"]] < a.per_kind:
            calls.append(c)
            counts[c["kind"]] += 1
    if not calls or len({c[field] for c in calls}) != len(calls):
        p.error("expected nonempty calls with unique IDs")

    os.environ["HF_HUB_OFFLINE"] = "1"
    import jiwer
    import mlx.core as mx
    from parakeet_mlx import DecodingConfig, from_pretrained
    from parakeet_mlx.audio import get_logmel
    from whisper_normalizer.english import EnglishTextNormalizer

    mx.set_cache_limit(1 << 30)
    asr = from_pretrained("mlx-community/parakeet-tdt-0.6b-v2")
    whisper = EnglishTextNormalizer()

    def norm(text):
        return whisper(re.sub(r"\b(h+m+|m{2,}|u+[mh]+)\b", " ", text, flags=re.I))

    with a.out.open("x", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(FIELDS)
        for name, command in models.items():
            start = time.monotonic()
            rows = []
            words = errors = 0
            for c in calls:
                key = c[field]
                path = f"room16/{key}.pcm" if a.meetings else f"raw/{key}.wav"
                x = audio(a.devset / path, command)
                mel = get_logmel(mx.array(x), asr.preprocessor_config)
                text = asr.generate(mel, decoding_config=DecodingConfig())[0].text
                ref = norm(c["text"])
                w = jiwer.process_words(ref, norm(text))
                n = len(ref.split())
                group = c["group"] if a.meetings else key
                rows.append([key, c["kind"], group, name, n, w.hits, w.substitutions, w.deletions, w.insertions])
                words += n
                errors += w.substitutions + w.deletions + w.insertions
            writer.writerows(rows)
            f.flush()
            speed = len(rows) / (time.monotonic() - start)
            print(f"{name}: {len(rows)} calls at {speed:.2f} calls/s, WER {100 * errors / words:.2f}% ({errors}/{words})", flush=True)


if __name__ == "__main__":
    main()
