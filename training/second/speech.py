"""Fetch public speech, noises and rooms straight from their sources: speech.py FOLDER

Speech: LibriSpeech train-clean-100 (up to 10 minutes a reader) and train-other-500 (up to 4), CC BY 4.0, from the
openslr copy on Hugging Face. Noises and rooms: OpenSLR 28. The split of noises and rooms is that of ../prepare.py, so what
the test sets use never enters training: a tenth of the noises, 96 room responses, and the validation tenth.
"""

import io
import json
import sys
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import soundfile as sf

OUT = Path(sys.argv[1])
RATE = 16000
API = "https://huggingface.co/api/datasets/openslr/librispeech_asr/tree/main/all/"
GET = "https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/"


def shard(job):
    """Decode one parquet file into a raw file of its own, a few minutes per reader."""
    import pyarrow.parquet as pq

    i, path, cap, tag = job
    here = OUT / f"part-{i:03d}.parquet"
    for attempt in range(5):
        try:
            urllib.request.urlretrieve(GET + path, here)
            break
        except Exception as e:  # noqa: BLE001
            print("again", path, type(e).__name__, flush=True)
    table = pq.ParquetFile(here)
    used, rows, at = {}, [], 0
    with (OUT / f"part-{i:03d}.i16").open("wb") as f:
        for g in range(table.num_row_groups):
            who = [str(v) for v in table.read_row_group(g, ["speaker_id"])["speaker_id"].to_pylist()]
            if all(used.get(w, 0) >= cap for w in who):
                continue
            audio = table.read_row_group(g, ["audio"])["audio"].to_pylist()
            for w, a in zip(who, audio):
                if used.get(w, 0) >= cap:
                    continue
                x, rate = sf.read(io.BytesIO(a["bytes"]), dtype="int16")
                if rate != RATE or x.ndim != 1:
                    continue
                f.write(x.astype("<i2").tobytes())
                rows.append([tag + w, at, len(x)])
                at += len(x)
                used[w] = used.get(w, 0) + len(x)
    here.unlink()
    return i, rows, at


def speech():
    jobs = []
    for part, cap, tag in (("train.clean.100", 10, "c"), ("train.other.500", 4, "o")):
        files = sorted(f["path"] for f in json.loads(urllib.request.urlopen(API + part).read()) if f["path"].endswith(".parquet"))
        jobs += [(len(jobs) + k, p, cap * 60 * RATE, tag) for k, p in enumerate(files)]
    print(len(jobs), "files", flush=True)
    rows, at = [], 0
    with ProcessPoolExecutor(3) as pool, (OUT / "speech.i16").open("wb") as f:
        for i, mine, size in pool.map(shard, jobs):
            part = OUT / f"part-{i:03d}.i16"
            f.write(part.read_bytes())
            part.unlink()
            rows += [[w, at + a, n] for w, a, n in mine]
            at += size
            print(i, len({r[0] for r in rows}), "readers", round(at / RATE / 3600, 1), "h", flush=True)
    (OUT / "speech.json").write_text(json.dumps(rows))


def banks():
    kept = OUT / "rirs_noises.zip"
    for url in ("https://www.openslr.org/resources/28/rirs_noises.zip", "https://us.openslr.org/resources/28/rirs_noises.zip"):
        try:
            urllib.request.urlretrieve(url, kept)
            break
        except Exception as e:  # noqa: BLE001
            print("again", type(e).__name__, flush=True)

    def pcm(b):
        x, r = sf.read(io.BytesIO(b), dtype="int16")
        assert r == RATE
        return x if x.ndim == 1 else x[:, 0].copy()

    def pack(name, arrays):
        # The validation tenth stays out here already.
        rows, at = [], 0
        with (OUT / f"bank-{name}.i16").open("wb") as f:
            for i, x in enumerate(arrays):
                if i % 10:
                    f.write(x.astype("<i2").tobytes())
                    rows.append([at, len(x)])
                    at += len(x)
        (OUT / f"bank-{name}.json").write_text(json.dumps(rows))
        print(name, len(rows), "of", len(arrays), "samples", at, flush=True)

    with zipfile.ZipFile(kept) as z:
        names = [p for p in z.namelist() if p.endswith(".wav")]
        noises = np.random.default_rng(1221).permutation(sorted(p for p in names if "pointsource_noises/" in p))
        clips = [pcm(z.read(p))[: 40 * RATE] for i, p in enumerate(noises) if i % 10 != 0]
        pack("noise", [c for c in clips if len(c) > 1600 and np.abs(c).max() > 60])
        rooms = np.random.default_rng(16).permutation(sorted(p for p in names if "simulated_rirs/" in p))
        tails = []
        for p in np.r_[rooms[:512], rooms[608:2608]]:
            ir = pcm(z.read(p)).astype("float32")
            peak = int(np.argmax(np.abs(ir)))
            tail = ir[peak : peak + 8000].copy()
            tail[0] = 0
            if len(tail) > 500 and np.abs(tail).max() > 1:
                tails.append(np.rint(tail / np.abs(tail).max() * 32000))
        pack("rooms", tails)
    kept.unlink()


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not (OUT / "speech.json").exists():
        speech()
    if not (OUT / "bank-rooms.json").exists():
        banks()
