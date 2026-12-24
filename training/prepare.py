"""Download public audio and pack it: prepare.py banks | train | test [options]

banks   noise clips and simulated rooms from OpenSLR 28, split into train and dev
train   LibriSpeech train-clean-100 and train-other-500, a few minutes from every reader
test    readers for a new test set, skipping every reader already packed for training

Archives are read straight from the download. Only the packed samples touch the disk.
"""

import argparse
import io
import json
import tarfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
from paths import DATA, PACKED

RATE = 16000
LIBRISPEECH = "https://www.openslr.org/resources/12/{}.tar.gz"
NOISES = "https://www.openslr.org/resources/28/rirs_noises.zip"


class Resuming(io.RawIOBase):
    """A download that reconnects where it stopped."""

    def __init__(self, url):
        self.url, self.at, self.body = url, 0, None
        head = urllib.request.Request(url, method="HEAD")
        self.size = int(urllib.request.urlopen(head, timeout=60).headers["Content-Length"])

    def readable(self):
        return True

    def readinto(self, b):
        for attempt in range(60):
            if self.at >= self.size:
                return 0
            try:
                if self.body is None:
                    r = urllib.request.Request(self.url, headers={"Range": f"bytes={self.at}-"})
                    self.body = urllib.request.urlopen(r, timeout=60)
                    if self.at and self.body.status != 206:
                        raise OSError("server ignored the range")
                data = self.body.read(len(b))
                if data:
                    b[: len(data)] = data
                    self.at += len(data)
                    return len(data)
            except Exception as exc:  # noqa: BLE001
                print("reconnect at", self.at, type(exc).__name__, flush=True)
                time.sleep(min(60, 5 * (attempt + 1)))
            self.body = None
        raise OSError("download failed")


def pcm(b):
    x, rate = sf.read(io.BytesIO(b), dtype="int16")
    assert rate == RATE
    return x if x.ndim == 1 else x[:, 0].copy()


def pack(name, arrays):
    rows, at = [], 0
    with (PACKED / f"{name}.i16").open("wb") as f:
        for x in arrays:
            f.write(x.astype("<i2").tobytes())
            rows.append([at, len(x)])
            at += len(x)
    (PACKED / f"{name}.json").write_text(json.dumps(rows))
    print(name, len(rows), flush=True)


def banks():
    archive = DATA / "rirs_noises.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        with part.open("wb") as f, io.BufferedReader(Resuming(NOISES), 1 << 22) as source:
            while block := source.read(1 << 22):
                f.write(block)
        part.rename(archive)
    with zipfile.ZipFile(archive) as z:
        names = [p for p in z.namelist() if p.endswith(".wav")]
        noises = np.random.default_rng(1221).permutation(sorted(p for p in names if "pointsource_noises/" in p))
        for split in ("train", "dev"):
            keep = [p for i, p in enumerate(noises) if (i % 10 != 0) == (split == "train")]
            clips = [pcm(z.read(p))[: 40 * RATE] for p in keep]
            pack(f"noise-{split}", [c for c in clips if len(c) > 1600 and np.abs(c).max() > 60])
        rooms = np.random.default_rng(16).permutation(sorted(p for p in names if "simulated_rirs/" in p))
        for split, keep in (("train", np.r_[rooms[:512], rooms[608:2608]]), ("dev", rooms[512:608])):
            tails = []
            for p in keep:
                ir = pcm(z.read(p)).astype("float32")
                peak = int(np.argmax(np.abs(ir)))
                tail = ir[peak : peak + 8000].copy()
                tail[0] = 0
                if len(tail) > 500 and np.abs(tail).max() > 1:
                    tails.append(np.rint(tail / np.abs(tail).max() * 32000))
            pack(f"rooms-{split}", tails)


def speech(f, part, minutes, prefix="", skip=(), readers=None, at=0):
    """Append up to `minutes` from every reader of one LibriSpeech part. Returns rows of [reader, start, length, text]."""
    rows, used, text = [], {}, {}
    with tarfile.open(fileobj=io.BufferedReader(Resuming(LIBRISPEECH.format(part)), 1 << 22), mode="r|gz") as tar:
        for m in tar:
            if m.name.endswith(".trans.txt"):
                text.update(line.split(" ", 1) for line in tar.extractfile(m).read().decode().splitlines())
            if not m.name.endswith(".flac"):
                continue
            name = Path(m.name).stem
            who = name.split("-", 1)[0]
            if who in skip or used.get(who, 0) >= minutes * 60 * RATE:
                continue
            if readers and who not in used and len(used) == readers:
                break
            x = pcm(tar.extractfile(m).read())
            f.write(x.astype("<i2").tobytes())
            rows.append([prefix + who, at, len(x), name])
            at += len(x)
            if who not in used and len(used) % 50 == 49:
                print(part, len(used) + 1, "readers", flush=True)
            used[who] = used.get(who, 0) + len(x)
    print(part, len(used), "readers", round(sum(used.values()) / RATE / 3600, 1), "h", flush=True)
    return [[w, a, n, text.get(name, "")] for w, a, n, name in rows], at


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("banks", "train", "test"))
    p.add_argument("--part", default="train-clean-360", help="test: which LibriSpeech part")
    p.add_argument("--readers", type=int, help="stop after this many readers of a part")
    p.add_argument("--minutes", type=float, default=4, help="test: minutes per reader")
    p.add_argument("--name", default="test", help="test: name of the packed set")
    p.add_argument("--avoid", nargs="*", default=[], help="test: other packed sets whose readers must not return")
    a = p.parse_args()
    PACKED.mkdir(parents=True, exist_ok=True)
    if a.what == "banks":
        return banks()
    name = "train" if a.what == "train" else a.name
    seen = set()
    if a.what == "test":
        for other in ["train", *a.avoid]:
            seen |= {r[0].lstrip("co") for r in json.loads((PACKED / f"speech-{other}.json").read_text())}
    with (PACKED / f"speech-{name}.i16").open("wb") as f:
        if a.what == "train":
            rows, at = speech(f, "train-clean-100", 10, "c", readers=a.readers)
            rows += speech(f, "train-other-500", 5, "o", readers=a.readers, at=at)[0]
        else:
            rows, _ = speech(f, a.part, a.minutes, skip=seen, readers=a.readers)
            rows = [r for r in rows if r[3]]
    (PACKED / f"speech-{name}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
