"""Pack room responses with their direct sound, as measured: rooms.py FOLDER RIRS_NOISES.zip

  air   Aachen Impulse Response database (RWTH, MIT), the measured ones inside OpenSLR 28's zip. RWCP ("research and
        development use only") and REVERB 2014 (no terms found) in the same folder are left out.
  mb    MB-RIRs 1.0 (CC0), expected as FOLDER/rooms-src/mb.gz and src_rec_mb.gz, simulated with walls that absorb each frequency differently
  head  the same rooms heard at a head's left ear from a talker with a mouth's direction

Archives are read as a stream and never unpacked to disk. Writes real-rooms.i16 and real-rooms.json.
"""

import gzip
import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

HERE = Path(sys.argv[1])
ZIP = sys.argv[2]
RATE, LONGEST = 16000, 24000
rows, at = [], 0


def facts(x, d):
    """Decay time from the backward integral, and direct sound against everything after it, in dB."""
    p = np.square(x[d:].astype("float64"))
    s = np.cumsum(p[::-1])[::-1]
    s = 10 * np.log10(s / s[0] + 1e-12)
    a, b = np.argmax(s < -5), np.argmax(s < -25)
    t60 = 3 * (b - a) / RATE if b > a else None
    k = int(0.0025 * RATE)
    direct = np.square(x[max(0, d - k) : d + k].astype("float64")).sum()
    return t60, float(10 * np.log10(direct / max(p[k:].sum(), 1e-12)))


def add(out, x, rate, src, name, room):
    global at
    x = np.asarray(x, "float32")
    if x.ndim > 1:
        x = x[:, 0]
    if rate != RATE:
        x = soxr.resample(x, rate, RATE)
    top = np.abs(x).max()
    if not np.isfinite(top) or top <= 0:
        return
    d = int(np.argmax(np.abs(x) > 0.5 * top))
    x = x[max(0, d - 32) :]
    d = min(d, 32)
    t60, drr = facts(x, d)
    if t60 is None or not 0.05 < t60 < 6:
        return
    # Stop where nothing is left to hear, 60 dB under the whole.
    s = np.cumsum(np.square(x[::-1].astype("float64")))[::-1]
    n = min(LONGEST, int((s > s[0] * 1e-6).sum()))
    x = np.rint(x[:n] / np.abs(x[:n]).max() * 32000).astype("<i2")
    out.write(x.tobytes())
    rows.append(dict(at=at, n=len(x), d=d, src=src, name=name, room=room, t60=round(t60, 3), drr=round(drr, 1)))
    at += len(x)


with (HERE / "real-rooms.i16").open("wb") as out:
    with zipfile.ZipFile(ZIP) as z:
        for p in sorted(z.namelist()):
            m = re.search(r"/air_type1_air_(binaural|phone)_(.+)\.wav$", p)
            if m:
                x, rate = sf.read(io.BytesIO(z.read(p)), dtype="float32", always_2d=True)
                kind, name = m.groups()
                if kind == "phone":  # bt_corridor_hhp, bathroom_hfrp: held at the ear, or lying in front as a loudspeaker
                    room, src = re.sub(r"^bt_|_h\w+$", "", name), "handset" if name.endswith("hhp") else "handsfree"
                else:
                    room, src = re.match(r"[a-z_]*[a-z]", name)[0], "air"
                for c in range(x.shape[1]):
                    add(out, x[:, c], rate, src, f"{name}-{c}", f"air-{room}")
    print("air", len(rows), flush=True)
    for src, name in (("mb", "mb"), ("head", "src_rec_mb")):
        path, before = HERE / "rooms-src" / f"{name}.gz", len(rows)
        try:
            with tarfile.open(fileobj=gzip.open(path), mode="r|") as tar:
                for m in tar:
                    if m.isfile() and m.name.lower().endswith((".wav", ".flac")) and "/._" not in m.name:
                        x, rate = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32")
                        add(out, x, rate, src, Path(m.name).stem, f"mb-{Path(m.name).stem}")
                    elif m.isfile() and len(rows) == before:
                        print("other file", m.name[:80], m.size, flush=True)
        except (EOFError, tarfile.ReadError) as e:  # only the first part of the archive was fetched
            print("end of the part:", type(e).__name__, flush=True)
        print(src, len(rows) - before, flush=True)
(HERE / "real-rooms.json").write_text(json.dumps(rows))
q = lambda s, k: np.quantile([r[k] for r in rows if r["src"] == s], [0.05, 0.25, 0.5, 0.75, 0.95]).round(2)
for s in dict.fromkeys(r["src"] for r in rows):
    print(f"{s:<10} {sum(r['src'] == s for r in rows):5} responses, {len({r['room'] for r in rows if r['src'] == s})} rooms, decay s {q(s, 't60')} direct dB {q(s, 'drr')}")
print(round(at * 2 / 1e6), "MB")
