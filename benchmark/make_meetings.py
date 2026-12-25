"""Rebuild the real meeting clips of COMPARISON.md: make_meetings.py OUT [--channels N]

Fetches 49 headset channels of the ICSI Meeting Corpus (CC BY 4.0) one after another, cuts the clips listed in
meetings.json and deletes each channel again. Run it again to continue. `--channels 1` tries a single one.

OUT/raw    the clip as recorded, 16 kHz
OUT/room   the clip after Opus at 48 kbit/s. Filters get this one.
OUT/calls.json  what the wearer said, for score.py
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from opus import opus

RATE = 16000
SOURCE = "https://groups.inf.ed.ac.uk/ami/ICSIsignals/SPH"


def fetch(meeting, channel, path):
    """The server refuses clients in a hurry, so wait longer after each refusal."""
    for attempt in range(8):
        time.sleep(8 if not attempt else min(600, 30 * 2**attempt))
        if subprocess.run(["curl", "-sS", "--fail", "-C", "-", "--limit-rate", "2M", "-o", str(path), f"{SOURCE}/{meeting}/{channel}.sph"]).returncode == 0:
            return
    raise SystemExit(f"could not fetch {meeting}/{channel}. Try again later.")


def decode(path):
    head = [line.split(" ", 2) for line in path.open("rb").read(1024).decode("latin-1").split("\n")]
    field = {h[0]: h[2] for h in head if len(h) == 3}
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-"], capture_output=True, check=True).stdout
    x = np.frombuffer(raw, "<i2")
    if len(x) != int(field["sample_count"]) or (int(x.astype(np.int64).sum()) - int(field["sample_checksum"])) & 0xFFFF:
        path.unlink()
        raise SystemExit(f"{path.name} arrived damaged and was deleted. Run this again.")
    return x


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("--channels", type=int)
    a = p.parse_args()
    clips = json.loads((Path(__file__).parent / "meetings.json").read_text())
    for k in ("raw", "room"):
        (a.out / k).mkdir(parents=True, exist_ok=True)
    for meeting, channel in list(dict.fromkeys((c["meeting"], c["channel"]) for c in clips))[: a.channels]:
        mine = [c for c in clips if (c["meeting"], c["channel"]) == (meeting, channel)]
        if all((a.out / "room" / f"{c['key']}.wav").exists() for c in mine):
            continue
        path = a.out / f"{meeting}-{channel}.sph"
        fetch(meeting, channel, path)
        x = decode(path)
        for c in mine:
            raw = a.out / "raw" / f"{c['key']}.wav"
            sf.write(raw, x[round(c["start"] * RATE) : round(c["end"] * RATE)], RATE, subtype="PCM_16")
            opus(raw, a.out / "room" / f"{c['key']}.wav")
        path.unlink()
        print(meeting, channel, len(mine), "clips", flush=True)
    ready = [c for c in clips if (a.out / "room" / f"{c['key']}.wav").exists()]
    (a.out / "calls.json").write_text(json.dumps([{k: c[k] for k in ("key", "kind", "group", "text")} for c in ready], indent=1))
    print(len(ready), "of", len(clips), "clips ready")


if __name__ == "__main__":
    main()
