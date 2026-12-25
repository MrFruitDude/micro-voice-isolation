"""Does a speech recognizer hear the caller better with a filter in front of it?

    score.py table results/heldout-800.csv
    score.py run data/calls --asr 'python benchmark/asr_whisper.py' --out mine.csv \\
        --filter micro-64='target/release/micro weights/micro-64.nfw'

A filter reads mono 16 kHz PCM16 on stdin and writes the same number of samples on stdout.
The recognizer reads one WAV path per line on stdin and writes one line of text for each, in the same order.

Word error = wrong + missed + extra words, over the caller's words, after Whisper's English text normalizer, without hums.
`extra` is mostly other people's speech. Each filter is paired with --vs call by call, and the 95% interval
resamples the CSV's `group`: a call, a recording session or a speaker. It does so within each kind of call, unless a
group appears in several kinds.
"""

import argparse
import csv
import json
import re
import shlex
import subprocess
import tempfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FIELDS = ["call", "kind", "group", "filter", "words", "heard", "wrong", "missed", "extra"]


def table(rows, vs="none", seed=7):
    calls = list(dict.fromkeys((r["call"], r["kind"], r["group"]) for r in rows))
    by = defaultdict(dict)
    for r in rows:
        by[r["filter"]][r["call"]] = [float(r[k]) for k in FIELDS[4:]]
    scores = {f: np.array([v[c] for c, _, _ in calls]) for f, v in by.items()}
    kinds, order = np.array([k for _, k, _ in calls]), list(dict.fromkeys(k for _, k, _ in calls))
    names = sorted({g for _, _, g in calls})
    where = np.array([names.index(g) for _, _, g in calls])
    rng = np.random.default_rng(seed)
    pools = [np.array(sorted({where[i] for i in np.flatnonzero(kinds == k)})) for k in order]
    if sum(map(len, pools)) > len(names):  # a group is in two kinds of call: draw it once, with all its calls
        pools = [np.arange(len(names))]
    picks = np.concatenate([rng.choice(p, (10000, len(p))) for p in pools], axis=1)
    print(f"{len(calls)} calls, {int(next(iter(scores.values()))[:, 0].sum())} words. Numbers are % of the caller's words.")
    print(f"{'':12}{'error':>7}{'wrong':>7}{'missed':>7}{'extra':>7} | " + " ".join(f"{k:>6}" for k in order) + f" | error against {vs}")
    for name, t in sorted(scores.items(), key=lambda kv: kv[1][:, 2:].sum()):
        n, bad = t[:, 0], t[:, 2:].sum(1)
        line = f"{name:12}" + "".join(f"{100 * v.sum() / n.sum():7.2f}" for v in (bad, t[:, 2], t[:, 3], t[:, 4])) + " | "
        line += " ".join(f"{100 * bad[kinds == k].sum() / n[kinds == k].sum():6.1f}" for k in order)
        if vs in scores and name != vs:
            d = bad - scores[vs][:, 2:].sum(1)
            a, b = (np.bincount(where, v, len(names))[picks].sum(1) for v in (d, n))
            lo, hi = np.quantile(100 * a / b, [0.025, 0.975])
            line += f" | {100 * d.sum() / n.sum():+.2f} [{lo:+.2f}, {hi:+.2f}]"
        print(line)


def render(command, path, out):
    import soundfile as sf
    import soxr

    x, rate = sf.read(path, dtype="float32")
    if command:
        x = soxr.resample(x, rate, 16000)
        raw = (np.clip(x, -1, 1) * 32767).round().astype("<i2").tobytes()
        done = subprocess.run(command, input=raw, capture_output=True, check=True).stdout
        if len(done) != len(raw):
            raise SystemExit(f"{command[0]}: {len(done) // 2} samples out, {len(raw) // 2} in")
        x, rate = np.frombuffer(done, "<i2").astype("float32") / 32768, 16000
    sf.write(out, x, rate, subtype="PCM_16")


def run(a):
    import jiwer
    from whisper_normalizer.english import EnglishTextNormalizer

    whisper = EnglishTextNormalizer()
    # It drops "hmm", "um" and "uh" but keeps "hmmm", "ummm" and "uhhh", so any length goes first.
    norm = lambda text: whisper(re.sub(r"\b(h+m+|m{2,}|u+[mh]+)\b", " ", text, flags=re.I))  # noqa: E731
    calls = json.loads((a.calls / "calls.json").read_text())
    filters = {"none": None, **{n: shlex.split(c) for n, _, c in (f.partition("=") for f in a.filter)}}
    rows = []
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(2) as pool:
        for name, command in filters.items():
            outs = [Path(folder) / f"{name}-{i}.wav" for i in range(len(calls))]
            list(pool.map(lambda co: render(command, a.calls / a.audio / f"{co[0]['key']}.wav", co[1]), zip(calls, outs)))
            heard = subprocess.run(shlex.split(a.asr), input="\n".join(map(str, outs)) + "\n", capture_output=True, text=True, check=True).stdout.splitlines()
            if len(heard) != len(calls):
                raise SystemExit(f"the recognizer wrote {len(heard)} lines for {len(calls)} files")
            for c, text in zip(calls, heard):
                ref, hyp = norm(c["text"]), norm(text)
                n = len(ref.split())
                w = jiwer.process_words(ref, hyp) if hyp else None
                counts = [w.hits, w.substitutions, w.deletions, w.insertions] if w else [0, 0, n, 0]
                rows.append(dict(zip(FIELDS, [c["key"], c["kind"], c["group"], name, n, *counts])))
            print("heard", name, flush=True)
    if a.out:
        with a.out.open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS)
            w.writeheader()
            w.writerows(rows)
    table(rows, a.vs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest="what", required=True)
    t = s.add_parser("table", help="recompute a table from per-call counts")
    t.add_argument("csv", type=Path)
    r = s.add_parser("run", help="filter, recognize and score")
    r.add_argument("calls", type=Path)
    r.add_argument("--asr", required=True)
    r.add_argument("--filter", action="append", default=[], metavar="NAME=COMMAND")
    r.add_argument("--audio", default="room")
    r.add_argument("--out", type=Path)
    for q in (t, r):
        q.add_argument("--vs", default="none")
    a = p.parse_args()
    if a.what == "table":
        with a.csv.open() as f:
            table(list(csv.DictReader(f)), a.vs)
    else:
        run(a)


if __name__ == "__main__":
    main()
