"""Select the 4-bit gate bias on development meetings, before scoring on different speakers."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def choose(rows):
    keys = {}
    errors = defaultdict(Counter)
    for r in rows:
        name = r["filter"]
        row = keys.setdefault(name, {})
        if r["call"] in row or r["kind"] not in {"voices", "alone"}:
            raise ValueError("Duplicate clip or unexpected kind")
        row[r["call"]] = (r["kind"], r["group"], r["words"])
        errors[name][r["kind"]] += sum(int(r[k]) for k in ("wrong", "missed", "extra"))
    expected = {f"{v}-{h}" for v in ("qat", "strict") for h in (32, 64, 128)}
    if set(keys) != expected or not all(k == keys["qat-32"] for k in keys.values()):
        raise ValueError("All six variants must be scored on the same calls")
    if Counter(k[0] for k in keys["qat-32"].values()) != {"voices": 100, "alone": 15}:
        raise ValueError("Expected the 115 ICSI development clips")
    picked = {}
    for h in (32, 64, 128):
        variants = [f"qat-{h}", f"strict-{h}"]
        solo = errors[variants[0]]["alone"]

        def penalty(name):
            return sum(errors[name].values()) + 2 * max(0, errors[name]["alone"] - solo)

        picked[h] = min(variants, key=penalty)
    return picked


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with args.scores.open() as f:
        choice = choose(csv.DictReader(f))
    print(choice)
    with args.out.open("x") as f:
        json.dump(choice, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
