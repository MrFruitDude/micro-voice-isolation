"""Fine-tune several versions at once on the same calls: train.py PLAN.json

PLAN: {"out": folder, "tracks": folder, "frames": 1250, "batch": 96, "steps": 3000, "lr": 0.002, "seed": 1, "every": 500,
"runs": [{"name": ..., "data": "far,party", "start": "c64.pt", "keep": 4, "far": 1, ...}]}. Runs with the same "data" see the
same calls in the same order. Writes OUT/NAME.pt (averaged weights), OUT/log.txt and OUT/state.pt to go on from.
"""

import copy
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np

BASE = dict(data="", start="c64.pt", keep=4.0, hiss=0.05, label=0.1, far=0.0, near_down=1e-4, pause_down=1e-4, near_cover=0.3, pause_cover=0.3, over=1.0, bits=0, bits_from=0)
MATRICES = ("embed.weight", "a.weight_ih_l0", "a.weight_hh_l0", "b.weight_ih_l0", "b.weight_hh_l0", "out.weight")


def work(queue, folder, names, frames, batch, data, seed, me, start, also, counts):
    """One process making recipes. Batch number b of a data setting is the same whoever makes it."""
    os.environ["OMP_NUM_THREADS"] = "1"
    import recipes

    mix = recipes.Mix.of(recipes.Tracks(folder, names, also=also, counts=counts), frames, data)
    b = start + me
    while True:
        queue.put((b, mix.batch(np.random.default_rng([seed, b]), batch)))
        b += WORKERS


WORKERS = int(os.environ.get("WORKERS", 2))


def main():
    import torch

    import net as N
    import recipes

    plan = json.loads(Path(sys.argv[1]).read_text())
    out = Path(plan["out"])
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.txt").open("a")

    def say(*q):
        print(*q, flush=True)
        print(*q, file=log, flush=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = plan.get("names", ["caller", "other", "dry", "noise", "far", "near", "away", "bump", "floor"])
    tracks = recipes.Tracks(plan["tracks"], names, also=plan.get("also"))
    if dev.type == "cpu":
        store, files = recipes.Disk(tracks), []
    else:
        store, files = torch.empty(tracks.count * recipes.FRAMES, 256, dtype=torch.float16, device=dev), tracks.files
    at = 0
    for path, n in files:
        z = np.memmap(path, "<f2", "r", shape=(n * recipes.FRAMES, 256))
        for a in range(0, len(z), 1 << 20):
            piece = torch.from_numpy(np.array(z[a : a + (1 << 20)]))
            store[at : at + len(piece)] = piece.to(dev)
            at += len(piece)
    say("tracks", tracks.count, "on", dev)
    sets = {}
    for s in plan.get("sets", ["V", "P"]):
        x = torch.from_numpy(np.fromfile(Path(plan.get("home", plan["tracks"])) / f"{s}.f16", "<f2").reshape(-1, 1250, 104).astype("float32")).to(dev)
        sets[s] = (x[..., :80], x[..., 80:], N.targets(x[:, 1:, 80:]))
    runs, steps = [dict(BASE, **{k: v for k, v in plan.items() if k in ("steps", "lr")}, **r) for r in plan["runs"]], plan["steps"]
    for r in runs:
        state = torch.load(Path(plan.get("home", plan["tracks"])) / r["start"], weights_only=True)
        torch.manual_seed(plan["seed"])
        r["net"] = N.SmallNet(len(state["embed.bias"]), state["embed.weight"].shape[1]).to(dev)
        r["net"].load_state_dict(state)
        r["ema"] = copy.deepcopy(r["net"])
        r["opt"] = torch.optim.AdamW(r["net"].parameters(), r["lr"], weight_decay=1e-4, betas=(0.9, 0.98))
        r["seen"] = []
    first = 0
    if (out / "state.pt").exists():
        state = torch.load(out / "state.pt", weights_only=False)
        first = state["step"]
        for r in runs:
            for k in ("net", "ema", "opt"):
                r[k].load_state_dict(state[r["name"]][k])
        say("going on from step", first)
    datas, ctx, queues = list(dict.fromkeys(r["data"] for r in runs)), mp.get_context("spawn"), {}
    for d in datas:
        queues[d] = [ctx.Queue(3) for _ in range(WORKERS)]
        for w, q in enumerate(queues[d]):
            ctx.Process(target=work, args=(q, plan["tracks"], names, plan["frames"], plan["batch"], d, plan["seed"], w, first, plan.get("also"), {k: len(v[2]) for k, v in tracks.t.items()}), daemon=True).start()

    def show(step):
        for r in runs:
            if r["net"].embed.in_features > 80:
                say(f"{step:6} {r['name']:14} train {np.mean(r['seen'][-200:]) if r['seen'] else 0:.4f} | not judged on V and P, which lack its fine inputs")
                continue
            line = f"{step:6} {r['name']:14} train {np.mean(r['seen'][-200:]) if r['seen'] else 0:.4f}"
            for s, (x, e, t) in sets.items():
                v = torch.cat([N.judge(r["ema"], x[i : i + 60], e[i : i + 60], tuple(q[i : i + 60] for q in t)) for i in range(0, len(x), 60)], 1).mean(1).tolist()
                line += f" | {s} lost {v[0]:.5f} leak {v[1]:.4f} heard {v[2]:.4f}"
            say(line)

    if not first:
        show(0)
    t, waited = time.time(), 0.0
    warm = max(1, min(100, steps // 10))
    for step in range(first + 1, steps + 1):
        lr = min(1, step / warm) * (0.03 + 0.97 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        for d in datas:
            w = time.time()
            b, batch = queues[d][(step - 1 - first) % WORKERS].get()
            assert b == step - 1, (b, step)
            waited += time.time() - w
            x, e = N.render(store, batch, fine=any(r["net"].embed.in_features > 80 for r in runs))
            known = N.targets(e[:, 1:])
            for r in runs:
                if r["data"] != d:
                    continue
                full = {}
                if r["bits"] and step > r["bits_from"]:
                    top = 2 ** (r["bits"] - 1) - 1
                    for k, p in r["net"].named_parameters():
                        if k in MATRICES:
                            full[k] = p.data.clone()
                            unit = p.data.abs().amax(1, keepdim=True).clamp_min(1e-8) / top
                            p.data.copy_((p.data / unit).round() * unit)
                value = N.objective(r["net"], x[..., : r["net"].embed.in_features], e, r, known)
                r["opt"].param_groups[0]["lr"] = r["lr"] * lr
                r["opt"].zero_grad(set_to_none=True)
                value.backward()
                for k, p in r["net"].named_parameters():
                    if k in full:
                        p.data.copy_(full[k])
                torch.nn.utils.clip_grad_norm_(r["net"].parameters(), 0.5)
                r["opt"].step()
                with torch.no_grad():
                    for p, q in zip(r["ema"].parameters(), r["net"].parameters()):
                        p.lerp_(q, plan.get("ema", 0.01))
                if step % 10 == 0:
                    r["seen"].append(value.item())
        if step % plan["every"] == 0 or step == steps or step == 20:
            say(f"step {step} {time.time() - t:.0f}s, waited for calls {waited:.0f}s")
            show(step)
            for r in runs:
                torch.save({k: v.cpu() for k, v in r["ema"].state_dict().items()}, out / f"{r['name']}.pt")
            part = out / "state.part"
            torch.save(dict(step=step, **{r["name"]: {k: r[k].state_dict() for k in ("net", "ema", "opt")} for r in runs}), part)
            part.rename(out / "state.pt")
    say("finished")


if __name__ == "__main__":
    main()
    for p in mp.active_children():
        p.kill()
    os._exit(0)
