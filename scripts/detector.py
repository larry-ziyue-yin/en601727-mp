"""The effect detector: make its training tasks, train it, and list the effects of benchmark tasks.

    python scripts/detector.py generate --pool detector_speech --split train --start 0 --count 40000 --out data_dir
    python scripts/detector.py generate --pool detector_speech --split val --start 0 --count 4000 --out data_dir
    python scripts/detector.py train --data data_dir --out models/speech
    python scripts/detector.py lists --model models/speech --tasks data/tasks/speech_test.jsonl --pool speech \
        --out results/effect_lists/speech.json

generate: training tasks drawn as the benchmark draws them (seed s has 1 + s mod 5 steps), each on three clips of
three speakers, from a pool that shares no speaker with the tests. A chain is kept only if its canonical form is not shorter
and the judge tells it from each shorter program on these clips; the refitting test is left out because of its cost.
With --categories (sing inst sfx for the non-speech pool), seed s draws from the split <split>_<category> of
category s mod k. Large counts can be spread over several runs with different --start.

train: binary cross-entropy over the ten effects; the epoch with the lowest validation loss is kept. The threshold
is the grid value with the most expected passes on the validation tasks of four and five steps, under a cost model
fitted to development searches: a complete list with w wrong effects passes (27.0 - 1.65 w) / 40 of the tasks, an
incomplete one 18.3 / 40. Several --data folders train one detector on all of them.
"""
import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from voxpbe.benchmark import load_tasks, sample_program, shorter_match
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.dsl import canonicalize, render
from voxpbe.eval import Judge
from voxpbe.synth.detector import CORE, Detector, labels, load_detector, pair_features, predict

TAGS = {"train": 0, "val": 1}
GRID = (0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)
_W = {}


def _by_speaker(pool, split):
    out = {}
    for c in pool.in_split(split):
        out.setdefault(c.speaker, []).append(c.clip_id)
    return sorted(out.items())


def _init(pool, split=None, categories=()):
    torch.set_num_threads(1)
    pool = open_pool(pool)
    _W.update(pool=pool, judge=Judge(SR), categories=categories)
    if split:
        _W["speakers"] = ([_by_speaker(pool, f"{split}_{c}") for c in categories] if categories
                          else [_by_speaker(pool, split)])


# ------------------------------------------------------------------------------------------------ generate
def _draw(job):
    seed, tag = job
    rng = np.random.default_rng([72, tag, seed, 1] if _W["categories"] else [72, tag, seed])
    length = 1 + seed % 5
    program = canonicalize(sample_program(rng, length))
    if len(program) != length:
        return seed, "canonical form is shorter", None
    spk = _W["speakers"][seed % len(_W["speakers"])]
    ids = [spk[i][1][int(rng.integers(len(spk[i][1])))] for i in rng.choice(len(spk), size=3, replace=False)]
    dry = [_W["pool"].audio(c) for c in ids]
    reason = shorter_match(program, dry, _W["judge"])
    if reason:
        return seed, reason, None
    return seed, None, (length, labels(program), pair_features([(x, render(program, x, SR)) for x in dry], SR))


def generate(a):
    kept, dropped = [], Counter()
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool, a.split, tuple(a.categories))) as ex:
        for seed, reason, item in ex.map(_draw, [(s, TAGS[a.split]) for s in range(a.start, a.start + a.count)],
                                         chunksize=4):
            if item is None:
                dropped[reason.split(":")[0]] += 1
            else:
                kept.append((seed, *item))
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.split}_{a.start}_{a.count}.npz"
    np.savez(path, x=np.stack([k[3] for k in kept]), y=np.stack([k[2] for k in kept]),
             length=np.array([k[1] for k in kept]), ids=np.array([k[0] for k in kept]))
    print(f"{len(kept)} of {a.count} chains kept, dropped {dict(dropped)} -> {path}")


# ------------------------------------------------------------------------------------------------ train
def load(paths):
    """Features, labels and lengths of all files; the features are filled in file by file to save memory."""
    parts = [np.load(p) for p in paths]
    y, length = (np.concatenate([p[k] for p in parts]) for k in ("y", "length"))
    x, start = None, 0
    for p in parts:
        xp = p["x"]
        x = np.empty((len(y), *xp.shape[1:]), xp.dtype) if x is None else x
        x[start:start + len(xp)] = xp
        start += len(xp)
    return x, y, length


def expected_passes(prob, y, length, t):
    """The cost model's share of passes on tasks of four and five steps, per 40 tasks."""
    sel = length >= 4
    listed, true = prob[sel] >= t, y[sel].astype(bool)
    complete, wrong = ~(true & ~listed).any(1), (listed & ~true).sum(1)
    return float(np.where(complete, 27.0 - 1.65 * wrong, 18.3).mean())


def train(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.workers)
    x, y, _ = load([p for d in a.data for p in sorted(d.glob("train_*.npz"))])
    vx, vy, vlen = load([p for d in a.data for p in sorted(d.glob("val_*.npz"))])
    if a.limit:
        x, y = x[:a.limit], y[:a.limit]
    print(f"{len(x)} training tasks, {len(vx)} validation tasks", flush=True)
    net = Detector(a.width, a.time_pool)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    batches = len(x) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * batches, pct_start=0.1)
    lossf = torch.nn.BCEWithLogitsLoss()
    a.out.mkdir(parents=True, exist_ok=True)
    best, log, t0 = None, [], time.time()
    for epoch in range(1, a.epochs + 1):
        net.train()
        order, total = np.random.permutation(len(x)), 0.0
        for i in range(batches):
            idx = np.sort(order[i * a.batch:(i + 1) * a.batch])
            xb = torch.from_numpy(x[idx].astype(np.float32))[:, torch.randperm(3)]
            loss = lossf(net(xb), torch.from_numpy(y[idx].astype(np.float32)))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss)
        p = predict(net, vx)
        val = float(-np.mean(vy * np.log(np.clip(p, 1e-7, 1)) + (1 - vy) * np.log(np.clip(1 - p, 1e-7, 1))))
        log.append({"epoch": epoch, "train_loss": total / batches, "val_loss": val})
        print(f"epoch {epoch}: train loss {total / batches:.4f}, validation loss {val:.4f}, {time.time() - t0:.0f} s",
              flush=True)
        if best is None or val < best[0]:
            best = (val, epoch)
            torch.save(net.state_dict(), a.out / "model.pt")
    net.load_state_dict(torch.load(a.out / "model.pt", weights_only=True))
    p = predict(net, vx)
    curve = {t: expected_passes(p, vy, vlen, t) for t in GRID}
    info = {"width": a.width, "time_pool": a.time_pool, "threshold": max(GRID, key=lambda t: (curve[t], t)),
            "effects": list(CORE), "train_tasks": len(x), "val_tasks": len(vx), "best_epoch": best[1],
            "val_loss": best[0], "epochs": a.epochs, "batch": a.batch, "lr": a.lr, "weight_decay": a.weight_decay,
            "seed": a.seed, "expected_passes_by_threshold": curve, "log": log}
    (a.out / "detector.json").write_text(json.dumps(info, indent=1) + "\n")
    print(f"best epoch {best[1]}, threshold {info['threshold']} -> {a.out}")


# ------------------------------------------------------------------------------------------------ lists
def _features(task):
    truth = task.ground_truth()
    return pair_features([(x, render(truth, x, SR)) for x in map(_W["pool"].audio, task.example_clips)], SR)


def lists(a):
    net, threshold = load_detector(a.model)
    tasks = load_tasks(a.tasks)
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool,)) as ex:
        x = np.stack(list(ex.map(_features, tasks, chunksize=4)))
    prob = predict(net, x)
    out = {t.task_id: [e for e, v in zip(CORE, p) if v >= threshold] for t, p in zip(tasks, prob)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("{\n" + ",\n".join(f" {json.dumps(k)}: {json.dumps(v)}" for k, v in out.items()) + "\n}\n")
    true = {t.task_id: set(t.ground_truth().effects()) for t in tasks}
    hit = sum(len(true[k] & set(v)) for k, v in out.items())
    print(f"{len(out)} lists, recall {hit / sum(map(len, true.values())):.3f}, "
          f"precision {hit / sum(map(len, out.values())):.3f} -> {a.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="mode", required=True)
    g, t, ls = (sub.add_parser(m) for m in ("generate", "train", "lists"))
    for p in (g, t, ls):
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--workers", type=int, default=os.cpu_count())
    g.add_argument("--pool", choices=POOLS, default="detector_speech")
    g.add_argument("--split", choices=list(TAGS), default="train")
    g.add_argument("--start", type=int, default=0, help="first seed")
    g.add_argument("--count", type=int, default=1000, help="seeds to draw (fewer are kept)")
    g.add_argument("--categories", nargs="*", default=[])
    t.add_argument("--data", type=Path, nargs="+", required=True, help="folders with train_*.npz and val_*.npz")
    t.add_argument("--epochs", type=int, default=20)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--lr", type=float, default=2e-3)
    t.add_argument("--weight-decay", type=float, default=1e-4)
    t.add_argument("--width", type=int, default=16)
    t.add_argument("--time-pool", type=int, default=2, help="frames averaged before the convolutions")
    t.add_argument("--limit", type=int, default=0, help="train on the first N tasks only")
    t.add_argument("--seed", type=int, default=0)
    ls.add_argument("--model", type=Path, required=True)
    ls.add_argument("--tasks", type=Path, required=True)
    ls.add_argument("--pool", choices=POOLS, default="speech")
    a = ap.parse_args()
    {"generate": generate, "train": train, "lists": lists}[a.mode](a)


if __name__ == "__main__":
    main()
