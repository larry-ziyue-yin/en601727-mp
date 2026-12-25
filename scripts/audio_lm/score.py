"""Audio language models, step 3 of 3: score the replies.

    python scripts/audio_lm/score.py --dir runs/audio_lm --tasks data/tasks/speech_dev.jsonl --out answers.csv
    python scripts/audio_lm/score.py --out results/audio_lm/answers.csv      # tables of answers scored before

Naming the effects: the last JSON list of the answer, after any thinking. A reply with no list names nothing. The
hearing score is the mean over effects of (share named when present - share named when absent): an answer that does
not depend on the audio scores 0 whatever it tends to name, and 1 is perfect. F1 is compared with the best constant
list, the one list with the highest mean F1 on these tasks, chosen with hindsight.

Writing the program: the last fenced block, or the whole answer if it parses. An effect written without parentheses
is read with its default settings. Programs are judged on the hidden clips as written and after CMA-ES has refitted
their settings to the three examples (2,500 evaluations).
"""
import argparse
import csv
import itertools
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from voxpbe.benchmark import load_tasks
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.dsl import DSLError, canonicalize, effects_in, format_program, parse, render
from voxpbe.eval import Judge
from voxpbe.synth import fit_parameters

CORE = [e.name for e in effects_in("core")]
ALIASES = {"highpass": "hpf", "high_pass": "hpf", "high_pass_filter": "hpf", "lowpass": "lpf", "low_pass": "lpf",
           "low_pass_filter": "lpf", "lowshelf": "low_shelf", "highshelf": "high_shelf", "peaking": "peak",
           "peak_eq": "peak", "compression": "compressor", "limiting": "limiter", "reverberation": "reverb",
           "overdrive": "distortion", "saturation": "distortion"}
MODELS = {"afnext": "Audio Flamingo Next", "moss": "MOSS-Audio", "qwen-instruct": "Qwen3-Omni Instruct",
          "qwen-thinking": "Qwen3-Omni Thinking"}
FORMATS = {"concat": "one clip", "pair": "two clips"}
FIELDS = ("model", "fmt", "probe", "task_id", "true_effects", "parsed", "named_effects", "program", "passed",
          "refit_passed")
# An effect name with no "(...)" after it, as in "hpf > reverb(wet=0.4)"; not a part of a number or a setting's name.
BARE_NAME = re.compile(r"(?<![\w.])([a-z_][a-z0-9_]*)\b(?!\s*[(=])")
_W = {}


def answer_part(reply):
    """The reply after the thinking; None if the thinking never ended."""
    if "</think>" in reply:
        return reply.rsplit("</think>", 1)[1]
    return None if "<think>" in reply else reply


def named_effects(answer):
    """The known names in the last list of the answer, or None if there is no list."""
    lists = re.findall(r"\[[^\[\]]*\]", answer or "")
    if not lists:
        return None
    names = (re.sub(r"[\s-]+", "_", n.strip().lower())
             for n in re.findall(r"[A-Za-z][A-Za-z _-]*[A-Za-z]|[A-Za-z]", lists[-1]))
    return {ALIASES.get(n, n) for n in names} & set(CORE)


def program_in(answer):
    blocks = re.findall(r"```(?:dsl)?\s*\n(.*?)```", answer or "", flags=re.S)
    text = " ".join(blocks[-1].split()) if blocks else (answer or "").strip()
    for t in (text, BARE_NAME.sub(r"\1()", text)):
        try:
            return parse(t) if t else None
        except DSLError:
            pass
    return None


def f1(pred, truth):
    return 1.0 if not pred and not truth else 2 * len(pred & truth) / (len(pred) + len(truth))


def _init(pool):
    import torch
    torch.set_num_threads(1)
    _W.update(pool=open_pool(pool), judge=Judge(SR))


def _grade(job):
    task, text = job
    pool, judge, truth, prog = _W["pool"], _W["judge"], task.ground_truth(), parse(text)
    hidden = [pool.audio(c) for c in task.hidden_clips]
    refs = judge.references(truth, hidden)
    passed = refit = judge.judge(prog, hidden, refs).passed
    if len(prog):
        examples = [(x, render(truth, x, SR)) for x in map(pool.audio, task.example_clips)]
        fit = fit_parameters(prog.effects(), examples, SR, budget=2500, seed=task.seed, init=prog)
        refit = judge.judge(fit.program, hidden, refs).passed
    return (task.task_id, text), (int(passed), int(refit))


def score(a):
    """Reads the replies, judges the programs and writes one row per question."""
    items = {it["item_id"]: it for it in map(json.loads, (a.dir / "items.jsonl").open())}
    tasks = {t.task_id: t for t in load_tasks(a.tasks)}
    rows = []
    for m in MODELS:
        path = a.dir / "replies" / f"{m}.jsonl"
        for r in map(json.loads, path.open()) if path.exists() else ():
            it, answer = items[r["item_id"]], answer_part(r["reply"])
            row = dict.fromkeys(FIELDS, "") | {k: it[k] for k in ("fmt", "probe", "task_id")}
            if it["probe"] == "effects":
                got = named_effects(answer)
                named = got or set()
            else:
                got = program_in(answer)
                named = set() if got is None else set(canonicalize(got).effects())
                row["program"] = "" if got is None else format_program(got)
            row.update(model=m, true_effects=" ".join(it["truth_effects"]), parsed=int(got is not None),
                       named_effects=" ".join(sorted(named)))
            rows.append(row)
    todo = sorted({(r["task_id"], r["program"]) for r in rows if r["program"] and r["task_id"] in tasks})
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool,)) as ex:
        grades = dict(ex.map(_grade, [(tasks[t], p) for t, p in todo]))
    for r in rows:
        if (r["task_id"], r["program"]) in grades:
            r["passed"], r["refit_passed"] = grades[(r["task_id"], r["program"])]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def hearing(rows):
    out = []
    for e in CORE:
        there = [e in p for p, t in rows if e in t]
        absent = [e in p for p, t in rows if e not in t]
        if there and absent:
            out.append(np.mean(there) - np.mean(absent))
    return float(np.mean(out))


def tables(path):
    with open(path) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        r["pair"] = (set(r["named_effects"].split()), set(r["true_effects"].split()))
    truths = list({r["task_id"]: r["pair"][1] for r in rows if r["true_effects"]}.values())
    lists = (set(c) for k in range(len(CORE) + 1) for c in itertools.combinations(CORE, k))
    constant = max(lists, key=lambda c: np.mean([f1(c, t) for t in truths]))
    best = np.mean([f1(constant, t) for t in truths])
    print(f"Naming the effects ({len(truths)} tasks; the best constant list has an F1 of {best:.2f})\n")
    print("| model | input | hearing score (95% interval) | F1 | F1 less the constant list's | effects named | controls answered none |\n" + "|---" * 7 + "|")
    rng = np.random.default_rng(1)
    select = lambda m, f, p: ([r for r in rows if (r["model"], r["fmt"], r["probe"]) == (m, f, p) and r["true_effects"]],
                              [r for r in rows if (r["model"], r["fmt"], r["probe"]) == (m, f, p) and not r["true_effects"]])
    for m, f in itertools.product(MODELS, FORMATS):
        real, controls = select(m, f, "effects")
        if real:
            pairs = [r["pair"] for r in real]
            gain = np.array([f1(p, t) - f1(constant, t) for p, t in pairs])
            glo, ghi = np.percentile(gain[rng.integers(0, len(gain), (10000, len(gain)))].mean(1), [2.5, 97.5])
            boot = [hearing([pairs[i] for i in rng.integers(0, len(pairs), len(pairs))]) for _ in range(2000)]
            lo, hi = np.percentile(boot, [2.5, 97.5])
            none = sum(r["parsed"] == "1" and not r["named_effects"] for r in controls)
            print(f"| {MODELS[m]} | {FORMATS[f]} | {hearing(pairs):.2f} ({lo:.2f}, {hi:.2f}) | "
                  f"{np.mean([f1(*p) for p in pairs]):.2f} | {gain.mean():.2f} ({glo:.2f}, {ghi:.2f}) | "
                  f"{np.mean([len(p) for p, _ in pairs]):.1f} | {none} of {len(controls)} |")
    print("\nWriting the program\n\n| model | input | programs that parse | tasks passed | after refitting |\n" + "|---" * 5 + "|")
    for m, f in itertools.product(MODELS, FORMATS):
        real, _ = select(m, f, "program")
        if real:
            print(f"| {MODELS[m]} | {FORMATS[f]} | " + " | ".join(
                f"{sum(r[k] == '1' for r in real)} of {len(real)}" for k in ("parsed", "passed", "refit_passed")) + " |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", type=Path, help="the folder of prepare.py and ask.py; without it, --out is only read")
    ap.add_argument("--tasks", type=Path, default=Path("data/tasks/speech_dev.jsonl"))
    ap.add_argument("--pool", choices=POOLS, default="speech")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    if a.dir:
        score(a)
    tables(a.out)


if __name__ == "__main__":
    main()
