"""The "true structure" reference: fit the settings of the hidden chain's own effects, in their order.

Each task gets five CMA-ES fits of 2,500 evaluations from the default settings; the reference counts the fit
closest to the examples. Writes one row per task and seed.

    python scripts/fit_true_structure.py --tasks data/tasks/speech_test.jsonl --pool speech --out true_structure.csv
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from voxpbe.benchmark import load_tasks
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.dsl import format_program, render
from voxpbe.eval import Judge
from voxpbe.synth import fit_parameters

FIELDS = ("task_id", "seed", "passed", "mrstft", "si_sdr", "example_loss", "evals", "program")
_W = {}


def _init(pool):
    torch.set_num_threads(1)
    _W.update(pool=open_pool(pool), judge=Judge(SR))


def _run(job):
    task, seed, budget = job
    pool, judge, truth = _W["pool"], _W["judge"], task.ground_truth()
    examples = [(x, render(truth, x, SR)) for x in map(pool.audio, task.example_clips)]
    fit = fit_parameters(truth.effects(), examples, SR, budget=budget, seed=task.seed + 10007 * seed)
    hidden = [pool.audio(c) for c in task.hidden_clips]
    v = judge.judge(fit.program, hidden, judge.references(truth, hidden))
    return dict(zip(FIELDS, (task.task_id, seed, int(v.passed), v.mrstft, v.si_sdr, fit.loss, fit.evals,
                             format_program(fit.program))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--pool", choices=POOLS, default="speech")
    ap.add_argument("--budget", type=int, default=2500)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--only", nargs="*", help="run only these task ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    tasks = [t for t in load_tasks(a.tasks) if not a.only or t.task_id in a.only]
    jobs = [(t, s, a.budget) for t in sorted(tasks, key=lambda t: -t.length) for s in a.seeds]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool,)) as ex:
        rows = sorted(ex.map(_run, jobs), key=lambda r: (r["task_id"], r["seed"]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    best = {t.task_id: min((r for r in rows if r["task_id"] == t.task_id), key=lambda r: r["example_loss"]) for t in tasks}
    print(f"best of {len(a.seeds)} fits: {sum(r['passed'] for r in best.values())} of {len(tasks)} tasks -> {a.out}")


if __name__ == "__main__":
    main()
