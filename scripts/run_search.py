"""Run the structure search on a set of tasks, with no list, a detector's list or the exact list.

    python scripts/run_search.py --tasks data/tasks/speech_test.jsonl --pool speech --seed 0 --out runs/no_list
    python scripts/run_search.py ... --list results/effect_lists/speech.json --out runs/detector
    python scripts/run_search.py ... --list exact --out runs/exact

--list takes a JSON file of task id -> effect names (scripts/detector.py lists writes one), or "exact" for the
task's own effects, an oracle. With a list, a step that stalls on it tries the other effects once.

Writes one JSON per task to <out>/seed<seed>: every climb and step, and the best program within each checkpoint of
the budget with the judge's verdict on the hidden clips. Tasks already there are skipped, so an interrupted run
continues where it stopped; --shard i/n runs every n-th task, to spread a set over several machines.
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from voxpbe.benchmark import load_tasks
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.dsl import parse, render
from voxpbe.eval import Judge, example_config
from voxpbe.synth.struct_search import CORE, search

CHECKPOINTS = (6750, 13500, 27000, 40500, 54000)
_W = {}


def _init(pool):
    torch.set_num_threads(1)
    _W.update(pool=open_pool(pool), judge=Judge(SR), example_judge=Judge(SR, example_config()))


def _run(job):
    task, vocab, seed, budget, path = job
    if path.exists():
        return
    pool, judge, truth = _W["pool"], _W["judge"], task.ground_truth()
    examples = [(x, render(truth, x, SR)) for x in map(pool.audio, task.example_clips)]
    hidden = [pool.audio(c) for c in task.hidden_clips]
    refs = judge.references(truth, hidden)
    kw = {} if vocab is None else {"vocab": vocab, "fallback": CORE}
    res = search(examples, SR, eval_budget=budget, seed=task.seed + 10007 * seed, judge=_W["example_judge"], **kw)
    verdicts, checkpoints = {}, []
    for b, evals, program, loss, matched in res.anytime([c for c in CHECKPOINTS if c < budget] + [budget]):
        if program not in verdicts:
            verdicts[program] = judge.judge(parse(program), hidden, refs)
        v = verdicts[program]
        checkpoints.append({"budget": b, "evals": evals, "program": program, "loss": loss, "matched": matched,
                            "passed": v.passed, "mrstft": v.mrstft, "si_sdr": v.si_sdr})
    rec = {"task_id": task.task_id, "length": task.length, "seed": seed, "budget": budget,
           "list": None if vocab is None else list(vocab), "checkpoints": checkpoints, **res.to_dict()}
    path.write_text(json.dumps(rec, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--pool", choices=POOLS, default="speech")
    ap.add_argument("--list", help="'exact' or a JSON file of task id -> effect names (default: no list)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=int, default=54000, help="CMA-ES evaluations per task")
    ap.add_argument("--only", nargs="*", help="run only these task ids")
    ap.add_argument("--shard", default="0/1", help="i/n: run tasks i, i + n, i + 2n, ...")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    i, n = map(int, a.shard.split("/"))
    tasks = [t for t in load_tasks(a.tasks) if not a.only or t.task_id in a.only][i::n]
    lists = json.loads(Path(a.list).read_text()) if a.list and a.list != "exact" else None

    def vocab(t):
        if not a.list:
            return None
        names = t.ground_truth().effects() if lists is None else lists[t.task_id]
        assert set(names) <= set(CORE), (t.task_id, names)
        return tuple(e for e in CORE if e in names)

    folder = a.out / f"seed{a.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(t, vocab(t), a.seed, a.budget, folder / f"{t.task_id}.json")
            for t in sorted(tasks, key=lambda t: -t.length)]  # long tasks first
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool,)) as ex:
        list(ex.map(_run, jobs))
    recs = [json.loads(j[-1].read_text()) for j in jobs]
    print(f"{sum(r['checkpoints'][-1]['passed'] for r in recs)} of {len(recs)} tasks passed -> {folder}")


if __name__ == "__main__":
    main()
