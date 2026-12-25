"""Generate tasks whose every step matters.

Random chains are tried with increasing seeds, so the output is deterministic: for each length, the valid tasks
with the lowest seeds are kept. Seeds of length n start at n * 100000 + --seed-offset, so sets with different
offsets share no task. Next to the tasks, <out>.stats.json counts the rejected chains by reason.

    python scripts/make_tasks.py --pool speech --split test --per-length 100 --seed-offset 75000 --out tasks.jsonl
"""
import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from voxpbe.benchmark import Task, save_tasks, try_make_task
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.eval import Judge

_W = {}


def _init(pool):
    torch.set_num_threads(1)
    _W.update(pool=open_pool(pool), judge=Judge(SR))


def _try(job):
    seed, length, split = job
    task, reason = try_make_task(seed, length, split, _W["pool"], _W["judge"])
    return seed, (task.to_json() if task else None), reason


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pool", choices=POOLS, default="speech")
    ap.add_argument("--split", required=True, help="speech: dev or test; nonspeech: test_sing, test_inst, test_sfx, "
                                                   "dev_sing, dev_inst, dev_sfx")
    ap.add_argument("--lengths", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    ap.add_argument("--per-length", type=int, default=100)
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--max-tries", type=int, default=2000, help="give up on a length after this many chains")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()

    tasks, stats = [], {}
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool,)) as ex:
        for length in a.lengths:
            first = seed = length * 100000 + a.seed_offset
            valid, rejected = {}, {}
            while len(valid) < a.per_length and seed - first < a.max_tries:
                batch = [(s, length, a.split) for s in range(seed, seed + 2 * a.workers)]
                seed += len(batch)
                for s, task, reason in ex.map(_try, batch):
                    if task:
                        valid[s] = task
                    else:
                        rejected[s] = reason
            tasks += [Task.from_json(valid[s]) for s in sorted(valid)[: a.per_length]]
            reasons = dict(Counter(rejected.values()).most_common())
            stats[length] = {"tried": len(valid) + len(rejected), "valid": len(valid), "rejected": reasons}
            print(f"length {length}: {len(valid)} of {len(valid) + len(rejected)} chains valid", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save_tasks(tasks, a.out)
    a.out.with_suffix(".stats.json").write_text(json.dumps(stats, indent=1) + "\n")
    print(f"{len(tasks)} tasks -> {a.out}")


if __name__ == "__main__":
    main()
