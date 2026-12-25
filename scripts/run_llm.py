"""Run a language model with execution feedback on a set of tasks.

    # Claude Sonnet 4.6 on Amazon Bedrock (AWS_BEARER_TOKEN_BEDROCK and AWS_REGION in the environment)
    python scripts/run_llm.py --model us.anthropic.claude-sonnet-4-6 --tasks data/tasks/speech_test.jsonl \
        --out runs/sonnet46
    # an open model behind vLLM (VLLM_BASE_URL in the environment)
    python scripts/run_llm.py --model vllm:Qwen/Qwen3.5-27B --tasks data/tasks/speech_test.jsonl --out runs/qwen35
    python scripts/run_llm.py ... --list results/effect_lists/speech.json --out runs/qwen35_list

--list adds one sentence with a task's likely effects to the first message: a JSON file of task id -> effect names,
or "exact" for the task's own. Writes one JSON per task with every round; finished tasks are skipped. After the
loop has ended, every tuned program is judged on the hidden clips.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from voxpbe.benchmark import load_tasks
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.dsl import parse, render
from voxpbe.eval import Judge
from voxpbe.synth.feedback import FeedbackSolver
from voxpbe.synth.llm import make_llm
from voxpbe.synth.struct_search import CORE

_W = {}


def _init(pool, model, effort, max_tokens):
    torch.set_num_threads(1)
    _W.update(pool=open_pool(pool), judge=Judge(SR), llm=make_llm(model, effort, max_tokens))


def _run(job):
    task, effects, settings, path = job
    if path.exists():
        return
    pool, judge, truth = _W["pool"], _W["judge"], task.ground_truth()
    examples = [(x, render(truth, x, SR)) for x in map(pool.audio, task.example_clips)]
    solver = FeedbackSolver(_W["llm"], SR, rounds=settings["rounds"], token_cap=settings["token_cap"],
                            fit_budget=settings["fit_budget"], seed=task.seed)
    t0 = time.time()
    res = solver.solve(examples, effects)
    rec = {"task_id": task.task_id, "length": task.length, "settings": settings, "list": effects,
           "seconds": time.time() - t0, **res.to_dict()}
    hidden = [pool.audio(c) for c in task.hidden_clips]
    refs = judge.references(truth, hidden)
    for rd in rec["rounds"]:
        if rd["fitted"] is not None:
            v = judge.judge(parse(rd["fitted"]), hidden, refs)
            rd["hidden"] = {"passed": v.passed, "mrstft": v.mrstft, "si_sdr": v.si_sdr}
    best = rec["rounds"][rec["best"]]["hidden"] if rec["best"] is not None else {}
    rec.update(passed=best.get("passed", False), mrstft=best.get("mrstft"), si_sdr=best.get("si_sdr"))
    path.write_text(json.dumps(rec, indent=1) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="a Bedrock model id, or vllm:<Hugging Face repo>")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--pool", choices=POOLS, default="speech")
    ap.add_argument("--list", help="'exact' or a JSON file of task id -> effect names (default: no list)")
    ap.add_argument("--effort", default="low", help="reasoning effort (Bedrock models)")
    ap.add_argument("--max-tokens", type=int, default=16000, help="output tokens per round")
    ap.add_argument("--token-cap", type=int, default=60000, help="stop a task once its output tokens reach this")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--fit-budget", type=int, default=1000, help="CMA-ES evaluations per round")
    ap.add_argument("--only", nargs="*", help="run only these task ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=12, help="tasks solved at the same time")
    a = ap.parse_args()

    settings = {k: getattr(a, k) for k in ("model", "effort", "max_tokens", "token_cap", "rounds", "fit_budget")}
    tasks = [t for t in load_tasks(a.tasks) if not a.only or t.task_id in a.only]
    lists = json.loads(Path(a.list).read_text()) if a.list and a.list != "exact" else None

    def listed(t):
        if not a.list:
            return None
        names = t.ground_truth().effects() if lists is None else lists[t.task_id]
        return [e for e in CORE if e in names]

    a.out.mkdir(parents=True, exist_ok=True)
    jobs = [(t, listed(t), settings, a.out / f"{t.task_id}.json") for t in tasks]
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.pool, a.model, a.effort, a.max_tokens)) as ex:
        list(ex.map(_run, jobs))
    recs = [json.loads(j[-1].read_text()) for j in jobs]
    print(f"{sum(r['passed'] for r in recs)} of {len(recs)} tasks passed -> {a.out}")


if __name__ == "__main__":
    main()
