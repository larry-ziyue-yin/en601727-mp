"""Tasks and the task generator.

A task is a ground-truth program plus clip ids: example clips, which a synthesizer sees together with their
processed versions, and hidden clips, which it never sees. Programs are random chains of distinct effects (a peak
EQ may appear twice) in random order, with settings drawn inside each argument's knob-grid span. Example clips and
hidden clips come from different speakers.

A random chain becomes a task only if every step matters:
1. its canonical form is not shorter;
2. without any one step, and without all of them, it fails the judge on the hidden clips and on the examples;
3. this still holds after the remaining steps have been refitted to the examples, so that no shorter program can
   stand in for it.
"""
import hashlib
import json
from dataclasses import asdict, dataclass

import numpy as np

from ..dsl import PEDALBOARD_VERSION, VOCAB, Program, canonicalize, effects_in, format_program, parse, step
from ..synth.param_fit import fit_parameters

DSL_VERSION = "0"
REFIT_BUDGET, REFIT_SIGMA = 2500, 0.15  # check 3: CMA-ES evaluations and first step size
_POOL = [e.name for e in effects_in("core")] + ["peak"]  # peak may appear twice


@dataclass
class Task:
    task_id: str
    split: str
    length: int
    program: str
    example_clips: list
    hidden_clips: list
    seed: int
    dsl_version: str = DSL_VERSION
    pedalboard_version: str = PEDALBOARD_VERSION
    judge_version: str = "0"
    sha256: str = ""

    def ground_truth(self):
        return parse(self.program)

    def finalize(self):
        self.sha256 = self.checksum()
        return self

    def checksum(self):
        body = {k: v for k, v in asdict(self).items() if k != "sha256"}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def to_json(self):
        return json.dumps(asdict(self), sort_keys=True)

    @classmethod
    def from_json(cls, line):
        return cls(**json.loads(line))


def sample_value(p, rng):
    lo, hi = min(p.grid), max(p.grid)
    if lo == hi:
        return float(lo)
    if p.scale == "log":
        v = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    else:
        v = float(rng.uniform(lo, hi))
    return float(f"{v:.4g}")


def sample_program(rng, length):
    names = [_POOL[i] for i in rng.choice(len(_POOL), size=length, replace=False)]
    steps = []
    for name in names:
        steps.append(step(name, **{p.name: sample_value(p, rng) for p in VOCAB[name].params}))
    return Program(tuple(steps))


def pick_clips(rng, clips, n_examples, n_hidden):
    """Hidden clips from n_hidden distinct speakers (balanced by gender), examples from other speakers."""
    by_speaker = {}
    for c in clips:
        by_speaker.setdefault(c.speaker, []).append(c)
    speakers = {g: sorted(s for s, cs in by_speaker.items() if cs[0].gender == g) for g in ("F", "M")}
    hidden_spk = []
    for g, n in (("F", n_hidden // 2), ("M", n_hidden - n_hidden // 2)):
        hidden_spk += [speakers[g][i] for i in rng.choice(len(speakers[g]), size=n, replace=False)]
    rest = sorted(set(by_speaker) - set(hidden_spk))
    example_spk = [rest[i] for i in rng.choice(len(rest), size=n_examples, replace=False)]

    def one(spk):
        cs = by_speaker[spk]
        return cs[int(rng.integers(len(cs)))].clip_id

    return [one(s) for s in example_spk], [one(s) for s in hidden_spk]


def shorter_programs(program):
    """(dropped effect, program) for each step of `program` dropped in turn, and (None, the empty program) if the
    program has more than one step."""
    out = [(s.effect, Program(program.steps[:i] + program.steps[i + 1:])) for i, s in enumerate(program.steps)]
    if len(program) > 1:
        out.append((None, Program(())))
    return out


def shorter_match(program, clips, judge, where=""):
    """Check 2: the first shorter program that the judge cannot tell from `program` on `clips`, as
    "inert step<where>: <effect>" or "no-op<where>", else None."""
    refs = judge.references(program, clips)
    for dropped, p in shorter_programs(program):
        if judge.judge(p, clips, refs).passed:
            return f"inert step{where}: {dropped}" if dropped else f"no-op{where}"
    return None


def absorbed_step(program, seed, examples, hidden, judge, budget=REFIT_BUDGET):
    """Check 3: drop each step in turn, refit the others to the examples by CMA-ES from their own values, and
    judge the result. The first step whose refitted remainder matches the examples or passes the hidden clips is
    returned as "refit <kind>: <effect>", else None. A one-step program has nothing left to refit."""
    if len(program) < 2:
        return None
    ex_refs, hid_refs = judge.references(program, examples), judge.references(program, hidden)
    for i, (effect, short) in enumerate(shorter_programs(program)[:len(program)]):
        fit = fit_parameters(short.effects(), list(zip(examples, ex_refs)), judge.sr, budget=budget,
                             seed=seed + 101 * i, init=short, sigma0=REFIT_SIGMA)
        on_examples = judge.judge(fit.program, examples, ex_refs).passed
        on_hidden = judge.judge(fit.program, hidden, hid_refs).passed
        if on_examples or on_hidden:
            kind = "redundant" if on_examples and on_hidden else "under-determined" if on_examples else \
                "inert on hidden"
            return f"refit {kind}: {effect}"
    return None


def try_make_task(seed, length, split, pool, judge, n_examples=3, n_hidden=10, refit_check=absorbed_step):
    """(task, None) or (None, why the chain drawn from this seed was rejected)."""
    rng = np.random.default_rng(seed)
    program = canonicalize(sample_program(rng, length))
    if len(program) != length:
        return None, "canonical form is shorter"
    examples, hidden = pick_clips(rng, pool.in_split(split), n_examples, n_hidden)
    ex_audio, hid_audio = [pool.audio(c) for c in examples], [pool.audio(c) for c in hidden]
    reason = (shorter_match(program, hid_audio, judge) or shorter_match(program, ex_audio, judge, " on examples")
              or refit_check(program, seed, ex_audio, hid_audio, judge))
    if reason:
        return None, reason
    task = Task(f"{split}-L{length}-s{seed}", split, length, format_program(program), examples, hidden, seed,
                judge_version=judge.config.version)
    return task.finalize(), None


def load_tasks(path):
    with open(path) as fh:
        return [Task.from_json(line) for line in fh if line.strip()]


def save_tasks(tasks, path):
    with open(path, "w") as fh:
        for t in tasks:
            fh.write(t.to_json() + "\n")
