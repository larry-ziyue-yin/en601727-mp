"""Fit the settings of a fixed effect sequence to example pairs with CMA-ES.

Each argument is mapped to [0, 1] on its own scale (log or linear, over the language's full range), CMA-ES
searches that box, and the loss is the fast MR-STFT distance between the candidate's outputs and the processed
examples, averaged over the examples. Given the ground truth's effect sequence this is the "true structure"
reference of the paper; the search and the language-model loop call it on their own structures.
"""
import math
from dataclasses import dataclass

import cma
import numpy as np

from ..dsl import VOCAB, Program, render, step
from ..eval import FastMRSTFT


def _to_unit(p, v):
    if p.scale == "log":
        return math.log(v / p.lo) / math.log(p.hi / p.lo)
    return (v - p.lo) / (p.hi - p.lo)


def _from_unit(p, u):
    u = min(max(u, 0.0), 1.0)
    v = p.lo * (p.hi / p.lo) ** u if p.scale == "log" else p.lo + u * (p.hi - p.lo)
    return min(max(v, p.lo), p.hi)


def encode(program):
    return [_to_unit(p, v) for s in program.steps for p, v in zip(s.spec.params, s.values)]


def decode(effects, u):
    steps, i = [], 0
    for name in effects:
        params = VOCAB[name].params
        steps.append(step(name, **{p.name: _from_unit(p, u[i + k]) for k, p in enumerate(params)}))
        i += len(params)
    return Program(tuple(steps))


@dataclass
class FitResult:
    program: Program
    loss: float
    evals: int


def fit_parameters(effects, examples, sr, budget=400, seed=0, init=None, sigma0=0.25, stds=None):
    """The best program found within `budget` evaluations; examples: list of (dry, processed) arrays.

    init: the starting program (default: every argument at its default). stds: optional multipliers of sigma0, one
    per argument of `effects` in order, so that some arguments are searched more widely than others.
    """
    dist = FastMRSTFT()
    targets = [(x, dist.spectra(y)) for x, y in examples]

    def loss(u):
        prog = decode(effects, u)
        return float(np.mean([dist.distance(render(prog, x, sr), spectra) for x, spectra in targets]))

    if init is None:
        init = Program(tuple(step(name) for name in effects))
    x0 = encode(init)
    if not x0:  # the empty program: nothing to fit
        return FitResult(Program(), loss([]), 1)
    opts = {"bounds": [0, 1], "maxfevals": budget, "seed": seed + 1, "verbose": -9}
    if stds is not None:
        if len(stds) != len(x0):
            raise ValueError(f"stds has {len(stds)} entries for {len(x0)} parameters")
        opts["CMA_stds"] = list(stds) + ([1.0] if len(x0) == 1 else [])
    if len(x0) == 1:  # the cma package needs at least two dimensions; add one that decode ignores
        x0 = x0 + [0.5]
    es = cma.CMAEvolutionStrategy(x0, sigma0, opts)
    best_u, best = list(x0), loss(x0)
    evals = 1
    while not es.stop():
        cands = es.ask()
        vals = [loss(c) for c in cands]
        evals += len(cands)
        es.tell(cands, vals)
        k = int(np.argmin(vals))
        if vals[k] < best:
            best, best_u = vals[k], list(cands[k])
    return FitResult(decode(effects, best_u), best, evals)
