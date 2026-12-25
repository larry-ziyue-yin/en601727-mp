"""Local search over program structure with restarts, optionally guided by a list of likely effects.

One climb starts from the empty program. Each step tries every one-step edit of the current program (delete a
step, insert an effect anywhere, replace a step, move a step), screens each edit with a short CMA-ES fit on the
worst-matching example, warm-started from the current settings, and fits the best few on all examples. The best
one is accepted if it lowers the loss by at least 2%. When the first three full fits do not help, the next ones
follow, up to nine, skipping edits whose new effect does nothing. A climb ends when the examples match or no edit
helps; the search then starts again with a new seed until the budget is spent.

With a list, inserts and replacements add listed effects only (`vocab`). A list can miss an effect, so a step that
stalls on the list tries the effects outside it once (`fallback`) before the climb ends.

Edits that only reorder neighbouring linear time-invariant steps are skipped, since those steps commute. Only the
example pairs are used; the hidden clips never reach the search.
"""
import time
from dataclasses import asdict, dataclass, field

import numpy as np

from ..dsl import VOCAB, Program, format_program, render, step
from ..eval import FastMRSTFT, Judge
from .param_fit import fit_parameters

CORE = tuple(name for name, e in VOCAB.items() if e.tier == "core")


def structure_key(effects):
    """Effects with each run of adjacent LTI steps sorted: equal keys are equal programs up to commuting."""
    out, run = [], []
    for e in effects:
        if VOCAB[e].kind == "lti":
            run.append(e)
        else:
            out += sorted(run) + [e]
            run = []
    return tuple(out + sorted(run))


def neighbours(effects, max_len=7, vocab=CORE):
    """One-step edits as (description, new effects, source index per new position or None for a new step)."""
    n = len(effects)
    idx = list(range(n))
    seen = {structure_key(effects)}

    def emit(desc, positions):
        new = tuple(effects[i] if isinstance(i, int) else i[1] for i in positions)
        key = structure_key(new)
        if key in seen or not new:
            return None
        seen.add(key)
        return desc, new, [i if isinstance(i, int) else None for i in positions]

    out = []
    for i in range(n):
        out.append(emit(f"delete {effects[i]} at {i}", idx[:i] + idx[i + 1:]))
    if n < max_len:
        for i in range(n + 1):
            for e in vocab:
                out.append(emit(f"insert {e} at {i}", idx[:i] + [("new", e)] + idx[i:]))
    for i in range(n):
        for e in vocab:
            if e != effects[i]:
                out.append(emit(f"replace {effects[i]} at {i} by {e}", idx[:i] + [("new", e)] + idx[i + 1:]))
    for i in range(n):
        rest = idx[:i] + idx[i + 1:]
        for j in range(n):
            if j != i:
                out.append(emit(f"move {effects[i]} from {i} to {j}", rest[:j] + [i] + rest[j:]))
    return [o for o in out if o is not None]


def warm_program(program, new_effects, sources):
    """The new structure with each kept step's current values and default values for new steps."""
    return Program(tuple(program.steps[s] if s is not None else step(e) for e, s in zip(new_effects, sources)))


def moved_steps(sources):
    """Positions of kept steps whose order relative to the other kept steps changed (both steps of a swap)."""
    kept = [(p, s) for p, s in enumerate(sources) if s is not None]
    srcs = [s for _, s in kept]
    if srcs == sorted(srcs):
        return set()
    return {p for k, (p, _) in enumerate(kept) if srcs[:k] + srcs[k + 1:] == sorted(srcs[:k] + srcs[k + 1:])}


def screen_sigmas(new_effects, sources, kept_sigma, new_sigma):
    """(sigma0, multipliers per argument or None) for a screening fit: new and moved steps search with new_sigma,
    kept ones with kept_sigma."""
    moved = moved_steps(sources)
    per = [new_sigma if s is None or p in moved else kept_sigma
           for p, (e, s) in enumerate(zip(new_effects, sources)) for _ in VOCAB[e].params]
    sigma0 = max(per)
    return sigma0, (None if min(per) == sigma0 else [v / sigma0 for v in per])


@dataclass
class SearchStep:
    neighbours: int                  # edits screened
    shortlist: list                  # (description, screening loss, full loss, program) of the fully fitted edits
    accepted: str | None
    loss: float
    example_pass: bool
    evals: int                       # evaluations of the whole search so far, at the end of this step
    program: str                     # the current program at the end of this step
    wide: bool = False               # a fallback step: it tried only effects outside the list


@dataclass
class Climb:
    program: Program
    loss: float
    example_pass: bool
    start_loss: float = 0.0
    start_pass: bool = False
    start_program: str = ""
    steps: list = field(default_factory=list)
    evals: int = 0

    def to_dict(self):
        return {"program": format_program(self.program), "loss": self.loss, "example_pass": self.example_pass,
                "start_program": self.start_program, "start_loss": self.start_loss, "start_pass": self.start_pass,
                "steps": [asdict(s) for s in self.steps], "evals": self.evals}


def climb(start, examples, sr, judge=None, vocab=CORE, fallback=None, steps=7, max_len=7, screen_budget=60,
          full_budget=800, top_k=3, max_full=9, min_gain=0.02, kept_sigma=0.01, new_sigma=0.1, full_sigma=0.15,
          eval_budget=None, seed=0):
    """Hill-climb over one-step structure edits from the program `start`. examples: (dry, processed) pairs.

    steps: most accepted edits. eval_budget: stop once this many CMA-ES evaluations have been used (checked before
    each fit, so it may be overrun by one fit).
    """
    judge = judge or Judge(sr)
    dist = FastMRSTFT()
    targets = [(x, dist.spectra(y)) for x, y in examples]

    def loss(prog, which=None):
        sel = targets if which is None else [targets[which]]
        return float(np.mean([dist.distance(render(prog, x, sr), t) for x, t in sel]))

    def passes(prog):
        return judge.compare([render(prog, x, sr) for x, _ in examples], [y for _, y in examples]).passed

    cur, cur_loss, evals = start, loss(start), 0
    ok = passes(cur)
    result = Climb(cur, cur_loss, ok, cur_loss, ok, format_program(cur))

    def spent():
        return eval_budget is not None and evals >= eval_budget

    outside = tuple(e for e in (fallback or ()) if e not in vocab)
    s, wide = 0, False
    while s < steps and not result.example_pass and not spent():
        sd = seed + 50021 * wide
        per_example = [loss(cur, i) for i in range(len(examples))]
        worst = int(np.argmax(per_example))
        if wide:
            edits = [nb for nb in neighbours(cur.effects(), max_len, outside) if None in nb[2]]
        else:
            edits = neighbours(cur.effects(), max_len, vocab)
        screened = []
        for k, (desc, new, src) in enumerate(edits):
            if spent():
                break
            sigma0, stds = screen_sigmas(new, src, kept_sigma, new_sigma)
            fit = fit_parameters(new, [examples[worst]], sr, budget=screen_budget, seed=sd + 1000 * s + k,
                                 init=warm_program(cur, new, src), sigma0=sigma0, stds=stds)
            evals += fit.evals
            inert = False
            if None in src:  # does the new step do anything? Score the edit without it.
                j = src.index(None)
                evals += 1
                without = Program(fit.program.steps[:j] + fit.program.steps[j + 1:])
                inert = loss(without, worst) - fit.loss < min_gain * fit.loss
            screened.append((fit.loss, desc, new, fit.program, inert))
        screened.sort(key=lambda c: c[0])
        # the best top_k edits, then, only while nothing helps, the next ones that are not inert, top_k at a time
        order = screened[:top_k] + [c for c in screened[top_k:] if not c[4]][: max(0, max_full - top_k)]
        shortlist, best = [], None
        for n, (screen_loss, desc, new, prog, _) in enumerate(order):
            improved = best is not None and best[0] < cur_loss * (1 - min_gain)
            if spent() or (n >= top_k and n % top_k == 0 and improved):
                break
            fit = fit_parameters(new, examples, sr, budget=full_budget, seed=sd + 7 * s, init=prog, sigma0=full_sigma)
            evals += fit.evals
            shortlist.append([desc, screen_loss, fit.loss, format_program(fit.program)])
            if best is None or fit.loss < best[0]:
                best = (fit.loss, desc, fit.program)
        accepted = None
        if best is not None and best[0] < cur_loss * (1 - min_gain):
            cur_loss, accepted, cur = best
        ok = passes(cur)
        result.steps.append(SearchStep(len(screened), shortlist, accepted, cur_loss, ok, evals, format_program(cur),
                                       wide))
        result.program, result.loss, result.example_pass = cur, cur_loss, ok
        if accepted is not None:
            s, wide = s + 1, False
        elif outside and not wide:
            wide = True
        else:
            break
    result.evals = evals
    return result


@dataclass
class SearchResult:
    program: Program
    loss: float
    example_pass: bool
    climbs: list                     # step evaluations count from the start of the first climb
    seconds: float
    evals: int

    def to_dict(self):
        return {"program": format_program(self.program), "loss": self.loss, "example_pass": self.example_pass,
                "climbs": [c.to_dict() for c in self.climbs], "seconds": self.seconds, "evals": self.evals}

    def anytime(self, budgets):
        """The best program within each evaluation budget: (budget, evaluations spent, program, loss, matched).
        A program counts from the end of the step that reached it."""
        found, before = [], 0
        for c in self.climbs:
            found.append((before, c.start_program, c.start_loss, c.start_pass))
            found += [(st.evals, st.program, st.loss, st.example_pass) for st in c.steps]
            before += c.evals
        out = []
        for b in budgets:
            best = min((f for f in found if f[0] <= b), key=lambda f: (not f[3], f[2]))
            out.append((b, min(b, self.evals), best[1], best[2], best[3]))
        return out


def search(examples, sr, eval_budget=54000, seed=0, judge=None, **kw):
    """Climb from the empty program, again and again with new seeds, until a climb matches the examples or the
    evaluation budget is used up; returns the best fit to the examples over all climbs. kw goes to climb."""
    t0 = time.time()
    judge = judge or Judge(sr)
    climbs, evals, best = [], 0, None
    while evals < eval_budget:
        res = climb(Program(()), examples, sr, judge, seed=seed + 7919 * len(climbs), eval_budget=eval_budget - evals,
                    **kw)
        for st in res.steps:
            st.evals += evals
        evals += res.evals
        climbs.append(res)
        if best is None or (not res.example_pass, res.loss) < (not best.example_pass, best.loss):
            best = res
        if best.example_pass or res.evals == 0:
            break
    return SearchResult(best.program, best.loss, best.example_pass, climbs, time.time() - t0, evals)
