"""Canonical forms: one representative for programs that are equivalent by construction.

The rewrites are exact for Pedalboard 0.9.26 up to float rounding; tests/test_dsl.py checks them
by rendering random programs.

1. Drop no-op steps: gain of 0 dB, an EQ band with 0 dB gain, a compressor with ratio 1,
   a reverb with no wet signal and unity dry level.
2. Push every gain to the right. A gain commutes with linear time-invariant (LTI) steps,
   and passes through a compressor if the compressor's threshold moves by the same
   amount: gain(g) > compressor(t) == compressor(t - g) > gain(g).
3. Merge adjacent gains.
4. Sort each run of adjacent LTI steps (filters, EQ, reverb) into vocabulary order, then
   by parameter values; a gain at the end of the run stays last.

Equivalences that hold only for some inputs (a limiter that never engages, a reverb too
quiet to hear) are not rewritten here; the judge handles those.
"""
from .effects import VOCAB
from .program import Program, step

_ORDER = {name: i for i, name in enumerate(VOCAB)}
_GAIN_LIMIT = VOCAB["gain"].param("gain").hi
_EPS = 1e-9


def _round(v):
    return round(v, 9) + 0.0  # + 0.0 turns -0.0 into 0.0


def is_noop(s):
    p = s.params()
    if s.effect == "gain":
        return abs(p["gain"]) < _EPS
    if s.effect in ("peak", "low_shelf", "high_shelf"):
        return abs(p["gain"]) < _EPS
    if s.effect == "compressor":
        return abs(p["ratio"] - 1.0) < _EPS
    if s.effect == "reverb":
        return p["wet"] < _EPS and abs(p["dry"] - 0.5) < _EPS
    return False


def _is_lti(s):
    return VOCAB[s.effect].kind == "lti"


def _push_gains(steps):
    """Move gains right through LTI steps and compressors, merging gains that meet."""
    steps = list(steps)
    changed = True
    while changed:
        changed = False
        for i in range(len(steps) - 1):
            a, b = steps[i], steps[i + 1]
            if a.effect != "gain":
                continue
            g = a["gain"]
            if b.effect == "gain":
                # Merge; a sum beyond the gain range is split as (the limit, the remainder).
                total = _round(g + b["gain"])
                head = max(-_GAIN_LIMIT, min(_GAIN_LIMIT, total))
                merged = [step("gain", gain=head)] + ([step("gain", gain=_round(total - head))] if total != head else [])
                if merged != steps[i:i + 2]:
                    steps[i:i + 2] = merged
                    changed = True
                    break
            elif _is_lti(b):
                steps[i], steps[i + 1] = b, a
                changed = True
                break
            elif b.effect == "compressor":
                t = _round(b["threshold"] - g)
                spec = VOCAB["compressor"].param("threshold")
                if spec.lo <= t <= spec.hi:
                    steps[i], steps[i + 1] = b.replace(threshold=t), a
                    changed = True
                    break
    return [s for s in steps if not (s.effect == "gain" and abs(s["gain"]) < _EPS)]


def _sort_lti_runs(steps):
    out, run = [], []

    def flush():
        filters = sorted((s for s in run if s.effect != "gain"), key=lambda s: (_ORDER[s.effect], s.values))
        out.extend(filters + [s for s in run if s.effect == "gain"])
        run.clear()

    for s in steps:
        if _is_lti(s):
            run.append(s)
        else:
            flush()
            out.append(s)
    flush()
    return out


def canonicalize(p):
    steps = [s for s in p.steps if not is_noop(s)]
    steps = _push_gains(steps)
    steps = _sort_lti_runs(steps)
    return Program(tuple(steps))


def equivalent_by_construction(p, q):
    """True if p and q have the same canonical form. False does not mean they sound different."""
    return canonicalize(p) == canonicalize(q)
