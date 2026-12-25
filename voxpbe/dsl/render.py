"""Render programs with Pedalboard."""
import warnings

import pedalboard as pb

from .effects import PEDALBOARD_VERSION

if pb.__version__ != PEDALBOARD_VERSION:
    warnings.warn(f"Pedalboard {pb.__version__} is installed, but the benchmark is defined on "
                  f"{PEDALBOARD_VERSION}; rendered outputs may differ", stacklevel=2)


def to_pedalboard(p):
    """The program as (Pedalboard class name, keyword arguments) pairs."""
    out = []
    for s in p.steps:
        spec = s.spec
        kwargs = {q.pb_name: v * q.pb_factor for q, v in zip(spec.params, s.values)}
        kwargs.update(dict(spec.fixed))
        out.append((spec.pb_class, kwargs))
    return tuple(out)


def render(p, x, sr):
    """Run a mono float32 signal through the program; the output has the same length."""
    if not p.steps:
        return x.copy()
    board = pb.Pedalboard([getattr(pb, name)(**kwargs) for name, kwargs in to_pedalboard(p)])
    return board(x[None, :], sr)[0]
