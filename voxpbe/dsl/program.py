"""Programs: an ordered chain of steps, each an effect with every parameter set.

Steps and programs are immutable and hashable, so they can be deduplicated and cached.
Constructing a step type-checks it: the effect must exist, parameters must belong to
it, and values must be finite and inside their ranges. Omitted parameters take their
defaults. Errors say what was wrong and what is allowed, since LLMs will read them.
"""
import difflib
import math
from dataclasses import dataclass

from .effects import VOCAB


class DSLError(ValueError):
    """A program that does not parse or does not type-check."""

    def __init__(self, message, pos=None):
        super().__init__(message if pos is None else f"{message} (at character {pos})")
        self.pos = pos


@dataclass(frozen=True)
class Step:
    effect: str
    values: tuple  # one float per parameter, in the effect's parameter order

    @property
    def spec(self):
        return VOCAB[self.effect]

    def __getitem__(self, name):
        return self.values[self.spec.param_names.index(name)]

    def params(self):
        return dict(zip(self.spec.param_names, self.values))

    def replace(self, clamp=False, **changes):
        return step(self.effect, clamp=clamp, **{**self.params(), **changes})


@dataclass(frozen=True)
class Program:
    steps: tuple = ()

    def __len__(self):
        return len(self.steps)

    def __iter__(self):
        return iter(self.steps)

    def __str__(self):
        from .syntax import format_program
        return format_program(self)

    def effects(self):
        return tuple(s.effect for s in self.steps)


def _suggest(name, options):
    close = difflib.get_close_matches(name, options, n=1)
    return f" Did you mean '{close[0]}'?" if close else ""


def step(effect, clamp=False, pos=None, **params):
    """Build a type-checked step. With clamp=True, out-of-range values are moved to the nearest bound."""
    if effect not in VOCAB:
        raise DSLError(f"unknown effect '{effect}'.{_suggest(effect, list(VOCAB))} "
                       f"Effects: {', '.join(VOCAB)}", pos)
    spec = VOCAB[effect]
    for name in params:
        if name not in spec.param_names:
            raise DSLError(f"{effect} has no parameter '{name}'.{_suggest(name, spec.param_names)} "
                           f"Parameters: {', '.join(spec.param_names)}", pos)
    values = []
    for p in spec.params:
        v = float(params.get(p.name, p.default))
        if not math.isfinite(v):
            raise DSLError(f"{effect}.{p.name} must be a finite number, got {v}", pos)
        if not p.lo <= v <= p.hi:
            if not clamp:
                unit = f" {p.unit}" if p.unit else ""
                raise DSLError(f"{effect}.{p.name} = {v:g} is out of range [{p.lo:g}, {p.hi:g}]{unit}", pos)
            v = min(max(v, p.lo), p.hi)
        values.append(v)
    return Step(effect, tuple(values))


def program(*steps):
    return Program(tuple(steps))


IDENTITY = Program()
