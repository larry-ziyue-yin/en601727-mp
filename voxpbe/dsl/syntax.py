"""The text form of programs: a parser and a printer.

    program ::= "identity" | step { ">" step }
    step    ::= NAME "(" [ arg { "," arg } ] ")"
    arg     ::= NAME "=" NUMBER
    NAME    ::= [a-z_][a-z0-9_]*
    NUMBER  ::= ["+" | "-"] digits ["." digits] [("e" | "E") ["+" | "-"] digits]

Whitespace is ignored. Steps run left to right. Parameters are keyword-only and may be
omitted, in which case they take their defaults. Example:

    hpf(cutoff=100) > compressor(threshold=-24, ratio=4) > peak(freq=3000, gain=4, q=1)

The printer always writes every parameter, in the effect's order, with the shortest
number that reads back exactly, so parse(format_program(p)) == p.
"""
import re

from .program import DSLError, Program, step

GRAMMAR = __doc__.split("\n\n")[1]

_TOKEN = re.compile(r"""
    (?P<ws>\s+)
  | (?P<number>[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<punct>[>(),=])
""", re.VERBOSE)


def _tokens(text):
    pos = 0
    out = []
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            raise DSLError(f"unexpected character {text[pos]!r}", pos)
        kind = m.lastgroup
        if kind != "ws":
            out.append((kind, m.group(), pos))
        pos = m.end()
    out.append(("end", "", len(text)))
    return out


class _Parser:
    def __init__(self, text, clamp):
        self.toks = _tokens(text)
        self.i = 0
        self.clamp = clamp

    def peek(self):
        return self.toks[self.i]

    def take(self, kind, value=None):
        k, v, pos = self.toks[self.i]
        if k != kind or (value is not None and v != value):
            want = repr(value) if value is not None else kind
            got = "end of input" if k == "end" else repr(v)
            raise DSLError(f"expected {want}, found {got}", pos)
        self.i += 1
        return v, pos

    def program(self):
        k, v, _ = self.peek()
        if k == "end" or (k == "name" and v == "identity" and self.toks[self.i + 1][0] == "end"):
            return Program()
        steps = [self.step()]
        while self.peek()[1] == ">":
            self.take("punct", ">")
            steps.append(self.step())
        self.take("end")
        return Program(tuple(steps))

    def step(self):
        name, pos = self.take("name")
        self.take("punct", "(")
        args = {}
        if self.peek()[1] != ")":
            while True:
                key, kpos = self.take("name")
                self.take("punct", "=")
                k, v, vpos = self.peek()
                if k != "number":
                    got = "end of input" if k == "end" else repr(v)
                    raise DSLError(f"expected a number for '{key}', found {got}", vpos)
                self.i += 1
                if key in args:
                    raise DSLError(f"parameter '{key}' is given twice in {name}", kpos)
                args[key] = float(v)
                if self.peek()[1] != ",":
                    break
                self.take("punct", ",")
        self.take("punct", ")")
        return step(name, clamp=self.clamp, pos=pos, **args)


def parse(text, clamp=False):
    """Parse and type-check a program. Raises DSLError with the position of the problem."""
    return _Parser(text, clamp).program()


def _num(v):
    short = f"{v:g}"
    return short if float(short) == v else repr(float(v))


def format_step(s):
    return f"{s.effect}(" + ", ".join(f"{n}={_num(v)}" for n, v in zip(s.spec.param_names, s.values)) + ")"


def format_program(p):
    return " > ".join(format_step(s) for s in p.steps) if p.steps else "identity"
