"""Checks for the language: syntax, canonical forms, rendering."""
import numpy as np
import pytest

from voxpbe.dsl import (GRAMMAR, IDENTITY, VOCAB, DSLError, Program, canonicalize, describe, format_program, parse,
                        render, step, to_pedalboard)

SR = 44100
NOOPS = ("gain(gain=0)", "peak(freq=1000, gain=0)", "low_shelf(gain=0)", "compressor(ratio=1)", "reverb(wet=0, dry=0.5)")


def _random_value(p, rng):
    r = rng.random()
    if r < 0.4:
        return float(rng.choice(p.grid))
    if r < 0.5:
        return p.default
    if p.scale == "log":
        return float(np.exp(rng.uniform(np.log(p.lo), np.log(p.hi))))
    return float(rng.uniform(p.lo, p.hi))


def random_program(rng, tiers=("core",), max_len=6):
    effects = [e for e in VOCAB.values() if e.tier in tiers]
    steps = []
    for _ in range(int(rng.integers(0, max_len + 1))):
        e = effects[int(rng.integers(len(effects)))]
        steps.append(step(e.name, **{p.name: _random_value(p, rng) for p in e.params}))
    return Program(tuple(steps))


def with_gains_and_noops(p, rng):
    """Insert gains and no-op steps so that every canonicalization rule gets exercised."""
    steps = list(p.steps)
    for _ in range(int(rng.integers(0, 3))):
        steps.insert(int(rng.integers(0, len(steps) + 1)), step("gain", gain=float(rng.choice([-6, -3, 3, 6]))))
    if rng.random() < 0.5:
        steps.insert(int(rng.integers(0, len(steps) + 1)), parse(str(rng.choice(NOOPS))).steps[0])
    return Program(tuple(steps))


def speechlike(seconds=2.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    env = (0.5 * (1 + np.sin(2 * np.pi * 3 * t))) ** 2
    x = env * (0.3 * np.sin(2 * np.pi * 180 * t) + 0.1 * rng.standard_normal(t.size))
    return np.concatenate([x, np.zeros(SR // 2)]).astype(np.float32)


# ---------------------------------------------------------------- vocabulary and syntax

def test_vocabulary_is_consistent():
    for e in VOCAB.values():
        for p in e.params:
            assert p.lo <= p.default <= p.hi, (e.name, p.name)
            assert all(p.lo <= v <= p.hi for v in p.grid), (e.name, p.name)
            assert p.scale in ("lin", "log") and (p.scale == "lin" or p.lo > 0), (e.name, p.name)
    assert "compressor" in describe() and "delay" not in describe()
    assert "program ::=" in GRAMMAR


def test_print_then_parse_returns_the_same_program():
    rng = np.random.default_rng(0)
    for _ in range(500):
        p = random_program(rng, tiers=("core", "time", "extra"))
        assert parse(format_program(p)) == p


def test_defaults_whitespace_and_identity():
    assert parse("hpf()") == Program((step("hpf", cutoff=80),))
    assert parse("") == IDENTITY and parse("identity") == IDENTITY
    assert format_program(IDENTITY) == "identity"
    p = parse(" peak( freq = 3000 , gain=4 )>gain(gain=-6) ")
    assert p.effects() == ("peak", "gain") and p.steps[0]["q"] == 1.0


@pytest.mark.parametrize("text, fragment", [
    ("compresor(threshold=-20)", "Did you mean 'compressor'"),
    ("hpf(cutof=100)", "Did you mean 'cutoff'"),
    ("hpf(cutoff=5)", "out of range [20, 1000] Hz"),
    ("hpf(cutoff=100, cutoff=120)", "given twice"),
    ("hpf(cutoff=100) >", "expected name"),
    ("hpf(cutoff=)", "expected a number"),
    ("hpf(cutoff=100) ; lpf()", "unexpected character"),
])
def test_errors_say_what_is_wrong(text, fragment):
    with pytest.raises(DSLError) as err:
        parse(text)
    assert fragment in str(err.value)


def test_clamp_moves_values_into_range():
    assert parse("hpf(cutoff=5)", clamp=True) == Program((step("hpf", cutoff=20),))


def test_pedalboard_mapping():
    ((cls, kw),) = to_pedalboard(parse("delay(time=250)"))
    assert cls == "Delay" and kw["delay_seconds"] == pytest.approx(0.25)
    ((cls, kw),) = to_pedalboard(parse("reverb()"))
    assert cls == "Reverb" and kw["width"] == 1.0 and kw["dry_level"] == 0.5


# ---------------------------------------------------------------- canonical forms

SAME = [
    ("hpf(cutoff=100) > peak(freq=3000, gain=4)", "peak(freq=3000, gain=4) > hpf(cutoff=100)"),
    ("lpf(cutoff=3400) > gain(gain=-3) > gain(gain=-3)", "gain(gain=-6) > lpf(cutoff=3400)"),
    ("gain(gain=6) > compressor(threshold=-30, ratio=8)", "compressor(threshold=-36, ratio=8) > gain(gain=6)"),
    ("hpf(cutoff=80) > gain(gain=0) > peak(freq=1000, gain=0) > compressor(ratio=1)", "hpf(cutoff=80)"),
    ("reverb(room=0.6, wet=0.3) > peak(freq=3000, gain=5)", "peak(freq=3000, gain=5) > reverb(room=0.6, wet=0.3)"),
    ("gain(gain=20) > gain(gain=10)", "gain(gain=10) > gain(gain=20)"),
]
DIFFERENT = [
    ("compressor(threshold=-24) > peak(freq=3000, gain=4)", "peak(freq=3000, gain=4) > compressor(threshold=-24)"),
    ("gain(gain=6) > distortion(drive=10)", "distortion(drive=10) > gain(gain=6)"),
    ("gain(gain=6) > limiter(threshold=-6)", "limiter(threshold=-12) > gain(gain=6)"),
]


@pytest.mark.parametrize("a, b", SAME)
def test_equivalent_programs_share_a_canonical_form(a, b):
    assert canonicalize(parse(a)) == canonicalize(parse(b))


@pytest.mark.parametrize("a, b", DIFFERENT)
def test_different_programs_keep_different_canonical_forms(a, b):
    assert canonicalize(parse(a)) != canonicalize(parse(b))


def test_canonicalize_is_idempotent():
    rng = np.random.default_rng(1)
    for _ in range(500):
        c = canonicalize(with_gains_and_noops(random_program(rng), rng))
        assert canonicalize(c) == c


@pytest.mark.parametrize("a, b", SAME)
def test_equivalent_examples_render_the_same(a, b):
    x = speechlike()
    y, z = render(parse(a), x, SR), render(parse(b), x, SR)
    assert np.linalg.norm(y - z) / (np.linalg.norm(y) + 1e-12) < 1e-4


def test_canonical_form_renders_the_same_audio():
    rng = np.random.default_rng(2)
    x = speechlike()
    worst = 0.0
    for _ in range(100):
        p = with_gains_and_noops(random_program(rng, max_len=5), rng)
        y, z = render(p, x, SR), render(canonicalize(p), x, SR)
        worst = max(worst, float(np.linalg.norm(y - z) / (np.linalg.norm(y) + 1e-12)))
    assert worst < 1e-3, worst
