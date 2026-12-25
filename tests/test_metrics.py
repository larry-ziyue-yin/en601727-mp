"""Checks for the distance functions."""
import numpy as np

from voxpbe.eval import SI_SDR_CAP, Scorer, si_sdr

SR = 44100


def _speechlike(seed=0, seconds=1.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    envelope = 0.5 * (1 + np.sin(2 * np.pi * 3 * t))
    return (envelope * (0.3 * np.sin(2 * np.pi * 220 * t) + 0.05 * rng.standard_normal(t.size))).astype(np.float32)


def test_identical_signals_are_at_distance_zero():
    x = _speechlike()
    d = Scorer(SR)(x, x.copy())
    assert d["mrstft"] == 0.0
    assert d["si_sdr"] == SI_SDR_CAP
    assert d["mel_db"] == 0.0
    assert d["lufs_diff"] == 0.0


def test_si_sdr_ignores_gain_but_mrstft_does_not():
    x = _speechlike()
    louder = (x * 10 ** (3 / 20)).astype(np.float32)
    assert si_sdr(louder, x) > 90
    assert Scorer(SR).mrstft(louder, x) > 0.05


def test_distances_grow_with_added_noise():
    x = _speechlike()
    rng = np.random.default_rng(1)
    noise = rng.standard_normal(x.size).astype(np.float32)
    scorer = Scorer(SR)
    small = scorer(x + 0.001 * noise, x)
    large = scorer(x + 0.05 * noise, x)
    assert small["mrstft"] < large["mrstft"]
    assert small["si_sdr"] > large["si_sdr"]
