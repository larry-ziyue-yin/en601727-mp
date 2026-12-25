"""The judge: do two programs behave the same on the hidden clips?

A candidate program passes a task if, averaged over the task's hidden clips, its output is within
tau_mrstft MR-STFT and at least tau_sisdr dB SI-SDR of the ground truth's output.

A synthesizer that decides by the examples when to stop asks for EXAMPLE_MARGIN dB more SI-SDR on
them (example_config), because a program that only just matches three examples can fail the hidden
clips. The hidden clips are always judged at the thresholds themselves.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from ..dsl import render
from .metrics import Scorer, si_sdr


@dataclass(frozen=True)
class JudgeConfig:
    version: str = "0"
    tau_mrstft: float = 0.13
    tau_sisdr: float = 25.7


EXAMPLE_MARGIN = 2.0  # dB; chosen on development tasks


def example_config(margin=EXAMPLE_MARGIN, config=JudgeConfig()):
    """The thresholds for deciding that the examples are matched: SI-SDR `margin` dB above `config`'s."""
    return replace(config, tau_sisdr=config.tau_sisdr + margin)


@dataclass
class Verdict:
    passed: bool
    mrstft: float
    si_sdr: float
    per_clip: list = field(default_factory=list)  # (mrstft, si_sdr) per hidden clip


class Judge:
    def __init__(self, sr, config=JudgeConfig()):
        self.sr = sr
        self.config = config
        self._scorer = Scorer(sr)

    def references(self, program, clips):
        """The ground truth's outputs on the hidden clips; compute once per task and reuse."""
        return [render(program, x, self.sr) for x in clips]

    def compare(self, outputs, references):
        per_clip = [(self._scorer.mrstft(o, r), si_sdr(o, r)) for o, r in zip(outputs, references)]
        m = float(np.mean([p[0] for p in per_clip]))
        s = float(np.mean([p[1] for p in per_clip]))
        return Verdict(m <= self.config.tau_mrstft and s >= self.config.tau_sisdr, m, s, per_clip)

    def judge(self, candidate, clips, references):
        """Render the candidate program on the hidden clips and compare with the references."""
        return self.compare([render(candidate, x, self.sr) for x in clips], references)
