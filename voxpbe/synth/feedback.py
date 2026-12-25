"""The language-model loop: write a program, tune its settings, read how the output differs, revise.

Each program's settings are tuned on the examples by CMA-ES, starting from the model's own values. The model then
reads the judge's two distances on every example and, for the worst-matching one (the counterexample), the
measurements of its tuned program's output and the band levels that are still off. The loop stops once the tuned
program matches every example, or after a fixed number of rounds, and returns the matching program or else the one
with the lowest MR-STFT on the examples. Hidden clips never reach it.
"""
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import pyloudnorm

from ..dsl import DSLError, format_program, parse, render
from ..eval import Judge, example_config
from .descriptors import band_difference, describe_pair
from .llm import BASE, build_user_message, extract_program
from .param_fit import fit_parameters


def system_prompt(rounds, config, fit_budget):
    scores = (f"the MR-STFT distance (lower is closer; a match needs at most {config.tau_mrstft} on average) and SI-SDR "
              f"(higher is closer; a match needs at least {config.tau_sisdr} dB on average)")
    return BASE + f"""

You have up to {rounds} rounds. After each program you write, its parameters are tuned automatically \
on the example recordings ({fit_budget} trials of an optimizer, starting from your values), and you get back the tuned \
program and how its output compares with the processed recordings: {scores}, and measurements of the tuned output on \
the worst-matching example. Your main job is the structure: which effects, in which order. If the tuned program still \
does not match, change the structure; your parameter values serve as starting points. Start with a reasonable guess \
rather than long hand calculations. End every answer with the program alone in a fenced block:

```dsl
<program>
```"""


@dataclass
class Round:
    reply: str
    thinking: str
    program_text: str | None
    program: str | None              # the parsed program
    error: str | None                # API error, missing program or parse error
    input_tokens: int
    output_tokens: int
    stop_reason: str
    seconds: float
    fitted: str | None = None        # the program after tuning; this is what was scored
    fit_evals: int = 0
    example_mrstft: float | None = None
    example_sisdr: float | None = None
    example_pass: bool = False
    feedback: str | None = None      # the message sent after this round, if any


@dataclass
class LoopResult:
    rounds: list
    best: int | None                 # index of the returned round
    stopped: str                     # example_pass, rounds, token_cap, api_error

    @property
    def program(self):
        """Text of the program the loop returns."""
        return None if self.best is None else self.rounds[self.best].fitted

    def to_dict(self):
        return {"rounds": [asdict(r) for r in self.rounds], "best": self.best, "stopped": self.stopped,
                "program": self.program}


def best_round(rounds):
    """The round to return: one that matches the examples, else the lowest example MR-STFT."""
    scored = [i for i, rd in enumerate(rounds) if rd.example_mrstft is not None]
    return min(scored, key=lambda i: (not rounds[i].example_pass, rounds[i].example_mrstft)) if scored else None


class FeedbackSolver:
    def __init__(self, llm, sr, rounds=5, token_cap=60000, config=None, fit_budget=1000, seed=0):
        self.llm, self.sr, self.rounds, self.token_cap = llm, sr, rounds, token_cap
        self.config = config or example_config()
        self.fit_budget, self.seed = fit_budget, seed
        self.judge = Judge(sr, self.config)
        self.meter = pyloudnorm.Meter(sr)
        self.system = system_prompt(rounds, self.config, fit_budget)

    def first_message(self, examples, effects=None):
        """effects: a list of effect names to tell the model, or None."""
        return build_user_message([describe_pair(x, y, self.sr) for x, y in examples], effects)

    def _feedback(self, r, prog, fitted, examples, outputs, verdict):
        k = int(np.argmax([m for m, _ in verdict.per_clip]))
        x, y = examples[k]
        lines = [f"Round {r} of {self.rounds}. Your program: `{format_program(prog)}`", "",
                 f"After tuning its parameters on the examples: `{format_program(fitted)}`", "",
                 "The tuned program's output on the examples, compared with the processed recordings:"]
        lines += [f"- Example {i + 1}: MR-STFT {m:.3f}, SI-SDR {s:.1f} dB" for i, (m, s) in enumerate(verdict.per_clip)]
        lines += [f"Average: MR-STFT {verdict.mrstft:.3f} (a match needs at most {self.config.tau_mrstft}), "
                  f"SI-SDR {verdict.si_sdr:.1f} dB (a match needs at least {self.config.tau_sisdr} dB).", "",
                  f"Worst match: Example {k + 1}. Measurements of the dry recording against the tuned program's output "
                  f"(compare with Example {k + 1} above):", describe_pair(x, outputs[k], self.sr), ""]
        centres, diff = band_difference(outputs[k], y, self.sr)
        loud = self.meter.integrated_loudness(outputs[k]) - self.meter.integrated_loudness(y)
        lines += [f"The tuned output minus the processed recording on Example {k + 1}: loudness {loud:+.1f} dB; band "
                  "levels (band centre: dB): " + ", ".join(f"{c:.0f} Hz: {v:+.1f}" for c, v in zip(centres, diff)), "",
                  f"Revise the program ({self.rounds - r} rounds left). End with the program alone in a fenced block."]
        return "\n".join(lines)

    def solve(self, examples, effects=None):
        """examples: list of (dry, processed) arrays. Returns a LoopResult."""
        messages = [{"role": "user", "content": self.first_message(examples, effects)}]
        targets = [y for _, y in examples]
        rounds, out_tokens, stopped = [], 0, "rounds"
        for r in range(1, self.rounds + 1):
            rep = self.llm.chat(self.system, messages)
            out_tokens += rep.output_tokens
            text = extract_program(rep.text) if rep.stop_reason not in ("refusal", "error") else None
            rd = Round(rep.text, rep.thinking, text, None, rep.error, rep.input_tokens, rep.output_tokens,
                       rep.stop_reason, rep.seconds)
            rounds.append(rd)
            if rep.error:
                stopped = "api_error"
                break
            messages.append({"role": "assistant", "content": rep.text.strip() or
                             "(No answer: the reply ran out of tokens while thinking.)"})
            if text is None:
                rd.error = "no program in the reply"
                fb = (f"Round {r} of {self.rounds}: your reply ended before a program block. Give your best program "
                      f"now ({self.rounds - r} rounds left); you can refine it after the feedback.")
            else:
                try:
                    prog = parse(text)
                except DSLError as e:
                    rd.error = f"parse error: {e}"
                    fb = (f"Round {r} of {self.rounds}: the program could not be parsed: {e}. Fix it "
                          f"({self.rounds - r} rounds left).")
                else:
                    fit = fit_parameters(prog.effects(), examples, self.sr, budget=self.fit_budget,
                                         seed=self.seed + r, init=prog)
                    outputs = [render(fit.program, x, self.sr) for x, _ in examples]
                    v = self.judge.compare(outputs, targets)
                    rd.program, rd.fitted, rd.fit_evals = format_program(prog), format_program(fit.program), fit.evals
                    rd.example_mrstft, rd.example_sisdr, rd.example_pass = v.mrstft, v.si_sdr, v.passed
                    if v.passed:
                        stopped = "example_pass"
                        break
                    fb = self._feedback(r, prog, fit.program, examples, outputs, v)
            if r == self.rounds:
                break
            if self.token_cap and out_tokens >= self.token_cap:
                stopped = "token_cap"
                break
            rd.feedback = fb
            messages.append({"role": "user", "content": fb})
        return LoopResult(rounds, best_round(rounds), stopped)
