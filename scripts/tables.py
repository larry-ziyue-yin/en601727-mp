"""Recompute the paper's numbers on the two tests from the per-task results in results/.

    python scripts/tables.py        # writes results/numbers.json and results/tables.md

Searches count as the mean of three seeds. Intervals are 95% bootstrap intervals over tasks (10,000 resamples), and
two methods are compared with the exact two-sided sign test over tasks: a task favours the method more of whose
seeds pass it. No audio is needed.
"""
import csv
import json
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from voxpbe.benchmark import load_tasks
from voxpbe.dsl import canonicalize, parse

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BUDGETS = (6750, 13500, 27000, 40500, 54000)
SEARCHES = {"no_list": "Search, no list", "detector_speech": "+ detector trained on speech",
            "detector_nonspeech": "+ detector trained on non-speech", "detector_both": "+ detector trained on both",
            "exact_list": "+ exact list"}
LLMS = {"llm_qwen35": "LLM, Qwen3.5-27B", "llm_sonnet46": "LLM, Sonnet 4.6",
        "llm_qwen35_list": "LLM, Qwen3.5-27B + detector's list"}
NAMES = {**SEARCHES, **LLMS, "true_structure": "True structure"}
THRESHOLDS = ((0.05, 35.0), (0.08, 30.0), (0.13, 25.7), (0.25, 20.0), (0.5, 15.0), (1.0, 10.0), (1.2, 9.0))
CATEGORIES = {"test_sing": "singing", "test_inst": "instruments", "test_sfx": "sound effects"}
# the usual order in a studio: filters, equalizer and gain, then dynamics and distortion, then reverb
USUAL = {**dict.fromkeys(("hpf", "lpf", "low_shelf", "high_shelf", "peak", "gain"), 0),
         **dict.fromkeys(("compressor", "limiter", "distortion"), 1), "reverb": 2}
PAIRS = {
    "speech": [("exact_list", "no_list"), ("detector_speech", "no_list"), ("exact_list", "detector_speech"),
               ("detector_both", "no_list"), ("llm_qwen35_list", "llm_qwen35"), ("llm_sonnet46", "llm_qwen35"),
               ("detector_speech", "llm_sonnet46"), ("no_list", "llm_sonnet46")],
    "nonspeech": [("exact_list", "no_list"), ("detector_speech", "no_list"), ("detector_nonspeech", "no_list"),
                  ("detector_both", "no_list"), ("exact_list", "detector_nonspeech")]}


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def sign_test(a, b):
    n = a + b
    return min(1.0, 2 * sum(comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def structure_match(got, true):
    """same, or how the effects of an accepted program differ from the hidden chain's."""
    if got == true:
        return "same"
    g, t = Counter(got), Counter(true)
    return "other order" if g == t else "fewer steps" if not g - t else "extra steps" if not t - g else "other effects"


class Split:
    """One test: its tasks and, for every method, the share of seeds that pass each task."""

    def __init__(self, name):
        self.name = name
        self.tasks = {t.task_id: t for t in load_tasks(ROOT / f"data/tasks/{name}_test.jsonl")}
        self.ids = sorted(self.tasks)
        self.length = {i: self.tasks[i].length for i in self.ids}
        self.effects = {i: self.tasks[i].ground_truth().effects() for i in self.ids}
        self.runs, self.share = {}, {}
        for m in SEARCHES:
            path = RES / name / f"search_{m}.csv"
            if path.exists():
                self.runs[m] = rows = read(path)
                assert Counter(r["task_id"] for r in rows) == dict.fromkeys(self.ids, 3), path
                for b in BUDGETS:
                    self.share[f"{m}@{b}"] = self.mean(rows, lambda r, b=b: r[f"pass_{b}"] == "1")
                self.share[m] = self.share[f"{m}@{BUDGETS[-1]}"]
                self.share[f"{m}, any seed"] = {i: float(v > 0) for i, v in self.share[m].items()}
        for m in LLMS:
            path = RES / name / f"{m}.csv"
            if path.exists():
                self.runs[m] = read(path)
                self.share[m] = self.mean(self.runs[m], lambda r: r["passed"] == "1")
        self.fits = read(RES / name / "true_structure.csv")
        best = {}
        for r in self.fits:  # the fit closest to the examples
            if r["task_id"] not in best or float(r["example_loss"]) < float(best[r["task_id"]]["example_loss"]):
                best[r["task_id"]] = r
        self.share["true_structure"] = self.mean(best.values(), lambda r: r["passed"] == "1")
        self.resamples = np.random.default_rng(0).integers(0, len(self.ids), size=(10000, len(self.ids)))

    def mean(self, rows, passed):
        got = {i: [] for i in self.ids}
        for r in rows:
            got[r["task_id"]].append(passed(r))
        return {i: sum(v) / len(v) for i, v in got.items()}

    def vector(self, m):
        return np.array([self.share[m][i] for i in self.ids], dtype=float)

    def passes(self, m, ids=None):
        return round(float(sum(self.share[m][i] for i in (self.ids if ids is None else ids))), 2)

    def row(self, m):
        ci = np.percentile(self.vector(m)[self.resamples].sum(1), [2.5, 97.5])
        return {"by_length": [self.passes(m, [i for i in self.ids if self.length[i] == n]) for n in range(1, 6)],
                "all": self.passes(m), "ci": [round(float(q), 1) for q in ci]}

    def compare(self, x, y, ids=None):
        ids = self.ids if ids is None else ids
        a, b = self.share[x], self.share[y]
        up, down = sum(a[i] > b[i] for i in ids), sum(b[i] > a[i] for i in ids)
        return {"passes": [self.passes(x, ids), self.passes(y, ids)], "ahead": [up, down], "p": sign_test(up, down)}

    def gap_closed(self, m):
        """Share of the gap between no list and the exact list that m closes, with its interval."""
        lo, x, hi = (self.vector(k) for k in ("no_list", m, "exact_list"))
        b = (x - lo)[self.resamples].sum(1) / (hi - lo)[self.resamples].sum(1)
        return {"percent": round(100 * float((x - lo).sum() / (hi - lo).sum()), 1),
                "ci": [round(100 * float(q)) for q in np.percentile(b, [2.5, 97.5])]}

    def lists(self, detector):
        """The detector's lists against the true effects, and the search given them where they are complete or not."""
        lists = json.loads((RES / f"effect_lists/{detector}.json").read_text())
        c, found, complete = Counter(), {}, set()
        for i in self.ids:
            got, true = set(lists[i]), set(self.effects[i])
            c += Counter(hit=len(got & true), true=len(true), listed=len(got), wrong=len(got - true))
            if true <= got:
                complete.add(i)
            kind = self.tasks[i].split
            for e in true:
                found.setdefault(kind, {}).setdefault(e, []).append(e in got)
        n = len(self.ids)
        return {"list size": round(c["listed"] / n, 2), "true size": round(c["true"] / n, 2),
                "recall": round(c["hit"] / c["true"], 3), "precision": round(c["hit"] / c["listed"], 3),
                "wrong per task": round(c["wrong"] / n, 2), "tasks missing an effect": n - len(complete),
                "recall by effect": {k: {e: round(float(np.mean(v)), 2) for e, v in sorted(d.items())}
                                     for k, d in sorted(found.items())},
                "complete lists": self.compare(f"detector_{detector}", "no_list", sorted(complete)),
                "incomplete lists": self.compare(f"detector_{detector}", "no_list", sorted(set(self.ids) - complete))}

    def accepted(self, m):
        """Accepted programs whose structure differs from the hidden chain's, as written and in canonical form."""
        k, canonical = Counter(), 0
        for r in self.runs[m]:
            if r["pass_54000"] == "1":
                p, t = parse(r["program"]), self.tasks[r["task_id"]].ground_truth()
                k[structure_match(p.effects(), t.effects())] += 1
                canonical += canonicalize(p).effects() != canonicalize(t).effects()
        n = sum(k.values())
        matched = [r["pass_54000"] == "1" for r in self.runs[m] if r["matched"] == "1"]
        return {"accepted": n, **k, "percent different": round(100 * (1 - k["same"] / n), 1),
                "percent different, canonical": round(100 * canonical / n, 1),
                "runs matching the examples": len(matched), "of these passed": sum(matched)}

    def usual_order(self, methods):
        rank = {i: [USUAL[e] for e in self.effects[i]] for i in self.ids}
        usual = [i for i in self.ids if rank[i] == sorted(rank[i])]
        out = {}
        for name, ids in (("usual order", usual), ("other orders", sorted(set(self.ids) - set(usual)))):
            by = {n: [i for i in ids if self.length[i] == n] for n in range(1, 6)}
            out[name] = {"tasks": [len(v) for v in by.values()],
                         "passes": {m: [self.passes(m, v) for v in by.values()] for m in methods},
                         "exact_list vs no_list": self.compare("exact_list", "no_list", ids),
                         "detector_speech vs no_list": self.compare("detector_speech", "no_list", ids)}
        return out


def llm_runs(s, m):
    rows = s.runs[m]
    mean = lambda k: float(np.mean([float(r[k]) for r in rows]))
    missing, full = [0, 0], [0, 0]  # [passes, tasks] of two or more steps
    for r in rows:
        if s.length[r["task_id"]] > 1:
            got = set(parse(r["program"]).effects()) if r["program"] else set()
            c = missing if set(s.effects[r["task_id"]]) - got else full
            c[0] += r["passed"] == "1"
            c[1] += 1
    return {"evaluations": round(mean("evals")), "rounds": round(mean("rounds"), 2),
            "output tokens": round(mean("output_tokens")), "program lacks an effect": missing,
            "program has every effect": full}


def thresholds(s):
    """Passes, and those with four or five steps, when the same answers are judged with other thresholds."""
    out = {}
    for m in ("no_list", "detector_speech", "exact_list", *LLMS):
        seeds = 3 if m in SEARCHES else 1
        ok = lambda r, t: r["mrstft"] != "" and float(r["mrstft"]) <= t[0] and float(r["si_sdr"]) >= t[1]
        share = [s.mean(s.runs[m], lambda r, t=t: ok(r, t)) for t in THRESHOLDS]
        out[m] = {"seeds": seeds, "all": [round(sum(v.values()), 2) for v in share],
                  "four or five steps": [round(sum(x for i, x in v.items() if s.length[i] >= 4), 2) for v in share]}
        s.share.update({f"{m}, {t[0]:g}/{t[1]:g}": v for t, v in zip(THRESHOLDS, share)})
    for x in ("detector_speech", "exact_list"):
        out[f"{x} vs no_list, p"] = [s.compare(f"{x}, {t[0]:g}/{t[1]:g}", f"no_list, {t[0]:g}/{t[1]:g}")["p"]
                                     for t in THRESHOLDS]
    return out


def numbers():
    N = {}
    for name in ("speech", "nonspeech"):
        s = Split(name)
        methods = [m for m in NAMES if m in s.share]
        searches = [m for m in methods if m in SEARCHES]
        long = [i for i in s.ids if s.length[i] >= 4]
        n = {"tasks": len(s.ids), "passes": {m: s.row(m) for m in s.share},
             "comparisons": {f"{x} vs {y}": s.compare(x, y) for x, y in PAIRS[name]},
             "comparisons, four or five steps": {f"{x} vs {y}": s.compare(x, y, long) for x, y in PAIRS[name]},
             "gap closed": {m: s.gap_closed(m) for m in searches if m.startswith("detector")},
             "evaluations": {m: round(float(np.mean([float(r["evals"]) for r in s.runs[m]]))) for m in searches},
             "core-hours per seed": {m: round(sum(float(r["seconds"]) for r in s.runs[m]) / 3 / 3600) for m in searches},
             "single fits of the true structure": [sum(r["passed"] == "1" for r in s.fits if r["seed"] == str(k))
                                                   for k in range(5)],
             "lists": {m.removeprefix("detector_"): s.lists(m.removeprefix("detector_")) for m in searches
                       if m.startswith("detector")},
             "accepted programs": {m: s.accepted(m) for m in searches}}
        n["comparisons"] |= {f"{x} vs no_list at 27,000": s.compare(f"{x}@27000", "no_list@27000")
                             for x in ("detector_speech", "exact_list")}
        if name == "speech":
            n["language models"] = {m: llm_runs(s, m) for m in LLMS}
            n["thresholds"] = {"mrstft": [t[0] for t in THRESHOLDS], "si_sdr": [t[1] for t in THRESHOLDS]} | thresholds(s)
            n["order"] = s.usual_order(["no_list", "detector_speech", "exact_list", "llm_sonnet46"])
        else:
            by = {v: [i for i in s.ids if s.tasks[i].split == k] for k, v in CATEGORIES.items()}
            n["by category"] = {c: {m: s.passes(m, ids) for m in methods} for c, ids in by.items()}
        N[name] = n
    N["random chains"] = json.loads((RES / "generator_counts.json").read_text())
    return N


def tables(N):
    f = lambda v: f"{v:.1f}".removesuffix(".0")
    L = ["# Results on the two tests", "", "Written by `scripts/tables.py` from the per-task files next to it. Searches: mean of "
         "three seeds at 54,000 evaluations; language models: one run.", ""]
    for name, title in (("speech", "Speech test, 500 tasks (100 per length)"), ("nonspeech", "Non-speech test, 300 tasks (60 per length)")):
        n = N[name]
        L += [f"## {title}", "", "| tasks passed | 1 step | 2 | 3 | 4 | 5 | all | 95% interval |", "|---|---|---|---|---|---|---|---|"]
        for m, label in NAMES.items():
            if m in n["passes"]:
                r = n["passes"][m]
                L.append(f"| {label} | " + " | ".join(map(f, r["by_length"])) + f" | **{f(r['all'])}** | {r['ci'][0]:.0f}–{r['ci'][1]:.0f} |")
        if "by category" in n:
            L += ["", "| tasks passed (of 100) | " + " | ".join(n["by category"]) + " |", "|---" * 4 + "|"]
            L += [f"| {NAMES[m]} | " + " | ".join(f(c[m]) for c in n["by category"].values()) + " |" for m in NAMES if m in n["passes"]]
        L += ["", "| comparison | passes | tasks ahead | p (sign test) |", "|---|---|---|---|"]
        L += [f"| {k} | {f(t['passes'][0])} : {f(t['passes'][1])} | {t['ahead'][0]} : {t['ahead'][1]} | {t['p']:.2g} |"
              for k, t in n["comparisons"].items()]
        L += ["", "| detector trained on | list size | recall | precision | tasks missing an effect | gap to the exact list closed |", "|---|---|---|---|---|---|"]
        for d, q in n["lists"].items():
            g = n["gap closed"][f"detector_{d}"]
            L.append(f"| {d} | {q['list size']:.1f} | {q['recall']:.2f} | {q['precision']:.2f} | {q['tasks missing an effect']} | "
                     f"{g['percent']:.0f}% ({g['ci'][0]} to {g['ci'][1]}) |")
        L.append("")
    t = N["speech"]["thresholds"]
    L += ["## Other thresholds of the judge, speech test", "", "| MR-STFT at most / SI-SDR at least (dB) | "
          + " | ".join(f"{a:g} / {b:g}" for a, b in zip(t["mrstft"], t["si_sdr"])) + " |", "|---" * (len(t["mrstft"]) + 1) + "|"]
    L += [f"| {NAMES[m]} | " + " | ".join(f"{v:.0f}" for v in t[m]["all"]) + " |" for m in NAMES if m in t]
    L += ["", "## What the generator rejects", "", "| set | steps | drawn | kept | a step does nothing | a step is absorbed after refitting |", "|---|---|---|---|---|---|"]
    L += [f"| {k.replace('_', ' ')} | {n} | " + " | ".join(str(v) for v in c.values()) + " |" for k, d in N["random chains"].items() for n, c in d.items()]
    return "\n".join(L) + "\n"


def main():
    N = numbers()
    (RES / "numbers.json").write_text(json.dumps(N, indent=1) + "\n")
    (RES / "tables.md").write_text(tables(N))
    print(tables(N))


if __name__ == "__main__":
    main()
