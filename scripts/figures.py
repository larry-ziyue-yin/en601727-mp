"""Draw the paper's figures of the results from results/numbers.json.

    python scripts/figures.py --out figures      # candidates.pdf and results.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUDGETS = (6750, 13500, 27000, 40500, 54000)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral"],
         "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
         "legend.fontsize": 7.5, "axes.titlesize": 8.5, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
         "ytick.color": MUTED, "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
         "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 0, "axes.spines.top": False,
         "axes.spines.right": False, "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y",
         "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "pdf.fonttype": 42, "savefig.bbox": "tight",
         "savefig.pad_inches": 0.01}


def candidates(N, path):
    """What happens to random chains, by length: kept, a step is absorbed after refitting, a step does nothing."""
    c = N["random chains"]["speech_test"]
    fig, ax = plt.subplots(figsize=(2.62, 1.75))
    x, base = np.arange(5), np.zeros(5)
    for key, color, name in (("kept", BLUE, "kept"),
                             ("absorbed after refitting", ORANGE, "a step is absorbed by the others"),
                             ("does nothing", YELLOW, "a step does nothing as set")):
        share = np.array([100 * c[str(n)][key] / c[str(n)]["drawn"] for n in range(1, 6)])
        ax.bar(x, share, 0.62, bottom=base, color=color, label=name, edgecolor="white", linewidth=1.0)
        for i, h, b in zip(x, share, base):
            if h >= 8:
                ax.text(i, b + h / 2, f"{h:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if key == "kept" else INK)
        base += share
    ax.set_xticks(x, [str(n) for n in range(1, 6)])
    ax.set(xlabel="steps in the drawn chain", ylabel="random chains (%)", ylim=(0, 100), yticks=[0, 25, 50, 75, 100])
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, handlelength=0.9, handleheight=0.9,
              labelspacing=0.2, borderpad=0.1)
    fig.savefig(path)
    plt.close(fig)


def results(N, path):
    """(a) passes against the evaluation budget; (b) passes along the judge's thresholds."""
    passes, along = N["speech"]["passes"], N["speech"]["thresholds"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.5, 2.15), gridspec_kw={"wspace": 0.42})
    kw = dict(mec="white", mew=0.6, clip_on=False)
    searches = [("exact_list", AQUA, "exact list (oracle)", "s"), ("detector_speech", BLUE, "detector's list", "o"),
                ("no_list", ORANGE, "no list", "^")]
    llms = [("llm_qwen35_list", MAGENTA, "Qwen3.5-27B + detector's list", "D"), ("llm_sonnet46", VIOLET, "Sonnet 4.6", "P"),
            ("llm_qwen35", YELLOW, "Qwen3.5-27B", "X")]
    for k, color, name, marker in searches:
        a.plot(np.array(BUDGETS) / 1000, [passes[f"{k}@{q}"]["all"] for q in BUDGETS], color=color, marker=marker, ms=4,
               lw=1.4, label=f"search, {name}", **kw)
    for k, color, name, marker in llms:
        a.plot([5], [passes[k]["all"]], color=color, marker=marker, ms=5, ls="", label=f"LLM, {name}", **kw)
    true = passes["true_structure"]["all"]
    a.axhline(true, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    a.text(55, true + 5, f"true chain, settings refitted: {true:.0f}", ha="right", va="bottom", fontsize=7, color=MUTED)
    a.set_xticks([5, 13.5, 27, 40.5, 54], ["5", "13.5", "27", "40.5", "54"])
    a.set(xlim=(0, 56), xlabel="evaluation budget per task (thousands)", ylabel="tasks passed (of 500)")
    for k, color, name, marker in searches + llms:
        b.plot(range(5), along[k]["all"][:5], color=color, marker=marker, ms=4, lw=1.4, **kw)
    b.axvline(2, color=MUTED, lw=0.8, ls=(0, (4, 3)))
    b.text(2.06, 20, "our judge", fontsize=7, color=MUTED, ha="left", va="bottom")
    b.set_xticks(range(5), [f"{m:g}\n{s:g}" for m, s in zip(along["mrstft"][:5], along["si_sdr"][:5])])
    b.set(xlim=(-0.15, 4.15), xlabel="MR-STFT at most / SI-SDR at least (dB)")
    for ax, title in ((a, "(a) Budget"), (b, "(b) Judge, strict to loose")):
        ax.set(ylim=(0, 500), yticks=[0, 100, 200, 300, 400, 500])
        ax.set_title(title, loc="left", color=INK)
    fig.legend(*a.get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 0.97), ncol=3, frameon=False,
               columnspacing=1.4, handletextpad=0.5, handlelength=1.6, labelspacing=0.3)
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "figures")
    a = ap.parse_args()
    plt.rcParams.update(STYLE)
    N = json.loads((ROOT / "results/numbers.json").read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    candidates(N, a.out / "candidates.pdf")
    results(N, a.out / "results.pdf")
    print(f"candidates.pdf and results.pdf -> {a.out}")


if __name__ == "__main__":
    main()
