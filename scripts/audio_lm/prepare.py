"""Audio language models, step 1 of 3: write the audio and the questions each model is given.

For each task the model hears the first example clip before and after the hidden chain and gets one of two questions:
name the effects (a JSON list of the ten names), or write the chain as a program. The two recordings are given as one
clip with a second of silence between them ("concat") or as two audio inputs ("pair"). The controls are clips given
twice, unprocessed; they show how often a model hears effects that are not there.

    python scripts/audio_lm/prepare.py --tasks data/tasks/speech_dev.jsonl --out runs/audio_lm

The models' environments need no Pedalboard: everything rendered is written here as float WAV at 44.1 kHz.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from voxpbe.benchmark import load_tasks
from voxpbe.datasets import POOLS, SR, open_pool
from voxpbe.dsl import GRAMMAR, IDENTITY, canonicalize, describe, format_program, render

GAP = 1.0  # seconds of silence between the two parts of a concat clip

VOCAB_LIST = """- hpf: high-pass filter (reduces the low frequencies)
- lpf: low-pass filter (reduces the high frequencies)
- low_shelf: low-shelf EQ (boosts or cuts everything below a frequency)
- high_shelf: high-shelf EQ (boosts or cuts everything above a frequency)
- peak: peaking EQ (boosts or cuts a band around a frequency)
- compressor: dynamic range compressor
- limiter: limiter (holds the peaks down and adds make-up gain)
- gain: a change of level
- reverb: artificial reverberation
- distortion: distortion (a tanh waveshaper)"""

INTRO = {
    "concat": ("The audio clip has two parts separated by one second of silence. The first part is an original, "
               "unprocessed speech recording. The second part is the same recording after it was passed through "
               "a chain of audio effects."),
    "pair": ("Recording A is an original, unprocessed speech recording. Recording B is the same recording after "
             "it was passed through a chain of audio effects."),
}

CHAIN = ("The chain has 0 to 5 effects (0 means the recording was not changed), each from this list and each used "
         "at most once, except peak, which may appear twice:\n\n" + VOCAB_LIST)

ASK = {
    "effects": ("Listen to both and name the effects that were applied. Reply with a JSON list of effect names from "
                "the list, for example [\"lpf\", \"reverb\"], or [] if the recording was not changed. Reply with "
                "the list only."),
    "program": (f"Write the chain as a program in this language:\n\n{GRAMMAR}\n\nEffects and their parameters (any "
                f"parameter you leave out takes its default):\n\n{describe('core')}\n\nWrite \"identity\" if the "
                "recording was not changed. End your answer with the program alone in a fenced block:\n\n"
                "```dsl\n<program>\n```"),
}


def content(fmt, probe, paths):
    """The user turn as parts, {"text": ...} or {"audio": path}; ask.py turns them into each model's own format."""
    question = f"{INTRO[fmt]}\n\n{CHAIN}\n\n{ASK[probe]}"
    if fmt == "concat":
        return [{"audio": paths["concat"]}, {"text": question}]
    return [{"text": "Recording A:"}, {"audio": paths["dry"]}, {"text": "Recording B:"}, {"audio": paths["wet"]},
            {"text": question}]


def write_audio(folder, name, dry, wet):
    gap = np.zeros(int(GAP * SR), dtype=np.float32)
    paths = {}
    for kind, x in (("dry", dry), ("wet", wet), ("concat", np.concatenate([dry, gap, wet]))):
        paths[kind] = str(folder / f"{name}_{kind}.wav")
        sf.write(paths[kind], x.astype(np.float32), SR, subtype="FLOAT")  # float: a boosted clip may pass 0 dBFS
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--pool", choices=POOLS, default="speech")
    ap.add_argument("--controls", type=int, default=20, help="unprocessed controls, from other tasks' second example")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tasks, pool = load_tasks(a.tasks), open_pool(a.pool)
    folder = a.out.resolve() / "audio"
    folder.mkdir(parents=True, exist_ok=True)
    cases = []
    for t in tasks:
        x, truth = pool.audio(t.example_clips[0]), t.ground_truth()
        cases.append((t.task_id, t.length, t.program, sorted(set(canonicalize(truth).effects())), x,
                      render(truth, x, SR)))
    step = max(1, len(tasks) // max(1, a.controls))
    for i, t in enumerate(tasks[::step][: a.controls]):
        x = pool.audio(t.example_clips[1])
        cases.append((f"control-{i:02d}", 0, format_program(IDENTITY), [], x, x))
    n = 0
    with open(a.out / "items.jsonl", "w") as fh:
        for task_id, length, program, effects, dry, wet in cases:
            paths = write_audio(folder, task_id, dry, wet)
            for fmt in ("concat", "pair"):
                for probe in ("effects", "program"):
                    fh.write(json.dumps({"item_id": f"{task_id}|{probe}|{fmt}", "task_id": task_id, "length": length,
                                         "probe": probe, "fmt": fmt, "truth": program, "truth_effects": effects,
                                         "content": content(fmt, probe, paths)}) + "\n")
                    n += 1
    print(f"{len(tasks)} tasks and {len(cases) - len(tasks)} controls, {n} questions -> {a.out / 'items.jsonl'}")


if __name__ == "__main__":
    main()
