# VoxPBE: Programming by Example for Audio Effect Chains

Given a few recordings before and after an unknown chain of audio effects, write the chain as a program that does the same to recordings it has not seen.

```
hpf(cutoff=120) > compressor(threshold=-24, ratio=4) > reverb(room=0.6, wet=0.2)
```

This repository holds the benchmark, the synthesizers and the results of the final project of Ziyue Yin for EN.601.727 Machine Programming (Johns Hopkins University, Fall 2026):

| | |
|---|---|
| Report | [docs/report.pdf](docs/report.pdf) |
| Proposal | [docs/proposal.md](docs/proposal.md) |
| Slides | [docs/slides.pdf](docs/slides.pdf) |

## The benchmark

A program is a chain of up to five of ten effects (high-pass and low-pass filter, low and high shelf, peaking equalizer, compressor, limiter, gain, reverb, distortion), rendered with [Pedalboard](https://github.com/spotify/pedalboard). A task gives three example clips before and after a hidden chain. A synthesizer returns a program, and a judge renders it on ten hidden clips by other speakers or sources: it passes if its outputs match the hidden chain's within an average MR-STFT distance of 0.13 and an average SI-SDR of at least 25.7 dB. The generator keeps a random chain only if every step matters: no step does nothing, and none can be absorbed by refitting the others.

| set | tasks | file |
|---|---|---|
| speech test | 500, 100 per length | `data/tasks/speech_test.jsonl` |
| non-speech test (singing, instruments, sound effects) | 300, 60 per length | `data/tasks/nonspeech_test.jsonl` |
| speech development | 100 and 200 held out | `data/tasks/speech_dev.jsonl`, `speech_dev_heldout.jsonl` |

Each line has the hidden program, the identifiers of the clips, the seed and a checksum. The recordings are not included, because the licences of the collections differ; [data/README.md](data/README.md) says where to get them.

## Results

Tasks passed. Searches are the mean of three seeds with 54,000 evaluations per task; language models ran once.

| | speech (of 500) | 1 step | 2 | 3 | 4 | 5 | non-speech (of 300) |
|---|---|---|---|---|---|---|---|
| Qwen3.5-27B with feedback | 173 | 91 | 55 | 22 | 4 | 1 | – |
| Claude Sonnet 4.6 with feedback | 215 | 93 | 76 | 36 | 9 | 1 | – |
| Qwen3.5-27B with feedback and the detector's list | 223 | 93 | 80 | 37 | 11 | 2 | – |
| Search, no list | 390.7 | 100 | 100 | 90.3 | 61 | 39.3 | 227.7 |
| Search, list of a detector trained on speech | 410.0 | 100 | 100 | 95 | 71.7 | 43.3 | 216.3 |
| Search, list of a detector trained on non-speech | – | – | – | – | – | – | 236.7 |
| Search, list of a detector trained on both | 413.7 | 100 | 100 | 94.3 | 74 | 45.3 | 234.0 |
| Search, exact list (oracle) | 426.3 | 100 | 100 | 95.3 | 80.3 | 50.7 | 244.3 |
| True structure, settings refitted (reference) | 468 | 100 | 100 | 98 | 92 | 78 | 279 |

[results/tables.md](results/tables.md) has the intervals, tests and further tables.

## Installation

```bash
conda env create -f environment.yml
conda activate voxpbe
pytest                      # a few minutes, no recordings needed
```

## Recomputing the paper's numbers

These need no recordings and take less than a minute each.

| in the report | command |
|---|---|
| Tables 3, 4, 6–8 and 11–13, and the numbers of Section 6 | `python scripts/tables.py` |
| Figures 3 and 4 | `python scripts/figures.py` |
| Table 9, audio language models | `python scripts/audio_lm/score.py --out results/audio_lm/answers.csv` |

The first command writes `results/tables.md` and, in more detail, `results/numbers.json`. All of them read the per-task files in `results/`: for every task, method and seed, whether the answer passes at each budget, its distances on the hidden clips, and the program. Table 10 collects development experiments with variants that the final method does not use; they are not part of this repository.

## Running the methods

First prepare the clips of the pools you need (see [data/README.md](data/README.md)):

```bash
python scripts/prepare_clips.py --corpora /path/to/corpora --pools speech nonspeech
```

Then, on the speech test (for the other one, use `data/tasks/nonspeech_test.jsonl` and `--pool nonspeech`):

```bash
TASKS="--tasks data/tasks/speech_test.jsonl --pool speech"

# structure search: without a list, with the detector's, with the exact one
python scripts/run_search.py $TASKS --seed 0 --out runs/no_list
python scripts/run_search.py $TASKS --seed 0 --list results/effect_lists/speech.json --out runs/detector
python scripts/run_search.py $TASKS --seed 0 --list exact --out runs/exact

# the detector's lists, from a trained model
python scripts/detector.py lists --model models/speech $TASKS --out lists.json

# language models with feedback: Amazon Bedrock, or an open model served by vLLM (VLLM_BASE_URL)
python scripts/run_llm.py $TASKS --model us.anthropic.claude-sonnet-4-6 --out runs/sonnet46
python scripts/run_llm.py $TASKS --model vllm:Qwen/Qwen3.5-27B --out runs/qwen35

# reference: the true structure with refitted settings
python scripts/fit_true_structure.py $TASKS --out runs/true_structure.csv
```

A search takes 1.2 to 1.5 hours per task on one CPU core, so 500 tasks with one seed are 600 to 750 core-hours. `--only` runs single tasks, `--budget` sets fewer evaluations, and `--shard i/n` splits a set over machines.

To train a detector or make new tasks, see the first lines of `scripts/detector.py` and `scripts/make_tasks.py`. The probe of audio language models has three steps in `scripts/audio_lm/`: `prepare.py`, `ask.py` (needs a GPU) and `score.py`.

**Reproducibility.** All seeds are fixed, and rendering with Pedalboard 0.9.26 gave identical samples on all our machines. The fits are identical bit for bit only between CPUs with the same vector instructions; the results here come from machines with AVX-512.

## Layout

```
voxpbe/dsl/         the language: effects and ranges, syntax, canonical forms, rendering
voxpbe/eval/        the distances and the judge
voxpbe/datasets/    pools of clips
voxpbe/benchmark/   tasks and their generator
voxpbe/synth/       CMA-ES fits, structure search, detector, language models with feedback
scripts/            command-line tools
data/               tasks and lists of clips
models/             the three trained detectors (0.46 M parameters each)
results/            per-task results, effect lists, and the numbers and tables computed from them
tests/              checks of all of the above
```
