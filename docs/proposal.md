# Sound to Program: Synthesizing Voice Effect Chains from Examples

**Members:** Ziyue Yin (zyin29@jh.edu)

## 1. Motivation

**Problem.** Streamers, podcasters, and singers shape their voices with effect chains (EQ, compression, reverb), and recreating a sound means tuning knobs by ear. The chain is a small program, so I treat recovering it as **programming by example**: given 1–3 dry/processed pairs (x, y) from an unknown chain P\*, synthesize a program P in a typed DSL with P(x′) ≈ P\*(x′) on new inputs x′. Examples are the behavioral specification; the DSL is the structural one.

**Closest work.** LLM2Fx-Tools [1] fine-tunes an LLM to emit a music effect chain in one pass and grades it on the same signal. Okita & Katayose [2] fit guitar chains with a trained predictor plus CMA-ES. DSP-PBE [3], the only audio PBE work, has three operators, no LLM, and no held-out test. Open audio LLMs barely hear these processing differences [4, 5].

**What this project adds.** No prior work or dataset grades recovered *programs* by equivalence on held-out voice inputs. I build **VoxPBE**, a benchmark graded this way, and compare training-free synthesizers on it, with a text LLM plus a numeric verifier as the main pipeline and audio LLMs as a baseline.

## 2. Expected Outcomes

1. **DSL.** A BNF grammar of ordered effects with typed, range-bounded parameters (e.g., threshold ∈ [−60, 0] dB) and a knob grid for enumeration, rendered with Pedalboard [6].
2. **VoxPBE.** Tasks use clean speech (VCTK, DAPS; singing if time allows). Each gives 1–3 example pairs and hides 10 unseen clips (new segments, new speakers) as unit tests. Ground truths are random chains of length 1–3 (stretch: 5) and human-designed DiffVox presets [7]. Diagnostic subsets: order sensitivity, hidden equivalences, under-determined examples.
3. **Training-free synthesizers.** S1: bottom-up enumeration with observational-equivalence pruning, then CMA-ES on parameters. S2: zero-shot, few-shot, and CoT prompting with the DSL, given numeric audio descriptors (text LLM) or the audio itself (audio LLM). S3: S2 plus execution feedback, using the worst-matching example pair as a counterexample [8]. S4 (stretch): a PCFG fitted to LLM samples guides S1, as in HySynth [9].

**Metrics.** Primary: held-out equivalence. A program passes if P(x′) matches P\*(x′) on the hidden clips within a listening-calibrated threshold on multi-resolution STFT distance and SI-SDR; I report pass@1 and pass@3. Secondary: same-signal fit, structure F1 and order accuracy after canonicalizing equivalent chains, and cost (LLM calls, renders, time).

**Comparisons.** S1–S4 at equal render budgets by chain length; text vs audio LLMs; whether same-signal fit predicts held-out equivalence; how often "wrong" programs are equivalent.

## 3. Division of Work

I am the only member and will do all parts of the project:

- **Nov 9–15:** DSL, renderer, task generator, and metrics
- **Nov 16–22:** S1 and threshold calibration
- **Nov 23–29:** S2 and S3
- **Nov 30 – Dec 13:** full experiments; S4 if time allows
- **Dec 14–22:** report and slides; presentation on Dec 22

## References

1. Doh et al. [LLM2Fx-Tools: Tool Calling for Music Post-Production](https://arxiv.org/abs/2512.01559). ICLR 2026.
2. Okita & Katayose. [Audio Effect Estimation with DNN-Based Prediction and Search Algorithm](https://arxiv.org/abs/2604.22276). arXiv 2026.
3. Santolucito et al. [Programming-by-Example for Audio: Synthesizing Digital Signal Processing Programs](https://par.nsf.gov/biblio/10113566). FARM @ ICFP 2018.
4. Li et al. [MRMAD: A Multi-Round Multi-Audio Benchmark for Evaluating Acoustic Degradation Perception in Large Audio-Language Models](https://arxiv.org/abs/2608.22236). arXiv 2026.
5. Sun et al. [SonicBench: Dissecting the Physical Perception Bottleneck in Large Audio Language Models](https://arxiv.org/abs/2601.11039). arXiv 2026.
6. Spotify. [Pedalboard](https://github.com/spotify/pedalboard), Python audio effects library.
7. Yu et al. [DiffVox: A Differentiable Model for Capturing and Analysing Vocal Effects Distributions](https://arxiv.org/abs/2504.14735). DAFx 2025.
8. Li, Parsert & Polgreen. [Guiding Enumerative Program Synthesis with Large Language Models](https://arxiv.org/abs/2403.03997). CAV 2024.
9. Barke et al. [HySynth: Context-Free LLM Approximation for Guiding Program Synthesis](https://arxiv.org/abs/2405.15880). NeurIPS 2024.
