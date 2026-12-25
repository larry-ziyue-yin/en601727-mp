"""Checks for the task generator, the fits, the search and the language-model loop (no audio files, no API calls)."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from voxpbe.benchmark import (Task, absorbed_step, load_tasks, sample_program, shorter_match, shorter_programs,
                              try_make_task)
from voxpbe.datasets import ROOT, read_manifest
from voxpbe.dsl import Program, canonicalize, parse, render, step
from voxpbe.eval import EXAMPLE_MARGIN, Judge, JudgeConfig, example_config
from voxpbe.synth import decode, describe_pair, encode, fit_parameters, nonlinear_share, tail_levels
from voxpbe.synth.descriptors import TAIL_FLOOR_DB
from voxpbe.synth.detector import CORE as DETECTOR_EFFECTS
from voxpbe.synth.detector import Detector, load_detector, pair_features, predict
from voxpbe.synth.feedback import FeedbackSolver
from voxpbe.synth.llm import Reply, VLLMClient, build_user_message, extract_program, make_llm
from voxpbe.synth.struct_search import CORE, climb, neighbours, screen_sigmas, search, structure_key

SR = 44100


def noise(rng, seconds=0.5, level=0.1):
    return (level * rng.standard_normal(int(seconds * SR))).astype(np.float32)


def pulsed(rng, rate, seconds=4.0, tail=0.5):
    """Noise with a slow envelope, followed by silence: speech-like in level and pauses."""
    t = np.arange(int(seconds * SR)) / SR
    x = 0.05 * np.abs(np.sin(2 * np.pi * rate * t)) * rng.standard_normal(t.size)
    return np.concatenate([x, np.zeros(int(tail * SR))]).astype(np.float32)


# ---------------------------------------------------------------- the released data

@pytest.mark.parametrize("name, count, per_length", [("speech_test", 500, 100), ("nonspeech_test", 300, 60),
                                                     ("speech_dev", 100, 20), ("speech_dev_heldout", 200, 40)])
def test_released_tasks_are_consistent(name, count, per_length):
    tasks = load_tasks(ROOT / f"data/tasks/{name}.jsonl")
    clips = {c.clip_id: c for c in read_manifest(ROOT / "data/clips" / f"{name.split('_')[0]}.csv")}
    assert len({t.task_id for t in tasks}) == len(tasks) == count
    assert Counter(t.length for t in tasks) == dict.fromkeys(range(1, 6), per_length)
    for t in tasks:
        assert t.sha256 == t.checksum()
        assert canonicalize(t.ground_truth()) == t.ground_truth() and len(t.ground_truth()) == t.length
        used = [clips[c] for c in t.example_clips + t.hidden_clips]
        assert len({c.speaker for c in used}) == 13 and all(c.split == t.split for c in used)


def test_no_test_speaker_is_in_a_detectors_pool_or_the_same_kind_of_development_clips():
    for pool in ("speech", "nonspeech"):
        speakers = {}
        for c in read_manifest(ROOT / f"data/clips/{pool}.csv"):
            speakers.setdefault(c.split, set()).add(c.speaker)
        trained_on = {c.speaker for c in read_manifest(ROOT / f"data/clips/detector_{pool}.csv")}
        for split in [s for s in speakers if s.startswith("test")]:
            assert not speakers[split] & trained_on
            assert not speakers[split] & speakers[split.replace("test", "dev")]


def test_released_detectors_load():
    assert DETECTOR_EFFECTS == CORE
    x = np.zeros((2, 3, 2, 80, 194), np.float16)
    for name in ("speech", "nonspeech", "both"):
        net, threshold = load_detector(ROOT / "models" / name)
        assert threshold == 0.1 and predict(net, x).shape == (2, 10)


# ---------------------------------------------------------------- the generator

def test_sampled_programs_use_distinct_effects_within_the_grid_span():
    rng = np.random.default_rng(0)
    for _ in range(200):
        length = int(rng.integers(1, 6))
        p = sample_program(rng, length)
        counts = Counter(p.effects())
        assert len(p) == length
        assert all(n == 1 for e, n in counts.items() if e != "peak") and counts.get("peak", 0) <= 2
        for s in p.steps:
            for q, v in zip(s.spec.params, s.values):
                assert min(q.grid) <= v <= max(q.grid)


def test_task_round_trip_and_checksum():
    t = Task("dev-L1-s1", "dev", 1, "hpf(cutoff=100)", ["a"], ["b", "c"], 1).finalize()
    u = Task.from_json(t.to_json())
    assert u == t and u.checksum() == t.sha256
    assert u.ground_truth() == Program((step("hpf", cutoff=100),))
    assert Task("dev-L1-s1", "dev", 1, "hpf(cutoff=120)", ["a"], ["b", "c"], 1).finalize().sha256 != t.sha256


class FakeJudge:
    """Passes a candidate when passes(candidate, clips) says so; clips are clip ids (the fake pool's audio)."""
    config = SimpleNamespace(version="0")

    def __init__(self, passes):
        self.passes = passes

    def references(self, program, clips):
        return clips

    def judge(self, candidate, clips, references):
        return SimpleNamespace(passed=self.passes(candidate, clips))


def test_the_generator_rejects_tasks_with_a_step_that_does_not_matter():
    clips = [SimpleNamespace(clip_id=f"{g}{s}-{k}", speaker=f"{g}{s}", gender=g)
             for g in "FM" for s in range(8) for k in range(2)]
    pool = SimpleNamespace(in_split=lambda split: clips, audio=lambda c: c)
    refits = []

    def make(length, passes, refit=None):
        def check(program, seed, examples, hidden, judge):
            refits.append((len(program), len(examples), len(hidden)))
            return refit
        return try_make_task(100000 * length + 7, length, "dev", pool, FakeJudge(passes), refit_check=check)

    task, _ = make(3, lambda p, c: False)
    speakers = {c.split("-")[0] for c in task.example_clips + task.hidden_clips}
    assert len(task.example_clips) == 3 and len(task.hidden_clips) == 10 and len(speakers) == 13
    assert refits == [(3, 3, 10)]
    assert make(3, lambda p, c: False, refit="refit redundant: gain") == (None, "refit redundant: gain")
    refits.clear()
    assert make(2, lambda p, c: len(p) == 0 and len(c) == 3) == (None, "no-op on examples")
    assert make(1, lambda p, c: len(p) == 0)[1].startswith("inert step: ")
    assert refits == []                                                       # the cheap checks come first


def test_a_gain_that_a_reverb_can_absorb_is_found():
    """A gain after a reverb is the reverb with its wet and dry levels scaled."""
    rng = np.random.default_rng(2)
    clip = lambda: pulsed(rng, 3, seconds=0.5, tail=0.0)
    examples, hidden = [clip() for _ in range(3)], [clip() for _ in range(2)]
    program = parse("reverb(room=0.5, damping=0.5, wet=0.2, dry=0.4) > gain(gain=3)")
    judge = Judge(SR)
    assert shorter_match(program, examples, judge) is None
    assert absorbed_step(program, 11, examples, hidden, judge, budget=300) == "refit redundant: gain"
    assert absorbed_step(parse("gain(gain=3)"), 11, examples, hidden, judge) is None
    assert [e for e, _ in shorter_programs(program)] == ["reverb", "gain", None]


def test_examples_must_match_with_a_margin():
    """An output 26.7 dB from the target passes the judge (25.7 dB) but not the rule for examples (27.7 dB)."""
    assert EXAMPLE_MARGIN == 2.0 and example_config(0) == JudgeConfig()
    rng = np.random.default_rng(6)
    refs = [noise(rng, 2.0) for _ in range(3)]
    outs = []
    for r in refs:
        e = rng.standard_normal(r.size)
        outs.append((r + e * np.linalg.norm(r) / np.linalg.norm(e) * 10 ** (-26.7 / 20)).astype(np.float32))
    assert Judge(SR).compare(outs, refs).passed
    assert not Judge(SR, example_config()).compare(outs, refs).passed


# ---------------------------------------------------------------- fits and search

def test_encode_then_decode_returns_the_program():
    rng = np.random.default_rng(1)
    for _ in range(100):
        p = sample_program(rng, int(rng.integers(1, 6)))
        q = decode(p.effects(), encode(p))
        for a, b in zip(p.steps, q.steps):
            assert a.effect == b.effect and np.allclose(a.values, b.values, rtol=1e-9, atol=1e-9)


def test_fit_parameters_checks_the_step_sizes():
    x = noise(np.random.default_rng(0), 0.25)
    assert fit_parameters(("gain",), [(x, 2 * x)], SR, budget=40, stds=[1.0]).evals > 1
    with pytest.raises(ValueError):
        fit_parameters(("gain",), [(x, 2 * x)], SR, budget=40, stds=[1.0, 1.0])


def test_neighbours_skip_commuting_reorders_and_respect_the_list():
    assert structure_key(("hpf", "peak", "compressor", "lpf")) == structure_key(("peak", "hpf", "compressor", "lpf"))
    nb = neighbours(("hpf", "peak", "compressor"))
    keys = [structure_key(n) for _, n, _ in nb]
    assert len(keys) == len(set(keys)) and structure_key(("hpf", "peak", "compressor")) not in keys
    assert any(n == ("compressor", "hpf", "peak") for _, n, _ in nb)
    _, new, src = next(x for x in nb if x[0] == "replace hpf at 0 by lpf")
    assert new == ("lpf", "peak", "compressor") and src == [None, 1, 2]
    vocab = ("hpf", "reverb", "gain")
    added = {new[i] for _, new, src in neighbours(("hpf", "reverb"), vocab=vocab) for i, s in enumerate(src) if s is None}
    assert added == set(vocab)


def test_screening_searches_new_and_moved_steps_widely():
    sigma0, stds = screen_sigmas(("hpf", "peak"), [0, None], 0.03, 0.3)        # an insert: peak has 3 arguments
    assert sigma0 == 0.3 and np.allclose(stds, [0.1, 1, 1, 1])
    assert screen_sigmas(("hpf", "peak"), [0, 1], 0.03, 0.3) == (0.03, None)
    assert screen_sigmas(("hpf", "peak"), [1, 0], 0.03, 0.3) == (0.3, None)    # a swap


def test_a_climb_replaces_a_wrong_step():
    rng = np.random.default_rng(6)

    def brown():  # most energy at low frequencies, where a high-pass and a low shelf differ
        x = np.cumsum(rng.standard_normal(SR))
        x -= np.convolve(x, np.ones(2001) / 2001, mode="same")
        return np.concatenate([0.05 * x / np.abs(x).max(), np.zeros(SR // 4)]).astype(np.float32)

    truth = parse("hpf(cutoff=300) > gain(gain=4)")
    examples = [(x, render(truth, x, SR)) for x in (brown(), brown())]
    start = parse("low_shelf(freq=300, gain=-3, q=0.707) > gain(gain=4)")
    res = climb(start, examples, SR, steps=1, screen_budget=30, top_k=2, max_full=2, full_budget=150, max_len=3)
    assert res.loss < res.start_loss and res.steps[0].accepted and "hpf" in res.program.effects()


def test_a_stalled_step_fits_more_edits():
    """min_gain makes every edit fall short here, so the shortlist grows to max_full."""
    rng = np.random.default_rng(3)
    truth = parse("hpf(cutoff=300) > gain(gain=4)")
    examples = [(x, render(truth, x, SR)) for x in (noise(rng), noise(rng))]
    kw = dict(steps=1, screen_budget=10, full_budget=10, max_len=3, min_gain=0.99)
    few = climb(Program(()), examples, SR, top_k=2, max_full=2, **kw).steps[0]
    more = climb(Program(()), examples, SR, top_k=2, max_full=5, **kw).steps[0]
    assert few.accepted is None and more.accepted is None
    assert len(few.shortlist) == 2 and len(more.shortlist) > 2 and more.shortlist[:2] == few.shortlist


def test_a_step_that_stalls_on_the_list_tries_the_effects_outside_it():
    rng = np.random.default_rng(6)
    examples = [(x, render(parse("gain(gain=-12)"), x, SR)) for x in (noise(rng), noise(rng))]
    kw = dict(steps=1, screen_budget=10, top_k=2, max_full=2, full_budget=20, max_len=2, vocab=())
    assert len(climb(Program(()), examples, SR, **kw).program) == 0
    res = climb(Program(()), examples, SR, fallback=("hpf", "gain"), **kw)
    assert [st.wide for st in res.steps] == [False, True]
    assert res.steps[1].accepted == "insert gain at 0" and res.program.effects() == ("gain",)


def test_the_search_restarts_until_the_budget_is_spent():
    rng = np.random.default_rng(5)
    truth = parse("hpf(cutoff=800) > distortion(drive=20)")
    examples = [(x, render(truth, x, SR)) for x in (noise(rng), noise(rng))]
    res = search(examples, SR, eval_budget=400, steps=1, screen_budget=10, top_k=1, max_full=1, full_budget=10, max_len=3)
    assert len(res.climbs) >= 2 and res.evals >= 400 and not res.example_pass
    assert res.loss == min(c.loss for c in res.climbs)
    marks = [st.evals for c in res.climbs for st in c.steps]
    assert marks == sorted(marks) and marks[-1] == res.evals
    found = res.anytime([0, 200, 10 ** 6])
    assert found[0][2] == "identity" and found[-1][1] == res.evals and found[-1][3] == res.loss <= found[1][3]


# ---------------------------------------------------------------- the detector

def test_detector_features_and_output_shapes():
    rng = np.random.default_rng(0)
    pairs = [(x, 0.5 * x) for x in (noise(rng, 4.5) for _ in range(3))]
    x = pair_features(pairs, SR)
    assert x.shape == (3, 2, 80, 194) and x.dtype == np.float16
    assert np.allclose(x[:, 0] - x[:, 1], 20 * np.log10(2), atol=0.1)          # half the level, 6 dB lower
    p = predict(Detector(), x[None])
    assert p.shape == (1, 10) and ((p > 0) & (p < 1)).all()


# ---------------------------------------------------------------- the language-model loop

def test_extract_program_takes_the_last_fenced_block():
    text = "First idea:\n```dsl\nhpf()\n```\nOn reflection:\n```dsl\nhpf(cutoff=100) >\n  compressor(ratio=4)\n```\n"
    assert extract_program(text) == "hpf(cutoff=100) > compressor(ratio=4)"
    assert extract_program("no block here") is None
    assert build_user_message(["a", "b"]).startswith("Example 1:\na\n\nExample 2:\nb")
    assert "in no particular order: hpf, gain." in build_user_message(["a"], ["hpf", "gain"])


def test_measurements_tell_filters_reverb_and_distortion_apart():
    rng = np.random.default_rng(3)
    t = np.arange(4 * SR) / SR
    voiced = sum(np.sin(2 * np.pi * 150 * h * t) / h for h in range(1, 20))
    dry = 0.05 * np.abs(np.sin(2 * np.pi * 2 * t)) ** 2 * voiced + 0.005 * rng.standard_normal(t.size)
    dry = np.concatenate([dry, np.zeros(SR // 2)]).astype(np.float32)          # it stops abruptly, as in the pool
    lpf, rev, dist = (render(parse(p), dry, SR) for p in ("lpf(cutoff=3000)", "reverb(room=0.5, wet=0.3)",
                                                          "distortion(drive=25)"))
    assert max(tail_levels(lpf, SR)) < TAIL_FLOOR_DB < -60 < tail_levels(rev, SR)[0]
    assert "none" in describe_pair(dry, lpf, SR).split("tail after")[1].split("\n")[0]
    assert "change +6.0 dB" in describe_pair(dry, 2 * dry, SR)
    assert nonlinear_share(dry, dist, SR) > nonlinear_share(dry, lpf, SR) + 20
    assert nonlinear_share(dry, dist, SR) > nonlinear_share(dry, rev, SR)


class Scripted:
    """A language model that gives prepared replies."""

    def __init__(self, texts):
        self.texts, self.seen = list(texts), []

    def chat(self, system, messages):
        self.seen.append(messages[-1]["content"])
        return Reply(self.texts.pop(0), "", 10, 5, "end_turn", 0.0)


def test_the_loop_handles_bad_replies_and_stops_when_the_examples_match():
    rng = np.random.default_rng(4)
    truth = parse("gain(gain=6) > lpf(cutoff=4000)")
    examples = [(x, render(truth, x, SR)) for x in (pulsed(rng, 1), pulsed(rng, 2))]
    llm = Scripted(["thinking out loud, no block", "```dsl\nlpf(cutof=4000)\n```", "```dsl\ngain(gain=6)\n```",
                    "```dsl\ngain(gain=0) > lpf(cutoff=9000)\n```", "unused"])
    res = FeedbackSolver(llm, SR, rounds=5, fit_budget=300).solve(examples)
    assert [r.error is not None for r in res.rounds] == [True, True, False, False]
    assert "ended before a program" in llm.seen[1] and "could not be parsed" in llm.seen[2]
    assert "Worst match: Example" in llm.seen[3] and "band levels" in llm.seen[3]
    assert not res.rounds[2].example_pass and res.rounds[2].feedback == llm.seen[3]
    last = res.rounds[3]
    assert res.stopped == "example_pass" and res.best == 3 and last.example_pass
    assert res.program == last.fitted != last.program                          # the settings were tuned
    assert "at least 27.7 dB" in FeedbackSolver(None, SR).system


def test_the_vllm_client_retries_and_maps_replies(monkeypatch):
    from voxpbe.synth import llm as module
    calls = []

    class Resp:
        def __init__(self, code, body):
            self.status_code, self.body, self.text = code, body, str(body)

        def json(self):
            return self.body

    def post(url, json, timeout):
        calls.append((url, json))
        if len(calls) == 1:
            return Resp(503, {})                                               # a server still loading
        return Resp(200, {"choices": [{"message": {"content": "```dsl\ngain(gain=3)\n```", "reasoning": "hmm"},
                                       "finish_reason": "length"}],
                          "usage": {"prompt_tokens": 12, "completion_tokens": 34}})

    monkeypatch.setattr(module.requests, "post", post)
    monkeypatch.setattr(module.time, "sleep", lambda s: None)
    model = make_llm("vllm:Qwen/Qwen3.5-27B", max_tokens=100)
    assert isinstance(model, VLLMClient)
    r = model.chat("sys", [{"role": "user", "content": "q"}])
    assert (r.text, r.thinking, r.input_tokens, r.output_tokens, r.stop_reason, r.error) == \
        ("```dsl\ngain(gain=3)\n```", "hmm", 12, 34, "max_tokens", None)
    url, body = calls[-1]
    assert url.endswith("/chat/completions") and body["model"] == "Qwen/Qwen3.5-27B" and body["max_tokens"] == 100
    monkeypatch.setattr(module.requests, "post", lambda url, json, timeout: Resp(400, {"error": "too long"}))
    assert model.chat("sys", []).error.startswith("HTTP 400")
