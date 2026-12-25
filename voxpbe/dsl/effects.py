"""The effect vocabulary: each effect's parameters, their types and ranges, and how they map onto Pedalboard.

Every parameter is a real number with a unit and a closed range (a refinement type), a
default, a scale (linear or log, which says how the knob grid and perturbations are
spaced) and a hand-picked knob grid for enumeration.

Effects are grouped into tiers. The benchmark uses the ten static effects of the "core" tier.
"time" effects shift or modulate the signal in time and need a different metric; "extra"
effects do nothing useful on clean recordings.

`kind` drives canonicalization: "lti" effects are linear and time-invariant, so they
commute with each other; a "compressor" lets a gain pass through it if its threshold
moves by the same amount.
"""
from dataclasses import dataclass

PEDALBOARD_VERSION = "0.9.26"  # outputs, and so the benchmark's answers, depend on the renderer version


@dataclass(frozen=True)
class Param:
    name: str
    unit: str          # "Hz", "dB", "ms", "st" (semitones), "" (ratio or 0-1 amount)
    lo: float
    hi: float
    default: float
    grid: tuple        # knob values for enumeration
    scale: str = "lin"  # "lin" or "log"
    pb_name: str = ""   # Pedalboard argument
    pb_factor: float = 1.0  # DSL value times this gives the Pedalboard value (ms -> s)
    doc: str = ""


@dataclass(frozen=True)
class Effect:
    name: str
    pb_class: str
    params: tuple
    tier: str          # "core", "time" or "extra"
    kind: str          # "lti", "compressor", "nonlinear" or "time"
    doc: str
    fixed: tuple = ()  # Pedalboard arguments the DSL does not expose, as (name, value) pairs

    def param(self, name):
        for p in self.params:
            if p.name == name:
                return p
        raise KeyError(name)

    @property
    def param_names(self):
        return tuple(p.name for p in self.params)


def _freq(lo, hi, default, grid, doc="corner or centre frequency"):
    return Param("freq", "Hz", lo, hi, default, grid, "log", "cutoff_frequency_hz", doc=doc)


def _gain(limit=12.0, grid=(-6.0, -3.0, 3.0, 6.0)):
    return Param("gain", "dB", -limit, limit, 0.0, grid, "lin", "gain_db", doc="boost (+) or cut (-)")


def _q(lo, hi, default, grid):
    return Param("q", "", lo, hi, default, grid, "log", "q", doc="bandwidth; higher is narrower")


def _attack(default, grid):
    return Param("attack", "ms", 0.1, 100.0, default, grid, "log", "attack_ms", doc="how fast it reacts")


def _release(default, grid):
    return Param("release", "ms", 10.0, 1000.0, default, grid, "log", "release_ms", doc="how fast it recovers")


EFFECTS = (
    # ---- core: static effects
    Effect("hpf", "HighpassFilter", (
        Param("cutoff", "Hz", 20.0, 1000.0, 80.0, (40.0, 80.0, 120.0, 200.0, 400.0), "log", "cutoff_frequency_hz",
              doc="frequencies below this are reduced"),
    ), "core", "lti", "High-pass filter, first order (6 dB per octave)."),
    Effect("lpf", "LowpassFilter", (
        Param("cutoff", "Hz", 1000.0, 20000.0, 12000.0, (3000.0, 5000.0, 8000.0, 12000.0, 16000.0), "log",
              "cutoff_frequency_hz", doc="frequencies above this are reduced"),
    ), "core", "lti", "Low-pass filter, first order (6 dB per octave)."),
    Effect("low_shelf", "LowShelfFilter", (
        _freq(40.0, 1000.0, 200.0, (80.0, 150.0, 250.0, 400.0)),
        _gain(),
        _q(0.3, 2.0, 0.707, (0.5, 0.707, 1.0)),
    ), "core", "lti", "Low-shelf EQ: boosts or cuts everything below the frequency."),
    Effect("high_shelf", "HighShelfFilter", (
        _freq(1000.0, 16000.0, 6000.0, (3000.0, 5000.0, 8000.0, 12000.0)),
        _gain(),
        _q(0.3, 2.0, 0.707, (0.5, 0.707, 1.0)),
    ), "core", "lti", "High-shelf EQ: boosts or cuts everything above the frequency."),
    Effect("peak", "PeakFilter", (
        _freq(40.0, 16000.0, 1000.0, (100.0, 250.0, 500.0, 1000.0, 2000.0, 3500.0, 6000.0)),
        _gain(),
        _q(0.3, 8.0, 1.0, (0.5, 1.0, 2.0, 4.0)),
    ), "core", "lti", "Peaking EQ: boosts or cuts a band around the frequency."),
    Effect("compressor", "Compressor", (
        Param("threshold", "dB", -60.0, 0.0, -20.0, (-40.0, -30.0, -24.0, -18.0, -12.0), "lin", "threshold_db",
              doc="level above which it compresses"),
        Param("ratio", "", 1.0, 20.0, 4.0, (2.0, 3.0, 4.0, 8.0), "log", "ratio",
              doc="input dB above threshold per output dB"),
        _attack(5.0, (1.0, 5.0, 20.0)),
        _release(100.0, (50.0, 100.0, 250.0)),
    ), "core", "compressor", "Compressor: reduces level above the threshold."),
    Effect("limiter", "Limiter", (
        Param("threshold", "dB", -24.0, 0.0, -6.0, (-12.0, -6.0, -3.0, -1.0), "lin", "threshold_db",
              doc="ceiling; also sets a built-in make-up gain of about (3.75 - threshold) dB"),
        _release(100.0, (50.0, 100.0, 250.0)),
    ), "core", "nonlinear", "Limiter: holds peaks under the threshold and adds make-up gain."),
    Effect("gain", "Gain", (
        _gain(24.0, (-12.0, -6.0, -3.0, 3.0, 6.0, 12.0)),
    ), "core", "lti", "Gain: changes the level."),
    Effect("reverb", "Reverb", (
        Param("room", "", 0.0, 1.0, 0.5, (0.2, 0.5, 0.8), "lin", "room_size", doc="room size"),
        Param("damping", "", 0.0, 1.0, 0.5, (0.2, 0.5, 0.8), "lin", "damping", doc="high-frequency damping"),
        Param("wet", "", 0.0, 1.0, 0.33, (0.1, 0.2, 0.35), "lin", "wet_level", doc="reverberant level"),
        Param("dry", "", 0.0, 1.0, 0.5, (0.3, 0.5), "lin", "dry_level", doc="direct level; 0.5 is unity gain"),
    ), "core", "lti", "Reverb (Freeverb), mono.", fixed=(("width", 1.0), ("freeze_mode", 0.0))),
    Effect("distortion", "Distortion", (
        Param("drive", "dB", 0.0, 40.0, 10.0, (3.0, 6.0, 12.0, 20.0, 30.0), "lin", "drive_db",
              doc="gain into the tanh waveshaper"),
    ), "core", "nonlinear", "Distortion: tanh waveshaper after a drive gain."),
    # ---- time: shift or modulate the signal in time; the core metric cannot grade them
    Effect("delay", "Delay", (
        Param("time", "ms", 1.0, 2000.0, 250.0, (60.0, 125.0, 250.0, 500.0), "log", "delay_seconds", 0.001,
              doc="echo spacing"),
        Param("feedback", "", 0.0, 0.9, 0.3, (0.0, 0.3, 0.6), "lin", "feedback", doc="echo decay"),
        Param("mix", "", 0.0, 1.0, 0.3, (0.2, 0.35, 0.5), "lin", "mix", doc="wet share"),
    ), "time", "time", "Echo with feedback."),
    Effect("chorus", "Chorus", (
        Param("rate", "Hz", 0.05, 10.0, 1.0, (0.5, 1.0, 2.0, 4.0), "log", "rate_hz", doc="modulation rate"),
        Param("depth", "", 0.0, 1.0, 0.25, (0.1, 0.25, 0.5), "lin", "depth", doc="modulation depth"),
        Param("center_delay", "ms", 1.0, 50.0, 7.0, (3.0, 7.0, 15.0), "log", "centre_delay_ms", doc="mean delay"),
        Param("feedback", "", 0.0, 0.9, 0.0, (0.0, 0.3), "lin", "feedback", doc="feedback"),
        Param("mix", "", 0.0, 1.0, 0.5, (0.3, 0.5, 0.7), "lin", "mix", doc="wet share"),
    ), "time", "time", "Chorus."),
    Effect("pitch_shift", "PitchShift", (
        Param("semitones", "st", -12.0, 12.0, 0.0, (-5.0, -3.0, -2.0, 2.0, 3.0, 5.0), "lin", "semitones",
              doc="shift in semitones"),
    ), "time", "time", "Pitch shift without changing duration."),
    # ---- extra: valid, but does nothing on clean recordings
    Effect("noise_gate", "NoiseGate", (
        Param("threshold", "dB", -80.0, 0.0, -50.0, (-60.0, -50.0, -40.0, -30.0), "lin", "threshold_db",
              doc="level below which it closes"),
        Param("ratio", "", 1.0, 20.0, 10.0, (2.0, 4.0, 10.0), "log", "ratio", doc="expansion ratio"),
        _attack(1.0, (1.0, 5.0)),
        _release(100.0, (50.0, 100.0, 250.0)),
    ), "extra", "nonlinear", "Noise gate: attenuates the signal below the threshold."),
)

VOCAB = {e.name: e for e in EFFECTS}
TIERS = ("core", "time", "extra")


def effects_in(*tiers):
    """Effects of the given tiers, in vocabulary order."""
    return tuple(e for e in EFFECTS if e.tier in tiers)


def describe(*tiers):
    """A plain-text reference of the vocabulary, for documentation and LLM prompts."""
    lines = []
    for e in effects_in(*(tiers or ("core",))):
        lines.append(f"{e.name}: {e.doc}")
        for p in e.params:
            unit = f" {p.unit}" if p.unit else ""
            lines.append(f"  {p.name}: {p.lo:g} to {p.hi:g}{unit}, default {p.default:g}. {p.doc}")
    return "\n".join(lines)
