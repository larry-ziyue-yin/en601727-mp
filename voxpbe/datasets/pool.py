"""Clip pools: which dry clips exist and which split their speaker belongs to.

A pool is a CSV manifest in data/clips (one row per clip: id, corpus, speaker, gender, split, path inside the
corpora folder, offset, seconds) plus a folder of prepared clips, one .npy each (44.1 kHz mono float32, 4 s of
sound and 0.5 s of silence, -23 LUFS), which scripts/prepare_clips.py writes. Speakers, singers and players, not
clips, are assigned to splits, so none of the test's is in a detector's pool or in development clips of its kind.
"""
import csv
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .audio import SR

ROOT = Path(__file__).resolve().parents[2]
POOLS = ("speech", "nonspeech", "detector_speech", "detector_nonspeech")


@dataclass(frozen=True)
class Clip:
    clip_id: str
    corpus: str
    speaker: str
    gender: str
    split: str
    path: str
    offset: float
    seconds: float


def read_manifest(path):
    with open(path) as fh:
        return [Clip(**{**r, "offset": float(r["offset"]), "seconds": float(r["seconds"])})
                for r in csv.DictReader(fh)]


class ClipPool:
    """Read access to a prepared pool; clips are loaded on first use."""

    def __init__(self, manifest, cache_dir):
        self.clips = read_manifest(manifest)
        self.by_id = {c.clip_id: c for c in self.clips}
        self.cache_dir = Path(cache_dir)
        self.sr = SR
        self._audio = {}

    def audio(self, clip_id):
        if clip_id not in self._audio:
            self._audio[clip_id] = np.load(self.cache_dir / f"{clip_id}.npy")
        return self._audio[clip_id]

    def in_split(self, split):
        return [c for c in self.clips if c.split == split]


def cache_dir(name):
    """Where the prepared clips of a pool live: $VOXPBE_CACHE/<name>, by default cache/<name>."""
    return Path(os.environ.get("VOXPBE_CACHE", ROOT / "cache")) / name


def open_pool(name):
    return ClipPool(ROOT / "data/clips" / f"{name}.csv", cache_dir(name))
