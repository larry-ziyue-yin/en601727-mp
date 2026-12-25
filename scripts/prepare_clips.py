"""Prepare the dry clips of the pools: cut, resample, pad and loudness-normalize them.

Reads the manifests in data/clips and the recordings under --corpora (see the README for the folders), and writes
one .npy per clip to cache/<pool>. Clips already there are kept.

    python scripts/prepare_clips.py --corpora /path/to/corpora --pools speech nonspeech
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from voxpbe.datasets import PEAK_CAP_DB, POOLS, ROOT, load_clip, read_manifest
from voxpbe.datasets.pool import cache_dir


def prepare(job):
    clip, corpora, out, peak_cap_db = job
    path = out / f"{clip.clip_id}.npy"
    if not path.exists():
        np.save(path, load_clip(corpora / clip.path, clip.seconds, offset=clip.offset, peak_cap_db=peak_cap_db))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpora", type=Path, required=True, help="folder that holds the source collections")
    ap.add_argument("--pools", nargs="+", choices=POOLS, default=["speech", "nonspeech"])
    ap.add_argument("--split", nargs="*", help="only these splits, e.g. test")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    for pool in a.pools:
        clips = [c for c in read_manifest(ROOT / "data/clips" / f"{pool}.csv") if not a.split or c.split in a.split]
        out = cache_dir(pool)
        out.mkdir(parents=True, exist_ok=True)
        cap = PEAK_CAP_DB if "nonspeech" in pool else None  # speech clips are not capped
        with ProcessPoolExecutor(a.workers) as ex:
            list(ex.map(prepare, [(c, a.corpora, out, cap) for c in clips], chunksize=8))
        print(f"{pool}: {len(clips)} clips in {out}")


if __name__ == "__main__":
    main()
