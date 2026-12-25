"""Load a dry clip: resample, crop, pad and loudness-normalize."""
import warnings

import librosa
import numpy as np
import pyloudnorm
import soundfile as sf

SR = 44100
TARGET_LUFS = -23.0  # every dry clip is normalized to this, so level-dependent effects behave the same
TAIL_SECONDS = 0.5   # silence appended so that reverb tails are kept
PEAK_CAP_DB = -1.0   # non-speech clips with higher peaks are turned down to this level
warnings.filterwarnings("ignore", message="Possible clipped samples")  # clips are float, so nothing is clipped


def load_clip(path, seconds, offset=0.0, sr=SR, lufs=TARGET_LUFS, tail=TAIL_SECONDS, peak_cap_db=None):
    """Return `seconds` of a file from `offset` as mono float32 at `sr`, padded with `tail` s of silence."""
    info = sf.info(path)
    start = int(round(offset * info.samplerate))
    stop = start + int(np.ceil(seconds * info.samplerate)) + 1
    x, file_sr = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if file_sr != sr:
        x = librosa.resample(x, orig_sr=file_sr, target_sr=sr)
    n = int(round(seconds * sr))
    if len(x) < n:
        raise ValueError(f"{path} has less than {seconds} s from {offset} s")
    x = np.concatenate([x[:n], np.zeros(int(round(tail * sr)), np.float32)])
    meter = pyloudnorm.Meter(sr)
    x = pyloudnorm.normalize.loudness(x, meter.integrated_loudness(x), lufs)
    x = np.ascontiguousarray(x, dtype=np.float32)
    if peak_cap_db is not None:
        cap, peak = 10 ** (peak_cap_db / 20), float(np.abs(x).max())
        if peak > cap:
            x = (x * (cap / peak)).astype(np.float32)
    return x
