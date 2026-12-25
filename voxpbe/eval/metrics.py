"""Distances between a candidate's output and the reference output on the same dry clip.

All functions take mono float32 arrays of equal length. Lower means closer, except
SI-SDR, where higher means closer.
"""
import auraloss
import librosa
import numpy as np
import pyloudnorm
import torch

SI_SDR_CAP = 100.0  # identical signals would give +inf dB


def si_sdr(est, ref):
    est = est.astype(np.float64) - est.mean()
    ref = ref.astype(np.float64) - ref.mean()
    target = (est @ ref) / max(ref @ ref, 1e-20) * ref
    noise = est - target
    if noise @ noise <= 0:
        return SI_SDR_CAP
    return float(min(10 * np.log10(max(target @ target, 1e-20) / (noise @ noise)), SI_SDR_CAP))


class Scorer:
    """Computes every distance for one (estimate, reference) pair."""

    def __init__(self, sr):
        self.sr = sr
        self._mrstft = auraloss.freq.MultiResolutionSTFTLoss()
        self._meter = pyloudnorm.Meter(sr)

    def mrstft(self, est, ref):
        """auraloss multi-resolution STFT loss (spectral convergence + log magnitude)."""
        with torch.no_grad():
            e = torch.from_numpy(np.ascontiguousarray(est))[None, None]
            r = torch.from_numpy(np.ascontiguousarray(ref))[None, None]
            return float(self._mrstft(e, r))

    def _logmel(self, x):
        s = librosa.feature.melspectrogram(y=x, sr=self.sr, n_fft=2048, hop_length=512, n_mels=128)
        return librosa.power_to_db(s, ref=1.0, amin=1e-10)

    def mel_db(self, est, ref):
        """Mean absolute log-mel difference in dB; bins more than 80 dB below the reference peak are floored."""
        e, r = self._logmel(est), self._logmel(ref)
        floor = r.max() - 80.0
        return float(np.mean(np.abs(np.maximum(e, floor) - np.maximum(r, floor))))

    def lufs_diff(self, est, ref):
        """Absolute difference in integrated loudness (LU)."""
        return float(abs(self._meter.integrated_loudness(est) - self._meter.integrated_loudness(ref)))

    def __call__(self, est, ref):
        return {
            "mrstft": self.mrstft(est, ref),
            "si_sdr": si_sdr(est, ref),
            "mel_db": self.mel_db(est, ref),
            "lufs_diff": self.lufs_diff(est, ref),
        }
