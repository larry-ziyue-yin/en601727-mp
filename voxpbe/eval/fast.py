"""A fast multi-resolution STFT distance for the inner loop of search.

The judge uses auraloss's MR-STFT with its default settings (about 270 ms per 4.5 s pair
on one core). Search calls a distance thousands of times against the same target, so the
synthesizers use this one instead: the same formula (spectral convergence plus log-magnitude
L1, averaged over resolutions) with coarser hops, and the target's spectra computed once.
"""
import numpy as np
import torch

FFT_SIZES = (512, 1024, 2048)
_EPS = 1e-8


class FastMRSTFT:
    def __init__(self, fft_sizes=FFT_SIZES):
        self.fft_sizes = fft_sizes
        self.windows = {n: torch.hann_window(n) for n in fft_sizes}

    def spectra(self, x):
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        out = []
        for n in self.fft_sizes:
            z = torch.stft(t, n_fft=n, hop_length=n // 4, win_length=n, window=self.windows[n], return_complex=True)
            out.append(torch.sqrt(torch.clamp(z.real ** 2 + z.imag ** 2, min=_EPS)))
        return out

    def distance(self, est, ref_spectra):
        """Distance from an estimate (waveform) to a reference given by its precomputed spectra."""
        with torch.no_grad():
            total = 0.0
            for e, r in zip(self.spectra(est), ref_spectra):
                sc = torch.linalg.norm(r - e) / torch.linalg.norm(r)
                log_mag = torch.mean(torch.abs(torch.log(r) - torch.log(e)))
                total += float(sc + log_mag)
            return total / len(self.fft_sizes)
