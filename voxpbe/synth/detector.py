"""The effect detector: a small CNN that hears a task's three example pairs and scores each effect.

Each pair becomes two log-mel spectrograms, dry and processed (80 HTK mel bands from 20 Hz to 20 kHz, 2048-point
frames every 1024 samples, power in dB floored at -100). They and their difference, averaged over pairs of frames
(46 ms), go through the same convolution blocks, pooled over time at the end so that the frequency axis is kept.
The three pair embeddings are averaged, and a head gives one logit per effect. An effect is listed when its
probability reaches the detector's threshold, the same for every effect.
"""
import json
from pathlib import Path

import librosa
import numpy as np
import torch
from torch import nn

CORE = ("hpf", "lpf", "low_shelf", "high_shelf", "peak", "compressor", "limiter", "gain", "reverb", "distortion")
N_FFT, HOP, N_MELS, FMIN, FMAX, FLOOR_DB = 2048, 1024, 80, 20.0, 20000.0, -100.0
_FB = {}


def logmel(x, sr):
    if sr not in _FB:
        _FB[sr] = librosa.filters.mel(sr=sr, n_fft=N_FFT, n_mels=N_MELS, fmin=FMIN, fmax=FMAX,
                                      htk=True).astype(np.float32)
    s = np.abs(librosa.stft(x, n_fft=N_FFT, hop_length=HOP, center=True)) ** 2
    return np.maximum(10 * np.log10(_FB[sr] @ s + 1e-12), FLOOR_DB).astype(np.float16)


def pair_features(pairs, sr):
    """(pairs, 2, 80, frames) for a list of (dry, processed) clips."""
    return np.stack([np.stack([logmel(d, sr), logmel(w, sr)]) for d, w in pairs])


def labels(program):
    names = set(program.effects())
    return np.array([e in names for e in CORE], np.uint8)


class Detector(nn.Module):
    def __init__(self, width=16, time_pool=2):
        super().__init__()

        def block(i, o, pool):
            layers = [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]
            return nn.Sequential(*layers, nn.MaxPool2d(2)) if pool else nn.Sequential(*layers)

        w = width
        self.time_pool = time_pool
        self.conv = nn.Sequential(block(3, w, True), block(w, 2 * w, True), block(2 * w, 4 * w, True),
                                  block(4 * w, 4 * w, False))
        self.pair = nn.Sequential(nn.Linear(8 * w * 10, 256), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, len(CORE)))

    def forward(self, x):  # x: (batch, 3 pairs, dry and processed, 80 mel bands, frames), dB
        b, k = x.shape[:2]
        dry, wet = x[:, :, 0], x[:, :, 1]
        z = torch.stack([dry / 50, wet / 50, (wet - dry) / 10], 2).flatten(0, 1)
        z = nn.functional.avg_pool2d(z, (1, self.time_pool)) if self.time_pool > 1 else z
        h = self.conv(z)  # (b k, 4w, 10, frames / 16)
        h = torch.cat([h.mean(-1), h.amax(-1)], 1).flatten(1)
        return self.head(self.pair(h).view(b, k, -1).mean(1))


def predict(net, x, batch=128):
    """Probabilities, (tasks, effects), for features x of shape (tasks, 3, 2, 80, frames)."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(torch.sigmoid(net(torch.from_numpy(x[i:i + batch].astype(np.float32)))).numpy())
    return np.concatenate(out)


def load_detector(folder):
    """(network, threshold) from a folder with model.pt and detector.json, as scripts/detector.py train writes."""
    folder = Path(folder)
    info = json.loads((folder / "detector.json").read_text())
    net = Detector(info["width"], info["time_pool"])
    net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return net, info["threshold"]
