"""Numeric descriptions of a (dry, processed) example pair, written as text for a text LLM.

A text LLM cannot listen, so it reads measurements instead: loudness and peaks, level change by
band (EQ and filters), level change for quiet versus loud frames (compression and limiting), the
tail after the clip ends (reverb), spectral flatness and crest factor, and the share of the loud
frames that no linear processing explains (distortion). Only example pairs are described; hidden
clips never reach a synthesizer.

- Tail: every clip is cut off abruptly, so even an EQ rings for a few milliseconds after the cut.
  The first 50 ms are skipped, and a tail below -90 dB is reported as "none".
- Nonlinear part: a multi-frame linear filter in the STFT domain (so reverb counts as linear)
  followed by a gain per frame (so slow compression is explained too) is fitted to the pair, and
  what is left in the loudest frames is reported.
"""
import numpy as np
import pyloudnorm
from scipy.signal import stft, welch

BANDS_HZ = np.geomspace(50, 20000, 18)  # half-octave edges, 17 bands
FRAME_S = 0.05
TAIL_SKIP_S = 0.05                       # ringing from cutting off the speech dies out within this
TAIL_WINDOWS_S = ((0.05, 0.15), (0.15, 0.3), (0.3, 0.5))
TAIL_FLOOR_DB = -90.0                    # chains without reverb stay below -110 dB after 50 ms
NL_NPERSEG, NL_LAGS, NL_ITERS = 2048, 40, 3  # 40 hops of 512 samples cover 0.46 s of reverb


def _db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def _frames_db(x, sr):
    n = int(FRAME_S * sr)
    f = x[: len(x) // n * n].reshape(-1, n)
    return _db(np.mean(f ** 2, axis=1))


def _band_levels(x, sr):
    freqs, psd = welch(x, sr, nperseg=4096)
    out = []
    for lo, hi in zip(BANDS_HZ[:-1], BANDS_HZ[1:]):
        sel = (freqs >= lo) & (freqs < hi)
        out.append(_db(psd[sel].mean()))
    return np.array(out)


def _flatness_db(x, sr):
    _, psd = welch(x, sr, nperseg=2048)
    psd = psd[1:] + 1e-20
    return float(10 * np.log10(np.exp(np.mean(np.log(psd))) / np.mean(psd)))


def tail_levels(wet, sr, speech_seconds=4.0):
    """Level of the processed clip after the speech ends, per window, in dB relative to the processed speech."""
    n = int(speech_seconds * sr)
    level = lambda v: 10 * np.log10(max(float(np.mean(v.astype(np.float64) ** 2)), 1e-30))  # silence: about -300
    ref = level(wet[:n])
    return [level(wet[n + int(a * sr): n + int(b * sr)]) - ref for a, b in TAIL_WINDOWS_S]


def nonlinear_share(dry, wet, sr, speech_seconds=4.0):
    """Share of the loudest tenth of speech frames (dB) that no linear filter, reverb included, explains.

    Model, per STFT bin f and frame t: wet(f, t) = g(t) * sum_k H(f, k) dry(f, t - k), with K = NL_LAGS
    complex taps per bin and one real gain per frame, fitted by alternating least squares.
    """
    hop = NL_NPERSEG // 4
    _, _, X = stft(dry, sr, nperseg=NL_NPERSEG, noverlap=NL_NPERSEG - hop, boundary=None)
    _, _, Y = stft(wet[: len(dry)], sr, nperseg=NL_NPERSEG, noverlap=NL_NPERSEG - hop, boundary=None)
    T = X.shape[1]
    L = np.stack([np.pad(X, ((0, 0), (k, 0)))[:, :T] for k in range(NL_LAGS)], -1)  # F x T x K
    g = np.ones(T)
    for _ in range(NL_ITERS):
        A = L * g[None, :, None]
        AH = np.conj(A).transpose(0, 2, 1)
        H = np.linalg.solve(AH @ A + 1e-9 * np.eye(NL_LAGS)[None], AH @ Y[:, :, None])[..., 0]
        M = (L @ H[:, :, None])[..., 0]
        g = np.maximum(np.real((np.conj(M) * Y).sum(0)) / np.maximum((np.abs(M) ** 2).sum(0), 1e-30), 1e-6)
    R = Y - g * M
    level = _db((np.abs(X) ** 2).sum(0))
    speech = np.arange(T) * hop + NL_NPERSEG <= int(speech_seconds * sr)
    loud = speech & (level >= np.percentile(level[speech & (level > level[speech].max() - 40)], 90))
    return float(np.median(_db((np.abs(R[:, loud]) ** 2).sum(0) / np.maximum((np.abs(Y[:, loud]) ** 2).sum(0), 1e-30))))


def band_difference(est, ref, sr, speech_seconds=4.0):
    """Half-octave band levels of est minus ref over the speech part: (band centres in Hz, dB)."""
    n = int(speech_seconds * sr)
    return np.sqrt(BANDS_HZ[:-1] * BANDS_HZ[1:]), _band_levels(est[:n], sr) - _band_levels(ref[:n], sr)


def describe_pair(dry, wet, sr, speech_seconds=4.0):
    n = int(speech_seconds * sr)
    meter = pyloudnorm.Meter(sr)
    d_speech, w_speech = dry[:n], wet[:n]
    lines = []
    ld, lw = meter.integrated_loudness(dry), meter.integrated_loudness(wet)
    lines.append(f"loudness: dry {ld:.1f} LUFS, processed {lw:.1f} LUFS (change {lw - ld:+.1f} dB)")
    pd, pw = 20 * np.log10(np.abs(dry).max() + 1e-12), 20 * np.log10(np.abs(wet).max() + 1e-12)
    lines.append(f"peak: dry {pd:.1f} dBFS, processed {pw:.1f} dBFS")
    cd = pd - _db(np.mean(d_speech ** 2))
    cw = pw - _db(np.mean(w_speech ** 2))
    lines.append(f"crest factor (peak minus RMS): dry {cd:.1f} dB, processed {cw:.1f} dB")

    # Level change by input level: compression lowers loud frames more than quiet ones.
    fd, fw = _frames_db(d_speech, sr), _frames_db(w_speech, sr)
    active = fd > fd.max() - 40
    gain = fw[active] - fd[active]
    q = np.percentile(fd[active], [25, 50, 90])
    quiet = gain[fd[active] <= q[0]]
    mid = gain[(fd[active] > q[0]) & (fd[active] <= q[1])]
    loud = gain[fd[active] >= q[2]]
    lines.append("level change by input level (50 ms frames): quietest quarter {:+.1f} dB, "
                 "second quarter {:+.1f} dB, loudest tenth {:+.1f} dB".format(
                     np.median(quiet), np.median(mid), np.median(loud)))
    rng_d = np.percentile(fd[active], 95) - np.percentile(fd[active], 10)
    rng_w = np.percentile(fw[active], 95) - np.percentile(fw[active], 10)
    lines.append(f"dynamic range (95th minus 10th percentile of frame level): dry {rng_d:.1f} dB, "
                 f"processed {rng_w:.1f} dB")

    # Spectrum: processed minus dry, per half-octave band, over the speech part.
    diff = _band_levels(w_speech, sr) - _band_levels(d_speech, sr)
    centers = np.sqrt(BANDS_HZ[:-1] * BANDS_HZ[1:])
    lines.append("band level change, processed minus dry (band centre: dB): " + ", ".join(
        f"{c:.0f} Hz: {v:+.1f}" for c, v in zip(centers, diff)))

    # Tail: the dry clip is silent after the speech; anything there in the processed clip is decay.
    # The speech is cut off mid-word, so filters ring briefly; the first 50 ms are skipped.
    if len(wet) >= n + int(TAIL_WINDOWS_S[-1][1] * sr):
        levels = tail_levels(wet, sr, speech_seconds)
        head = (f"tail after the speech ends (dry is silent there; the first {TAIL_SKIP_S * 1000:.0f} ms are skipped, "
                f"since cutting off the speech makes any filter ring briefly): ")
        if max(levels) < TAIL_FLOOR_DB:
            lines.append(head + f"none (below {TAIL_FLOOR_DB:.0f} dB)")
        else:
            lines.append(head + ", ".join(f"{a * 1000:.0f}-{b * 1000:.0f} ms {max(v, -120):.1f} dB"
                                          for (a, b), v in zip(TAIL_WINDOWS_S, levels))
                         + " relative to the processed speech")
    lines.append(f"spectral flatness: dry {_flatness_db(d_speech, sr):.1f} dB, "
                 f"processed {_flatness_db(w_speech, sr):.1f} dB")
    lines.append(f"nonlinear part of the loudest frames: {nonlinear_share(dry, wet, sr, speech_seconds):.1f} dB "
                 f"relative to the processed signal (what remains after the best fit of a linear filter lasting up to "
                 f"0.46 s, which covers EQ and reverb, followed by a gain that varies every 12 ms)")
    return "\n".join(lines)
