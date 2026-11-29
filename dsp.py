"""dsp.py -- team 25 (HotBox), Module 2 "The Doorbell's Ears".

Everything the laptop side needs that is not board I/O:
    quantise / dequantise / pack / unpack   (Mission 2)
    sqnr_db, spectrum_db                    (Mission 2)
    features                                (Mission 3, same recipe as features.h)
    stream payload helpers                  (Missions 1, 4, 5)
"""
import numpy as np

from team_audio import clip_list, get_clip

TEAM = 25
FMT_BITS = {"i16": 16, "i8": 8}
FMT_BYTES = {"f32": 4, "i16": 2, "i8": 1}


# ---------------------------------------------------------------- quantisation
def quantise(x, bits, S=1.0):
    """README formula: q = clip(round(x / S * (2**(b-1) - 1)), -2**(b-1), 2**(b-1) - 1)."""
    qmax = 2 ** (bits - 1) - 1
    q = np.clip(np.round(np.asarray(x, np.float64) / S * qmax), -qmax - 1, qmax)
    return q.astype(np.int16 if bits == 16 else np.int8)


def dequantise(q, bits, S=1.0):
    """xhat = q * S / (2**(b-1) - 1)  (float32, as the board computes it)."""
    qmax = 2 ** (bits - 1) - 1
    return (q.astype(np.float32) * np.float32(1.0 / qmax) * np.float32(S)).astype(np.float32)


def pack(x, fmt, S=1.0):
    """float samples -> the bytes the board expects for fmt."""
    if fmt == "f32":
        return np.asarray(x, "<f4").tobytes()
    q = quantise(x, FMT_BITS[fmt], S)
    return q.astype("<i2" if fmt == "i16" else np.int8).tobytes()


def unpack(b, fmt, S=1.0):
    """bytes -> float32 samples, exactly as pushSamples() on the board decodes them."""
    if fmt == "f32":
        return np.frombuffer(b, "<f4").copy()
    q = np.frombuffer(b, "<i2" if fmt == "i16" else np.int8)
    return dequantise(q, FMT_BITS[fmt], S)


def sqnr_db(x, xhat):
    x = np.asarray(x, np.float64); e = x - np.asarray(xhat, np.float64)
    return 10 * np.log10(np.sum(x ** 2) / max(np.sum(e ** 2), 1e-30))


def spectrum_db(x, fs):
    X = np.fft.rfft(np.asarray(x, np.float64) * np.hanning(len(x)))
    return np.fft.rfftfreq(len(x), 1 / fs), 20 * np.log10(np.abs(X) / len(x) + 1e-12)


def alias_freq(f, fs):
    """Where a tone at f lands after sampling at fs: distance from the nearest multiple of fs."""
    return abs(f - fs * round(f / fs))


# ---------------------------------------------------------------- features (README section 5)
def mel_filterbank(fs, nfft, mels, fmin=20.0):
    hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
    mel2hz = lambda m: 700.0 * (10 ** (m / 2595.0) - 1.0)
    edge = mel2hz(np.linspace(hz2mel(fmin), hz2mel(fs / 2.0), mels + 2))
    f = np.arange(nfft // 2 + 1) * fs / nfft
    W = np.zeros((mels, f.size))
    for m in range(mels):
        lo, ce, hi = edge[m], edge[m + 1], edge[m + 2]
        up = (f > lo) & (f <= ce)
        dn = (f > ce) & (f < hi)
        W[m, up] = (f[up] - lo) / (ce - lo)
        W[m, dn] = (hi - f[dn]) / (hi - ce)
    return W


def dct_ortho(mels, n):
    m = np.arange(mels)
    D = np.cos(np.pi * np.arange(n)[:, None] * (2 * m + 1) / (2.0 * mels))
    D[0] *= np.sqrt(1.0 / mels); D[1:] *= np.sqrt(2.0 / mels)
    return D


def features(x, fs=16000, win=480, hop=320, nfft=512, mels=40, mfcc=0):
    """(frames, mels or mfcc) log-mel / MFCC; frame k = samples k*hop .. k*hop+win-1, whole frames only."""
    x = np.asarray(x, np.float64)
    n = 0 if len(x) < win else 1 + (len(x) - win) // hop
    if n == 0:
        return np.zeros((0, mfcc or mels))
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    fr = x[idx] * np.hanning(win)
    P = np.abs(np.fft.rfft(fr, nfft)) ** 2 / nfft
    L = 10 * np.log10(np.maximum(P @ mel_filterbank(fs, nfft, mels).T, 1e-10))
    return L @ dct_ortho(mels, mfcc).T if mfcc else L


# ---------------------------------------------------------------- whole-recording helpers
def all_clips(fs=16000, antialias=True, team=TEAM):
    """The 144 clips back to back: (float32 samples, [(clip_id, label), ...])."""
    cl = clip_list(team)
    return np.concatenate([get_clip(team, cid, fs, antialias) for cid, _ in cl]), cl


def frame_labels(first_sample, win, fs, clips, clip_len=None):
    """Label each frame from first_sample. A frame that straddles two clips gets label None
    (we drop it: half of it is the next word, so no label is honest)."""
    clip_len = clip_len or fs
    first = np.asarray(first_sample, np.int64)
    a = first // clip_len; b = (first + win - 1) // clip_len
    ok = (a == b) & (a < len(clips))
    labels = np.array([clips[i][1] if k else "" for i, k in zip(np.minimum(a, len(clips) - 1), ok)], dtype=object)
    return a, labels, ok
