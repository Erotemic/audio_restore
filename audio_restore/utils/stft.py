from __future__ import annotations
import numpy as np
from .audio_io import safe_db

def _hann(n):
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)

def stft_db(y, sr, *, n_fft=16384, hop=2048, window='hann', center=True):
    """Compute magnitude STFT and return dB spectrogram.

    Args:
        y: mono float array
        sr: sample rate
        n_fft: fft size
        hop: hop size
        window: 'hann'
        center: pad so frames centered like librosa

    Returns:
        S_db: (n_freq, n_frames) in dB
        freqs: (n_freq,)
        times: (n_frames,)
    """
    y = np.asarray(y, dtype=np.float32)
    if center:
        pad = n_fft // 2
        y = np.pad(y, (pad, pad), mode='reflect')
    if window == 'hann':
        win = _hann(n_fft).astype(np.float32)
    else:
        raise KeyError(window)

    n = len(y)
    if n < n_fft:
        y = np.pad(y, (0, n_fft - n), mode='constant')
        n = len(y)

    n_frames = 1 + (n - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        y,
        shape=(n_frames, n_fft),
        strides=(y.strides[0] * hop, y.strides[0]),
        writeable=False
    )
    frames = frames * win[None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=1)
    mag = np.abs(spec).T  # (n_freq, n_frames)
    S_db = safe_db(mag)

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    times = (np.arange(n_frames) * hop) / sr
    return S_db, freqs, times
