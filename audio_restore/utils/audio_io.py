from __future__ import annotations
import numpy as np
import ubelt as ub

def read_audio(path):
    """Read audio using soundfile.

    Returns:
        y (np.ndarray): shape (n,) or (n, c)
        sr (int)
    """
    import soundfile as sf
    path = ub.Path(path)
    y, sr = sf.read(str(path), always_2d=True)
    # shape (n, c)
    return y.astype(np.float32), int(sr)

def to_mono(y: np.ndarray) -> np.ndarray:
    if y.ndim == 1:
        return y
    return y.mean(axis=1)

def safe_db(x, amin=1e-12):
    x = np.maximum(x, amin)
    return 20.0 * np.log10(x)
