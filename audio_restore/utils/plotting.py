from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

def plot_spectrum(freqs, P_db, *, baseline_db=None, residual_db=None, candidates=None, out_fpath=None, title=None, flim=None):
    fig = plt.figure(figsize=(16, 6))
    ax = plt.gca()
    ax.plot(freqs, P_db, label='median spectrum (dB)')
    if baseline_db is not None:
        ax.plot(freqs, baseline_db, label='baseline', alpha=0.8)
    if residual_db is not None:
        ax2 = ax.twinx()
        ax2.plot(freqs, residual_db, label='residual', alpha=0.6)
        ax2.set_ylabel('Residual (dB)')
    if candidates:
        for c in candidates:
            f0 = c['f0_hz']
            ax.axvline(f0, alpha=0.4)
            ax.text(f0, np.nanmax(P_db), f"{f0:.0f}", rotation=90, va='top', ha='center', fontsize=7)
    ax.set_xlabel('Frequency (Hz)')
    ax.set_ylabel('dB')
    if title:
        ax.set_title(title)
    if flim:
        ax.set_xlim(flim)
    ax.legend(loc='best')
    fig.tight_layout()
    if out_fpath is not None:
        fig.savefig(out_fpath, dpi=150)
        plt.close(fig)
    return fig

def plot_spectrogram(freqs, times, S_db, *, candidates=None, out_fpath=None, title=None, flim=None, tlim=None, db_floor=-90, db_ceil=0):
    S = np.clip(S_db, db_floor, db_ceil)
    fig = plt.figure(figsize=(16, 6))
    ax = plt.gca()
    extent = [times[0], times[-1], freqs[0], freqs[-1]]
    ax.imshow(S, origin='lower', aspect='auto', extent=extent)
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Frequency (Hz)')
    if title:
        ax.set_title(title)
    if flim:
        ax.set_ylim(flim)
    if tlim:
        ax.set_xlim(tlim)
    if candidates:
        for c in candidates:
            ax.axhline(c['f0_hz'], alpha=0.6)
    fig.tight_layout()
    if out_fpath is not None:
        fig.savefig(out_fpath, dpi=150)
        plt.close(fig)
    return fig
