from __future__ import annotations
import math
import ubelt as ub  # NOQA
import numpy as np
from scipy.signal import find_peaks


def _moving_median(x, k):
    # k odd
    k = int(k)
    if k < 3:
        return x.copy()
    if k % 2 == 0:
        k += 1
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode='edge')
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.median(xp[i:i+k])
    return out


def _moving_percentile(x, k, q=20.0):
    """
    Rolling percentile filter.

    For dense tonal spikes (common above ~10kHz in VHS captures), a *median*
    baseline can ride up onto the spikes and subtract them out. A low percentile
    (e.g. 10-30%) tracks the lower envelope, preserving spikes in the residual.
    """
    k = int(k)
    if k < 3:
        return x.copy()
    if k % 2 == 0:
        k += 1
    q = float(q)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode='edge')
    out = np.empty_like(x)
    for i in range(len(x)):
        out[i] = np.percentile(xp[i:i+k], q)
    return out


def _hz_to_bin(freqs, hz):
    return int(np.clip(np.searchsorted(freqs, hz), 0, len(freqs) - 1))

def compute_longterm_spectrum(S_db, agg='median'):
    if agg == 'median':
        return np.median(S_db, axis=1)
    elif agg == 'mean':
        return np.mean(S_db, axis=1)
    else:
        raise KeyError(agg)

def whiten_spectrum(P_db, freqs, baseline_width_hz=200.0, baseline_percentile=20.0):
    df = float(freqs[1] - freqs[0])
    k = max(3, int(round(baseline_width_hz / df)))
    baseline = _moving_percentile(P_db, k, q=baseline_percentile)
    residual = P_db - baseline
    return residual, baseline

def estimate_bandwidth(residual_db, freqs, idx, width_db=6.0):
    peak = residual_db[idx]
    thr = peak - width_db
    i = idx
    while i > 0 and residual_db[i] > thr:
        i -= 1
    j = idx
    while j < len(residual_db) - 1 and residual_db[j] > thr:
        j += 1
    bw = float(freqs[j] - freqs[i])
    bw = max(bw, float(freqs[1] - freqs[0]))
    return bw, float(freqs[i]), float(freqs[j])

def estimate_persistence(S_db, idx, *, drop_db=9.0):
    row = S_db[idx, :]
    med = float(np.median(row))
    thr = med - drop_db
    return float(np.mean(row > thr))

def estimate_drift(S_db, freqs, idx, *, drift_window_hz=200.0):
    f0 = freqs[idx]
    lo = _hz_to_bin(freqs, f0 - drift_window_hz)
    hi = _hz_to_bin(freqs, f0 + drift_window_hz)
    sub = S_db[lo:hi+1, :]
    arg = np.argmax(sub, axis=0)
    track = freqs[lo + arg]
    drift = float(track.max() - track.min())
    return drift

def apply_priors(freqs, *, mains_hz=60.0, video_standard='auto'):
    priors = []
    # mains + harmonics up to 2k
    for h in range(1, 40):
        f = mains_hz * h
        if f > 2000:
            break
        priors.append((f, 'mains_hum'))
    if video_standard in {'auto', 'pal'}:
        priors.extend([(15625.0, 'pal_line'), (7812.5, 'pal_half_line')])
    if video_standard in {'auto', 'ntsc'}:
        priors.extend([(15734.0, 'ntsc_line'), (7867.0, 'ntsc_half_line')])
    # filter to range
    priors = [(f, k) for f, k in priors if freqs[0] <= f <= freqs[-1]]
    return priors

def analyze_tones(S_db, freqs, times, *,
                 baseline_width_hz=200.0,
                 prominence_db=12.0,
                 baseline_percentile=50.0,
                 persistence_min=0.85,
                 persistence_drop_db=3.0,
                 width_db=6.0,
                 peak_distance_hz=10.0,
                 track_drift=False,
                 drift_window_hz=200.0,
                 use_priors=False,
                 mains_hz=60.0,
                 video_standard='auto'):
    P_db = compute_longterm_spectrum(S_db, agg='median')

    residual, baseline = whiten_spectrum(
        P_db, freqs,
        baseline_width_hz=baseline_width_hz,
        baseline_percentile=baseline_percentile,
    )

    df = float(freqs[1] - freqs[0])
    distance_bins = max(1, int(round(peak_distance_hz / df)))

    # Use true prominence-based peak detection (SciPy).
    peak_idxs, props = find_peaks(
        residual,
        prominence=float(prominence_db),
        distance=distance_bins,
    )
    peak_idxs = peak_idxs.astype(int)

    # Debug: keep the raw peaks list (freq + prom + height)
    peak_debug = []
    prominences = props.get('prominences', None)

    for j, idx in enumerate(peak_idxs):
        peak_debug.append({
            'idx': int(idx),
            'f0_hz': float(freqs[idx]),
            'height_db': float(residual[idx]),
            'prominence_db': float(prominences[j]) if prominences is not None else float(residual[idx]),
        })
    print(f'peak_debug = {ub.urepr(peak_debug, nl=1)}')

    candidates = []
    for idx in peak_idxs:
        pers = estimate_persistence(S_db, idx, drop_db=float(persistence_drop_db))

        if pers < persistence_min:
            print(f'Reject idx={idx} for low {pers=}')
            continue
        keep = pers >= persistence_min
        bw, fL, fR = estimate_bandwidth(residual, freqs, idx, width_db=width_db)
        f0 = float(freqs[idx])
        q = float(f0 / bw) if bw > 0 else 9999.0
        # If SciPy computed prominence, prefer that value (it differs from height).
        prom = float(residual[idx])
        if props is not None and 'prominences' in props:
            # props aligns with peak_idxs in order returned.
            # We need index into returned arrays; easiest: build a map once.
            pass
        cand = {
            'f0_hz': f0,
            'bw_hz': float(bw),
            'q': q,
            'prominence_db': float(residual[idx]),
            'persistence': pers,
            'drift_hz': 0.0,
            'kind': 'detected',
            'action': 'notch',
        }
        if not keep:
            cand['action'] = 'reject_low_persistence'
        if track_drift:
            cand['drift_hz'] = estimate_drift(S_db, freqs, idx, drift_window_hz=drift_window_hz)
        candidates.append(cand)

    # Replace prominence_db field with SciPy prominences (true prominence) if available
    if props is not None and 'prominences' in props and len(candidates):
        # Build index map from peak bin -> prominence
        prom_map = {int(p): float(pr) for p, pr in zip(peak_idxs, props['prominences'])}
        for c in candidates:
            pbin = _hz_to_bin(freqs, c['f0_hz'])
            if pbin in prom_map:
                c['prominence_db'] = prom_map[pbin]

    if use_priors:
        pri = apply_priors(freqs, mains_hz=mains_hz, video_standard=video_standard)
        # add prior if nearby candidate exists; else only add if residual at bin is above half threshold
        for f, kind in pri:
            idx = _hz_to_bin(freqs, f)
            # if already have a nearby tone, tag it
            near = min(candidates, key=lambda c: abs(c['f0_hz'] - f), default=None)
            if near is not None and abs(near['f0_hz'] - f) < max(5.0, 2*df):
                near['kind'] = kind
                continue
            if residual[idx] >= (prominence_db * 0.6):
                pers = estimate_persistence(S_db, idx, drop_db=float(persistence_drop_db))
                bw, fL, fR = estimate_bandwidth(residual, freqs, idx, width_db=width_db)
                f0 = float(freqs[idx])
                q = float(f0 / bw) if bw > 0 else 9999.0
                candidates.append({
                    'f0_hz': f0, 'bw_hz': float(bw), 'q': q,
                    'prominence_db': float(residual[idx]),
                    'persistence': pers,
                    'drift_hz': 0.0,
                    'kind': kind,
                    'action': 'notch',
                })

    # sort by score
    candidates.sort(key=lambda c: (c['prominence_db'] * c['persistence']), reverse=True)
    return {
        'P_db': P_db,
        'baseline_db': baseline,
        'residual_db': residual,
        'candidates': candidates,
    }

def filter_candidates(candidates, *, max_notches=None, min_prominence_db=None, min_persistence=None):
    out = []
    for c in candidates:
        if c.get('action', 'notch') != 'notch':
            continue
        if min_prominence_db is not None and c.get('prominence_db', 0) < min_prominence_db:
            continue
        if min_persistence is not None and c.get('persistence', 0) < min_persistence:
            continue
        out.append(c)
    if max_notches is not None:
        out = out[:int(max_notches)]
    return out

def summarize_candidates(candidates, top=10):
    lines = []
    for c in candidates[:top]:
        lines.append(f"{c['f0_hz']:.2f} Hz  prom={c['prominence_db']:.1f} dB  pers={c['persistence']:.2f}  bw={c['bw_hz']:.2f} Hz  kind={c.get('kind','')}")
    return lines
