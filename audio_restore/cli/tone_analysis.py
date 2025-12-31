"""
Glossary
========

This module detects persistent tonal interference (horizontal lines in a
spectrogram) by analyzing a time-frequency representation of audio and then
measuring which frequencies behave like stable, narrowband tones over time.

STFT
    Short-Time Fourier Transform. A windowed FFT computed over time frames,
    producing a complex-valued time-frequency representation. In this module we
    typically work with the magnitude (or magnitude in dB).

Spectrogram (S_db)
    A 2D array indexed by frequency and time: S_db[f, t] is the magnitude of the
    STFT at frequency bin f and time frame t, expressed in dB. Visualized as an
    image where horizontal ridges correspond to constant-frequency tones.

Frequency bin
    A discrete frequency index in the STFT corresponding to a specific
    frequency in Hz determined by the FFT size and sample rate. Narrow tones
    often occupy one or a few adjacent bins.

Long-term spectrum (P_db)
    A 1D summary spectrum derived from the spectrogram by aggregating across
    time for each frequency bin (typically the median over time). Persistent
    tonal interference appears as narrow spikes in this spectrum.

Baseline (baseline_db)
    A smooth estimate of the local “typical” level of the long-term spectrum,
    computed via a sliding-window statistic in frequency (e.g., moving
    percentile). The baseline approximates the broad spectral envelope / noise
    floor, excluding narrow spikes.

Whitening / residual (residual_db)
    The baseline-subtracted long-term spectrum: residual_db = P_db - baseline_db.
    Whitening makes narrowband tonal spikes stand out above local context so they
    can be found by peak detection even when the overall spectrum slopes.

Baseline width (baseline_width_hz)
    The width (in Hz) of the sliding frequency window used to compute the
    baseline. Larger widths yield a smoother baseline; too-small widths can
    follow dense spike fields and suppress them.

Baseline percentile (baseline_percentile)
    The percentile used in the sliding window baseline estimator. Low
    percentiles (e.g., 10–30%) track the lower envelope and are robust when
    spikes are dense (common in high frequencies of VHS captures).

Peak
    A local maximum in the whitened residual spectrum. Each peak is a candidate
    tone center frequency.

Peak prominence (prominence_db)
    A measure of how strongly a peak stands out relative to its surrounding
    neighborhood in the residual spectrum. Prominence is preferred over simple
    height thresholds because it adapts to local context.

Peak distance (peak_distance_hz)
    A minimum separation constraint between detected peaks to avoid reporting
    multiple nearby maxima as separate tones.

Candidate tone
    A detected peak along with estimated properties (center frequency f0_hz,
    bandwidth bw_hz, Q-factor, persistence, optional drift). Candidates are
    typically written to a YAML file for later review and filtering.

Persistence
    A measure of how constant a tone is over time, computed as the fraction of
    STFT frames where energy at th
"""
from __future__ import annotations
import json
import ubelt as ub
import scriptconfig as scfg
import yaml

from audio_restore.utils.audio_io import read_audio, to_mono
from audio_restore.utils.stft import stft_db
from audio_restore.utils import tone_detect
from audio_restore.utils.plotting import plot_spectrum, plot_spectrogram


class ToneAnalysisConfig(scfg.DataConfig):
    input_wav = scfg.Value(None, required=True, help='Input wav (e.g. work/00_audio.wav)', position=1)
    workdir = scfg.Value(None, help='Project root (default: inferred from input_wav)')
    notes_dpath = scfg.Value(None, help='Where to write notes (default: <workdir>/notes/tone_analysis)')
    force = scfg.Value(False, isflag=True)

    # STFT
    n_fft = scfg.Value(16384)
    hop = scfg.Value(2048)
    window = scfg.Value('hann')
    min_freq = scfg.Value(0.0)
    max_freq = scfg.Value(None)

    # Detection
    baseline_width_hz = scfg.Value(200.0, help=ub.paragraph(
        '''
        Sliding-window width (Hz) used to estimate the smooth baseline of the
        time-median spectrum. Larger values keep dense HF spikes from being absorbed
        into the baseline; smaller values follow local structure more closely.
        '''
    ))

    prominence_db = scfg.Value(6.0, help=ub.paragraph(
        '''
        Minimum peak prominence (dB) on the whitened residual spectrum. Lower values
        detect more tones (more false positives); higher values keep only strong,
        locally-distinct spikes.
        '''
    ))

    persistence_min = scfg.Value(0.60, help=ub.paragraph(
        '''
        Minimum persistence fraction for a candidate tone. Persistence is the fraction
        of STFT frames where the tone bin stays above its threshold; higher values
        favor constant interference over musical partials.
        '''
    ))

    width_db = scfg.Value(6.0, help=ub.paragraph(
        '''
        Peak drop (dB) used to estimate bandwidth: measure width where residual falls
        to (peak - width_db). Smaller values yield wider notches (safer for drift);
        larger values yield narrower notches (more surgical).
        '''
    ))

    peak_distance_hz = scfg.Value(10.0, help=ub.paragraph(
        '''
        Minimum separation (Hz) between detected peaks. Lower values allow dense
        comb-like tone patterns; higher values prevent near-duplicate peaks but can
        suppress closely-spaced interference lines.
        '''
    ))

    track_drift = scfg.Value(False, isflag=True, help=ub.paragraph(
        '''
        If enabled, track each tone over time and report peak-to-peak drift (Hz) by
        searching for the strongest bin near f0 in each frame. Helps choose safer
        notch widths when tones wobble or jitter.
        '''
    ))

    drift_window_hz = scfg.Value(200.0, help=ub.paragraph(
        '''
        Half-width (Hz) of the frequency neighborhood searched when tracking drift:
        [f0 - drift_window_hz, f0 + drift_window_hz]. Larger windows tolerate more
        drift but can hop to nearby tones; smaller windows may underestimate drift.
        '''
    ))

    baseline_percentile = scfg.Value(50.0, help=ub.paragraph(
        '''
        Percentile used for the sliding baseline estimator. Low percentiles (10–30)
        track the lower envelope and preserve dense HF spikes; higher percentiles act
        more like a median and may subtract dense spike fields away.
        '''
    ))

    persistence_drop_db = scfg.Value(3.0, help=ub.paragraph(
        '''
        Persistence threshold margin (dB): a tone counts as “present” in a frame if its
        bin energy exceeds (median_bin_energy - persistence_drop_db). Larger values are
        more lenient to modulation/noise; smaller values are stricter.
        '''
    ))


    # Priors
    use_priors = scfg.Value(False, isflag=True, help=ub.paragraph(
        '''
        Enable optional priors for common analog interference (mains harmonics and
        PAL/NTSC line-related whine) to label nearby peaks and propose weak candidates.
        Detection still depends on measured residuals to avoid forcing false notches.
        '''
    ))

    mains_hz = scfg.Value(60.0, help=ub.paragraph(
        '''
        Base mains frequency (Hz) for hum priors (usually 50 or 60). When priors are
        enabled, harmonics up to a reasonable limit are considered for labeling /
        candidate suggestions.
        '''
    ))

    video_standard = scfg.Value('auto', help=ub.paragraph(
        '''
        Video standard for line-frequency priors: "pal" (~15625 Hz), "ntsc" (~15734 Hz),
        or "auto" (enable both). Used only when priors are enabled to label/propose
        candidates near known VHS/TV interference frequencies.
        '''
    ))


    # Plot
    db_floor = scfg.Value(-90.0)
    db_ceil = scfg.Value(0.0)

    verbose = scfg.Value(1)


def main(argv=1, **kwargs):
    cfg = ToneAnalysisConfig.cli(argv=argv, data=kwargs, strict=True, verbose='auto')
    input_wav = ub.Path(cfg.input_wav).absolute()

    if cfg.workdir is None:
        # infer: .../<workdir>/work/00_audio.wav
        cfg.workdir = str(input_wav.parent.parent) if input_wav.parent.name == 'work' else str(input_wav.parent)

    workdir = ub.Path(cfg.workdir).absolute()
    notes_dpath = ub.Path(cfg.notes_dpath) if cfg.notes_dpath is not None else (workdir / 'notes' / 'tone_analysis')
    notes_dpath = notes_dpath.absolute()
    notes_dpath.ensuredir()

    if cfg.verbose:
        print('read_audio')
    y, sr = read_audio(input_wav)
    if cfg.verbose:
        print('to_mono')
    y_mono = to_mono(y)

    if cfg.verbose:
        print('stft_db')
    S_db, freqs, times = stft_db(y_mono, sr, n_fft=cfg.n_fft, hop=cfg.hop, window=cfg.window)

    # Limit frequency range for plots / analysis if requested
    if cfg.max_freq is not None:
        mask = freqs <= float(cfg.max_freq)
        S_db = S_db[mask, :]
        freqs = freqs[mask]
    if cfg.min_freq:
        mask = freqs >= float(cfg.min_freq)
        S_db = S_db[mask, :]
        freqs = freqs[mask]

    if cfg.verbose:
        print('analyze_tones')

    info = tone_detect.analyze_tones(
        S_db, freqs, times,
        baseline_width_hz=cfg.baseline_width_hz,
        prominence_db=cfg.prominence_db,
        persistence_min=cfg.persistence_min,
        width_db=cfg.width_db,
        peak_distance_hz=cfg.peak_distance_hz,
        track_drift=cfg.track_drift,
        drift_window_hz=cfg.drift_window_hz,
        use_priors=cfg.use_priors,
        mains_hz=cfg.mains_hz,
        video_standard=cfg.video_standard,

        persistence_drop_db=cfg.persistence_drop_db,
        baseline_percentile=cfg.baseline_percentile,
    )

    candidates = info['candidates']

    if cfg.verbose:
        print('summarize_candidates')
    top_lines = tone_detect.summarize_candidates(candidates, top=None)
    (notes_dpath / 'top_candidates.txt').write_text('\n'.join(top_lines) + '\n')

    # Suggest gain_db if missing
    for c in candidates:
        if 'gain_db' not in c:
            prom = float(c.get('prominence_db', 0))
            # heuristic: 0.8x prominence, clamp
            gain = -max(12.0, min(45.0, 0.8 * prom))
            c['gain_db'] = float(gain)

    payload = {
        'meta': {
            'input_wav': str(input_wav),
            'sample_rate': sr,
            'stft': {'n_fft': cfg.n_fft, 'hop': cfg.hop, 'window': cfg.window},
            'detection': {
                'baseline_width_hz': cfg.baseline_width_hz,
                'prominence_db': cfg.prominence_db,
                'persistence_min': cfg.persistence_min,
                'width_db': cfg.width_db,
                'peak_distance_hz': cfg.peak_distance_hz,
                'track_drift': bool(cfg.track_drift),
                'drift_window_hz': cfg.drift_window_hz,
                'use_priors': bool(cfg.use_priors),
                'mains_hz': cfg.mains_hz,
                'video_standard': cfg.video_standard,
            }
        },
        'candidates': candidates,
    }

    if cfg.verbose:
        print('Wrote:', notes_dpath)
        print(f'Candidates: {len(candidates)}')
        for line in top_lines:
            print('  ' + line)

    yaml_fpath = notes_dpath / 'tone_candidates.yaml'
    json_fpath = notes_dpath / 'tone_candidates.json'
    if (not yaml_fpath.exists()) or cfg.force:
        if cfg.verbose:
            print(f'write {yaml_fpath}')
        yaml_fpath.write_text(yaml.safe_dump(payload, sort_keys=False))
    if (not json_fpath.exists()) or cfg.force:
        if cfg.verbose:
            print(f'write {json_fpath}')
        json_fpath.write_text(json.dumps(payload, indent=2))

    # Plots
    if cfg.verbose:
        print('plot spectrum_annotated')
    plot_spectrum(
        freqs, info['P_db'],
        baseline_db=info['baseline_db'],
        residual_db=info['residual_db'],
        candidates=candidates,
        out_fpath=notes_dpath / 'spectrum_annotated.png',
        title='Median spectrum + baseline/residual (annotated)',
    )
    if cfg.verbose:
        print('plot spectrum_raw')
    plot_spectrum(
        freqs, info['P_db'],
        baseline_db=info['baseline_db'],
        residual_db=info['residual_db'],
        candidates=None,
        out_fpath=notes_dpath / 'spectrum_raw.png',
        title='Median spectrum + baseline/residual (raw)',
    )


    plot_spectrum(
        freqs,
        info['residual_db'],
        candidates=candidates[:50],
        out_fpath=notes_dpath / 'residual_annotated.png',
        title='Whitened residual (annotated)',
    )


    if cfg.verbose:
        print('plot spectrogram_annotated')
    plot_spectrogram(
        freqs, times, S_db,
        candidates=candidates,
        out_fpath=notes_dpath / 'spectrogram_annotated.png',
        title='Spectrogram (annotated)',
        db_floor=cfg.db_floor,
        db_ceil=cfg.db_ceil,
    )
    if cfg.verbose:
        print('plot spectrogram_raw')
    plot_spectrogram(
        freqs, times, S_db,
        candidates=None,
        out_fpath=notes_dpath / 'spectrogram_raw.png',
        title='Spectrogram (raw)',
        db_floor=cfg.db_floor,
        db_ceil=cfg.db_ceil,
    )

    if 0:
        # High and low views
        if cfg.verbose:
            print('plot spectrogram_low_annotated')
        plot_spectrogram(
            freqs, times, S_db,
            candidates=candidates[:50],
            out_fpath=notes_dpath / 'spectrogram_low_annotated.png',
            title='Spectrogram low band (annotated)',
            flim=(0, 2000),
            db_floor=cfg.db_floor,
            db_ceil=cfg.db_ceil,
        )
        if cfg.verbose:
            print('plot spectrogram_high_annotated')
        plot_spectrogram(
            freqs, times, S_db,
            candidates=candidates[:50],
            out_fpath=notes_dpath / 'spectrogram_high_annotated.png',
            title='Spectrogram high band (annotated)',
            flim=(6000, float(freqs[-1])),
            db_floor=cfg.db_floor,
            db_ceil=cfg.db_ceil,
        )

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
