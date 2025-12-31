from __future__ import annotations
import json
import shlex
import ubelt as ub
import scriptconfig as scfg
import yaml

from audio_restore.utils.audio_io import read_audio, to_mono
from audio_restore.utils.stft import stft_db
from audio_restore.utils.tone_detect import filter_candidates
from audio_restore.utils.plotting import plot_spectrum, plot_spectrogram


class ToneCleanupConfig(scfg.DataConfig):
    input_wav = scfg.Value(None, required=True, help='Input wav', position=1)
    candidates_yaml = scfg.Value(None, required=True, help='tone_candidates.yaml from tone_analysis')
    output_wav = scfg.Value(None, help='Output wav (default: <workdir>/work/10_dewhine.wav)')
    workdir = scfg.Value(None, help='Project root (default: inferred from input_wav)')
    force = scfg.Value(False, isflag=True)

    method = scfg.Value('sox', help='sox|ffmpeg')
    sox = scfg.Value('sox')
    ffmpeg = scfg.Value('ffmpeg')

    max_notches = scfg.Value(None)
    min_prominence_db = scfg.Value(None)
    min_persistence = scfg.Value(None)

    q_scale = scfg.Value(1.25, help='Widen notches by dividing Q by this factor (>1 = wider)')

    write_removed = scfg.Value(False, isflag=True, help='Write removed.wav = original - processed')
    make_plots = scfg.Value(False, isflag=True)

    # STFT plot settings (if make_plots)
    n_fft = scfg.Value(16384)
    hop = scfg.Value(2048)
    db_floor = scfg.Value(-90.0)
    db_ceil = scfg.Value(0.0)

    verbose = scfg.Value(1)


def _run(cmd, verbose=0):
    info = ub.cmd(cmd, verbose=verbose >= 2)
    if info['ret'] != 0:
        raise RuntimeError(ub.codeblock(f'''
        Command failed with {info['ret']}
        cmd={cmd}
        stdout:
        {info['out']}
        stderr:
        {info['err']}
        '''))
    return info


def _sox_equalizer_cmd(cfg, in_wav, out_wav, notches):
    cmd = [cfg.sox, str(in_wav), str(out_wav)]
    for c in notches:
        f0 = float(c['f0_hz'])
        q = float(c.get('q', 80.0))
        q = max(2.0, q / float(cfg.q_scale))
        gain = float(c.get('gain_db', -24.0))
        cmd += ['equalizer', f'{f0}', f'{q}', f'{gain}']
    return cmd


def _ffmpeg_anequalizer_cmd(cfg, in_wav, out_wav, notches):
    # anequalizer uses bandwidth w in Hz, so derive from bw_hz if present
    parts_c0 = []
    parts_c1 = []
    for c in notches:
        f0 = float(c['f0_hz'])
        bw = float(c.get('bw_hz', max(5.0, f0 / max(2.0, float(c.get('q', 80.0))))))
        w = max(2.0, bw * 1.2)
        g = float(c.get('gain_db', -24.0))
        parts_c0.append(f"c0 f={f0}:w={w}:g={g}")
        parts_c1.append(f"c1 f={f0}:w={w}:g={g}")
    # join into one filter; apply both channels
    filt = 'anequalizer=' + '|'.join(parts_c0 + parts_c1)
    cmd = [cfg.ffmpeg, '-y' if cfg.force else '-n', '-hide_banner', '-loglevel', 'error',
           '-i', str(in_wav), '-filter:a', filt, '-c:a', 'pcm_s24le', str(out_wav)]
    return cmd


def main(argv=1, **kwargs):
    cfg = ToneCleanupConfig.cli(argv=argv, data=kwargs, strict=True)
    input_wav = ub.Path(cfg.input_wav).absolute()

    if cfg.workdir is None:
        cfg.workdir = str(input_wav.parent.parent) if input_wav.parent.name == 'work' else str(input_wav.parent)
    workdir = ub.Path(cfg.workdir).absolute()

    if cfg.output_wav is None:
        cfg.output_wav = str((workdir / 'work' / '10_dewhine.wav').absolute())
    output_wav = ub.Path(cfg.output_wav).absolute()
    output_wav.parent.ensuredir()

    payload = yaml.safe_load(ub.Path(cfg.candidates_yaml).read_text())
    candidates = payload.get('candidates', payload)

    notches = filter_candidates(
        candidates,
        max_notches=cfg.max_notches,
        min_prominence_db=cfg.min_prominence_db,
        min_persistence=cfg.min_persistence,
    )

    if not notches:
        raise RuntimeError('No notches selected after filtering. Check thresholds or YAML actions.')

    if output_wav.exists() and not cfg.force:
        raise FileExistsError(f'Output exists: {output_wav} (use --force)')

    if cfg.method == 'sox':
        cmd = _sox_equalizer_cmd(cfg, input_wav, output_wav, notches)
    elif cfg.method == 'ffmpeg':
        cmd = _ffmpeg_anequalizer_cmd(cfg, input_wav, output_wav, notches)
    else:
        raise KeyError(cfg.method)

    if cfg.verbose:
        print('RUN:', ' '.join(map(shlex.quote, cmd)))
        print(f'Applying {len(notches)} notches -> {output_wav}')
    _run(cmd, verbose=cfg.verbose)

    manifest = {
        'input_wav': str(input_wav),
        'output_wav': str(output_wav),
        'method': cfg.method,
        'num_notches': len(notches),
        'notches': notches,
        'cmd': cmd,
    }
    (workdir / 'notes' / 'tone_cleanup').ensuredir()
    (workdir / 'notes' / 'tone_cleanup' / 'cleanup_manifest.json').write_text(json.dumps(manifest, indent=2))

    if cfg.write_removed:
        removed = output_wav.parent / (output_wav.stem + '_removed.wav')
        cmd2 = [cfg.sox, '-m', '-v', '1', str(input_wav), '-v', '-1', str(output_wav), str(removed)]
        _run(cmd2, verbose=cfg.verbose)
        if cfg.verbose:
            print('Wrote:', removed)

    if cfg.make_plots:
        notes_dpath = workdir / 'notes' / 'tone_cleanup'
        notes_dpath.ensuredir()
        y0, sr = read_audio(input_wav)
        y1, sr1 = read_audio(output_wav)
        S0, f0, t0 = stft_db(to_mono(y0), sr, n_fft=cfg.n_fft, hop=cfg.hop)
        S1, f1, t1 = stft_db(to_mono(y1), sr1, n_fft=cfg.n_fft, hop=cfg.hop)
        # spectrum = median
        P0 = S0.mean(axis=1)
        P1 = S1.mean(axis=1)

        plot_spectrum(f0, P0, candidates=notches[:50], out_fpath=notes_dpath / 'spectrum_before.png', title='Before (annotated)')
        plot_spectrum(f1, P1, candidates=notches[:50], out_fpath=notes_dpath / 'spectrum_after.png', title='After (annotated)')
        plot_spectrogram(f0, t0, S0, candidates=notches[:50], out_fpath=notes_dpath / 'spectrogram_before.png',
                         title='Before spectrogram', db_floor=cfg.db_floor, db_ceil=cfg.db_ceil)
        plot_spectrogram(f1, t1, S1, candidates=notches[:50], out_fpath=notes_dpath / 'spectrogram_after.png',
                         title='After spectrogram', db_floor=cfg.db_floor, db_ceil=cfg.db_ceil)

        if cfg.verbose:
            print('Wrote plots to:', notes_dpath)

    if cfg.verbose:
        print('Done.')

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
