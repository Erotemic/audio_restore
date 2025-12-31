#!/usr/bin/env python3
r"""
Initialize an audio restoration working directory from an input video/audio
file.

This script:
1) Creates a structured work directory (project folder).
2) Extracts audio to a high-quality WAV working file (48 kHz, stereo by default).
3) Optionally extracts a video-only reference copy (for A/V sync later).
4) Generates quick-look spectrogram images to help identify whine/hum.

Requirements:
    pip install scriptconfig ubelt

External dependencies:
    ffmpeg (and ffprobe) installed and available on PATH.

Example:
    python prepare.py \
        --input foo.mkv \
        --workdir /data/joncrall/restoration/prototype/foo
"""
from __future__ import annotations

import json
import shlex

import scriptconfig as scfg
import ubelt as ub


class PrepareConfig(scfg.DataConfig):
    """
    Prepare a working directory for audio restoration experiments.
    """
    input = scfg.Value(None, help='Input video/audio file path', required=True, position=1)
    workdir = scfg.Value(None, help='Working directory to create (default: ./<input_stem>_work)')
    force = scfg.Value(False, isflag=True, help='If specified, overwrite existing outputs when possible')

    # Audio extraction settings
    out_sr = scfg.Value(48000, help='Output sample rate for working WAV')
    out_channels = scfg.Value(2, help='Output audio channels (1=mono, 2=stereo)')
    out_sample_fmt = scfg.Value('flt', help='Output sample format for WAV (s16, s24, s32, flt)')
    audio_track = scfg.Value(None, help='Optional: select audio stream index (ffmpeg -map 0:a:<idx>)')

    # Optional extraction of a reference video copy (useful for A/V sync later)
    extract_video_ref = scfg.Value(False, isflag=True, help='If specified, saves a video-only reference file')

    # Spectrogram settings
    make_spectrograms = scfg.Value(False, isflag=True, help='If specified, generate spectrogram images')
    spectrogram_size = scfg.Value('1920x1080', help='Spectrogram image size WxH')
    spectrogram_fps = scfg.Value(1, help='Frames for spectrogram generation (usually 1)')
    spectrogram_highband_hz = scfg.Value(8000, help='Also generate a zoomed highband spectrogram from this freq up')

    # Misc
    ffmpeg = scfg.Value('ffmpeg', help='ffmpeg executable')
    ffprobe = scfg.Value('ffprobe', help='ffprobe executable')
    verbose = scfg.Value(2, help='Verbosity level (0 quiet, 1 normal, 2 very verbose)')


def _log(msg: str, *, level: int = 1, cfg: PrepareConfig | None = None):
    if cfg is None or cfg.verbose >= level:
        print(msg)


def _run_cmd(cmd, cfg: PrepareConfig):
    """
    Run a command via ub.cmd, raising if it fails.
    """
    _log('RUN: ' + ' '.join(map(shlex.quote, cmd)), level=2, cfg=cfg)
    info = ub.cmd(cmd, verbose=cfg.verbose >= 2)
    if info['ret'] != 0:
        raise RuntimeError(ub.codeblock(
            f"""
            Command failed with exit code {info['ret']}:
            {' '.join(map(shlex.quote, cmd))}

            stdout:
            {info['out']}

            stderr:
            {info['err']}
            """
        ))
    return info


def _ffprobe_json(cfg: PrepareConfig, input_path: ub.Path) -> dict:
    cmd = [
        cfg.ffprobe,
        '-hide_banner',
        '-v', 'error',
        '-print_format', 'json',
        '-show_format',
        '-show_streams',
        str(input_path),
    ]
    info = _run_cmd(cmd, cfg)
    try:
        data = json.loads(info['out'])
    except Exception as ex:
        raise RuntimeError(ub.codeblock(
            f"""
            Failed to parse ffprobe JSON output: {ex}
            Raw:
            {info['out']}
            """
        ))
    return data


def _pick_audio_stream(probe: dict, cfg: PrepareConfig) -> tuple[int | None, str | None]:
    """
    Return (audio_stream_index, audio_stream_codec_name) within the 0:a stream list.

    Note: ffmpeg stream spec '-map 0:a:<idx>' uses the index in the audio-stream
    list, not the global stream index.
    """
    audio_streams = [s for s in probe.get('streams', []) if s.get('codec_type') == 'audio']
    if not audio_streams:
        return None, None

    if cfg.audio_track is not None:
        if cfg.audio_track < 0 or cfg.audio_track >= len(audio_streams):
            raise ValueError(f'--audio_track {cfg.audio_track} is out of range. Found {len(audio_streams)} audio streams.')
        s = audio_streams[cfg.audio_track]
        return cfg.audio_track, s.get('codec_name')

    s = audio_streams[0]
    return 0, s.get('codec_name')


def _codec_for_sample_fmt(sample_fmt: str) -> str:
    """
    Map a requested sample format to a compatible WAV PCM codec.
    """
    sample_fmt = str(sample_fmt).lower()
    if sample_fmt in {'s16', 's16le'}:
        return 'pcm_s16le'
    if sample_fmt in {'s24', 's24le'}:
        return 'pcm_s24le'
    if sample_fmt in {'s32', 's32le'}:
        return 'pcm_s32le'
    if sample_fmt in {'flt', 'f32', 'f32le', 'float', 'float32'}:
        return 'pcm_f32le'
    raise ValueError(f'Unsupported out_sample_fmt={sample_fmt!r}. Try one of: s16, s24, s32, flt')


def main(argv=1, **kwargs):
    cfg = PrepareConfig.cli(argv=argv, data=kwargs, strict=True)
    input_path = ub.Path(cfg.input).absolute()
    if not input_path.exists():
        raise FileNotFoundError(f'Input file does not exist: {input_path}')

    # Default workdir: ./<stem>_work in current directory
    if cfg.workdir is None:
        cfg.workdir = str((ub.Path.cwd() / (input_path.stem + '_work')).absolute())
    workdir = ub.Path(cfg.workdir).absolute()

    # Layout
    dirs = {
        'root': workdir,
        'input': workdir / 'input',
        'work': workdir / 'work',
        'derived': workdir / 'derived',
        'notes': workdir / 'notes',
        'recipes': workdir / 'recipes',
        'logs': workdir / 'logs',
        'spectrograms': workdir / 'notes' / 'spectrograms',
    }

    # Create directories
    for d in dirs.values():
        d.ensuredir()

    # Symlink/copy input into input/ for reproducibility
    local_fname = 'input-' + ub.hash_data(input_path.name)[0:24] + input_path.suffix
    local_input = dirs['input'] / local_fname
    if not local_input.exists() or cfg.force:
        try:
            if local_input.exists():
                local_input.delete()
            local_input.symlink_to(input_path)
            _log(f'Linked input -> {local_input}', cfg=cfg)
        except Exception:
            # Symlink failed; fall back to copy
            local_input.parent.ensuredir()
            ub.util_io.copy(src=str(input_path), dst=str(local_input), overwrite=cfg.force)
            _log(f'Copied input -> {local_input}', cfg=cfg)

    # Probe metadata
    probe = _ffprobe_json(cfg, local_input)

    # Save probe info
    probe_fpath = dirs['notes'] / 'ffprobe.json'
    if not probe_fpath.exists() or cfg.force:
        probe_fpath.write_text(json.dumps(probe, indent=2))

    # Extract summary info
    audio_stream_idx, audio_codec = _pick_audio_stream(probe, cfg)
    if audio_stream_idx is None:
        raise RuntimeError('No audio streams found in input; cannot prepare audio workflow.')

    # Write a README / notes scaffold
    readme_fpath = dirs['notes'] / 'README.txt'
    if not readme_fpath.exists() or cfg.force:
        readme_fpath.write_text(ub.codeblock(
            f"""
            Prepared: {ub.timestamp()}

            Input: {local_input}
            Workdir: {workdir}

            Audio settings:
              Selected audio stream: 0:a:{audio_stream_idx} (codec={audio_codec})
              Output WAV: sr={cfg.out_sr}, channels={cfg.out_channels}, sample_fmt={cfg.out_sample_fmt}

            Next steps:
              - Open work/00_audio.wav in Audacity/Reaper to inspect spectrogram.
              - Use notes/spectrograms/*.png to identify whine/hum frequencies.
              - Start adding scripts into recipes/ and outputs into work/.
            """
        ))

    # Create a baseline recipe scaffold
    recipe_fpath = dirs['recipes'] / 'restore_baseline.sh'
    if not recipe_fpath.exists() or cfg.force:
        recipe_fpath.write_text(ub.codeblock(
            r"""
            #!/usr/bin/env bash
            set -euo pipefail

            # Baseline restoration scaffold.
            # Edit notch frequencies after inspecting spectrograms in notes/spectrograms/

            IN="work/00_audio.wav"
            OUT="work/99_final.wav"

            # Example: dehum (60Hz + harmonics)
            # sox "$IN" work/10_dehum.wav \
            #   sinc -n 2048 -60 59-61 \
            #   sinc -n 2048 -60 119-121 \
            #   sinc -n 2048 -60 179-181

            # Example: dewhine (set F and BW)
            # F=10650
            # BW=40
            # sox work/10_dehum.wav work/20_dewhine.wav \
            #   sinc -n 4096 -60 ${F}-${BW},${F}+${BW}

            # Loudness normalize (optional)
            # ffmpeg -y -i work/20_dewhine.wav -filter:a loudnorm=I=-16:LRA=11:TP=-1.5 "$OUT"
            """
        ))
        recipe_fpath.chmod(0o775)

    # Extract audio to working WAV
    audio_out = dirs['work'] / '00_audio.wav'
    if audio_out.exists() and not cfg.force:
        _log(f'Audio already exists: {audio_out}', cfg=cfg)
    else:
        cmd = [cfg.ffmpeg, '-y' if cfg.force else '-n', '-hide_banner', '-loglevel', 'error', '-i', str(local_input)]
        cmd += ['-map', f'0:a:{audio_stream_idx}']
        cmd += ['-vn']
        audio_codec = _codec_for_sample_fmt(cfg.out_sample_fmt)
        cmd += ['-c:a', audio_codec]
        cmd += ['-ac', str(cfg.out_channels), '-ar', str(cfg.out_sr)]

        # Only set -sample_fmt when it's float; for integer PCM codecs it's redundant
        # and sometimes causes confusing errors with some ffmpeg builds.
        sf = str(cfg.out_sample_fmt).lower()
        if sf in {'flt', 'f32', 'f32le', 'float', 'float32'}:
            cmd += ['-sample_fmt', 'flt']

        cmd += [str(audio_out)]
        _run_cmd(cmd, cfg)
        _log(f'Wrote: {audio_out}', cfg=cfg)

    # Optional: extract video-only reference
    if cfg.extract_video_ref:
        video_ref = dirs['derived'] / '00_video_ref.mkv'
        if video_ref.exists() and not cfg.force:
            _log(f'Video reference already exists: {video_ref}', cfg=cfg)
        else:
            cmd = [cfg.ffmpeg, '-y' if cfg.force else '-n', '-hide_banner', '-loglevel', 'error', '-i', str(local_input)]
            cmd += ['-an', '-c:v', 'copy', str(video_ref)]
            _run_cmd(cmd, cfg)
            _log(f'Wrote: {video_ref}', cfg=cfg)

    # Spectrograms
    if cfg.make_spectrograms:
        dirs['spectrograms'].ensuredir()

        # Full-band spectrogram
        spec_full = dirs['spectrograms'] / '00_spectrogram_full.png'
        if not spec_full.exists() or cfg.force:
            cmd = [
                cfg.ffmpeg,
                '-y' if cfg.force else '-n',
                '-hide_banner', '-loglevel', 'error',
                '-i', str(audio_out),
                '-lavfi', f'showspectrumpic=s={cfg.spectrogram_size}:legend=1:color=channel',
                '-frames:v', str(cfg.spectrogram_fps),
                str(spec_full),
            ]
            _run_cmd(cmd, cfg)
            _log(f'Wrote: {spec_full}', cfg=cfg)

        # High-band zoom spectrogram (emphasize high freqs via highpass)
        spec_high = dirs['spectrograms'] / f'01_spectrogram_highpass_{cfg.spectrogram_highband_hz}Hz.png'
        if not spec_high.exists() or cfg.force:
            cmd = [
                cfg.ffmpeg,
                '-y' if cfg.force else '-n',
                '-hide_banner', '-loglevel', 'error',
                '-i', str(audio_out),
                '-lavfi', (
                    f'highpass=f={cfg.spectrogram_highband_hz},'
                    f'showspectrumpic=s={cfg.spectrogram_size}:legend=1:color=channel'
                ),
                '-frames:v', str(cfg.spectrogram_fps),
                str(spec_high),
            ]
            _run_cmd(cmd, cfg)
            _log(f'Wrote: {spec_high}', cfg=cfg)

    # Save config for reproducibility
    cfg_fpath = dirs['notes'] / 'prepare_config.json'
    if not cfg_fpath.exists() or cfg.force:
        cfg_fpath.write_text(json.dumps(cfg.asdict(), indent=2))

    _log('', cfg=cfg)
    _log('Preparation complete.', cfg=cfg)
    _log(f'Workdir: {workdir}', cfg=cfg)
    _log(f'Audio:   {audio_out}', cfg=cfg)
    _log(f'Notes:   {dirs["notes"]}', cfg=cfg)
    _log(f'Recipes: {dirs["recipes"]}', cfg=cfg)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
