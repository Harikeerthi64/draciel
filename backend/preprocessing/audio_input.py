"""Read one immutable snapshot of a local recording or uploaded bytes."""
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile

import imageio_ffmpeg
import numpy as np
import soundfile as sf

MAX_BYTES = 50 * 1024**2
MAX_SECONDS = 300
FORMATS = {'.wav': {'WAV', 'WAVEX'}, '.mp3': {'WAV', 'WAVEX'}, '.flac': {'FLAC'},
           '.ogg': {'OGG'}, '.m4a': {'WAV', 'WAVEX'}}


class InvalidAudio(ValueError):
    pass


def _decode_ffmpeg(data, ext):
    if ext == '.m4a' and data[4:8] != b'ftyp':
        raise InvalidAudio('Expected an M4A container')
    if ext == '.mp3' and (data[:4] in (b'RIFF', b'fLaC', b'OggS') or data[4:8] == b'ftyp'):
        raise InvalidAudio('Audio content does not match extension')
    container = 'mov' if ext == '.m4a' else 'mp3'
    label = ext[1:].upper()
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / f'input{ext}'
        dest = Path(tmp) / 'decoded.wav'
        source.write_bytes(data)
        try:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-nostdin', '-v', 'error',
                            '-xerror', '-protocol_whitelist', 'file', '-f', container,
                            '-i', str(source), '-map', '0:a:0', '-t', str(MAX_SECONDS+1),
                            '-fs', '240000000', '-c:a', 'pcm_f32le', str(dest)],
                           stderr=subprocess.PIPE, check=True, timeout=45)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise InvalidAudio(f'Cannot decode {label} audio') from exc
        if dest.stat().st_size >= 240000000:
            raise InvalidAudio('Decoded recording exceeds size limit')
        return dest.read_bytes()


def read_audio(source, filename=None):
    """Return frames x channels float32 samples and JSON-compatible metadata."""
    if isinstance(source, bytes):
        data = source
    else:
        path = Path(source)
        filename = path.name
        if not path.is_file():
            raise InvalidAudio('Recording not found')
        with path.open('rb') as stream:
            data = stream.read(MAX_BYTES + 1)
    name = Path(filename or '').name
    ext = Path(name).suffix.lower()
    if ext not in FORMATS or not 0 < len(data) <= MAX_BYTES:
        raise InvalidAudio('Unsupported format, empty file or file over 50 MiB')
    if ext == '.wav' and data[:4] == b'RIFF' and int.from_bytes(data[4:8], 'little') + 8 > len(data):
        raise InvalidAudio('Truncated WAV container')
    decoded = _decode_ffmpeg(data, ext) if ext in ('.m4a', '.mp3') else data
    try:
        with sf.SoundFile(io.BytesIO(decoded)) as f:
            if f.format not in FORMATS[ext]:
                raise InvalidAudio('Audio content does not match extension')
            if not 8000 <= f.samplerate <= 96000 or f.channels not in (1, 2):
                raise InvalidAudio('Expected mono or stereo audio at 8-96 kHz')
            if not 0 < f.frames <= f.samplerate * MAX_SECONDS:
                raise InvalidAudio('Expected up to five minutes of audio')
            samples = f.read(dtype='float32', always_2d=True)
            if len(samples) != f.frames or not np.isfinite(samples).all():
                raise InvalidAudio('Incomplete or non-finite audio')
            return samples, dict(filename=name, size_bytes=len(data), format=ext[1:],
                                 sha256=hashlib.sha256(data).hexdigest(), channels=f.channels,
                                 frames=f.frames, sample_rate=f.samplerate,
                                 duration_seconds=f.frames/f.samplerate)
    except sf.SoundFileError as exc:
        raise InvalidAudio('Unreadable or corrupt audio') from exc
