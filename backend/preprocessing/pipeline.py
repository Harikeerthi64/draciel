"""Recording-level preprocessing. All time spans are half-open."""
from dataclasses import dataclass
from functools import lru_cache
from math import gcd
from pathlib import Path
from uuid import uuid4

import numpy as np
import onnxruntime as ort
import soxr
from scipy.fft import next_fast_len
from scipy.signal import resample

from .audio_input import read_audio

RATE = 16000
WINDOW = RATE * 4
HOP = WINDOW // 2
MODEL = Path(__file__).resolve().parents[2] / 'models/silero-silero_vad_16k_sequence.onnx'


def downsample(x, rate):
    """Preserve the upper speech band used by the 16 kHz feature models."""
    # Exact rational lengths keep the sampling grid fixed. Silence separates
    # the endpoints of the FFT's periodic extension and is removed afterwards.
    divisor = gcd(rate, RATE)
    src, dst = rate // divisor, RATE // divisor
    count = max(1, round(len(x) * RATE / rate))
    blocks = next_fast_len((len(x) + rate // 20 + src - 1) // src, real=True)
    padded = np.pad(x, (0, blocks * src - len(x)))
    return resample(padded, blocks * dst)[:count].copy()


@lru_cache(maxsize=1)
def _session():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    if not MODEL.is_file():
        raise RuntimeError('Run python training/setup_vad.py first')
    return ort.InferenceSession(str(MODEL), options, providers=['CPUExecutionProvider'])


def speech_regions(x):
    # Silero sequence input uses 64 preceding samples and a 512 sample frame.
    padded = np.pad(x, (64, -len(x) % 512))
    frames = np.lib.stride_tricks.sliding_window_view(padded, 576)[::512]
    h = c = np.zeros((1, 1, 128), dtype=np.float32)
    scores = []
    for start in range(0, len(frames), 512):
        block = np.ascontiguousarray(frames[start:start+512])
        probs, h, c = _session().run(None, {'input': block, 'h': h, 'c': c})
        scores.append(probs)
    active = np.concatenate(scores) >= 0.5
    edges = np.flatnonzero(np.diff(np.r_[False, active, False])) * 512
    return [(int(a), min(int(b), len(x))) for a, b in edges.reshape(-1, 2)]


@dataclass
class PreparedAudio:
    samples: np.ndarray
    report: dict

    def segments(self):
        for item in self.report['segments']:
            clip = self.samples[item['start']:item['end']]
            yield np.pad(clip, (0, item['padding']))


def prepare_audio(source, filename=None, *, normalize=False):
    raw, metadata = read_audio(source, filename)
    rate = metadata['sample_rate']
    clipped = float(np.mean(np.abs(raw) >= 0.999))
    x = raw.mean(axis=1, dtype=np.float32)
    history = ['validated and decoded', 'averaged channels' if raw.shape[1] > 1 else 'already mono']
    # Avoid large prime FFT sizes for unusual source rates.
    if rate in (22050, 24000, 32000, 44100, 48000, 88200, 96000):
        x = downsample(x, rate)
        history.append(f'resampled {rate} to {RATE} Hz with band-limited FFT v1')
    elif rate != RATE:
        x = soxr.resample(x, rate, RATE, quality='HQ')
        history.append(f'resampled {rate} to {RATE} Hz with soxr HQ')
    if not len(x) or not np.isfinite(x).all():
        raise ValueError('Invalid signal after resampling')
    peak = float(np.abs(x).max())
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    # Default preserves in-range amplitudes. Optional boost is limited to 12 dB.
    gain = min(4.0 if normalize and rms >= 0.001 else 1.0,
               (0.95 if normalize else 1.0) / peak) if peak else 1.0
    x *= gain
    history.append(f'linear gain {gain:.8g}')
    regions = speech_regions(x)
    speech = sum(b-a for a, b in regions)
    flags = []
    if rms < 0.001:
        flags.append('very_quiet')
    if clipped >= 0.01:
        flags.append('possible_clipping')
    if speech < RATE // 2:
        flags.append('insufficient_speech')
    if speech / len(x) < 0.1:
        flags.append('low_speech_coverage')
    segments = []
    start = 0
    while True:
        end = min(start + WINDOW, len(x))
        segments.append(dict(start=start, end=end, padding=WINDOW-(end-start)))
        if end == len(x):
            break
        start += HOP
    history += ['Silero VAD 6.3 at threshold 0.5, no trimming', '4 s windows, 2 s hop']
    return PreparedAudio(x, dict(case_id=uuid4().hex, original=metadata, sample_rate=RATE,
        frames=len(x), gain=gain, speech_regions=regions, segments=segments, history=history,
        quality=dict(peak_before_gain=peak, rms_before_gain=rms, clipped_fraction=clipped,
                     speech_seconds=speech/RATE, speech_coverage=speech/len(x), flags=flags,
                     status='review' if flags else 'ok')))
