"""Recording-level acoustic features for unpadded 16 kHz speech."""
import numpy as np
from scipy.fft import dct, irfft, rfft
from scipy.ndimage import correlate1d

RATE = 16000
HOP = 160
FREQ = np.fft.rfftfreq(512, 1/RATE).astype('f')
WINDOW = np.hamming(400).astype('f')
STATS = ('mean', 'std', 'min', 'max', 'median', 'skew', 'excess_kurtosis')
TRACKS = [f'{kind}_{i:02d}' for kind in ('mfcc', 'lfcc', 'delta_mfcc', 'delta_lfcc',
          'delta2_mfcc', 'delta2_lfcc') for i in range(20)]
TRACKS += ['centroid_hz', 'bandwidth_hz', 'rolloff85_hz', 'flatness', 'zcr', 'rms', 'pitch_hz']
FEATURE_NAMES = tuple(f'{name}_{stat}' for name in TRACKS for stat in STATS) + ('pitch_voiced_fraction',)


def _bank(edges):
    left, center, right = (x[:, None] for x in (edges[:-2], edges[1:-1], edges[2:]))
    return np.maximum(0, np.minimum((FREQ-left)/(center-left), (right-FREQ)/(right-center)))


BANKS = np.vstack([_bank(np.geomspace(700, 8700, 42)-700),
                   _bank(np.linspace(0, 8000, 42))]).T.copy().astype('f')


def _frames(x, width, step):
    if len(x) < width:
        x = np.pad(x, (0, width-len(x)))
    return np.lib.stride_tricks.sliding_window_view(x, width)[::step]


def _pitch(x):
    # Normalized autocorrelation for lags 40..266 (60-400 Hz).
    y = _frames(x, 640, 320)
    y = y - y.mean(axis=1, keepdims=True)
    energy = np.cumsum(y*y, axis=1, dtype=np.float64)
    total = energy[:, -1:]
    ac = irfft(abs(rfft(y, n=1024))**2)[:, 39:268]
    denom = np.sqrt(energy[:, 372:601][:, ::-1] * (total-energy[:, 38:267]))
    corr = ac / np.maximum(denom, 1e-12)
    mid = corr[:, 1:-1]
    peaks = np.where((mid > corr[:, :-2]) & (mid >= corr[:, 2:]), mid, 0)
    good = (peaks.max(axis=1) >= .6) & (total[:, 0] > 640e-8)
    # Prefer the first strong peak to reduce octave-down errors.
    lag = 40 + (peaks >= .95*peaks.max(axis=1, keepdims=True)).argmax(axis=1)
    return RATE / lag[good], good.mean()


def _summary(tracks):
    mean = tracks.mean(axis=1, dtype=np.float64)
    centered = tracks - mean[:, None]
    std = np.sqrt((centered*centered).mean(axis=1))
    stable = std > 1e-8
    z = centered / np.where(stable, std, 1)[:, None]
    zz = z*z
    return np.column_stack((mean, std, tracks.min(axis=1), tracks.max(axis=1),
                            np.median(tracks, axis=1), np.where(stable, (zz*z).mean(axis=1), 0),
                            np.where(stable, (zz*zz).mean(axis=1)-3, 0))).ravel()


def extract_features(samples, sample_rate=RATE):
    """Return float32 vector ordered by FEATURE_NAMES, without metadata or label."""
    x = np.asarray(samples, dtype=np.float32)
    if sample_rate != RATE or x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError('Expected nonempty finite 16 kHz mono samples')
    frames = _frames(x, 400, HOP)
    power = abs(rfft(frames * WINDOW, n=512))**2 / 512
    log_bands = np.log(np.maximum(power @ BANKS, 1e-12)).reshape(len(frames), 2, 40)
    cep = dct(log_bands, norm='ortho')[:, :, :20].reshape(len(frames), 40).T.copy()
    kernel = [-.2, -.1, 0, .1, .2]
    delta = correlate1d(cep, kernel, mode='nearest')
    delta2 = correlate1d(delta, kernel, mode='nearest')
    total = power.sum(axis=1)
    weights = power / np.maximum(total[:, None], 1e-20)
    center = weights @ FREQ
    bandwidth = np.sqrt(((FREQ-center[:, None])**2 * weights).sum(axis=1))
    rolloff = FREQ[(np.cumsum(weights, axis=1) >= .85).argmax(axis=1)]
    flat = np.exp(np.log(np.maximum(power, 1e-12)).mean(axis=1)) / np.maximum(power.mean(axis=1), 1e-12)
    flat = np.where(total > 0, np.minimum(flat, 1), 0)
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    rms = np.sqrt((frames*frames).mean(axis=1))
    tracks = np.vstack((cep, delta, delta2, center, bandwidth, rolloff, flat, zcr, rms))
    pitch, fraction = _pitch(x)
    result = np.r_[_summary(tracks), _summary(pitch[None, :] if pitch.size else np.zeros((1,1))), fraction]
    result = result.astype('f')
    if not np.isfinite(result).all():
        raise ValueError('Non-finite features')
    return result
