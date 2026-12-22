from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.features import extract_features, FEATURE_NAMES
from backend.preprocessing import prepare_audio


def test_schema_and_tone():
    t = np.arange(16000) / 16000
    row = extract_features(.5 * np.sin(2*np.pi*200*t))
    assert row.shape == (890,) and row.dtype == np.float32
    assert len(set(FEATURE_NAMES)) == len(row)
    features = dict(zip(FEATURE_NAMES, row))
    assert features['pitch_hz_mean'] == pytest.approx(200, abs=2)
    assert features['rms_mean'] == pytest.approx(.5/np.sqrt(2), abs=.001)
    assert features['centroid_hz_mean'] == pytest.approx(200, abs=3)
    assert features['pitch_voiced_fraction'] == 1
    assert features['zcr_mean'] == pytest.approx(.025, abs=.003)


@pytest.mark.parametrize('n', [1, 399, 400, 640, 64000])
def test_silence(n):
    row = extract_features(np.zeros(n))
    assert np.isfinite(row).all()
    assert (row[-8:] == 0).all()
    assert row[FEATURE_NAMES.index('delta_lfcc_00_mean')] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize('bad', [[], [np.nan], [np.inf], np.zeros((100,2))])
def test_invalid(bad):
    with pytest.raises(ValueError):
        extract_features(bad)
    with pytest.raises(ValueError):
        extract_features([0], 44100)


def test_inference_parity():
    path = Path('datasets/ASVspoof2019_LA/LA/ASVspoof2019_LA_train/flac/LA_T_1138215.flac')
    if not path.exists():
        pytest.skip('ASVspoof unavailable')
    x, sr = sf.read(path, dtype='float32')
    batch = extract_features(x, sr)
    live = extract_features(prepare_audio(path).samples)
    np.testing.assert_array_equal(batch, live)
    assert batch[FEATURE_NAMES.index('delta2_mfcc_03_std')] > 0
    assert not np.array_equal(batch[:140], batch[140:280])
