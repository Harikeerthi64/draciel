import io

import numpy as np
import pytest
import soundfile as sf

from backend.detectors.dl import LENGTH, crop, spans, decision, predict_audio, AASIST, DIR


def test_official_crop():
    short = np.array([1,2,3],dtype=np.float32)
    assert np.array_equal(crop(short), np.tile(short, LENGTH//3+1)[:LENGTH])
    assert np.array_equal(crop(np.arange(LENGTH+4)),np.arange(LENGTH))
    for bad in ([],[np.nan],np.zeros((2,3))):
        with pytest.raises(ValueError):
            crop(bad)


@pytest.mark.parametrize('n',[3,LENGTH,LENGTH+1,LENGTH*3+437])
def test_coverage(n):
    intervals = list(spans(n))
    assert intervals[0][0] == 0 and intervals[-1][1] == n
    assert all(end-start == min(LENGTH,n) for start,end in intervals)
    assert all(a<c<=b for (a,b),(c,d) in zip(intervals,intervals[1:]))


def test_direction():
    config = dict(slope=1,intercept=0,cutoff=.5)
    assert decision(.5,config)['prediction'] == 'synthetic'
    assert decision(-2,config)['prediction'] == 'genuine'


def test_abstain():
    audio = io.BytesIO()
    sf.write(audio,np.zeros(16000),16000,format='WAV')
    assert predict_audio(audio.getvalue(),'test.wav')['prediction'] == 'review'


@pytest.mark.skipif(not (DIR/'AASIST.pth').exists(),reason='Run setup_aasist')
def test_model_cpu():
    scores = AASIST('cpu').scores(np.zeros((1,LENGTH),dtype=np.float32))
    assert scores.shape == (1,) and np.isfinite(scores).all()
