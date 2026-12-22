import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import soundfile as sf

from backend.detectors.ml import MODEL_DIR, predict_audio, predict_features
from training.train_ml import operating_point, OUT, DATA
from training.evaluate_ml import metrics


def test_eer():
    y = np.array([0,0,1,1])
    assert operating_point(y, np.array([0,.1,.3,.4])) == (0, .3)
    assert operating_point(y, np.ones(4))[0] == .5
    m = metrics(y, y, y.astype(float), y)
    assert m['eer'] == m['brier'] == 0
    assert m['recall'] == m['precision'] == 1


def test_reject_bad_features():
    with pytest.raises(ValueError):
        predict_features({}, np.ones((1,889)))
    with pytest.raises(ValueError):
        predict_features({}, np.full((1,890),np.nan))


def test_review_silence():
    f = io.BytesIO()
    sf.write(f,np.zeros(16000),16000,format='WAV')
    assert predict_audio(f.getvalue(),'quiet.wav')['prediction'] == 'review'


@pytest.mark.skipif(not (OUT/'evaluation_predictions.csv').exists(), reason='Run Phase 5 first')
def test_saved_predictions():
    results = pd.read_csv(OUT/'evaluation_predictions.csv')
    manifest = pd.read_csv(DATA/'eval.csv')
    assert np.array_equal(results.utterance_id, manifest.utterance_id)
    default = json.loads((MODEL_DIR/'selection.json').read_text())['primary']
    for idx in [0, manifest.query('target == 0').index[0]]:
        for name in ['logistic','forest','xgboost']:
            r = predict_audio(DATA/manifest.path[idx], name=None if name == default else name)
            assert r['model'] == name
            assert r['synthetic_probability'] == pytest.approx(results[name+'_p'][idx], abs=.0001)
            assert (r['prediction']=='synthetic') == bool(results[name+'_decision'][idx])
            assert r['calibration_warning']
