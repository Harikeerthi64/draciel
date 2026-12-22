"""Acoustic ML detector loaded from verified sklearn-free portable artifacts."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from backend.detectors.xgb_loader import XGBBoosterModel, load_xgb_model

from backend.features import FEATURE_NAMES, extract_features
from backend.preprocessing import prepare_audio

MODEL_DIR = Path(__file__).resolve().parents[2]/'models/ml'
PORTABLE_DIR = MODEL_DIR/'portable'


def _sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class _PlattCalibrator:
    def __init__(self, coef, intercept):
        self.coef = float(coef)
        self.intercept = float(intercept)

    def predict_proba(self, scores):
        s = np.asarray(scores, dtype=np.float64).ravel()
        p = expit(s * self.coef + self.intercept)
        return np.column_stack((1.0 - p, p))


class _LogisticModel:
    def __init__(self, scaler_mean, scaler_scale, coef, intercept):
        self.scaler_mean = np.asarray(scaler_mean, dtype=np.float64)
        scale = np.asarray(scaler_scale, dtype=np.float64)
        self.scaler_scale = np.where(scale == 0.0, 1.0, scale)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = float(intercept)

    def decision_function(self, X):
        X = np.asarray(X, dtype=np.float64)
        return ((X - self.scaler_mean) / self.scaler_scale) @ self.coef + self.intercept


class _ForestModel:
    def __init__(self, offsets, left_child, right_child, feature, threshold, value_pos):
        self.offsets = np.asarray(offsets, dtype=np.int32)
        self.left_child = np.asarray(left_child, dtype=np.int32)
        self.right_child = np.asarray(right_child, dtype=np.int32)
        self.feature = np.asarray(feature, dtype=np.int32)
        self.threshold = np.asarray(threshold, dtype=np.float64)
        self.value_pos = np.asarray(value_pos, dtype=np.float64)

    def predict_proba(self, X):
        X = np.asarray(X, dtype=np.float64)
        n_rows = X.shape[0]
        n_trees = len(self.offsets) - 1
        totals = np.zeros(n_rows, dtype=np.float64)
        left_arr = self.left_child
        right_arr = self.right_child
        feat_arr = self.feature
        thresh_arr = self.threshold
        val_arr = self.value_pos
        for r in range(n_rows):
            row = X[r]
            acc = 0.0
            for t in range(n_trees):
                base = int(self.offsets[t])
                idx = 0
                while True:
                    pos = base + idx
                    lc = int(left_arr[pos])
                    if lc == -1:
                        acc += float(val_arr[pos])
                        break
                    if row[int(feat_arr[pos])] <= float(thresh_arr[pos]):
                        idx = lc
                    else:
                        idx = int(right_arr[pos])
            totals[r] = acc / n_trees
        return np.column_stack((1.0 - totals, totals))


class _XGBoostModel(XGBBoosterModel):
    pass


def raw_score(model, X):
    if isinstance(model, XGBBoosterModel) or (
        type(model).__name__ == 'XGBClassifier' and type(model).__module__.startswith('xgboost')
    ):
        return model.predict(X, output_margin=True).astype(float)
    if hasattr(model, 'decision_function'):
        return model.decision_function(X)
    return model.predict_proba(X)[:,1]


@lru_cache(maxsize=1)
def _load_manifest():
    manifest = json.loads((PORTABLE_DIR/'manifest.json').read_text(encoding='utf-8'))
    if manifest['feature_names'] != list(FEATURE_NAMES):
        raise ValueError('Detector schema mismatch')
    return manifest


@lru_cache(maxsize=3)
def _load_portable(name):
    entry = _load_manifest()['models'][name]
    artifact = PORTABLE_DIR/entry['artifact']
    if _sha256(artifact) != entry['sha256']:
        raise ValueError(f'Portable {name} checksum mismatch')
    source = MODEL_DIR/entry['source_joblib']
    if source.is_file() and _sha256(source) != entry['source_sha256']:
        raise ValueError(f'Source {name}.joblib checksum mismatch')
    if name == 'logistic':
        with np.load(artifact, allow_pickle=False) as data:
            model = _LogisticModel(data['scaler_mean'], data['scaler_scale'],
                                   data['coef'], data['intercept'])
            cal = _PlattCalibrator(data['cal_coef'], data['cal_intercept'])
            cutoff = float(data['cutoff'])
    elif name == 'forest':
        with np.load(artifact, allow_pickle=False) as data:
            model = _ForestModel(data['offsets'], data['left_child'], data['right_child'],
                                 data['feature'], data['threshold'], data['value_pos'])
            cal = _PlattCalibrator(data['cal_coef'], data['cal_intercept'])
            cutoff = float(data['cutoff'])
    else:
        meta = json.loads(artifact.read_text(encoding='utf-8'))
        xgb_path = MODEL_DIR/'xgboost.json'
        if _sha256(xgb_path) != meta['xgboost_json_sha256']:
            raise ValueError('XGBoost JSON checksum mismatch')
        model = load_xgb_model(xgb_path, n_jobs=None, best_iteration=meta['best_iteration'])
        cal = _PlattCalibrator(meta['cal_coef'], meta['cal_intercept'])
        cutoff = float(meta['cutoff'])
    return model, cal, cutoff


def load_detector(name=None):
    if name is None:
        name = json.loads((MODEL_DIR/'selection.json').read_text())['primary']
    if name not in ('logistic','forest','xgboost'):
        raise ValueError(name)
    model, calibrator, cutoff = _load_portable(name)
    return dict(model=model, calibrator=calibrator, cutoff=cutoff,
                feature_names=FEATURE_NAMES, name=name)


def predict_features(bundle, X):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES) or not np.isfinite(X).all():
        raise ValueError('Invalid feature matrix')
    scores = raw_score(bundle['model'], X)
    probabilities = bundle['calibrator'].predict_proba(scores[:,None])[:,1]
    return scores, probabilities, (scores >= bundle['cutoff']).astype('uint8')


def predict_audio(source, filename=None, *, name=None):
    audio = prepare_audio(source, filename)
    report = audio.report
    result = dict(case_id=report['case_id'], sha256=report['original']['sha256'],
                  quality=report['quality'])
    if report['quality']['status'] != 'ok':
        return dict(result, prediction='review', synthetic_probability=None)
    bundle = load_detector(name)
    X = extract_features(audio.samples)[None,:]
    score, prob, label = predict_features(bundle, X)
    return dict(result, model=bundle['name'], raw_score=float(score[0]),
                raw_threshold=bundle['cutoff'], synthetic_probability=float(prob[0]),
                probability_threshold=float(bundle['calibrator'].predict_proba([[bundle['cutoff']]])[0,1]),
                calibration_warning='Development calibration worsened held-out Brier scores. Do not interpret as reliable confidence.',
                prediction='synthetic' if label[0] else 'genuine')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('audio')
    parser.add_argument('--model', choices=['logistic','forest','xgboost'])
    args = parser.parse_args()
    print(json.dumps(predict_audio(args.audio, name=args.model), indent=2))
