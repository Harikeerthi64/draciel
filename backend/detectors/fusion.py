"""Shared scoring for benchmark and single-recording evidence."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
FILE = ROOT/'models/fusion/config.json'
NAMES = ('logistic', 'forest', 'xgboost', 'aasist')
WEIGHTS = {
    'logistic_aasist': [.5,0,0,.5],
    'forest_aasist': [0,.5,0,.5],
    'xgboost_aasist': [0,0,.5,.5],
    'mean': [.25]*4,
}


def fingerprints():
    keys = [f'ml/{n}.joblib' for n in NAMES[:-1]] + ['aasist/AASIST.pth','aasist/calibration.json']
    return {k: hashlib.sha256((ROOT/'models'/k).read_bytes()).hexdigest() for k in keys}


def load_config():
    config = json.loads(FILE.read_text())
    if config['models'] != fingerprints() or config['order'] != list(NAMES):
        raise ValueError('Detector artifacts changed. Refit fusion.')
    return config


def combine(raw, probabilities, method):
    raw, p = np.asarray(raw,float), np.asarray(probabilities,float)
    if (raw.ndim != 2 or raw.shape != p.shape or raw.shape[1] != 4 or
            not np.isfinite(raw).all() or not ((0 <= p) & (p <= 1)).all()):
        raise ValueError('Expected four finite scores and probabilities per row')
    w = np.asarray(method['weights'],float)
    if w.shape != (4,) or not np.isfinite(w).all():
        raise ValueError('Invalid coefficients')
    if 'bias' in method:
        score = raw @ w + method['bias']
        return score, expit(score)
    if np.min(w) < 0 or not np.isclose(w.sum(),1):
        raise ValueError('Invalid mixture')
    score = np.clip(p @ w,0,1)
    return score, score


def review_mask(decisions, fused):
    """Conservative policy: accept only unanimous decisions matching fusion."""
    return np.any(np.asarray(decisions) != np.asarray(fused)[:,None], axis=1)
