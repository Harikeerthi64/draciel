"""Versioned, speaker-separated Phase 15 recording detectors and learned fusion."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.special import expit
from .xgb_loader import load_xgb_model
from backend.features import FEATURE_NAMES

DIR = Path(__file__).resolve().parents[2]/'models/phase15'
ACTIVE = DIR/'approved.sha256'
FIELDS = ['paired_xgboost', 'dynamic_logistic', 'aasist_mean']
DYNAMIC = [i for i,n in enumerate(FEATURE_NAMES) if n.startswith('delta') or
           (n.startswith(('lfcc_', 'mfcc_')) and n.endswith(('_std','_skew','_kurtosis')))]


def eligible(seconds):
    return 12 <= seconds <= 40


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def enabled():
    if not ACTIVE.is_file():
        return False
    for revision in (1,2):
        file=directory(revision)/'fusion.json'
        if file.is_file() and ACTIVE.read_text().strip()==fingerprint(file):
            return revision
    raise ValueError('Unverified Phase 15 configuration')


def directory(revision):
    if revision not in (1,2):
        raise ValueError('Unknown Phase 15 revision')
    return DIR if revision==1 else DIR/'second'


@lru_cache(maxsize=2)
def load(revision=1):
    folder=directory(revision)
    cfg=json.loads((folder/'fusion.json').read_text())
    if cfg.get('revision',1)!=revision:
        raise ValueError('Incorrect Phase 15 revision')
    for name in ('paired.json','dynamic.npz'):
        if fingerprint(folder/name)!=cfg['sha256'][name]:
            raise ValueError('Phase 15 detector checksum mismatch')
    if cfg['fields']!=FIELDS or cfg['feature_names_sha256']!=hashlib.sha256(
            json.dumps(FEATURE_NAMES).encode()).hexdigest():
        raise ValueError('Phase 15 schema mismatch')
    model=load_xgb_model(folder/'paired.json', n_jobs=2)
    with np.load(folder/'dynamic.npz',allow_pickle=False) as params:
        coef=params['coef']
        bias=float(params['bias'])
    return cfg,model,coef,bias


def margins(X,deep,model,coef,bias):
    X=np.asarray(X,dtype=np.float32)
    if X.ndim!=2 or X.shape[1]!=len(FEATURE_NAMES) or not np.isfinite(X).all():
        raise ValueError('Invalid acoustic measurements')
    result=np.column_stack([model.predict(X,output_margin=True), X[:,DYNAMIC]@coef+bias, deep])
    if not np.isfinite(result).all():
        raise ValueError('Invalid detector scores')
    return result


def calculate(inputs,config):
    z=np.asarray(inputs,dtype=float)
    weights=np.asarray(config['weights'],dtype=float)
    if (config['fields']!=FIELDS or z.shape!=(3,) or weights.shape!=(3,) or
            not np.isfinite(z).all() or not np.isfinite(weights).all() or
            np.any(weights<0) or not np.isfinite(config['bias'])):
        raise ValueError('Invalid Phase 15 fusion')
    return float(expit(z@weights+config['bias']))


def predict(X,deep,revision=1):
    config,model,coef,bias=load(revision)
    values=margins(X,[deep],model,coef,bias)[0]
    score=calculate(values,config)
    return dict(score=score,prediction='synthetic' if score>=.5 else 'genuine',
                phase15=dict(inputs=dict(zip(FIELDS,values.tolist())),config=config))
