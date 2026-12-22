"""Specialist for signals with very little power above 4 kHz."""
import numpy as np
from functools import lru_cache
from pathlib import Path
import hashlib
import json
from .xgb_loader import load_xgb_model
from scipy.signal import resample_poly, welch
from backend.features import extract_features

PATH = Path(__file__).resolve().parents[2]/'models/phase13/calls.json'


def eligible(duration, high, edge):
    return 12 <= duration <= 65 and 0 <= high < 1e-4 and high*30 < edge <= 1


@lru_cache(maxsize=1)
def load():
    fingerprint = hashlib.sha256(PATH.read_bytes()).hexdigest()
    if fingerprint != json.loads(PATH.with_suffix('.sha256.json').read_text())['sha256']:
        raise ValueError('Call model checksum mismatch')
    model = load_xgb_model(PATH, n_jobs=2)
    return model, fingerprint


def measure(x):
    if not 12 <= len(x)/16000 <= 65:
        return None
    ratios = bandwidth(x)
    if not ratios['narrow']:
        return None
    return dict(**ratios, features=features(x).tolist())


def validate(item,duration):
    if not eligible(duration,item['high_fraction'],item['edge_fraction']) or item['narrow'] is not True:
        raise ValueError('Invalid call routing')
    values=np.asarray(item['features'],dtype='float32')
    if values.shape!=(890,) or not np.isfinite(values).all():
        raise ValueError('Invalid telephone features')
    model, fingerprint=load()
    margin=float(model.predict(values[None,:],output_margin=True)[0])
    return dict(**item,margin=margin,sha256=fingerprint)


def bandwidth(x):
    hz,power = welch(x,16000,nperseg=min(len(x),1024))
    total = power.sum()
    if total <= 0:
        raise ValueError('No signal')
    high = float(power[hz>4000].sum()/total)
    edge = float(power[(hz>=3000)&(hz<=4000)].sum()/total)
    # A narrow channel restricts usable bandwidth for either class.
    return dict(high_fraction=high,edge_fraction=edge,
                narrow=bool(high < 1e-4 and edge > high*30))


def features(x):
    # Consistent bandwidth for both training and inference. Time axis stays at 16 kHz.
    low = resample_poly(x,2,5,window=('kaiser',9.0))
    band = resample_poly(low,5,2,window=('kaiser',9.0))[:len(x)]
    return extract_features(band)

