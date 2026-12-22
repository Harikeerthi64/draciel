"""Phase 16 physical playback detectors. Input is audio, never a device ID or filename."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.signal import butter,sosfilt
from .xgb_loader import load_xgb_model
from backend.features import FEATURE_NAMES,extract_features
from backend.detectors.multilingual import intervals

DIR=Path(__file__).resolve().parents[2]/'models/phase16'
BAND=butter(3,[110,7400],btype='bandpass',output='sos',fs=16000)
FIELDS=['replay_xgb','replay_linear']
SCHEMA=hashlib.sha256(json.dumps(FEATURE_NAMES).encode()).hexdigest()


def crops(audio):
    x=audio.samples
    spans=list(intervals(len(x),audio.report['speech_regions']))
    features=[]
    for start,end,_ in spans:
        clip=sosfilt(BAND,x[start:end])
        clip*=.055/max(float(clip.std()),1e-6)
        features.append(extract_features(clip.astype('float32')))
    return spans,np.asarray(features,dtype='float32')


def sha(file):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


@lru_cache(maxsize=1)
def load():
    cfg=json.loads((DIR/'fusion.json').read_text())
    if cfg['schema']!=SCHEMA or cfg['fields']!=FIELDS or cfg['version']!=16:
        raise ValueError('Playback model schema mismatch')
    for name in ('replay.json','linear.npz'):
        if sha(DIR/name)!=cfg['sha256'][name]:
            raise ValueError('Playback detector checksum mismatch')
    tree=load_xgb_model(DIR/'replay.json', n_jobs=2)
    with np.load(DIR/'linear.npz',allow_pickle=False) as p:
        return cfg,tree,p['w'],float(p['b'])


def logits(X,tree,w,b):
    inputs=np.column_stack([tree.predict(X,output_margin=True),X@w+b])
    if not np.isfinite(inputs).all():
        raise ValueError('Invalid playback margins')
    return inputs


def measure(audio):
    spans,X=crops(audio)
    if not spans:
        raise ValueError('No usable speech')
    _,tree,w,b=load()
    return [dict(start=a,end=z,speech=n,margins=m.tolist())
            for (a,z,n),m in zip(spans,logits(X,tree,w,b))]


def pool(values,speech):
    x=np.asarray(values,float)
    weights=np.asarray(speech,float)
    if (x.shape!=(len(weights),2) or not len(weights) or not np.isfinite(x).all()
        or not np.isfinite(weights).all() or np.any(weights<=0)):
        raise ValueError('Invalid playback evidence')
    return np.average(np.clip(x,-6,6),weights=weights,axis=0)


def combine(rows,spans,config):
    if [(r['start'],r['end'],r['speech']) for r in rows]!=spans:
        raise ValueError('Playback window mismatch')
    inputs=pool([r['margins'] for r in rows],[r['speech'] for r in rows])
    weights=np.asarray(config['weights'],float)
    if (config['fields']!=FIELDS or weights.shape!=(2,) or not np.isfinite(weights).all()
            or np.any(weights<0) or not np.isfinite(config['bias'])):
        raise ValueError('Invalid playback fusion')
    score=float(expit(inputs@weights+config['bias']))
    return dict(score=score,prediction='synthetic' if score>=.5 else 'genuine',
                phase16=dict(inputs=dict(zip(FIELDS,inputs.tolist())),config=config,windows=rows))
