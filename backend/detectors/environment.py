"""Automatic routing estimates the recording channel independently of authenticity."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from .xgb_loader import load_xgb_model
from . import telephone,playback

DIR=Path(__file__).resolve().parents[2]/'models/phase17'


@lru_cache(maxsize=1)
def load():
    cfg=json.loads((DIR/'windows_config.json').read_text())
    path=DIR/'windows.json'
    if (cfg['version']!=17 or cfg['schema']!=playback.SCHEMA or
            cfg['sha256']!=playback.sha(path) or not 0<cfg['cutoff']<1):
        raise ValueError('Invalid environment model')
    model=load_xgb_model(path, n_jobs=2)
    return cfg,model


def choose(seconds,high,edge,score,cutoff):
    if not (0<=high<=1 and 0<=edge<=1 and 0<=score<=1 and 0<seconds<=300):
        raise ValueError('Invalid channel measurement')
    if telephone.eligible(seconds,high,edge):
        return 'call','limited_bandwidth'
    if high<1e-4 or seconds<3:
        return 'standard','limited_evidence'
    if score>=cutoff:
        return 'playback','playback_features'
    return 'standard','general_speech'


def measure(audio,band):
    spans,X=playback.crops(audio)
    if not spans:
        raise ValueError('No usable environment windows')
    scores=load()[1].predict_proba(X)[:,1].tolist()
    return route(scores,audio.report['original']['duration_seconds'],band)


def route(scores,seconds,band):
    cfg,_=load()
    high,edge=band['high_fraction'],band['edge_fraction']
    if not scores or not all(0<=s<=1 for s in scores):
        raise ValueError('Invalid window score')
    score=float(np.mean(scores))
    method,reason=choose(seconds,high,edge,score,cfg['cutoff'])
    return dict(version=17,method=method,reason=reason,playback_score=score,
                cutoff=cfg['cutoff'],sha256=cfg['sha256'],high_fraction=high,edge_fraction=edge,
                window_scores=scores)


def validate(seconds,item,current):
    if len(item['window_scores'])!=len(current['windows']):
        raise ValueError('Invalid window count')
    expected=route(item['window_scores'],seconds,item)
    actual='call' if 'call' in current else 'playback' if 'phase16' in current else 'standard'
    if actual!=expected['method'] or 'phase15' in current:
        raise ValueError('Environment selection mismatch')
    if actual=='call' and any(item[k]!=current['call'][k] for k in ('high_fraction','edge_fraction')):
        raise ValueError('Call bandwidth mismatch')
    current['environment']=expected
    current['review_reasons'].append('automatic_environment_review')
