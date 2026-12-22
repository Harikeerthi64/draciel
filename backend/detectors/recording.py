"""Phase 13. Full-recording fusion, separate from the reference stack."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from .xgb_loader import load_xgb_model

from . import multilingual

DIR = Path(__file__).resolve().parents[2]/'models/phase13'
CONFIG = DIR/'decision.json'
ACOUSTIC = DIR/'acoustic.json'
POLICY = 'voice-risk-v2'
FIELDS = ['adapted_xgboost', 'aasist_mean', 'dhwani_mean_logit']


def vector(acoustic, aasist, windows):
    if not windows or not aasist:
        raise ValueError('No speech windows')
    scores = np.asarray([w['score'] for w in windows])
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError('Invalid window score')
    # Limit the influence of extreme softmax outputs from any single crop.
    mean = np.average(logit(np.clip(scores, .001, .999)), weights=[w['speech'] for w in windows])
    x = np.array([acoustic, np.mean(aasist), mean],float)
    if not np.isfinite(x).all():
        raise ValueError('Non-finite recording scores')
    return x


def combine(x, config):
    if config['fields'] != FIELDS or config['dhwani_sha256'] != multilingual.SHA:
        raise ValueError('Recording fusion model mismatch')
    score = float(x @ np.array(config['weights']) + config['bias'])
    if not np.isfinite(score):
        raise ValueError('Non-finite recording decision')
    return dict(score=float(expit(score)), prediction='synthetic' if score >= 0 else 'genuine')


@lru_cache(maxsize=1)
def load():
    config = json.loads(CONFIG.read_text())
    if hashlib.sha256(ACOUSTIC.read_bytes()).hexdigest()!=config['acoustic_sha256']:
        raise ValueError('Acoustic detector mismatch')
    model = load_xgb_model(ACOUSTIC, n_jobs=2)
    return config, model


def call_result(margin):
    if not np.isfinite(margin):
        raise ValueError('Non-finite call margin')
    return dict(score=float(expit(margin)), prediction='synthetic' if margin>=0 else 'genuine')


def reconstruct(records, X, windows, call=None, *, use_room=False, use_phase15=False, playback_rows=None):
    from . import paired
    config, model = load()
    src, prep = records['E01'], records['E03']
    spans = list(multilingual.intervals(round(src['duration_seconds']*16000), prep['speech_regions_samples']))
    if [(w['start'],w['end'],w['speech']) for w in windows]!=spans:
        raise ValueError('Invalid multilingual window timing')
    acoustic = float(model.predict(X,output_margin=True)[0])
    segments = [s['raw_score'] for s in records['E07']['segments']]
    x = vector(acoustic, segments, windows)
    result = combine(x, config)
    reasons = []
    if call is not None:
        from .telephone import validate
        inputs = {key:call[key] for key in ('high_fraction','edge_fraction','narrow','features')}
        checked = validate(inputs,src['duration_seconds'])
        reference = result
        result = dict(**call_result(checked['margin']),call=checked,wideband=reference)
        reasons.append('limited_bandwidth_call')
        if reference['prediction'] != result['prediction']:
            reasons.append('wideband_fusion_conflict')
    stack = records['E11']['methods'][records['E11']['selected']]['prediction']
    if playback_rows is not None:
        from . import playback
        if call is not None or use_phase15:
            raise ValueError('Multiple recording policies')
        original = result
        result = playback.combine(playback_rows,spans,playback.load()[0])
        result['phase16']['reference_score'] = original['score']
        reasons.append('physical_playback_review')
        if original['prediction'] != result['prediction']:
            reasons.append('original_fusion_conflict')
        a,b = result['phase16']['inputs'].values()
        if (a>=0)!=(b>=0):
            reasons.append('playback_detector_conflict')
    elif use_phase15 and call is None and paired.eligible(src['duration_seconds']):
        original = result
        result = paired.predict(X,x[1],int(use_phase15))
        result['phase15']['reference_score'] = original['score']
        reasons.append('experimental_paired_fusion')
        if original['prediction'] != result['prediction']:
            reasons.append('original_fusion_conflict')
        a,b,_ = result['phase15']['inputs'].values()
        if (a>=0)!=(b>=0):
            reasons.append('paired_acoustic_conflict')
    elif use_room and call is None and 12 <= src['duration_seconds'] <= 40:
        from . import room
        margin = float(room.load().predict(X, output_margin=True)[0])
        original = result
        result = room.fuse(original['score'], acoustic, stack, margin)
        reasons.append('experimental_room_fusion')
        if original['prediction'] != result['prediction']:
            reasons.append('original_fusion_conflict')
        if (margin >= 0) != (result['prediction'] == 'synthetic'):
            reasons.append('room_detector_conflict')
    if result['prediction'] != stack:
        reasons.append('reference_stack_conflict')
    if .35 <= result['score'] <= .65:
        reasons.append('near_decision_boundary')
    if len({w['score']>=.5 for w in windows})>1:
        reasons.append('multilingual_window_conflict')
    if (acoustic>=0) != (result['prediction']=='synthetic'):
        reasons.append('adapted_detector_conflict')
    if (x[2]>=0) != (result['prediction']=='synthetic'):
        reasons.append('multilingual_detector_conflict')
    return dict(**result,windows=windows,inputs=dict(zip(FIELDS,x.tolist())),
                config=config,review_reasons=reasons)


def decision_checks(records):
    reasons = []
    if records['E10']['conflicting']:
        reasons.append('model_conflict')
    if records['E07']['segment_disagreement']:
        reasons.append('segment_conflict')
    return reasons + records['E12']['review_reasons']

