"""Read-only checks and bounded reanalysis tools for Phase 7 evidence."""
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from backend.detectors import dl, ml
from backend.detectors.fusion import load_config, NAMES
from backend.evidence.collector import IDS, LABEL, consolidate, analyze, explain
from backend.features import FEATURE_NAMES
from backend.preprocessing.audio_input import MAX_BYTES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Expected a finite number')
    return value


def match(actual, expected, ref):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), ref+' fields differ')
        for key, value in expected.items():
            match(actual[key], value, ref+'.'+key)
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual)==len(expected), ref+' length differs')
        for i, value in enumerate(expected):
            match(actual[i], value, f'{ref}[{i}]')
    elif isinstance(expected, float):
        require(math.isclose(number(actual),expected,rel_tol=1e-5,abs_tol=1e-5),ref+' differs')
    else:
        require(type(actual) is type(expected) and actual==expected,ref+' differs')


def inspect_package(package):
    require(package['schema_version']==1 and isinstance(package['case_id'],str)
            and package['case_id'], 'Invalid Phase 7 header')
    e = package['evidence']
    src, q, prep = e['E01'], e['E02'], e['E03']
    require(re.fullmatch('[a-f0-9]{64}',src['sha256']), 'E01 invalid SHA-256')
    duration = number(src['duration_seconds'])
    require(0 < duration <= 300 and src['channels'] in (1,2)
            and 8000 <= number(src['sample_rate']) <= 96000
            and math.isclose(duration,number(src['frames'])/src['sample_rate']), 'E01 invalid duration or format')
    require(prep['sample_rate']==16000 and prep['history'] and number(prep['gain'])>0,
            'E03 invalid preprocessing')
    end = total = 0
    for a,b in prep['speech_regions_samples']:
        require(end<=a<b<=math.ceil(duration*16000)+1,'E03 invalid speech region')
        total += b-a
        end = b
    match(q['speech_seconds'],total/16000,'E02 speech duration')
    require(0<=number(q['speech_coverage'])<=1 and 0<=number(q['clipped_fraction'])<=1
            and abs(duration*q['speech_coverage']-q['speech_seconds'])<=.0001,'E02 inconsistent coverage')
    flags = [name for name,flag in [
        ('very_quiet',number(q['rms_before_gain']) < .001),
        ('possible_clipping',q['clipped_fraction']>=.01),
        ('insufficient_speech',total<8000),
        ('low_speech_coverage',q['speech_coverage']<.1)] if flag]
    match(q['flags'],flags,'E02 flags')
    match(q['status'],'review' if flags else 'ok','E02 status')
    if flags:
        return dict(status='insufficient_quality',flags=flags,refs=['E01','E02','E03'])
    missing = [f'E{i:02}' for i in range(4,12) if f'E{i:02}' not in e]
    require(not missing,'Missing '+', '.join(missing))
    features, shap = e['E08'], e['E09']
    require(set(features)==set(FEATURE_NAMES),'E08 feature schema mismatch')
    for v in features.values():
        number(v)
    require(shap['source']=='E06' and len(shap['top'])==10,'E09 invalid explanation')
    margin = number(shap['bias']) + number(shap['remainder'])
    for t in shap['top']:
        match(t['value'],features[t['feature']],'E09 feature')
        margin += number(t['contribution'])
    require(math.isclose(margin,number(e['E06']['raw_score']),abs_tol=1e-4,rel_tol=1e-5),
            'E09 contributions do not reconstruct E06')
    return dict(status='ok',feature_count=len(features),speech_coverage=q['speech_coverage'],
                measurements={k:features[k] for k in ('rms_mean','pitch_hz_mean','centroid_hz_mean')},
                xgboost_contributors=shap['top'][:3],refs=['E01','E02','E03','E08','E09'])


def phase15_revision(e):
    full=e.get('E12',{})
    return full['phase15']['config'].get('revision',1) if 'phase15' in full else False


def cross_check(package):
    e = package['evidence']
    cfg = load_config()
    match(package['provenance'],dict(model_sha256=cfg['models'],fusion_version=cfg['version'],
                                    order=cfg['order']),'provenance')
    X = np.array([[e['E08'][k] for k in FEATURE_NAMES]],dtype=np.float32)
    for n in NAMES[:-1]:
        key = IDS[n]
        bundle = ml.load_detector(n)
        s,p,y = ml.predict_features(bundle,X)
        match(e[key],dict(model=n,raw_score=float(s[0]),raw_threshold=float(bundle['cutoff']),
                          synthetic_probability=float(p[0]),prediction=LABEL[int(y[0])]),key)
        if n=='xgboost':
            match(e['E09'],explain(bundle,X,s[0]),'E09')
    cal = json.loads((dl.DIR/'calibration.json').read_text())
    d = e['E07']
    match(d['raw_threshold'],cal['cutoff'],'E07 cutoff')
    segments = d['segments']
    expected = list(dl.spans(round(e['E01']['duration_seconds']*dl.RATE)))
    require(len(segments)==len(expected),'E07 segment count mismatch')
    for segment,(a,b) in zip(segments,expected):
        require(abs(number(segment['start_seconds'])-a/dl.RATE)<=1/dl.RATE and
                abs(number(segment['end_seconds'])-b/dl.RATE)<=1/dl.RATE,'E07 invalid timing')
        for k,v in dl.decision(number(segment['raw_score']),cal).items():
            match(segment[k],v,'E07 segment '+k)
            match(d[k],segments[0][k],'E07 prefix '+k)
    conflict = len({s['prediction'] for s in segments})>1
    match(d['segment_disagreement'],conflict,'E07 disagreement')
    rebuilt = dict(e)
    assessment = consolidate(rebuilt,cfg)
    for ref in ('E10','E11'):
        match(e[ref],rebuilt[ref],ref)
    match(package['assessment'],assessment,'preliminary assessment')
    ag = rebuilt['E10']
    result = dict(status='verified',**ag,segment_count=len(segments),segment_conflict=conflict,
                reasons=assessment['review_reasons'],selected=cfg['selected'],
                predictions={n:e[IDS[n]]['prediction'] for n in NAMES},
                refs=['E04','E05','E06','E07','E08','E09','E10','E11'])
    if 'E12' in e:
        from backend.detectors.recording import reconstruct, decision_checks
        current = reconstruct(e,X,e['E12']['windows'],e['E12'].get('call'),use_room='room' in e['E12'],
                              use_phase15=phase15_revision(e),
                              playback_rows=e['E12'].get('phase16',{}).get('windows'))
        if 'environment' in e['E12']:
            from backend.detectors.environment import validate
            validate(e['E01']['duration_seconds'],e['E12']['environment'],current)
        match(e['E12'],current,'E12')
        result['recording_prediction'] = current['prediction']
        result['recording_method'] = 'call' if 'call' in current else 'fusion'
        result['reasons'] = decision_checks(e)
        result['refs'].append('E12')
    return result


def recheck(package, path):
    e = package['evidence']
    methods = e['E11']['methods']
    result = dict(fusion_votes={k:v['prediction'] for k,v in methods.items()},
                  segment_votes=[s['prediction'] for s in e['E07']['segments']],
                  refs=['E01','E04','E05','E06','E07','E11'])
    if 'E12' in e:
        result['refs'].append('E12')
        result['fusion_votes']['recording'] = e['E12']['prediction']
    if path is None:
        return dict(result,status='source_unavailable')
    # Only an explicit caller-supplied path may be opened. Never follow package paths.
    path = Path(path)
    with path.open('rb') as f:
        data = f.read(MAX_BYTES+1)
    require(len(data)<=MAX_BYTES and hashlib.sha256(data).hexdigest()==e['E01']['sha256'],
            'E01 source hash mismatch')
    fresh = analyze(data,path.name,recording_policy='E12' in e,use_room='room' in e.get('E12',{}),
                    use_phase15=phase15_revision(e),use_phase16='phase16' in e.get('E12',{}),
                    automatic='environment' in e.get('E12',{}))['evidence']
    require('E10' in fresh,'Source quality failed on replay')
    changed = [key for key in IDS.values() if fresh[key]['prediction']!=e[key]['prediction']]
    if 'E12' in e:
        try:
            match(fresh.get('E12'),e['E12'],'recording replay')
        except ValueError:
            changed.append('recording')
    delta = {key:abs(fresh[key]['raw_score']-e[key]['raw_score']) for key in IDS.values()}
    if [s['prediction'] for s in fresh['E07']['segments']]!=result['segment_votes']:
        changed.append('segments')
    return dict(result,status='changed' if changed else 'reproduced',changed=changed,
                raw_score_differences=delta,hash_verified=True)

