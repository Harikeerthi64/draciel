"""Traceable model evidence for one validated audio snapshot."""
from datetime import datetime, timezone

import numpy as np
import xgboost as xgb

from backend.detectors.dl import predict_prepared
from backend.detectors.fusion import NAMES, combine, load_config, review_mask
from backend.detectors.ml import load_detector, predict_features
from backend.features import FEATURE_NAMES, extract_features
from backend.preprocessing import prepare_audio

LABEL = ('genuine','synthetic')
IDS = dict(zip(NAMES,('E04','E05','E06','E07')))


def explain(bundle, X, score):
    model = bundle['model']
    end = model.best_iteration + 1
    values = model.get_booster().predict(xgb.DMatrix(X), iteration_range=(0,end),
                                         pred_contribs=True)[0].astype(float)
    if not np.isclose(values.sum(),score,atol=1e-4):
        raise ValueError('SHAP values do not reconstruct XGBoost margin')
    top = np.argsort(-np.abs(values[:-1]))[:10]
    return dict(source='E06', units='XGBoost raw margin, positive favors synthetic',
                bias=float(values[-1]), remainder=float(values[:-1].sum()-values[top].sum()),
                top=[dict(feature=FEATURE_NAMES[i],value=float(X[0,i]),contribution=float(values[i]))
                     for i in top])


def consolidate(records, cfg):
    raw, probs, votes = [], [], []
    for n in NAMES:
        item = records[IDS[n]]
        if item['model'] != n or not np.isfinite(item['raw_threshold']):
            raise ValueError('Invalid detector or cutoff')
        vote = int(item['raw_score'] >= item['raw_threshold'])
        if LABEL[vote] != item['prediction']:
            raise ValueError('Score and prediction disagree')
        votes.append(vote)
        raw.append(item['raw_score'])
        probs.append(item['synthetic_probability'])
    outputs = {}
    for k,m in cfg['methods'].items():
        s,p = combine([raw],[probs],m)
        if not np.isfinite([s[0],p[0],m['cutoff']]).all():
            raise ValueError('Non-finite fusion output')
        outputs[k] = dict(score=float(s[0]),synthetic_probability=float(p[0]),
                          threshold=m['cutoff'],prediction=LABEL[int(s[0]>=m['cutoff'])])
    selected = outputs[cfg['selected']]['prediction']
    reasons = []
    if review_mask([votes],[LABEL.index(selected)])[0]:
        reasons.append('model_conflict')
    if records['E07']['segment_disagreement']:
        reasons.append('segment_conflict')
    records['E10'] = dict(synthetic_votes=sum(votes),unanimous=len(set(votes))==1,
                          probability_range=max(probs)-min(probs),
                          supporting=[i for i in IDS.values() if records[i]['prediction']==selected],
                          conflicting=[i for i in IDS.values() if records[i]['prediction']!=selected])
    records['E11'] = dict(inputs=list(IDS.values()), selected=cfg['selected'], methods=outputs,
                          selected_parameters=cfg['methods'][cfg['selected']])
    return dict(classification='inconclusive' if reasons else selected, review_reasons=reasons,
                evidence_refs=['E02','E07','E10','E11'])


def analyze(source, filename=None, *, detector=None, case_id=None, progress=None, recording_policy=None,
            use_room=None, use_phase15=None, use_phase16=False, automatic=False):
    audio = prepare_audio(source,filename)
    r = audio.report
    if case_id is not None:
        r['case_id'] = case_id
    evidence = {'E01':r['original'], 'E02':r['quality'],
                'E03':dict(history=r['history'],sample_rate=r['sample_rate'],gain=r['gain'],
                           speech_regions_samples=r['speech_regions'])}
    package = dict(schema_version=1, case_id=r['case_id'], timestamp=datetime.now(timezone.utc).isoformat(),
                   evidence=evidence, limitations=[
                       'Probabilities are experimental estimates. The classical models share acoustic features.',
                       'AASIST uses the first 64600 samples for fusion. Additional windows are exploratory.',
                       'Fusion methods reuse detector outputs and are not independent votes.',
                       'Results may be unreliable on compressed calls, singing and newer voice generators.'])
    if r['quality']['status'] != 'ok':
        package['assessment'] = dict(classification='insufficient_quality',
                                     review_reasons=r['quality']['flags'],evidence_refs=['E02'])
        return package
    if progress:
        progress('feature_extraction',15)
    cfg = load_config()
    package['provenance'] = dict(model_sha256=cfg['models'],fusion_version=cfg['version'],order=cfg['order'])
    X = extract_features(audio.samples)[None,:]
    evidence['E08'] = dict(zip(FEATURE_NAMES,X[0].tolist()))
    if progress:
        progress('classical_detection',25)
    for n in NAMES[:-1]:
        bundle = load_detector(n)
        raw,p,label = predict_features(bundle,X)
        evidence[IDS[n]] = dict(model=n, raw_score=float(raw[0]),raw_threshold=bundle['cutoff'],
                                 synthetic_probability=float(p[0]),prediction=LABEL[int(label[0])])
        if n=='xgboost':
            evidence['E09'] = explain(bundle,X,raw[0])
    if progress:
        progress('aasist',40)
    dl = predict_prepared(audio,detector=detector)
    evidence['E07'] = {k:dl[k] for k in ('raw_score','raw_threshold','synthetic_probability',
                                         'prediction','segments','segment_disagreement','scope')}
    evidence['E07']['model'] = 'aasist'
    if progress:
        progress('fusion',52)
    package['assessment'] = consolidate(evidence,cfg)
    from backend.detectors import multilingual, recording, telephone
    if recording_policy is None:
        recording_policy = recording.CONFIG.exists()
    if recording_policy:
        if progress:
            progress('multilingual_detection',55)
        windows = multilingual.predict(audio)['windows']
        if windows:
            selection = None
            if automatic:
                from backend.detectors import environment
                selection = environment.measure(audio,telephone.bandwidth(audio.samples))
                use_phase16 = selection['method']=='playback'
                use_phase15 = False
            call = telephone.measure(audio.samples) if not use_phase16 and telephone.PATH.exists() else None
            playback_rows = None
            if use_phase16:
                from backend.detectors.playback import measure
                playback_rows = measure(audio)
                use_phase15 = False
            if use_room is None:
                from backend.detectors.room import PATH
                use_room = PATH.is_file()
            if use_phase15 is None:
                from backend.detectors.paired import enabled
                use_phase15 = enabled()
            evidence['E12'] = recording.reconstruct(evidence, X, windows, call, use_room=use_room,
                                                     use_phase15=use_phase15, playback_rows=playback_rows)
            if automatic:
                environment.validate(r['original']['duration_seconds'],selection,evidence['E12'])
                package['limitations'].append('Phase 17 estimates the channel from sound. Device identity and recording history are unknown. Review the selected method.')
            if 'phase15' in evidence['E12']:
                package['limitations'].append('Phase 15 uses simulated playback during training. Human review is required. Dhwani and Phase 13 are reference evidence.')
            if 'room' in evidence['E12']:
                package['limitations'].append('Phase 14 uses direct and simulated playback training. Real device performance is unverified. Review is required.')
            if call is not None:
                package['limitations'].append('The call model was trained on simulated channels. Independent review is required.')
            package['limitations'][1] = 'Full-recording fusion uses all AASIST windows. The reference stack uses the first.'
            if 'phase16' in evidence['E12']:
                package['limitations'][1] = 'Phase 16 estimates speech origin for audio played through a speaker. AASIST and Dhwani are reference evidence. Unseen devices and generators can cause errors. Review required.'
            package['limitations'].append('The recording score is experimental. Review flagged decisions before use.')
    return package
