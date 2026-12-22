import io
import json
from copy import deepcopy

import numpy as np
import pytest
import soundfile as sf

from backend.agents.workflow import investigate
from backend.detectors.fusion import ROOT, FILE
from backend.evidence.collector import analyze
from training.investigate_examples import AUDIO


def example(name):
    f = ROOT/f'experiments/phase7/{name}.json'
    if not f.exists() or not FILE.exists():
        pytest.skip('Generate the Phase 7 evidence first')
    return json.loads(f.read_text())


@pytest.mark.parametrize('case,label,risk',[
    ('genuine','likely_genuine','low'),('synthetic','likely_synthetic','high'),
    ('conflict','inconclusive','medium')])
def test_saved_cases(case,label,risk):
    package = example(case)
    original = deepcopy(package)
    report = investigate(package)
    assert package==original
    json.dumps(report,allow_nan=False)
    assert report['decision']['classification']==label
    assert report['decision']['synthetic_speech_risk']==risk
    assert report['validation']['status']=='verified'
    assert report['analysis']['feature_count']==890
    assert len(report['trace'])==(4 if case=='conflict' else 3)
    if case=='conflict':
        assert report['replay']['status']=='source_unavailable'
        assert report['validation']['synthetic_votes']==2


def test_verified_replay_once():
    source = AUDIO/'LA_E_8339197.flac'
    if not source.exists():
        pytest.skip('Needs original FLAC')
    r=investigate(example('conflict'),source=source)
    assert r['replay']['hash_verified']
    assert r['replay']['status']=='reproduced'
    assert sum('recheck' in step['tools'] for step in r['trace'])==1
    assert r['decision']['classification']=='inconclusive'


def test_source_mismatch(tmp_path):
    source=tmp_path/'wrong.wav'
    source.write_bytes(b'wrong source')
    r=investigate(example('conflict'),source=source)
    assert 'hash mismatch' in r['replay']['issue']
    assert r['decision']['synthetic_speech_risk']=='undetermined'


def test_quality_gate():
    buf=io.BytesIO()
    sf.write(buf,np.zeros(16000),16000,format='WAV')
    r=investigate(analyze(buf.getvalue(),'silence.wav'))
    assert r['decision']['classification']=='insufficient_quality'
    assert r['validation']['status']=='skipped'
    assert 'replay' not in r


@pytest.mark.parametrize('change',[
    lambda p:p['evidence'].pop('E06'),
    lambda p:p['evidence']['E09']['top'][0].update(contribution=99),
    lambda p:p['evidence']['E08'].update(rms_mean=float('nan')),
    lambda p:p['evidence']['E04'].update(prediction='synthetic'),
    lambda p:p['evidence']['E07']['segments'][0].update(raw_score=100),
    lambda p:p['evidence']['E10'].update(synthetic_votes=4),
    lambda p:p['evidence']['E11']['methods']['stack'].update(score=0),
    lambda p:p['provenance'].update(fusion_version=999),
    lambda p:p['assessment'].update(classification='synthetic')])
def test_untrusted_claims(change):
    pkg=example('genuine')
    change(pkg)
    r=investigate(pkg)
    assert r['decision']['classification']=='inconclusive'
    assert r['decision']['synthetic_speech_risk']=='undetermined'
    assert 'replay' not in r
    assert r['decision']['reasons']



def test_controlled_segment_conflict():
    import numpy as np
    from backend.detectors.dl import LENGTH
    parts=[]
    for uid in ('LA_E_4581379','LA_E_2834763'):
        path=AUDIO/(uid+'.flac')
        if not path.exists() or not FILE.exists():
            pytest.skip('Needs Phase 7 and source dataset')
        samples, rate=sf.read(path,dtype='float32')
        assert rate==16000
        parts.append(np.resize(samples,LENGTH))
    buf=io.BytesIO()
    sf.write(buf,np.concatenate(parts),16000,format='WAV',subtype='FLOAT')
    r=investigate(analyze(buf.getvalue(),'controlled.wav'))
    assert r['validation']['segment_count']==3
    assert 'segment_conflict' in r['decision']['reasons']
    assert r['decision']['classification']=='inconclusive'
