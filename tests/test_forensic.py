import io
from copy import deepcopy
import numpy as np
import pytest
import soundfile as sf

from backend.agents.workflow import investigate
from backend.evidence.collector import analyze
from backend.forensic.assessment import assess,digest,load,save
from training.assess_examples import P7,P8,AUDIO


def inputs(key='conflict'):
    if not (P7/f'{key}.json').exists():
        pytest.skip('Needs Phase 7 and 8 examples')
    return load(P7/f'{key}.json'),load(P8/f'{key}.json')


@pytest.mark.parametrize('case,expected',[('genuine','likely_genuine'),('synthetic','likely_synthetic'),
                                         ('conflict','inconclusive')])
def test_preserve(case,expected,tmp_path):
    p,r=inputs(case)
    original=deepcopy(p)
    result=assess(p,r,source=AUDIO/p['evidence']['E01']['filename'])
    assert result['integrity']['source_check']=='matched'
    assert result['decision']==r['decision']
    assert result['decision']['classification']==expected
    assert len(result['evidence_index'])==11 and p==original
    for ref,pointer in result['evidence_index'].items():
        data=result
        for key in pointer[1:].split('/'):
            data=data[key]
        assert data==p['evidence'][ref]
    save(result,tmp_path/'case.json')
    data=load(tmp_path/'case.json')
    assert data.pop('assessment_sha256')==digest(data)
    result['decision']['classification']='tampered'
    with pytest.raises(ValueError,match='digest'):
        save(result,tmp_path/'wrong.json')


def test_quality_only():
    buf=io.BytesIO()
    sf.write(buf,np.zeros(16000),16000,format='WAV')
    p=analyze(buf.getvalue(),'silence.wav')
    report=assess(p,investigate(p))
    assert report['decision']['classification']=='insufficient_quality'
    assert report['integrity']['source_check']=='not_supplied'
    assert set(report['evidence_index'])=={'E01','E02','E03'}
    assert 'interpretation' not in report


@pytest.mark.parametrize('corrupt',[
    lambda p,r:r.update(case_id='different'),
    lambda p,r:r['decision'].update(classification='likely_synthetic'),
    lambda p,r:r['decision'].update(synthetic_speech_risk='low'),
    lambda p,r:r['validation'].update(synthetic_votes=4),
    lambda p,r:r['trace'].pop(),
    lambda p,r:r['replay'].update(hash_verified=False),
    lambda p,r:p['evidence']['E11'].update(selected='mean'),
    lambda p,r:p['evidence'].pop('E06')])
def test_reject_modified_inputs(corrupt):
    p,r=inputs()
    corrupt(p,r)
    with pytest.raises(ValueError):
        assess(p,r)


def test_wrong_source(tmp_path):
    file=tmp_path/'wrong.wav'
    file.write_bytes(b'No audio')
    with pytest.raises(ValueError,match='hash'):
        assess(*inputs(),source=file)


def test_mixed_segments():
    if not (P8/'controlled_evidence.json').exists():
        pytest.skip('Needs controlled mixture')
    r=assess(load(P8/'controlled_evidence.json'),load(P8/'controlled_investigation.json'))
    assert r['interpretation']['segment_disagreement']
    assert r['decision']['status']=='review'
    assert r['validation']['segment_count']==3
